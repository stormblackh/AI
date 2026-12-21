"""
P19-T4: Email & Calendar
IMAP/SMTP (fetch, send, filter), Matrix (matrix-nio), Telegram Bot API.
"""

import asyncio
import base64
import email
import imaplib
import logging
import re
import smtplib
import ssl
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.mime.application import MIMEApplication
from email.mime.base import MIMEBase
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import aiohttp

# Perbaikan v11: matrix-nio opsional (degradasi anggun bila tidak terpasang).
try:
    from nio import AsyncClient, MatrixRoom, RoomMessageText, InviteMemberEvent
except ImportError:  # pragma: no cover - lintas lingkungan
    AsyncClient = MatrixRoom = RoomMessageText = InviteMemberEvent = None

logger = logging.getLogger(__name__)


class EmailProtocol(str, Enum):
    """Email protocols."""
    IMAP = "imap"
    SMTP = "smtp"


class EmailFolder(str, Enum):
    """Standard email folders."""
    INBOX = "INBOX"
    SENT = "Sent"
    DRAFTS = "Drafts"
    TRASH = "Trash"
    SPAM = "Spam"
    ARCHIVE = "Archive"


@dataclass
class EmailAddress:
    """Email address with name."""
    email: str
    name: Optional[str] = None

    def __str__(self) -> str:
        if self.name:
            return f"{self.name} <{self.email}>"
        return self.email

    @classmethod
    def parse(cls, addr_str: str) -> "EmailAddress":
        """Parse email address string."""
        match = re.match(r'(.+?)\s*<(.+?)>', addr_str)
        if match:
            return cls(email=match.group(2), name=match.group(1).strip())
        return cls(email=addr_str.strip())


@dataclass
class EmailMessage:
    """Email message."""
    id: str
    subject: str
    from_addr: EmailAddress
    to_addrs: List[EmailAddress]
    cc_addrs: List[EmailAddress] = field(default_factory=list)
    bcc_addrs: List[EmailAddress] = field(default_factory=list)
    body_text: str = ""
    body_html: str = ""
    attachments: List[Dict[str, Any]] = field(default_factory=list)
    headers: Dict[str, str] = field(default_factory=dict)
    date: Optional[datetime] = None
    flags: Set[str] = field(default_factory=set)
    folder: str = "INBOX"

    def to_mime(self) -> MIMEMultipart:
        """Convert to MIME message."""
        msg = MIMEMultipart("alternative")
        msg["Subject"] = self.subject
        msg["From"] = str(self.from_addr)
        msg["To"] = ", ".join(str(a) for a in self.to_addrs)
        if self.cc_addrs:
            msg["Cc"] = ", ".join(str(a) for a in self.cc_addrs)

        if self.body_text:
            msg.attach(MIMEText(self.body_text, "plain", "utf-8"))
        if self.body_html:
            msg.attach(MIMEText(self.body_html, "html", "utf-8"))

        for att in self.attachments:
            part = MIMEBase(att.get("maintype", "application"), att.get("subtype", "octet-stream"))
            part.set_payload(att["data"])
            email.encoders.encode_base64(part)
            part.add_header(
                "Content-Disposition",
                f'attachment; filename="{att["filename"]}"'
            )
            msg.attach(part)

        return msg


@dataclass
class EmailFilter:
    """Email filter criteria."""
    folder: str = "INBOX"
    since: Optional[datetime] = None
    before: Optional[datetime] = None
    from_addrs: List[str] = field(default_factory=list)
    to_addrs: List[str] = field(default_factory=list)
    subject_contains: Optional[str] = None
    body_contains: Optional[str] = None
    has_attachment: Optional[bool] = None
    flags: Set[str] = field(default_factory=set)
    unread_only: bool = False
    limit: int = 50
    offset: int = 0


@dataclass
class IMAPConfig:
    """IMAP configuration."""
    host: str
    port: int = 993
    username: str = ""
    password: str = ""
    use_ssl: bool = True
    timeout: int = 30


@dataclass
class SMTPConfig:
    """SMTP configuration."""
    host: str
    port: int = 587
    username: str = ""
    password: str = ""
    use_tls: bool = True
    timeout: int = 30


class IMAPClient:
    """Async IMAP client."""

    def __init__(self, config: IMAPConfig):
        self.config = config
        self._conn: Optional[imaplib.IMAP4_SSL] = None
        self._lock = asyncio.Lock()

    async def connect(self) -> bool:
        """Connect to IMAP server."""
        async with self._lock:
            try:
                if self.config.use_ssl:
                    self._conn = imaplib.IMAP4_SSL(
                        self.config.host,
                        self.config.port,
                        timeout=self.config.timeout
                    )
                else:
                    self._conn = imaplib.IMAP4(
                        self.config.host,
                        self.config.port,
                        timeout=self.config.timeout
                    )
                    self._conn.starttls()

                self._conn.login(self.config.username, self.config.password)
                logger.info(f"Connected to IMAP {self.config.host}")
                return True
            except Exception as e:
                logger.error(f"IMAP connection failed: {e}")
                self._conn = None
                return False

    async def disconnect(self) -> None:
        """Disconnect from IMAP server."""
        async with self._lock:
            if self._conn:
                try:
                    self._conn.logout()
                except Exception:
                    pass
                self._conn = None

    async def list_folders(self) -> List[str]:
        """List available folders."""
        async with self._lock:
            if not self._conn:
                await self.connect()
            try:
                typ, data = self._conn.list()
                folders = []
                for line in data:
                    # Parse folder name from LIST response
                    parts = line.decode().split(' "/" ')
                    if len(parts) > 1:
                        folders.append(parts[1].strip('"'))
                return folders
            except Exception as e:
                logger.error(f"List folders failed: {e}")
                return []

    async def select_folder(self, folder: str, readonly: bool = True) -> bool:
        """Select folder."""
        async with self._lock:
            if not self._conn:
                await self.connect()
            try:
                typ, data = self._conn.select(folder, readonly=readonly)
                return typ == "OK"
            except Exception as e:
                logger.error(f"Select folder failed: {e}")
                return False

    async def search(self, criteria: str) -> List[str]:
        """Search messages."""
        async with self._lock:
            if not self._conn:
                await self.connect()
            try:
                typ, data = self._conn.search(None, criteria)
                if typ == "OK":
                    return data[0].decode().split() if data[0] else []
                return []
            except Exception as e:
                logger.error(f"Search failed: {e}")
                return []

    async def fetch_messages(self, msg_ids: List[str]) -> List[EmailMessage]:
        """Fetch full messages."""
        async with self._lock:
            if not self._conn:
                await self.connect()

            messages = []
            for msg_id in msg_ids:
                try:
                    typ, data = self._conn.fetch(msg_id, "(RFC822 FLAGS)")
                    if typ != "OK":
                        continue

                    raw_email = data[0][1]
                    flags = data[0][0].decode() if isinstance(data[0][0], bytes) else str(data[0][0])

                    # Parse flags
                    flag_set = set()
                    flag_match = re.search(r'\((.*?)\)', flags)
                    if flag_match:
                        flag_set = set(flag_match.group(1).split())

                    # Parse email
                    msg = email.message_from_bytes(raw_email)
                    email_msg = self._parse_message(msg, msg_id, flag_set)
                    messages.append(email_msg)

                except Exception as e:
                    logger.error(f"Fetch message {msg_id} failed: {e}")

            return messages

    def _parse_message(self, msg: email.message.Message, msg_id: str, flags: Set[str]) -> EmailMessage:
        """Parse email.message to EmailMessage."""
        # Headers
        headers = {k: v for k, v in msg.items()}

        # Addresses
        from_addr = EmailAddress.parse(msg.get("From", ""))
        to_addrs = [EmailAddress.parse(a.strip()) for a in msg.get("To", "").split(",") if a.strip()]
        cc_addrs = [EmailAddress.parse(a.strip()) for a in msg.get("Cc", "").split(",") if a.strip()]

        # Date
        date_str = msg.get("Date", "")
        date = None
        if date_str:
            try:
                date = email.utils.parsedate_to_datetime(date_str)
            except Exception:
                pass

        # Body
        body_text = ""
        body_html = ""
        attachments = []

        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                disposition = part.get("Content-Disposition", "")

                if "attachment" in disposition:
                    filename = part.get_filename() or f"attachment_{len(attachments)}"
                    attachments.append({
                        "filename": filename,
                        "content_type": content_type,
                        "data": part.get_payload(decode=True),
                        "size": len(part.get_payload(decode=True) or b"")
                    })
                elif content_type == "text/plain" and not body_text:
                    body_text = part.get_payload(decode=True).decode(errors="replace")
                elif content_type == "text/html" and not body_html:
                    body_html = part.get_payload(decode=True).decode(errors="replace")
        else:
            content_type = msg.get_content_type()
            payload = msg.get_payload(decode=True)
            if payload:
                if content_type == "text/html":
                    body_html = payload.decode(errors="replace")
                else:
                    body_text = payload.decode(errors="replace")

        return EmailMessage(
            id=msg_id,
            subject=msg.get("Subject", ""),
            from_addr=from_addr,
            to_addrs=to_addrs,
            cc_addrs=cc_addrs,
            body_text=body_text,
            body_html=body_html,
            attachments=attachments,
            headers=headers,
            date=date,
            flags=flags
        )

    async def fetch_emails(self, filter: EmailFilter) -> List[EmailMessage]:
        """Fetch emails matching filter."""
        # Build search criteria
        criteria_parts = []

        if filter.unread_only:
            criteria_parts.append("UNSEEN")
        if filter.since:
            criteria_parts.append(f'SINCE "{filter.since.strftime("%d-%b-%Y")}"')
        if filter.before:
            criteria_parts.append(f'BEFORE "{filter.before.strftime("%d-%b-%Y")}"')
        for addr in filter.from_addrs:
            criteria_parts.append(f'FROM "{addr}"')
        for addr in filter.to_addrs:
            criteria_parts.append(f'TO "{addr}"')
        if filter.subject_contains:
            criteria_parts.append(f'SUBJECT "{filter.subject_contains}"')
        if filter.body_contains:
            criteria_parts.append(f'BODY "{filter.body_contains}"')
        if filter.has_attachment:
            criteria_parts.append("HAS attachment")
        for flag in filter.flags:
            criteria_parts.append(f'FLAG {flag}')

        criteria = " ".join(criteria_parts) if criteria_parts else "ALL"

        await self.select_folder(filter.folder)
        msg_ids = await self.search(criteria)

        # Apply limit and offset
        msg_ids = msg_ids[filter.offset:filter.offset + filter.limit]

        return await self.fetch_messages(msg_ids)

    async def mark_as_read(self, msg_ids: List[str]) -> bool:
        """Mark messages as read."""
        async with self._lock:
            if not self._conn:
                await self.connect()
            try:
                for msg_id in msg_ids:
                    self._conn.store(msg_id, "+FLAGS", "\\Seen")
                return True
            except Exception as e:
                logger.error(f"Mark read failed: {e}")
                return False

    async def mark_as_unread(self, msg_ids: List[str]) -> bool:
        """Mark messages as unread."""
        async with self._lock:
            if not self._conn:
                await self.connect()
            try:
                for msg_id in msg_ids:
                    self._conn.store(msg_id, "-FLAGS", "\\Seen")
                return True
            except Exception as e:
                logger.error(f"Mark unread failed: {e}")
                return False

    async def delete_messages(self, msg_ids: List[str]) -> bool:
        """Delete messages (move to trash)."""
        async with self._lock:
            if not self._conn:
                await self.connect()
            try:
                for msg_id in msg_ids:
                    self._conn.store(msg_id, "+FLAGS", "\\Deleted")
                self._conn.expunge()
                return True
            except Exception as e:
                logger.error(f"Delete failed: {e}")
                return False

    async def move_messages(self, msg_ids: List[str], target_folder: str) -> bool:
        """Move messages to folder."""
        async with self._lock:
            if not self._conn:
                await self.connect()
            try:
                for msg_id in msg_ids:
                    self._conn.copy(msg_id, target_folder)
                    self._conn.store(msg_id, "+FLAGS", "\\Deleted")
                self._conn.expunge()
                return True
            except Exception as e:
                logger.error(f"Move failed: {e}")
                return False


class SMTPClient:
    """Async SMTP client."""

    def __init__(self, config: SMTPConfig):
        self.config = config

    async def send(self, message: EmailMessage) -> bool:
        """Send email message."""
        try:
            mime_msg = message.to_mime()

            if self.config.use_tls:
                context = ssl.create_default_context()
                server = smtplib.SMTP(self.config.host, self.config.port, timeout=self.config.timeout)
                server.starttls(context=context)
            else:
                server = smtplib.SMTP_SSL(self.config.host, self.config.port, timeout=self.config.timeout)

            server.login(self.config.username, self.config.password)

            all_recipients = (
                [str(a) for a in message.to_addrs] +
                [str(a) for a in message.cc_addrs] +
                [str(a) for a in message.bcc_addrs]
            )

            server.sendmail(
                str(message.from_addr),
                all_recipients,
                mime_msg.as_string()
            )
            server.quit()
            logger.info(f"Email sent to {len(all_recipients)} recipients")
            return True

        except Exception as e:
            logger.error(f"SMTP send failed: {e}")
            return False

    async def send_raw(
        self,
        from_addr: str,
        to_addrs: List[str],
        subject: str,
        body_text: str = "",
        body_html: str = "",
        attachments: List[Dict[str, Any]] = None
    ) -> bool:
        """Send raw email."""
        msg = EmailMessage(
            id="",
            subject=subject,
            from_addr=EmailAddress(email=from_addr),
            to_addrs=[EmailAddress(email=a) for a in to_addrs],
            body_text=body_text,
            body_html=body_html,
            attachments=attachments or []
        )
        return await self.send(msg)


class MatrixClient:
    """Matrix client using matrix-nio."""

    def __init__(
        self,
        homeserver: str,
        user_id: str,
        device_name: str = "AI-Swarm",
        store_path: Optional[str] = None
    ):
        self.homeserver = homeserver
        self.user_id = user_id
        self.device_name = device_name
        self.store_path = store_path or f"./matrix_store_{user_id.replace(':', '_').replace('@', '')}"
        self.client: Optional[AsyncClient] = None
        self._callbacks: List[Callable] = []
        self._sync_task: Optional[asyncio.Task] = None
        self._running = False

    async def login(self, password: str, device_id: Optional[str] = None) -> bool:
        """Login to Matrix homeserver."""
        self.client = AsyncClient(
            self.homeserver,
            self.user_id,
            device_id=device_id,
            store_path=self.store_path
        )

        # Add event callbacks
        self.client.add_event_callback(self._on_message, RoomMessageText)
        self.client.add_event_callback(self._on_invite, InviteMemberEvent)

        try:
            response = await self.client.login(password, device_name=self.device_name)
            if response.access_token:
                logger.info(f"Matrix login successful: {self.user_id}")
                return True
            else:
                logger.error(f"Matrix login failed: {response}")
                return False
        except Exception as e:
            logger.error(f"Matrix login error: {e}")
            return False

    async def logout(self) -> None:
        """Logout from Matrix."""
        if self.client:
            await self.client.logout()
            self.client = None

    async def start_sync(self, timeout: int = 30000) -> None:
        """Start sync loop."""
        if not self.client:
            return

        self._running = True
        self._sync_task = asyncio.create_task(self._sync_loop(timeout))

    async def stop_sync(self) -> None:
        """Stop sync loop."""
        self._running = False
        if self._sync_task:
            self._sync_task.cancel()
            try:
                await self._sync_task
            except asyncio.CancelledError:
                pass

    async def _sync_loop(self, timeout: int) -> None:
        """Background sync loop."""
        while self._running:
            try:
                await self.client.sync(timeout=timeout, full_state=True)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Matrix sync error: {e}")
                await asyncio.sleep(5)

    def add_callback(self, callback: Callable) -> None:
        """Add event callback."""
        self._callbacks.append(callback)

    async def _on_message(self, room: MatrixRoom, event: RoomMessageText) -> None:
        """Handle incoming message."""
        for callback in self._callbacks:
            try:
                await callback("message", room, event)
            except Exception as e:
                logger.error(f"Callback error: {e}")

    async def _on_invite(self, room: MatrixRoom, event: InviteMemberEvent) -> None:
        """Handle invite."""
        for callback in self._callbacks:
            try:
                await callback("invite", room, event)
            except Exception as e:
                logger.error(f"Callback error: {e}")

    async def send_message(
        self,
        room_id: str,
        text: str,
        html: Optional[str] = None,
        msgtype: str = "m.text"
    ) -> bool:
        """Send message to room."""
        if not self.client:
            return False

        try:
            content = {
                "msgtype": msgtype,
                "body": text
            }
            if html:
                content["format"] = "org.matrix.custom.html"
                content["formatted_body"] = html

            await self.client.room_send(
                room_id=room_id,
                message_type="m.room.message",
                content=content
            )
            return True
        except Exception as e:
            logger.error(f"Matrix send failed: {e}")
            return False

    async def send_image(
        self,
        room_id: str,
        image_path: Union[str, Path],
        caption: str = ""
    ) -> bool:
        """Send image to room."""
        if not self.client:
            return False

        try:
            image_path = Path(image_path)
            with open(image_path, "rb") as f:
                image_data = f.read()

            # Upload to homeserver
            response = await self.client.upload(
                image_data,
                content_type=f"image/{image_path.suffix.lstrip('.')}",
                filename=image_path.name
            )

            if response.content_uri:
                content = {
                    "msgtype": "m.image",
                    "body": caption or image_path.name,
                    "url": response.content_uri,
                    "info": {"mimetype": f"image/{image_path.suffix.lstrip('.')}"}
                }
                await self.client.room_send(
                    room_id=room_id,
                    message_type="m.room.message",
                    content=content
                )
                return True
            return False
        except Exception as e:
            logger.error(f"Matrix send image failed: {e}")
            return False

    async def join_room(self, room_id_or_alias: str) -> bool:
        """Join a room."""
        if not self.client:
            return False
        try:
            await self.client.join(room_id_or_alias)
            return True
        except Exception as e:
            logger.error(f"Matrix join failed: {e}")
            return False

    async def leave_room(self, room_id: str) -> bool:
        """Leave a room."""
        if not self.client:
            return False
        try:
            await self.client.room_leave(room_id)
            return True
        except Exception as e:
            logger.error(f"Matrix leave failed: {e}")
            return False

    async def get_rooms(self) -> List[MatrixRoom]:
        """Get joined rooms."""
        if not self.client:
            return []
        return list(self.client.rooms.values())

    async def create_room(
        self,
        name: str,
        topic: str = "",
        preset: str = "private_chat",
        invite: List[str] = None
    ) -> Optional[str]:
        """Create a new room."""
        if not self.client:
            return None
        try:
            response = await self.client.room_create(
                name=name,
                topic=topic,
                preset=preset,
                invite=invite or []
            )
            return response.room_id
        except Exception as e:
            logger.error(f"Matrix create room failed: {e}")
            return None


class TelegramClient:
    """Telegram Bot API client."""

    def __init__(self, bot_token: str, api_url: str = "https://api.telegram.org"):
        self.bot_token = bot_token
        self.api_url = api_url.rstrip("/")
        self._session: Optional[aiohttp.ClientSession] = None
        self._webhook_url: Optional[str] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self) -> None:
        """Close session."""
        if self._session and not self._session.closed:
            await self._session.close()

    async def _request(self, method: str, params: Dict[str, Any] = None, files: Dict = None) -> Dict[str, Any]:
        """Make API request."""
        session = await self._get_session()
        url = f"{self.api_url}/bot{self.bot_token}/{method}"

        if files:
            data = aiohttp.FormData()
            for key, value in (params or {}).items():
                data.add_field(key, str(value))
            for key, value in files.items():
                if isinstance(value, (str, Path)):
                    with open(value, "rb") as f:
                        data.add_field(key, f, filename=Path(value).name)
                else:
                    data.add_field(key, value)
            async with session.post(url, data=data) as resp:
                return await resp.json()
        else:
            async with session.post(url, json=params or {}) as resp:
                return await resp.json()

    async def get_me(self) -> Dict[str, Any]:
        """Get bot info."""
        return await self._request("getMe")

    async def send_message(
        self,
        chat_id: Union[int, str],
        text: str,
        parse_mode: Optional[str] = "HTML",
        disable_web_page_preview: bool = True,
        reply_to_message_id: Optional[int] = None,
        reply_markup: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Send text message."""
        params = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": disable_web_page_preview
        }
        if reply_to_message_id:
            params["reply_to_message_id"] = reply_to_message_id
        if reply_markup:
            params["reply_markup"] = reply_markup
        return await self._request("sendMessage", params)

    async def send_photo(
        self,
        chat_id: Union[int, str],
        photo: Union[str, Path, bytes],
        caption: str = "",
        parse_mode: Optional[str] = "HTML"
    ) -> Dict[str, Any]:
        """Send photo."""
        params = {"chat_id": chat_id, "caption": caption, "parse_mode": parse_mode}
        files = {}
        if isinstance(photo, (str, Path)):
            files["photo"] = photo
        else:
            files["photo"] = ("photo.jpg", photo, "image/jpeg")
        return await self._request("sendPhoto", params, files)

    async def send_document(
        self,
        chat_id: Union[int, str],
        document: Union[str, Path, bytes],
        caption: str = "",
        parse_mode: Optional[str] = "HTML"
    ) -> Dict[str, Any]:
        """Send document."""
        params = {"chat_id": chat_id, "caption": caption, "parse_mode": parse_mode}
        files = {}
        if isinstance(document, (str, Path)):
            files["document"] = document
        else:
            files["document"] = ("document", document, "application/octet-stream")
        return await self._request("sendDocument", params, files)

    async def send_audio(
        self,
        chat_id: Union[int, str],
        audio: Union[str, Path, bytes],
        caption: str = "",
        parse_mode: Optional[str] = "HTML"
    ) -> Dict[str, Any]:
        """Send audio."""
        params = {"chat_id": chat_id, "caption": caption, "parse_mode": parse_mode}
        files = {}
        if isinstance(audio, (str, Path)):
            files["audio"] = audio
        else:
            files["audio"] = ("audio", audio, "audio/mpeg")
        return await self._request("sendAudio", params, files)

    async def send_video(
        self,
        chat_id: Union[int, str],
        video: Union[str, Path, bytes],
        caption: str = "",
        parse_mode: Optional[str] = "HTML"
    ) -> Dict[str, Any]:
        """Send video."""
        params = {"chat_id": chat_id, "caption": caption, "parse_mode": parse_mode}
        files = {}
        if isinstance(video, (str, Path)):
            files["video"] = video
        else:
            files["video"] = ("video", video, "video/mp4")
        return await self._request("sendVideo", params, files)

    async def send_location(
        self,
        chat_id: Union[int, str],
        latitude: float,
        longitude: float
    ) -> Dict[str, Any]:
        """Send location."""
        return await self._request("sendLocation", {
            "chat_id": chat_id,
            "latitude": latitude,
            "longitude": longitude
        })

    async def set_webhook(self, url: str, secret_token: Optional[str] = None) -> Dict[str, Any]:
        """Set webhook for updates."""
        params = {"url": url}
        if secret_token:
            params["secret_token"] = secret_token
        self._webhook_url = url
        return await self._request("setWebhook", params)

    async def delete_webhook(self) -> Dict[str, Any]:
        """Delete webhook."""
        self._webhook_url = None
        return await self._request("deleteWebhook")

    async def get_updates(
        self,
        offset: Optional[int] = None,
        limit: int = 100,
        timeout: int = 30
    ) -> Dict[str, Any]:
        """Get updates via long polling."""
        params = {"limit": limit, "timeout": timeout}
        if offset:
            params["offset"] = offset
        return await self._request("getUpdates", params)

    async def answer_callback_query(
        self,
        callback_query_id: str,
        text: str = "",
        show_alert: bool = False
    ) -> Dict[str, Any]:
        """Answer callback query."""
        return await self._request("answerCallbackQuery", {
            "callback_query_id": callback_query_id,
            "text": text,
            "show_alert": show_alert
        })


class EmailCalendar:
    """
    Unified email and calendar automation.
    
    Combines IMAP/SMTP, Matrix, and Telegram for comprehensive
    messaging and notification capabilities.
    """

    def __init__(
        self,
        imap_config: Optional[IMAPConfig] = None,
        smtp_config: Optional[SMTPConfig] = None,
        matrix_homeserver: Optional[str] = None,
        matrix_user_id: Optional[str] = None,
        telegram_bot_token: Optional[str] = None
    ):
        self.imap = IMAPClient(imap_config) if imap_config else None
        self.smtp = SMTPClient(smtp_config) if smtp_config else None
        self.matrix = MatrixClient(matrix_homeserver, matrix_user_id) if matrix_homeserver and matrix_user_id else None
        self.telegram = TelegramClient(telegram_bot_token) if telegram_bot_token else None

    # Email methods

    async def connect_email(self) -> bool:
        """Connect to email servers."""
        results = []
        if self.imap:
            results.append(await self.imap.connect())
        return all(results) if results else True

    async def disconnect_email(self) -> None:
        """Disconnect from email servers."""
        if self.imap:
            await self.imap.disconnect()

    async def fetch_emails(self, folder: str = "INBOX", criteria: Optional[EmailFilter] = None) -> List[EmailMessage]:
        """
        Fetch emails.
        
        Args:
            folder: Email folder
            criteria: Filter criteria
            
        Returns:
            List of EmailMessage
        """
        if not self.imap:
            raise RuntimeError("IMAP not configured")

        if criteria is None:
            criteria = EmailFilter(folder=folder)
        else:
            criteria.folder = folder

        return await self.imap.fetch_emails(criteria)

    async def send_email(
        self,
        to: Union[str, List[str], List[EmailAddress]],
        subject: str,
        body: str,
        body_html: str = "",
        from_addr: Optional[str] = None,
        cc: List[str] = None,
        bcc: List[str] = None,
        attachments: List[Dict[str, Any]] = None
    ) -> bool:
        """
        Send email.
        
        Args:
            to: Recipient(s)
            subject: Email subject
            body: Plain text body
            body_html: HTML body
            from_addr: Sender address (uses SMTP username if not provided)
            cc: CC recipients
            bcc: BCC recipients
            attachments: List of attachments
            
        Returns:
            True if sent successfully
        """
        if not self.smtp:
            raise RuntimeError("SMTP not configured")

        # Normalize recipients
        if isinstance(to, str):
            to = [to]
        to_addrs = [EmailAddress(email=a) if isinstance(a, str) else a for a in to]
        cc_addrs = [EmailAddress(email=a) for a in (cc or [])]
        bcc_addrs = [EmailAddress(email=a) for a in (bcc or [])]

        message = EmailMessage(
            id="",
            subject=subject,
            from_addr=EmailAddress(email=from_addr or self.smtp.config.username),
            to_addrs=to_addrs,
            cc_addrs=cc_addrs,
            bcc_addrs=bcc_addrs,
            body_text=body,
            body_html=body_html,
            attachments=attachments or []
        )

        return await self.smtp.send(message)

    # Matrix methods

    async def connect_matrix(self, password: str) -> bool:
        """Connect to Matrix."""
        if not self.matrix:
            raise RuntimeError("Matrix not configured")
        return await self.matrix.login(password)

    async def disconnect_matrix(self) -> None:
        """Disconnect from Matrix."""
        if self.matrix:
            await self.matrix.stop_sync()
            await self.matrix.logout()

    async def send_matrix(
        self,
        room_id: str,
        text: str,
        html: Optional[str] = None
    ) -> bool:
        """Send Matrix message."""
        if not self.matrix:
            raise RuntimeError("Matrix not configured")
        return await self.matrix.send_message(room_id, text, html)

    async def send_matrix_image(
        self,
        room_id: str,
        image_path: Union[str, Path],
        caption: str = ""
    ) -> bool:
        """Send Matrix image."""
        if not self.matrix:
            raise RuntimeError("Matrix not configured")
        return await self.matrix.send_image(room_id, image_path, caption)

    # Telegram methods

    async def send_telegram(
        self,
        chat_id: Union[int, str],
        text: str,
        parse_mode: str = "HTML"
    ) -> Dict[str, Any]:
        """Send Telegram message."""
        if not self.telegram:
            raise RuntimeError("Telegram not configured")
        return await self.telegram.send_message(chat_id, text, parse_mode)

    async def send_telegram_photo(
        self,
        chat_id: Union[int, str],
        photo: Union[str, Path, bytes],
        caption: str = ""
    ) -> Dict[str, Any]:
        """Send Telegram photo."""
        if not self.telegram:
            raise RuntimeError("Telegram not configured")
        return await self.telegram.send_photo(chat_id, photo, caption)

    async def send_telegram_document(
        self,
        chat_id: Union[int, str],
        document: Union[str, Path, bytes],
        caption: str = ""
    ) -> Dict[str, Any]:
        """Send Telegram document."""
        if not self.telegram:
            raise RuntimeError("Telegram not configured")
        return await self.telegram.send_document(chat_id, document, caption)

    # Unified notification

    async def notify_all(
        self,
        message: str,
        subject: str = "Notification",
        matrix_rooms: List[str] = None,
        telegram_chats: List[Union[int, str]] = None,
        email_addrs: List[str] = None
    ) -> Dict[str, bool]:
        """Send notification via all configured channels."""
        results = {}

        if matrix_rooms and self.matrix:
            for room in matrix_rooms:
                results[f"matrix:{room}"] = await self.send_matrix(room, message)

        if telegram_chats and self.telegram:
            for chat in telegram_chats:
                result = await self.send_telegram(chat, message)
                results[f"telegram:{chat}"] = result.get("ok", False)

        if email_addrs and self.smtp:
            for addr in email_addrs:
                results[f"email:{addr}"] = await self.send_email(addr, subject, message)

        return results

    async def close(self) -> None:
        """Close all connections."""
        await self.disconnect_email()
        await self.disconnect_matrix()
        if self.telegram:
            await self.telegram.close()


# Convenience functions

def create_email_client(
    imap_host: str,
    imap_user: str,
    imap_pass: str,
    smtp_host: str,
    smtp_user: str,
    smtp_pass: str,
    imap_port: int = 993,
    smtp_port: int = 587
) -> EmailCalendar:
    """Create email client with IMAP and SMTP."""
    imap_config = IMAPConfig(imap_host, imap_port, imap_user, imap_pass)
    smtp_config = SMTPConfig(smtp_host, smtp_port, smtp_user, smtp_pass)
    return EmailCalendar(imap_config=imap_config, smtp_config=smtp_config)


def create_matrix_client(homeserver: str, user_id: str) -> MatrixClient:
    """Create Matrix client."""
    return MatrixClient(homeserver, user_id)


def create_telegram_client(bot_token: str) -> TelegramClient:
    """Create Telegram client."""
    return TelegramClient(bot_token)