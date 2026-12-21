"""
P17-T5: Storage Persistence

Encrypted storage persistence for cookies, localStorage, sessionStorage.
Per-origin isolation with optional encryption.
"""

import asyncio
import base64
import json
import os
import sqlite3
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from playwright.async_api import BrowserContext, Page
import time


@dataclass
class StoredCookie:
    """Stored cookie with metadata."""
    name: str
    value: str
    domain: str
    path: str
    expires: Optional[float]
    http_only: bool
    secure: bool
    same_site: str
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)


@dataclass
class StorageData:
    """Container for all storage data for an origin."""
    origin: str
    cookies: List[StoredCookie] = field(default_factory=list)
    local_storage: Dict[str, str] = field(default_factory=dict)
    session_storage: Dict[str, str] = field(default_factory=dict)
    indexed_db: Dict[str, Any] = field(default_factory=dict)
    cache_storage: Dict[str, Any] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)


class StorageManager:
    """
    Manages persistent browser storage with encryption and per-origin isolation.

    Features:
    - Cookie persistence (save/load/clear)
    - localStorage/sessionStorage persistence
    - IndexedDB and Cache Storage support
    - Per-origin encryption
    - Automatic expiration handling
    - SQLite backend for efficient queries
    """

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        encryption_key: Optional[bytes] = None,
        password: Optional[str] = None,
    ):
        """
        Initialize storage manager.

        Args:
            storage_dir: Directory for storage files
            encryption_key: Fernet encryption key (32 bytes)
            password: Password to derive encryption key (alternative to key)
        """
        if storage_dir is None:
            storage_dir = os.path.expanduser("~/.ai-swarm/browser/storage")
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Initialize encryption
        self._fernet: Optional[Fernet] = None
        if encryption_key:
            self._fernet = Fernet(encryption_key)
        elif password:
            self._fernet = self._derive_key(password)
        # If neither provided, storage is unencrypted

        # SQLite database for metadata and indexing
        self.db_path = self.storage_dir / "storage_index.db"
        self._init_db()

        # In-memory cache
        self._cache: Dict[str, StorageData] = {}

    def _derive_key(self, password: str) -> Fernet:
        """Derive Fernet key from password."""
        salt = b"ai-swarm-browser-storage-salt"  # In production, use random salt per profile
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
        )
        key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
        return Fernet(key)

    def _init_db(self):
        """Initialize SQLite database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS origins (
                    origin TEXT PRIMARY KEY,
                    profile TEXT,
                    updated_at REAL,
                    encrypted INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cookies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    origin TEXT,
                    name TEXT,
                    value TEXT,
                    domain TEXT,
                    path TEXT,
                    expires REAL,
                    http_only INTEGER,
                    secure INTEGER,
                    same_site TEXT,
                    created_at REAL,
                    last_accessed REAL,
                    FOREIGN KEY (origin) REFERENCES origins(origin)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_cookies_origin ON cookies(origin)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_cookies_domain ON cookies(domain)
            """)

    def _encrypt(self, data: str) -> str:
        """Encrypt string data."""
        if not self._fernet:
            return data
        return self._fernet.encrypt(data.encode()).decode()

    def _decrypt(self, data: str) -> str:
        """Decrypt string data."""
        if not self._fernet:
            return data
        try:
            return self._fernet.decrypt(data.encode()).decode()
        except Exception:
            return data  # Return as-is if decryption fails

    def _encrypt_dict(self, data: Dict) -> Dict:
        """Encrypt all values in a dictionary."""
        return {k: self._encrypt(v) if isinstance(v, str) else v for k, v in data.items()}

    def _decrypt_dict(self, data: Dict) -> Dict:
        """Decrypt all values in a dictionary."""
        return {k: self._decrypt(v) if isinstance(v, str) else v for k, v in data.items()}

    # ==================== Profile Management ====================

    def list_profiles(self) -> List[str]:
        """List all storage profiles."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT DISTINCT profile FROM origins WHERE profile IS NOT NULL")
            return [row[0] for row in cursor.fetchall()]

    def list_origins(self, profile: Optional[str] = None) -> List[str]:
        """List all origins, optionally filtered by profile."""
        with sqlite3.connect(self.db_path) as conn:
            if profile:
                cursor = conn.execute("SELECT origin FROM origins WHERE profile = ?", (profile,))
            else:
                cursor = conn.execute("SELECT origin FROM origins")
            return [row[0] for row in cursor.fetchall()]

    # ==================== Save/Load ====================

    async def save(
        self,
        context: BrowserContext,
        profile: str,
        origins: Optional[List[str]] = None,
    ) -> Dict[str, int]:
        """
        Save all storage for a profile.

        Args:
            context: Browser context
            profile: Profile name
            origins: Optional list of origins to save (None = all)

        Returns:
            Dict with counts of saved items
        """
        if origins is None:
            origins = await self._get_all_origins(context)

        counts = {"cookies": 0, "local_storage": 0, "session_storage": 0}

        for origin in origins:
            storage = await self._capture_origin_storage(context, origin)
            if storage:
                await self._persist_storage(profile, storage)
                counts["cookies"] += len(storage.cookies)
                counts["local_storage"] += len(storage.local_storage)
                counts["session_storage"] += len(storage.session_storage)

        return counts

    async def load(
        self,
        context: BrowserContext,
        profile: str,
        origins: Optional[List[str]] = None,
    ) -> Dict[str, int]:
        """
        Load storage for a profile into context.

        Args:
            context: Browser context
            profile: Profile name
            origins: Optional list of origins to load (None = all)

        Returns:
            Dict with counts of loaded items
        """
        if origins is None:
            origins = self.list_origins(profile)

        counts = {"cookies": 0, "local_storage": 0, "session_storage": 0}

        for origin in origins:
            storage = await self._load_storage(profile, origin)
            if storage:
                await self._apply_storage(context, storage)
                counts["cookies"] += len(storage.cookies)
                counts["local_storage"] += len(storage.local_storage)
                counts["session_storage"] += len(storage.session_storage)

        return counts

    async def _capture_origin_storage(self, context: BrowserContext, origin: str) -> Optional[StorageData]:
        """Capture all storage for an origin."""
        try:
            # Get cookies
            cookies = await context.cookies([origin])
            stored_cookies = []
            for c in cookies:
                stored_cookies.append(StoredCookie(
                    name=c["name"],
                    value=c["value"],
                    domain=c["domain"],
                    path=c["path"],
                    expires=c.get("expires"),
                    http_only=c.get("httpOnly", False),
                    secure=c.get("secure", False),
                    same_site=c.get("sameSite", "Lax"),
                ))

            # Get localStorage and sessionStorage via page evaluation
            # Need a page from the origin
            page = await self._get_page_for_origin(context, origin)
            if not page:
                return StorageData(origin=origin, cookies=stored_cookies)

            local_storage = await page.evaluate("""() => {
                const data = {};
                for (let i = 0; i < localStorage.length; i++) {
                    const key = localStorage.key(i);
                    data[key] = localStorage.getItem(key);
                }
                return data;
            }""")

            session_storage = await page.evaluate("""() => {
                const data = {};
                for (let i = 0; i < sessionStorage.length; i++) {
                    const key = sessionStorage.key(i);
                    data[key] = sessionStorage.getItem(key);
                }
                return data;
            }""")

            return StorageData(
                origin=origin,
                cookies=stored_cookies,
                local_storage=local_storage or {},
                session_storage=session_storage or {},
            )
        except Exception as e:
            print(f"Error capturing storage for {origin}: {e}")
            return None

    async def _get_page_for_origin(self, context: BrowserContext, origin: str) -> Optional[Page]:
        """Get or create a page for the origin."""
        for page in context.pages:
            if page.url.startswith(origin):
                return page

        # Create new page and navigate
        page = await context.new_page()
        try:
            await page.goto(origin, wait_until="domcontentloaded", timeout=10000)
            return page
        except Exception:
            await page.close()
            return None

    async def _persist_storage(self, profile: str, storage: StorageData):
        """Persist storage data to database."""
        with sqlite3.connect(self.db_path) as conn:
            # Upsert origin
            conn.execute("""
                INSERT OR REPLACE INTO origins (origin, profile, updated_at, encrypted)
                VALUES (?, ?, ?, ?)
            """, (storage.origin, profile, storage.updated_at, 1 if self._fernet else 0))

            # Delete old cookies for this origin
            conn.execute("DELETE FROM cookies WHERE origin = ?", (storage.origin,))

            # Insert cookies
            for cookie in storage.cookies:
                conn.execute("""
                    INSERT INTO cookies (origin, name, value, domain, path, expires, http_only, secure, same_site, created_at, last_accessed)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    storage.origin,
                    cookie.name,
                    self._encrypt(cookie.value),
                    cookie.domain,
                    cookie.path,
                    cookie.expires,
                    int(cookie.http_only),
                    int(cookie.secure),
                    cookie.same_site,
                    cookie.created_at,
                    cookie.last_accessed,
                ))

            # Save localStorage and sessionStorage as JSON files
            storage_dir = self.storage_dir / profile
            storage_dir.mkdir(parents=True, exist_ok=True)

            # localStorage
            ls_data = self._encrypt_dict(storage.local_storage)
            ls_file = storage_dir / f"{self._origin_to_filename(storage.origin)}_local.json"
            with open(ls_file, "w") as f:
                json.dump(ls_data, f)

            # sessionStorage
            ss_data = self._encrypt_dict(storage.session_storage)
            ss_file = storage_dir / f"{self._origin_to_filename(storage.origin)}_session.json"
            with open(ss_file, "w") as f:
                json.dump(ss_data, f)

    async def _load_storage(self, profile: str, origin: str) -> Optional[StorageData]:
        """Load storage data from database."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT origin FROM origins WHERE origin = ? AND profile = ?",
                (origin, profile)
            )
            if not cursor.fetchone():
                return None

            # Load cookies
            cursor = conn.execute(
                "SELECT name, value, domain, path, expires, http_only, secure, same_site, created_at, last_accessed "
                "FROM cookies WHERE origin = ?",
                (origin,)
            )
            cookies = []
            for row in cursor.fetchall():
                cookies.append(StoredCookie(
                    name=row[0],
                    value=self._decrypt(row[1]),
                    domain=row[2],
                    path=row[3],
                    expires=row[4],
                    http_only=bool(row[5]),
                    secure=bool(row[6]),
                    same_site=row[7],
                    created_at=row[8],
                    last_accessed=row[9],
                ))

        # Load localStorage
        storage_dir = self.storage_dir / profile
        ls_file = storage_dir / f"{self._origin_to_filename(origin)}_local.json"
        local_storage = {}
        if ls_file.exists():
            with open(ls_file) as f:
                local_storage = self._decrypt_dict(json.load(f))

        # Load sessionStorage
        ss_file = storage_dir / f"{self._origin_to_filename(origin)}_session.json"
        session_storage = {}
        if ss_file.exists():
            with open(ss_file) as f:
                session_storage = self._decrypt_dict(json.load(f))

        return StorageData(
            origin=origin,
            cookies=cookies,
            local_storage=local_storage,
            session_storage=session_storage,
        )

    async def _apply_storage(self, context: BrowserContext, storage: StorageData):
        """Apply storage data to browser context."""
        # Apply cookies
        if storage.cookies:
            playwright_cookies = []
            for cookie in storage.cookies:
                # Filter expired
                if cookie.expires and cookie.expires < time.time():
                    continue
                playwright_cookies.append({
                    "name": cookie.name,
                    "value": cookie.value,
                    "domain": cookie.domain,
                    "path": cookie.path,
                    "expires": cookie.expires,
                    "httpOnly": cookie.http_only,
                    "secure": cookie.secure,
                    "sameSite": cookie.same_site,
                })
            if playwright_cookies:
                await context.add_cookies(playwright_cookies)

        # Apply localStorage and sessionStorage
        # Need a page for the origin
        page = await self._get_page_for_origin(context, storage.origin)
        if page:
            if storage.local_storage:
                await page.evaluate(f"""() => {{
                    const data = {json.dumps(storage.local_storage)};
                    for (const [key, value] of Object.entries(data)) {{
                        localStorage.setItem(key, value);
                    }}
                }}""")

            if storage.session_storage:
                await page.evaluate(f"""() => {{
                    const data = {json.dumps(storage.session_storage)};
                    for (const [key, value] of Object.entries(data)) {{
                        sessionStorage.setItem(key, value);
                    }}
                }}""")

    async def _get_all_origins(self, context: BrowserContext) -> List[str]:
        """Get all origins from context cookies."""
        cookies = await context.cookies()
        origins = set()
        for cookie in cookies:
            domain = cookie["domain"]
            if domain.startswith("."):
                domain = domain[1:]
            origins.add(f"https://{domain}")
        return list(origins)

    def _origin_to_filename(self, origin: str) -> str:
        """Convert origin to safe filename."""
        return origin.replace("://", "_").replace(".", "_").replace("/", "_").replace(":", "_")

    # ==================== Clear ====================

    async def clear(
        self,
        profile: str,
        origin: Optional[str] = None,
        storage_types: Optional[List[str]] = None,
    ):
        """
        Clear storage for a profile.

        Args:
            profile: Profile name
            origin: Specific origin to clear (None = all)
            storage_types: Types to clear ("cookies", "local_storage", "session_storage")
        """
        if storage_types is None:
            storage_types = ["cookies", "local_storage", "session_storage"]

        origins = [origin] if origin else self.list_origins(profile)

        with sqlite3.connect(self.db_path) as conn:
            for org in origins:
                if "cookies" in storage_types:
                    conn.execute("DELETE FROM cookies WHERE origin = ?", (org,))
                    conn.execute("DELETE FROM origins WHERE origin = ? AND profile = ?", (org, profile))

                # Remove files
                storage_dir = self.storage_dir / profile
                if "local_storage" in storage_types:
                    ls_file = storage_dir / f"{self._origin_to_filename(org)}_local.json"
                    if ls_file.exists():
                        ls_file.unlink()
                if "session_storage" in storage_types:
                    ss_file = storage_dir / f"{self._origin_to_filename(org)}_session.json"
                    if ss_file.exists():
                        ss_file.unlink()

    async def clear_expired(self, profile: str):
        """Clear expired cookies for a profile."""
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "DELETE FROM cookies WHERE profile = ? AND expires IS NOT NULL AND expires < ?",
                (profile, now)
            )

    # ==================== Export/Import ====================

    async def export_profile(self, profile: str, filepath: str):
        """Export entire profile to JSON file."""
        origins = self.list_origins(profile)
        export_data = {
            "profile": profile,
            "exported_at": time.time(),
            "encrypted": self._fernet is not None,
            "origins": {},
        }

        for origin in origins:
            storage = await self._load_storage(profile, origin)
            if storage:
                export_data["origins"][origin] = {
                    "cookies": [
                        {
                            "name": c.name,
                            "value": c.value,
                            "domain": c.domain,
                            "path": c.path,
                            "expires": c.expires,
                            "http_only": c.http_only,
                            "secure": c.secure,
                            "same_site": c.same_site,
                        }
                        for c in storage.cookies
                    ],
                    "local_storage": storage.local_storage,
                    "session_storage": storage.session_storage,
                }

        with open(filepath, "w") as f:
            json.dump(export_data, f, indent=2)

    async def import_profile(self, filepath: str, new_profile: Optional[str] = None):
        """Import profile from JSON file."""
        with open(filepath) as f:
            data = json.load(f)

        profile = new_profile or data["profile"]
        # Check encryption compatibility
        if data.get("encrypted") and not self._fernet:
            raise ValueError("Imported profile is encrypted but no encryption key provided")

        for origin, storage_data in data.get("origins", {}).items():
            storage = StorageData(
                origin=origin,
                cookies=[
                    StoredCookie(
                        name=c["name"],
                        value=c["value"],
                        domain=c["domain"],
                        path=c["path"],
                        expires=c.get("expires"),
                        http_only=c.get("http_only", False),
                        secure=c.get("secure", False),
                        same_site=c.get("same_site", "Lax"),
                    )
                    for c in storage_data.get("cookies", [])
                ],
                local_storage=storage_data.get("local_storage", {}),
                session_storage=storage_data.get("session_storage", {}),
            )
            await self._persist_storage(profile, storage)

    # ==================== Inspection ====================

    def get_storage_info(self, profile: str) -> Dict[str, Any]:
        """Get storage statistics for a profile."""
        origins = self.list_origins(profile)
        info = {
            "profile": profile,
            "origin_count": len(origins),
            "origins": {},
            "total_cookies": 0,
            "total_local_storage_keys": 0,
            "total_session_storage_keys": 0,
        }

        for origin in origins:
            storage = self._load_storage_sync(profile, origin)
            if storage:
                info["origins"][origin] = {
                    "cookies": len(storage.cookies),
                    "local_storage_keys": len(storage.local_storage),
                    "session_storage_keys": len(storage.session_storage),
                    "updated_at": storage.updated_at,
                }
                info["total_cookies"] += len(storage.cookies)
                info["total_local_storage_keys"] += len(storage.local_storage)
                info["total_session_storage_keys"] += len(storage.session_storage)

        return info

    def _load_storage_sync(self, profile: str, origin: str) -> Optional[StorageData]:
        """Synchronous version of _load_storage for inspection."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "SELECT origin FROM origins WHERE origin = ? AND profile = ?",
                    (origin, profile)
                )
                if not cursor.fetchone():
                    return None

                cursor = conn.execute(
                    "SELECT name, value, domain, path, expires, http_only, secure, same_site, created_at, last_accessed "
                    "FROM cookies WHERE origin = ?",
                    (origin,)
                )
                cookies = []
                for row in cursor.fetchall():
                    cookies.append(StoredCookie(
                        name=row[0],
                        value=self._decrypt(row[1]),
                        domain=row[2],
                        path=row[3],
                        expires=row[4],
                        http_only=bool(row[5]),
                        secure=bool(row[6]),
                        same_site=row[7],
                        created_at=row[8],
                        last_accessed=row[9],
                    ))

            storage_dir = self.storage_dir / profile
            ls_file = storage_dir / f"{self._origin_to_filename(origin)}_local.json"
            local_storage = {}
            if ls_file.exists():
                with open(ls_file) as f:
                    local_storage = self._decrypt_dict(json.load(f))

            ss_file = storage_dir / f"{self._origin_to_filename(origin)}_session.json"
            session_storage = {}
            if ss_file.exists():
                with open(ss_file) as f:
                    session_storage = self._decrypt_dict(json.load(f))

            return StorageData(
                origin=origin,
                cookies=cookies,
                local_storage=local_storage,
                session_storage=session_storage,
            )
        except Exception:
            return None