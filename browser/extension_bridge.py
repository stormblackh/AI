"""
P17-T10: Browser Extension Bridge

Manifest V3 extension bridge for communication between browser automation
and browser extension (sidebar, content script, background, messaging).
"""

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union, Awaitable
from playwright.async_api import Page, BrowserContext, ConsoleMessage
from pathlib import Path


@dataclass
class ExtensionMessage:
    """Message between automation and extension."""
    id: str
    type: str
    target: str  # "content", "background", "sidebar", "popup", "devtools"
    source: str
    payload: Dict[str, Any]
    timestamp: float = field(default_factory=lambda: __import__('time').time())
    response_to: Optional[str] = None


@dataclass
class ExtensionConfig:
    """Configuration for extension bridge."""
    extension_path: str
    extension_id: Optional[str] = None
    content_script_matches: List[str] = field(default_factory=lambda: ["<all_urls>"])
    background_service_worker: str = "background.js"
    sidebar_page: str = "sidebar.html"
    popup_page: str = "popup.html"
    permissions: List[str] = field(default_factory=list)


class ExtensionBridge:
    """
    Bridge for communicating with Manifest V3 browser extension.

    Architecture:
    - Content scripts: Injected into pages, can access DOM
    - Background: Service worker, handles events, storage, alarms
    - Sidebar: Side panel UI
    - Popup: Action popup UI
    - DevTools: DevTools panel

    Communication:
    - chrome.runtime.sendMessage / onMessage
    - chrome.tabs.sendMessage (content scripts)
    - chrome.runtime.connect / Port (long-lived)
    - BroadcastChannel (same-origin)
    """

    def __init__(self, config: ExtensionConfig):
        self.config = config
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._message_handlers: Dict[str, List[Callable]] = {}
        self._pending_requests: Dict[str, asyncio.Future] = {}
        self._port: Optional[Any] = None  # CDP port for background
        self._connected = False
        self._extension_id: Optional[str] = None

    def attach_context(self, context: BrowserContext):
        """Attach to browser context."""
        self._context = context
        # Load extension
        if self.config.extension_path:
            # Note: Playwright doesn't directly support loading unpacked extensions
            # This would need Chrome launch args
            pass

    def attach_page(self, page: Page):
        """Attach to page for content script communication."""
        self._page = page
        page.on("console", self._on_console_message)

    async def connect(self, context: BrowserContext) -> str:
        """
        Connect to extension via CDP.

        Returns:
            Extension ID
        """
        self._context = context

        # Get extension ID from context
        # This requires the extension to be loaded
        # For now, we'll use a known ID or discover it
        self._extension_id = self.config.extension_id or await self._discover_extension_id()

        # Set up CDP connection to background page
        await self._connect_background()

        self._connected = True
        return self._extension_id

    async def _discover_extension_id(self) -> str:
        """Discover extension ID from loaded extensions."""
        if not self._context:
            raise RuntimeError("No context attached")

        # Get all targets via CDP
        cdp = await self._context.new_cdp_session(await self._context.new_page())
        result = await cdp.send("Target.getTargets")

        for target in result.get("targetInfos", []):
            if target.get("type") == "service_worker":
                # Extension background script
                url = target.get("url", "")
                if "chrome-extension://" in url:
                    return url.split("://")[1].split("/")[0]

        raise RuntimeError("Extension not found. Make sure it's loaded.")

    async def _connect_background(self):
        """Connect to extension background page via CDP."""
        if not self._context or not self._extension_id:
            return

        cdp = await self._context.new_cdp_session(await self._context.new_page())

        # Attach to background service worker
        result = await cdp.send("Target.getTargets")
        for target in result.get("targetInfos", []):
            if target.get("type") == "service_worker" and self._extension_id in target.get("url", ""):
                session = await cdp.send("Target.attachToTarget", {
                    "targetId": target["targetId"],
                    "flatten": True,
                })
                self._port = session.get("sessionId")
                break

        if self._port:
            # Set up message listener
            cdp.on("Runtime.consoleAPICalled", self._on_background_console)

    def _on_console_message(self, msg: ConsoleMessage):
        """Handle console messages from content scripts."""
        text = msg.text
        if text.startswith("[EXT_BRIDGE]"):
            try:
                data = json.loads(text[12:])  # Remove prefix
                self._handle_extension_message(data)
            except json.JSONDecodeError:
                pass

    def _on_background_console(self, params: Dict):
        """Handle background console messages."""
        # Similar to content script handling
        pass

    def _handle_extension_message(self, message: Dict):
        """Process incoming extension message."""
        msg = ExtensionMessage(**message)

        # Handle response to pending request
        if msg.response_to and msg.response_to in self._pending_requests:
            future = self._pending_requests.pop(msg.response_to)
            if not future.done():
                future.set_result(msg.payload)
            return

        # Handle regular message
        handlers = self._message_handlers.get(msg.type, [])
        for handler in handlers:
            try:
                asyncio.create_task(handler(msg))
            except Exception as e:
                print(f"Handler error: {e}")

    # ==================== Messaging API ====================

    async def send_message(
        self,
        target: str,
        message_type: str,
        payload: Dict[str, Any],
        timeout: float = 10.0,
    ) -> Any:
        """
        Send message to extension component.

        Args:
            target: "content", "background", "sidebar", "popup", "devtools"
            message_type: Message type
            payload: Message payload
            timeout: Response timeout

        Returns:
            Response payload
        """
        if not self._connected:
            raise RuntimeError("Not connected to extension. Call connect() first.")

        message_id = str(uuid.uuid4())
        message = ExtensionMessage(
            id=message_id,
            type=message_type,
            target=target,
            source="automation",
            payload=payload,
        )

        # Create future for response
        future = asyncio.get_event_loop().create_future()
        self._pending_requests[message_id] = future

        # Send based on target
        if target == "content":
            await self._send_to_content(message)
        elif target == "background":
            await self._send_to_background(message)
        elif target in ("sidebar", "popup", "devtools"):
            await self._send_to_ui(target, message)
        else:
            raise ValueError(f"Unknown target: {target}")

        try:
            response = await asyncio.wait_for(future, timeout=timeout)
            return response
        except asyncio.TimeoutError:
            self._pending_requests.pop(message_id, None)
            raise TimeoutError(f"Timeout waiting for response from {target}")

    async def _send_to_content(self, message: ExtensionMessage):
        """Send message to content script."""
        if not self._page:
            raise RuntimeError("No page attached")

        await self._page.evaluate(f"""
            chrome.runtime.sendMessage({json.dumps({
                "id": message.id,
                "type": message.type,
                "source": message.source,
                "payload": message.payload,
            })});
        """)

    async def _send_to_background(self, message: ExtensionMessage):
        """Send message to background service worker via CDP."""
        if not self._port:
            raise RuntimeError("Not connected to background")

        # Use CDP to send message to background
        # This is a simplified version - actual implementation
        # would use chrome.runtime.sendMessage via CDP
        pass

    async def _send_to_ui(self, target: str, message: ExtensionMessage):
        """Send message to sidebar/popup/devtools."""
        # These would typically be opened as pages
        # and communicated via BroadcastChannel or port
        pass

    def broadcast(self, message_type: str, payload: Dict[str, Any]):
        """Broadcast message to all content scripts."""
        if not self._page:
            return

        self._page.evaluate(f"""
            if (window.__ext_bridge_channel) {{
                window.__ext_bridge_channel.postMessage({{
                    type: "{message_type}",
                    payload: {json.dumps(payload)},
                }});
            }}
        """)

    def on_message(self, message_type: str, handler: Callable[[ExtensionMessage], Awaitable[None]]):
        """Register message handler."""
        if message_type not in self._message_handlers:
            self._message_handlers[message_type] = []
        self._message_handlers[message_type].append(handler)

    def off_message(self, message_type: str, handler: Callable):
        """Unregister message handler."""
        if message_type in self._message_handlers:
            if handler in self._message_handlers[message_type]:
                self._message_handlers[message_type].remove(handler)

    # ==================== Content Script API ====================

    async def inject_content_script(
        self,
        page: Page,
        script: str,
        run_at: str = "document_idle",
    ):
        """Inject content script into page."""
        await page.add_init_script(script)

    async def execute_in_content(
        self,
        page: Page,
        script: str,
        args: Optional[List] = None,
    ) -> Any:
        """Execute script in content script context."""
        return await page.evaluate(script, args or [])

    async def get_dom_data(self, page: Page, selector: str) -> Any:
        """Get DOM data via content script."""
        return await page.evaluate(f"""
            (() => {{
                const el = document.querySelector('{selector}');
                return el ? {{
                    html: el.outerHTML,
                    text: el.innerText,
                    rect: el.getBoundingClientRect(),
                    attributes: Array.from(el.attributes).reduce((acc, attr) => {{
                        acc[attr.name] = attr.value;
                        return acc;
                    }}, {{}}),
                }} : null;
            }})()
        """)

    async def simulate_event(
        self,
        page: Page,
        selector: str,
        event_type: str,
        event_props: Optional[Dict] = None,
    ):
        """Simulate DOM event via content script."""
        props = event_props or {}
        await page.evaluate(f"""
            (() => {{
                const el = document.querySelector('{selector}');
                if (el) {{
                    el.dispatchEvent(new {event_type}({json.dumps(props)}));
                }}
            }})()
        """)

    # ==================== Storage API ====================

    async def extension_storage_get(self, keys: List[str]) -> Dict:
        """Get data from extension storage (background)."""
        return await self.send_message("background", "storage.get", {"keys": keys})

    async def extension_storage_set(self, data: Dict) -> bool:
        """Set data in extension storage."""
        result = await self.send_message("background", "storage.set", {"data": data})
        return result.get("success", False)

    async def extension_storage_remove(self, keys: List[str]) -> bool:
        """Remove data from extension storage."""
        result = await self.send_message("background", "storage.remove", {"keys": keys})
        return result.get("success", False)

    # ==================== Tab Management ====================

    async def get_tabs(self) -> List[Dict]:
        """Get all tabs via extension."""
        return await self.send_message("background", "tabs.query", {})

    async def create_tab(self, url: str, active: bool = True) -> Dict:
        """Create new tab via extension."""
        return await self.send_message("background", "tabs.create", {"url": url, "active": active})

    async def close_tab(self, tab_id: int) -> bool:
        """Close tab via extension."""
        result = await self.send_message("background", "tabs.remove", {"tabId": tab_id})
        return result.get("success", False)

    async def switch_tab(self, tab_id: int) -> bool:
        """Switch to tab via extension."""
        result = await self.send_message("background", "tabs.update", {"tabId": tab_id, "active": True})
        return result.get("success", False)

    # ==================== Extension Lifecycle ====================

    async def reload_extension(self):
        """Reload the extension."""
        return await self.send_message("background", "extension.reload", {})

    async def get_extension_info(self) -> Dict:
        """Get extension manifest info."""
        return await self.send_message("background", "extension.getInfo", {})

    # ==================== WebRequest/DeclarativeNetRequest ====================

    async def set_request_rules(self, rules: List[Dict]) -> bool:
        """Set declarative net request rules."""
        result = await self.send_message("background", "dnr.setRules", {"rules": rules})
        return result.get("success", False)

    async def get_request_rules(self) -> List[Dict]:
        """Get current declarative net request rules."""
        result = await self.send_message("background", "dnr.getRules", {})
        return result.get("rules", [])

    # ==================== Context Menus ====================

    async def create_context_menu(self, item: Dict) -> int:
        """Create context menu item."""
        result = await self.send_message("background", "contextMenus.create", {"item": item})
        return result.get("id", -1)

    async def remove_context_menu(self, menu_id: int) -> bool:
        """Remove context menu item."""
        result = await self.send_message("background", "contextMenus.remove", {"menuItemId": menu_id})
        return result.get("success", False)

    # ==================== Notifications ====================

    async def show_notification(self, options: Dict) -> str:
        """Show notification via extension."""
        result = await self.send_message("background", "notifications.create", {"options": options})
        return result.get("notificationId", "")

    # ==================== Utility ====================

    def is_connected(self) -> bool:
        """Check if connected to extension."""
        return self._connected

    def get_extension_id(self) -> Optional[str]:
        """Get extension ID."""
        return self._extension_id


# ==================== Extension Manifest Generator ====================

def generate_manifest_v3(
    name: str,
    version: str,
    description: str = "",
    permissions: Optional[List[str]] = None,
    host_permissions: Optional[List[str]] = None,
    content_scripts: Optional[List[Dict]] = None,
    background: Optional[Dict] = None,
    sidebar: Optional[Dict] = None,
    popup: Optional[Dict] = None,
    devtools: Optional[Dict] = None,
    icons: Optional[Dict[str, str]] = None,
) -> Dict:
    """Generate Manifest V3 JSON."""
    manifest = {
        "manifest_version": 3,
        "name": name,
        "version": version,
        "description": description,
    }

    if permissions:
        manifest["permissions"] = permissions
    if host_permissions:
        manifest["host_permissions"] = host_permissions
    if content_scripts:
        manifest["content_scripts"] = content_scripts
    if background:
        manifest["background"] = background
    if sidebar:
        manifest["side_panel"] = sidebar
    if popup:
        manifest["action"] = popup
    if devtools:
        manifest["devtools_page"] = devtools.get("page", "devtools.html")
    if icons:
        manifest["icons"] = icons

    return manifest


def create_bridge_content_script() -> str:
    """Create content script for bridge communication."""
    return """
// Extension Bridge Content Script
(function() {
    'use strict';

    // Create broadcast channel for multi-page communication
    window.__ext_bridge_channel = new BroadcastChannel('ext_bridge');

    // Listen for messages from automation
    chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
        if (message.source === 'automation') {
            // Process message
            handleMessage(message).then(response => {
                if (message.id) {
                    chrome.runtime.sendMessage({
                        id: generateId(),
                        type: message.type + '_response',
                        target: 'automation',
                        source: 'content',
                        payload: response,
                        response_to: message.id,
                    });
                }
            }).catch(err => {
                console.error('[EXT_BRIDGE] Error:', err);
            });
            return true; // Async response
        }
    });

    // Listen for broadcast messages
    window.__ext_bridge_channel.onmessage = (event) => {
        handleMessage(event.data);
    };

    async function handleMessage(message) {
        switch (message.type) {
            case 'get_dom':
                return getDomData(message.payload.selector);
            case 'simulate_event':
                simulateEvent(message.payload.selector, message.payload.eventType, message.payload.props);
                return { success: true };
            case 'evaluate':
                return eval(message.payload.script);
            default:
                // Custom handler
                if (window.__ext_bridge_handler) {
                    return window.__ext_bridge_handler(message);
                }
        }
    }

    function getDomData(selector) {
        const el = document.querySelector(selector);
        if (!el) return null;
        return {
            html: el.outerHTML,
            text: el.innerText,
            rect: el.getBoundingClientRect(),
            attributes: Array.from(el.attributes).reduce((acc, attr) => {
                acc[attr.name] = attr.value;
                return acc;
            }, {}),
        };
    }

    function simulateEvent(selector, eventType, props) {
        const el = document.querySelector(selector);
        if (el) {
            el.dispatchEvent(new window[eventType](props));
        }
    }

    function generateId() {
        return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, c => {
            const r = Math.random() * 16 | 0;
            return (c === 'x' ? r : (r & 0x3 | 0x8)).toString(16);
        });
    }

    // Expose for debugging
    window.__ext_bridge = { sendMessage: chrome.runtime.sendMessage };
})();
"""


def create_bridge_background_script() -> str:
    """Create background service worker for bridge."""
    return """
// Extension Bridge Background Script
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    switch (message.type) {
        case 'storage.get':
            chrome.storage.local.get(message.payload.keys || null).then(data => {
                sendResponse({ success: true, data });
            });
            return true;

        case 'storage.set':
            chrome.storage.local.set(message.payload.data).then(() => {
                sendResponse({ success: true });
            });
            return true;

        case 'storage.remove':
            chrome.storage.local.remove(message.payload.keys).then(() => {
                sendResponse({ success: true });
            });
            return true;

        case 'tabs.query':
            chrome.tabs.query(message.payload || {}).then(tabs => {
                sendResponse({ tabs });
            });
            return true;

        case 'tabs.create':
            chrome.tabs.create(message.payload).then(tab => {
                sendResponse({ tab });
            });
            return true;

        case 'tabs.remove':
            chrome.tabs.remove(message.payload.tabId).then(() => {
                sendResponse({ success: true });
            });
            return true;

        case 'tabs.update':
            chrome.tabs.update(message.payload.tabId, message.payload).then(tab => {
                sendResponse({ success: true, tab });
            });
            return true;

        case 'extension.reload':
            chrome.runtime.reload();
            sendResponse({ success: true });
            return true;

        case 'extension.getInfo':
            chrome.management.getSelf().then(info => {
                sendResponse({ info });
            });
            return true;

        case 'contextMenus.create':
            chrome.contextMenus.create(message.payload.item).then(id => {
                sendResponse({ id });
            });
            return true;

        case 'contextMenus.remove':
            chrome.contextMenus.remove(message.payload.menuItemId).then(() => {
                sendResponse({ success: true });
            });
            return true;

        case 'notifications.create':
            chrome.notifications.create(message.payload.options).then(id => {
                sendResponse({ notificationId: id });
            });
            return true;

        case 'd nr.setRules':
            chrome.declarativeNetRequest.updateDynamicRules({
                removeRuleIds: message.payload.rules.map(r => r.id),
                addRules: message.payload.rules,
            }).then(() => {
                sendResponse({ success: true });
            });
            return true;

        case 'd nr.getRules':
            chrome.declarativeNetRequest.getDynamicRules().then(rules => {
                sendResponse({ rules });
            });
            return true;
    }
});
"""


# ==================== High-level API ====================

async def connect_extension(
    context: BrowserContext,
    extension_path: str,
    extension_id: Optional[str] = None,
) -> ExtensionBridge:
    """
    Connect to extension and return bridge.

    Args:
        context: Browser context
        extension_path: Path to unpacked extension
        extension_id: Known extension ID

    Returns:
        Connected ExtensionBridge
    """
    config = ExtensionConfig(extension_path=extension_path, extension_id=extension_id)
    bridge = ExtensionBridge(config)
    await bridge.connect(context)
    return bridge