"""
Visual Browser Automation - High-level visual interface for AI agents.

Wraps Playwright MCP visual tools to provide:
- Live browser view with screenshots
- Element detection with visual grounding
- Session persistence and sharing
- Visual assertions and debugging
- Agent-friendly "see and act" interface
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from enum import Enum

logger = logging.getLogger(__name__)


class VisualAction(Enum):
    """Visual actions that can be performed."""
    NAVIGATE = "navigate"
    CLICK = "click"
    TYPE = "type"
    SCROLL = "scroll"
    HOVER = "hover"
    DRAG_DROP = "drag_drop"
    SCREENSHOT = "screenshot"
    WAIT = "wait"


@dataclass
class VisualElement:
    """A visual element on the page."""
    element_id: str
    tag: str
    text: str
    bbox: Dict[str, float]  # x, y, width, height
    visible: bool
    interactive: bool
    attributes: Dict[str, str] = field(default_factory=dict)
    selector: str = ""
    confidence: float = 1.0


@dataclass
class VisualPageState:
    """Complete visual state of a page."""
    url: str
    title: str
    screenshot_b64: str  # base64 PNG
    elements: List[VisualElement]
    viewport: Dict[str, int]  # width, height
    scroll_position: Dict[str, int]  # x, y
    timestamp: float
    console_logs: List[Dict] = field(default_factory=list)
    network_requests: List[Dict] = field(default_factory=list)


@dataclass
class VisualSession:
    """A persistent visual browser session."""
    session_id: str
    created_at: float
    last_used: float
    browser_type: str = "chromium"
    headless: bool = True
    viewport: Dict[str, int] = field(default_factory=lambda: {"width": 1280, "height": 720})
    cookies: List[Dict] = field(default_factory=list)
    local_storage: Dict[str, str] = field(default_factory=dict)
    session_storage: Dict[str, str] = field(default_factory=dict)
    history: List[str] = field(default_factory=list)
    screenshots_dir: str = ""
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class VisualBrowser:
    """
    High-level visual browser for AI agents.
    
    Provides a "see and act" interface where agents can:
    1. See the current page (screenshot + element map)
    2. Find elements by description
    3. Perform actions with visual confirmation
    4. Share sessions between agents
    5. Record and replay interactions
    """
    
    def __init__(
        self,
        session_dir: str = "~/.config/kilo-swarm/browser_sessions",
        headless: bool = True,
        viewport: Optional[Dict[str, int]] = None,
        enable_live_view: bool = False,
        live_view_port: int = 8021,
    ):
        self.session_dir = Path(session_dir).expanduser()
        self.session_dir.mkdir(parents=True, exist_ok=True)
        
        self.default_headless = headless
        self.default_viewport = viewport or {"width": 1280, "height": 720}
        self.enable_live_view = enable_live_view
        self.live_view_port = live_view_port
        
        # Session management
        self.sessions: Dict[str, VisualSession] = {}
        self._playwright = None
        self._browsers: Dict[str, Any] = {}  # session_id -> browser
        self._contexts: Dict[str, Any] = {}  # session_id -> context
        self._pages: Dict[str, Any] = {}     # session_id -> page
        self._live_view_server = None
        self._default_session_id: Optional[str] = None  # Track active session
        
        # Load persisted sessions
        self._load_sessions()
    
    async def _ensure_playwright(self):
        """Lazy initialize Playwright."""
        if self._playwright is None:
            from playwright.async_api import async_playwright
            self._playwright = await async_playwright().start()
    
    async def _get_or_create_session(self, session_id: Optional[str] = None) -> VisualSession:
        """Get existing session or create new one."""
        # Use default session if none provided
        if session_id is None:
            session_id = self._default_session_id
        
        if session_id and session_id in self.sessions:
            session = self.sessions[session_id]
            session.last_used = time.time()
            self._default_session_id = session_id
            return session
        
        # Create new session
        session_id = session_id or str(uuid.uuid4())[:8]
        session = VisualSession(
            session_id=session_id,
            created_at=time.time(),
            last_used=time.time(),
            headless=self.default_headless,
            viewport=self.default_viewport,
            screenshots_dir=str(self.session_dir / session_id / "screenshots"),
        )
        Path(session.screenshots_dir).mkdir(parents=True, exist_ok=True)
        
        self.sessions[session_id] = session
        self._default_session_id = session_id
        self._save_sessions()
        
        # Initialize browser for this session
        await self._init_session_browser(session)
        
        return session
    
    async def _init_session_browser(self, session: VisualSession):
        """Initialize browser context for session."""
        await self._ensure_playwright()
        
        browser = await self._playwright.chromium.launch(headless=session.headless)
        context = await browser.new_context(
            viewport=session.viewport,
            record_video_dir=session.screenshots_dir if session.screenshots_dir else None,
        )
        
        # Restore cookies and storage
        if session.cookies:
            await context.add_cookies(session.cookies)
        
        page = await context.new_page()
        
        # Restore localStorage/sessionStorage
        if session.local_storage:
            await page.evaluate("""(storage) => {
                for (const [key, value] of Object.entries(storage)) {
                    localStorage.setItem(key, value);
                }
            }""", session.local_storage)
        
        if session.session_storage:
            await page.evaluate("""(storage) => {
                for (const [key, value] of Object.entries(storage)) {
                    sessionStorage.setItem(key, value);
                }
            }""", session.session_storage)
        
        # Navigate to last URL if history exists
        if session.history:
            try:
                await page.goto(session.history[-1], wait_until="domcontentloaded", timeout=30000)
            except Exception as e:
                logger.warning(f"Failed to restore last URL: {e}")
        
        self._browsers[session.session_id] = browser
        self._contexts[session.session_id] = context
        self._pages[session.session_id] = page
        
        # Start live view if enabled
        if self.enable_live_view:
            await self._start_live_view(session.session_id)
    
    async def _start_live_view(self, session_id: str):
        """Start live view WebSocket server for session."""
        try:
            from mcp_servers.playwright_mcp.visual_debugger import VisualDebugger
            if self._live_view_server is None:
                self._live_view_server = VisualDebugger(port=self.live_view_port)
                await self._live_view_server.start()
            await self._live_view_server.register_session(session_id, self._pages[session_id])
        except Exception as e:
            logger.warning(f"Live view not available: {e}")
    
    # ==================== Core Visual Actions ====================
    
    async def see(
        self,
        session_id: Optional[str] = None,
        include_elements: bool = True,
        include_console: bool = True,
        include_network: bool = False,
    ) -> VisualPageState:
        """
        Get current visual state of the page.
        
        Returns screenshot + element map + page metadata.
        """
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        # Take screenshot
        screenshot_bytes = await page.screenshot(full_page=True)
        screenshot_b64 = base64.b64encode(screenshot_bytes).decode()
        
        # Get page info
        url = page.url
        title = await page.title()
        viewport = page.viewport_size or session.viewport
        
        # Get scroll position
        scroll = await page.evaluate("() => ({ x: window.scrollX, y: window.scrollY })")
        
        # Get elements if requested
        elements = []
        if include_elements:
            elements = await self._get_page_elements(page)
        
        # Get console logs
        console_logs = []
        if include_console:
            # Note: Playwright doesn't expose console logs directly after navigation
            # Would need to set up listeners beforehand
            pass
        
        # Get network requests
        network_requests = []
        if include_network:
            pass
        
        state = VisualPageState(
            url=url,
            title=title,
            screenshot_b64=screenshot_b64,
            elements=elements,
            viewport=viewport,
            scroll_position=scroll,
            timestamp=time.time(),
            console_logs=console_logs,
            network_requests=network_requests,
        )
        
        # Update session history
        if url not in session.history:
            session.history.append(url)
            session.last_used = time.time()
            self._save_sessions()
        
        return state
    
    async def _get_page_elements(self, page) -> List[VisualElement]:
        """Extract visual elements from page using Playwright + visual grounding."""
        elements = []
        
        # Get all interactive elements via Playwright
        try:
            locators = await page.locator("a, button, input, select, textarea, [role=button], [onclick], [href]").all()
            
            for i, locator in enumerate(locators):
                try:
                    bbox = await locator.bounding_box()
                    if not bbox:
                        continue
                    
                    is_visible = await locator.is_visible()
                    is_enabled = await locator.is_enabled()
                    
                    tag = await locator.evaluate("el => el.tagName.toLowerCase()")
                    text = await locator.text_content() or ""
                    text = text.strip()[:200]
                    
                    # Get attributes
                    attrs = await locator.evaluate("""el => {
                        const attrs = {};
                        for (const attr of el.attributes) {
                            attrs[attr.name] = attr.value;
                        }
                        return attrs;
                    }""")
                    
                    # Generate selector
                    selector = await locator.evaluate("""el => {
                        if (el.id) return '#' + el.id;
                        if (el.name) return '[name="' + el.name + '"]';
                        const path = [];
                        while (el && el !== document.body) {
                            let selector = el.tagName.toLowerCase();
                            if (el.id) { selector += '#' + el.id; path.unshift(selector); break; }
                            if (el.className) { selector += '.' + el.className.split(' ')[0]; }
                            const siblings = Array.from(el.parentNode?.children || []).filter(c => c.tagName === el.tagName);
                            if (siblings.length > 1) {
                                const index = siblings.indexOf(el) + 1;
                                selector += ':nth-of-type(' + index + ')';
                            }
                            path.unshift(selector);
                            el = el.parentNode;
                        }
                        return path.join(' > ');
                    }""")
                    
                    elements.append(VisualElement(
                        element_id=f"elem_{i}",
                        tag=tag,
                        text=text,
                        bbox={"x": bbox["x"], "y": bbox["y"], "width": bbox["width"], "height": bbox["height"]},
                        visible=is_visible,
                        interactive=is_enabled,
                        attributes=attrs,
                        selector=selector,
                    ))
                except Exception:
                    continue
        except Exception as e:
            logger.debug(f"Element extraction failed: {e}")
        
        return elements
    
    async def find_elements(
        self,
        description: str,
        session_id: Optional[str] = None,
        min_confidence: float = 0.5,
    ) -> List[VisualElement]:
        """
        Find elements matching a natural language description.
        
        Uses visual grounding (Florence-2/OmniParser) if available,
        falls back to text/attribute matching.
        """
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        # Try visual grounding first
        try:
            from mcp_servers.playwright_mcp.visual_agent_bridge import VisualAgentBridge
            bridge = VisualAgentBridge(page)
            elements = await bridge.find_elements(description)
            
            # Convert to VisualElement
            visual_elements = []
            for elem in elements:
                visual_elements.append(VisualElement(
                    element_id=elem.get("element_id", str(uuid.uuid4())[:8]),
                    tag=elem.get("tag", "unknown"),
                    text=elem.get("text", ""),
                    bbox=elem.get("bbox", {"x": 0, "y": 0, "width": 0, "height": 0}),
                    visible=elem.get("visible", True),
                    interactive=elem.get("interactive", True),
                    attributes=elem.get("attributes", {}),
                    selector=elem.get("selector", ""),
                    confidence=elem.get("confidence", 1.0),
                ))
            
            # Filter by confidence
            visual_elements = [e for e in visual_elements if e.confidence >= min_confidence]
            return visual_elements
            
        except Exception as e:
            logger.debug(f"Visual grounding not available: {e}")
        
        # Fallback: text/attribute matching
        state = await self.see(session_id)
        matches = []
        
        desc_lower = description.lower()
        for elem in state.elements:
            score = 0.0
            # Match text content
            if elem.text and desc_lower in elem.text.lower():
                score += 0.5
            # Match tag
            if desc_lower in elem.tag.lower():
                score += 0.3
            # Match attributes
            for attr_val in elem.attributes.values():
                if desc_lower in attr_val.lower():
                    score += 0.2
                    break
            
            if score >= min_confidence:
                elem.confidence = score
                matches.append(elem)
        
        # Sort by confidence
        matches.sort(key=lambda e: e.confidence, reverse=True)
        return matches
    
    async def click_element(
        self,
        element_id: str,
        session_id: Optional[str] = None,
        verify: bool = True,
    ) -> Dict[str, Any]:
        """Click an element with visual verification."""
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        # Get element state before
        before_state = await self.see(session_id) if verify else None
        
        # Find element by selector (stored in element metadata)
        # For now, use the element_id as selector if it looks like one
        selector = element_id
        if not (selector.startswith("#") or selector.startswith(".") or ">" in selector):
            # Try to find element from current state
            state = await self.see(session_id, include_elements=True)
            target_elem = next((e for e in state.elements if e.element_id == element_id), None)
            if target_elem:
                selector = target_elem.selector
        
        # Perform click
        try:
            await page.click(selector, timeout=10000)
            await page.wait_for_load_state("domcontentloaded", timeout=10000)
        except Exception as e:
            return {"success": False, "error": str(e), "selector": selector}
        
        # Verify with after screenshot
        result = {"success": True, "selector": selector}
        if verify:
            after_state = await self.see(session_id)
            result["before_screenshot"] = before_state.screenshot_b64
            result["after_screenshot"] = after_state.screenshot_b64
            result["url_changed"] = before_state.url != after_state.url
            result["new_url"] = after_state.url
        
        return result
    
    async def type_text(
        self,
        element_id: str,
        text: str,
        session_id: Optional[str] = None,
        clear_first: bool = True,
        verify: bool = True,
    ) -> Dict[str, Any]:
        """Type text into an element with visual verification."""
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        before_state = await self.see(session_id) if verify else None
        
        # Find selector
        selector = element_id
        if not (selector.startswith("#") or selector.startswith(".") or ">" in selector):
            state = await self.see(session_id, include_elements=True)
            target_elem = next((e for e in state.elements if e.element_id == element_id), None)
            if target_elem:
                selector = target_elem.selector
        
        try:
            if clear_first:
                await page.fill(selector, "")
            await page.type(selector, text, delay=50)
        except Exception as e:
            return {"success": False, "error": str(e), "selector": selector}
        
        result = {"success": True, "selector": selector, "text": text}
        if verify:
            after_state = await self.see(session_id)
            result["before_screenshot"] = before_state.screenshot_b64
            result["after_screenshot"] = after_state.screenshot_b64
        
        return result
    
    async def navigate(
        self,
        url: str,
        session_id: Optional[str] = None,
        wait_until: str = "domcontentloaded",
        timeout: int = 30000,
        verify: bool = True,
    ) -> Dict[str, Any]:
        """Navigate to URL with visual verification."""
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        before_state = await self.see(session_id) if verify else None
        
        try:
            response = await page.goto(url, wait_until=wait_until, timeout=timeout)
            status = response.status if response else 0
        except Exception as e:
            return {"success": False, "error": str(e), "url": url}
        
        result = {"success": True, "url": url, "status": status}
        if verify:
            after_state = await self.see(session_id)
            result["before_screenshot"] = before_state.screenshot_b64
            result["after_screenshot"] = after_state.screenshot_b64
            result["title"] = after_state.title
        
        return result
    
    async def scroll(
        self,
        direction: str = "down",
        amount: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Scroll page visually."""
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        before_state = await self.see(session_id)
        
        if amount is None:
            viewport_height = page.viewport_size["height"] if page.viewport_size else 720
            amount = int(viewport_height * 0.8)
        
        try:
            if direction == "down":
                await page.evaluate(f"window.scrollBy(0, {amount})")
            elif direction == "up":
                await page.evaluate(f"window.scrollBy(0, -{amount})")
            elif direction == "top":
                await page.evaluate("window.scrollTo(0, 0)")
            elif direction == "bottom":
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        except Exception as e:
            return {"success": False, "error": str(e)}
        
        await asyncio.sleep(0.3)  # Wait for scroll
        after_state = await self.see(session_id)
        
        return {
            "success": True,
            "direction": direction,
            "amount": amount,
            "before_screenshot": before_state.screenshot_b64,
            "after_screenshot": after_state.screenshot_b64,
            "scroll_position": after_state.scroll_position,
        }
    
    async def screenshot(
        self,
        session_id: Optional[str] = None,
        full_page: bool = True,
        element_selector: Optional[str] = None,
        save_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Take screenshot with options."""
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        try:
            if element_selector:
                locator = page.locator(element_selector)
                screenshot_bytes = await locator.screenshot()
            else:
                screenshot_bytes = await page.screenshot(full_page=full_page)
            
            screenshot_b64 = base64.b64encode(screenshot_bytes).decode()
            
            # Save to file if path provided
            if save_path:
                Path(save_path).write_bytes(screenshot_bytes)
            elif session.screenshots_dir:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                auto_path = Path(session.screenshots_dir) / f"screenshot_{timestamp}.png"
                auto_path.write_bytes(screenshot_bytes)
                save_path = str(auto_path)
            
            return {
                "success": True,
                "screenshot_b64": screenshot_b64,
                "saved_path": save_path,
                "size": len(screenshot_bytes),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def wait_for(
        self,
        condition: str,
        session_id: Optional[str] = None,
        timeout: int = 30000,
    ) -> Dict[str, Any]:
        """Wait for a visual condition."""
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        try:
            if condition == "networkidle":
                await page.wait_for_load_state("networkidle", timeout=timeout)
            elif condition == "domcontentloaded":
                await page.wait_for_load_state("domcontentloaded", timeout=timeout)
            elif condition.startswith("element:"):
                selector = condition.split(":", 1)[1]
                await page.wait_for_selector(selector, state="visible", timeout=timeout)
            elif condition.startswith("text:"):
                text = condition.split(":", 1)[1]
                await page.wait_for_selector(f"text={text}", state="visible", timeout=timeout)
            elif condition.startswith("url:"):
                url_pattern = condition.split(":", 1)[1]
                await page.wait_for_url(url_pattern, timeout=timeout)
            else:
                # Custom JS condition
                await page.wait_for_function(condition, timeout=timeout)
            
            return {"success": True, "condition": condition}
        except Exception as e:
            return {"success": False, "error": str(e), "condition": condition}
    
    async def get_console_logs(self, session_id: Optional[str] = None) -> List[Dict]:
        """Get browser console logs."""
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        # Note: Playwright doesn't provide direct console log access after the fact
        # Would need to set up listeners. Return empty for now.
        return []
    
    async def evaluate(
        self,
        script: str,
        args: Optional[List] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate JavaScript in page context."""
        session = await self._get_or_create_session(session_id)
        page = self._pages[session.session_id]
        
        try:
            result = await page.evaluate(script, args or [])
            return {"success": True, "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    # ==================== Session Management ====================
    
    async def save_session(self, session_id: str, name: Optional[str] = None) -> Dict[str, Any]:
        """Save session state to disk."""
        if session_id not in self.sessions:
            return {"success": False, "error": "Session not found"}
        
        session = self.sessions[session_id]
        context = self._contexts.get(session_id)
        page = self._pages.get(session_id)
        
        if context:
            # Save cookies
            session.cookies = await context.cookies()
        
        if page:
            # Save localStorage (handle non-iterable)
            try:
                session.local_storage = await page.evaluate("""() => {
                    const obj = {};
                    for (let i = 0; i < localStorage.length; i++) {
                        const key = localStorage.key(i);
                        obj[key] = localStorage.getItem(key);
                    }
                    return obj;
                }""")
            except Exception:
                session.local_storage = {}
            
            # Save sessionStorage
            try:
                session.session_storage = await page.evaluate("""() => {
                    const obj = {};
                    for (let i = 0; i < sessionStorage.length; i++) {
                        const key = sessionStorage.key(i);
                        obj[key] = sessionStorage.getItem(key);
                    }
                    return obj;
                }""")
            except Exception:
                session.session_storage = {}
        
        # Save to file
        session_file = self.session_dir / session_id / "session.json"
        session_file.parent.mkdir(parents=True, exist_ok=True)
        
        session_data = asdict(session)
        session_data["name"] = name or session_id
        session_data["saved_at"] = time.time()
        
        session_file.write_text(json.dumps(session_data, indent=2))
        
        return {"success": True, "session_id": session_id, "file": str(session_file)}
    
    async def load_session(self, session_id: str) -> Dict[str, Any]:
        """Load session from disk."""
        session_file = self.session_dir / session_id / "session.json"
        if not session_file.exists():
            return {"success": False, "error": "Session file not found"}
        
        try:
            session_data = json.loads(session_file.read_text())
            session = VisualSession(**{k: v for k, v in session_data.items() if k in VisualSession.__dataclass_fields__})
            self.sessions[session_id] = session
            
            # Re-initialize browser with saved state
            await self._init_session_browser(session)
            
            return {"success": True, "session_id": session_id}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def list_sessions(self) -> List[Dict[str, Any]]:
        """List all saved sessions."""
        sessions = []
        for session_dir in self.session_dir.iterdir():
            if session_dir.is_dir():
                session_file = session_dir / "session.json"
                if session_file.exists():
                    try:
                        data = json.loads(session_file.read_text())
                        sessions.append({
                            "session_id": session_dir.name,
                            "name": data.get("name", session_dir.name),
                            "created_at": data.get("created_at", 0),
                            "last_used": data.get("last_used", 0),
                            "url": data.get("history", [""])[-1] if data.get("history") else "",
                            "tags": data.get("tags", []),
                        })
                    except Exception:
                        continue
        return sessions
    
    async def share_session(self, session_id: str, target_path: str) -> Dict[str, Any]:
        """Export session for sharing."""
        save_result = await self.save_session(session_id)
        if not save_result["success"]:
            return save_result
        
        # Copy session directory
        import shutil
        src = self.session_dir / session_id
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        
        return {"success": True, "exported_to": str(dst)}
    
    async def import_session(self, source_path: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Import shared session."""
        import shutil
        src = Path(source_path)
        if not src.exists():
            return {"success": False, "error": "Source not found"}
        
        new_id = session_id or src.name
        dst = self.session_dir / new_id
        
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        
        # Load the imported session
        return await self.load_session(new_id)
    
    async def close_session(self, session_id: str) -> Dict[str, Any]:
        """Close and cleanup session."""
        if session_id in self._pages:
            await self._pages[session_id].close()
            del self._pages[session_id]
        if session_id in self._contexts:
            await self._contexts[session_id].close()
            del self._contexts[session_id]
        if session_id in self._browsers:
            await self._browsers[session_id].close()
            del self._browsers[session_id]
        
        if session_id in self.sessions:
            del self.sessions[session_id]
        
        if self._live_view_server:
            await self._live_view_server.unregister_session(session_id)
        
        return {"success": True}
    
    async def close_all(self):
        """Close all sessions and browsers."""
        for session_id in list(self._pages.keys()):
            await self.close_session(session_id)
        
        if self._live_view_server:
            await self._live_view_server.stop()
        
        if self._playwright:
            await self._playwright.stop()
    
    def _save_sessions(self):
        """Persist session metadata."""
        for session_id, session in self.sessions.items():
            session_file = self.session_dir / session_id / "session.json"
            session_file.parent.mkdir(parents=True, exist_ok=True)
            session_data = asdict(session)
            session_data["saved_at"] = time.time()
            session_file.write_text(json.dumps(session_data, indent=2))
    
    def _load_sessions(self):
        """Load persisted session metadata."""
        for session_dir in self.session_dir.iterdir():
            if session_dir.is_dir():
                session_file = session_dir / "session.json"
                if session_file.exists():
                    try:
                        data = json.loads(session_file.read_text())
                        session = VisualSession(**{k: v for k, v in data.items() if k in VisualSession.__dataclass_fields__})
                        self.sessions[session.session_id] = session
                    except Exception as e:
                        logger.warning(f"Failed to load session {session_dir.name}: {e}")


# ==================== CLI ====================

async def main():
    """CLI for visual browser."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Visual Browser CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # see command
    see_parser = subparsers.add_parser('see', help='Get visual state of page')
    see_parser.add_argument('--session', help='Session ID')
    see_parser.add_argument('--url', help='Navigate to URL first')
    see_parser.add_argument('--save', help='Save screenshot to file')
    
    # navigate command
    nav_parser = subparsers.add_parser('navigate', help='Navigate to URL')
    nav_parser.add_argument('url', help='URL to navigate')
    nav_parser.add_argument('--session', help='Session ID')
    
    # click command
    click_parser = subparsers.add_parser('click', help='Click element')
    click_parser.add_argument('element', help='Element ID or selector')
    click_parser.add_argument('--session', help='Session ID')
    
    # find command
    find_parser = subparsers.add_parser('find', help='Find elements by description')
    find_parser.add_argument('description', help='Natural language description')
    find_parser.add_argument('--session', help='Session ID')
    
    # list sessions
    subparsers.add_parser('sessions', help='List saved sessions')
    
    # save session
    save_parser = subparsers.add_parser('save-session', help='Save session')
    save_parser.add_argument('session', help='Session ID')
    
    args = parser.parse_args()
    
    browser = VisualBrowser()
    
    try:
        if args.command == 'see':
            if args.url:
                await browser.navigate(args.url, session_id=args.session)
            state = await browser.see(session_id=args.session)
            print(f"URL: {state.url}")
            print(f"Title: {state.title}")
            print(f"Elements: {len(state.elements)}")
            if args.save:
                import base64
                Path(args.save).write_bytes(base64.b64decode(state.screenshot_b64))
                print(f"Screenshot saved to {args.save}")
        
        elif args.command == 'navigate':
            result = await browser.navigate(args.url, session_id=args.session)
            print(json.dumps(result, indent=2))
        
        elif args.command == 'click':
            result = await browser.click_element(args.element, session_id=args.session)
            print(json.dumps(result, indent=2))
        
        elif args.command == 'find':
            elements = await browser.find_elements(args.description, session_id=args.session)
            print(f"Found {len(elements)} elements:")
            for e in elements[:10]:
                print(f"  {e.element_id}: {e.tag} - '{e.text[:50]}' (conf: {e.confidence:.2f})")
        
        elif args.command == 'sessions':
            sessions = await browser.list_sessions()
            for s in sessions:
                print(f"  {s['session_id']}: {s['name']} - {s['url']}")
        
        elif args.command == 'save-session':
            result = await browser.save_session(args.session)
            print(json.dumps(result, indent=2))
    
    finally:
        await browser.close_all()


if __name__ == "__main__":
    asyncio.run(main())