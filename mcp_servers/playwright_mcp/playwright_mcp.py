#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Playwright MCP Server - Browser automation server with visual debugging.

Tools:
- browser_navigate: Navigate to URL
- browser_click: Click element
- browser_type: Type text into element
- browser_screenshot: Take screenshot
- browser_evaluate: Execute JavaScript
- browser_pdf: Generate PDF
- browser_wait: Wait for element/state
- browser_get_content: Get page content
- browser_find_elements: Find elements with visual metadata
- browser_describe_page: Get comprehensive page description
- browser_assert_visual: Run visual assertions
- browser_record_start: Start interaction recording
- browser_record_stop: Stop interaction recording
- browser_annotate_screenshot: Capture annotated screenshot
- browser_highlight_element: Highlight element in live view
- browser_live_view_start: Start live screenshot streaming
- browser_live_view_stop: Stop live screenshot streaming

Visual Debugging (via WebSocket on port 8021):
- Real-time screenshot streaming
- DOM tree inspection
- Console log streaming
- Network monitoring
- Element highlighting

Session management: persistent browser context per session_id
Headless/headful mode via env PLAYWRIGHT_HEADLESS (default true)
"""
import sys
import os
import asyncio
import base64
import uuid
import json
import logging
import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_server_base import MCPServerBase, TransportType, run_server

# Import new modules
try:
    from .session_manager import SessionManager, get_session_manager, set_session_manager
    from .visual_debugger import VisualDebugger, create_visual_debugger
    from .visual_agent_bridge import VisualAgentBridge, create_visual_agent_bridge, VisualAssertion, AnnotationType
    VISUAL_MODULES_AVAILABLE = True
except ImportError as e:
    VISUAL_MODULES_AVAILABLE = False
    logger.warning(f"Visual modules not available: {e}")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%dT%H:%M:%S'
)
logger = logging.getLogger("mcp-server.playwright")

# Try to import playwright
try:
    from playwright.async_api import async_playwright, Browser, BrowserContext, Page
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    logger.warning("Playwright not installed. Run: pip install playwright && playwright install chromium")


@dataclass
class BrowserSession:
    """Represents a persistent browser session."""
    session_id: str
    browser: 'Browser'
    context: 'BrowserContext'
    page: 'Page'
    created_at: float = field(default_factory=lambda: __import__('time').time())
    last_used: float = field(default_factory=lambda: __import__('time').time())


class PlaywrightMCPServer(MCPServerBase):
    """MCP Server for Playwright browser automation."""

    def __init__(
        self,
        name: str = "playwright-mcp",
        version: str = "1.0.0",
        transport: TransportType = TransportType.STDIO,
        host: str = "127.0.0.1",
        port: int = 8020,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name, version, transport, host, port, config)
        
        # Session management - use new SessionManager
        self._session_manager: Optional[SessionManager] = None
        self._playwright = None
        self._browser: Optional['Browser'] = None
        self._headless = os.environ.get("PLAYWRIGHT_HEADLESS", "true").lower() == "true"
        self._browser_type = os.environ.get("PLAYWRIGHT_BROWSER", "chromium")
        self._default_timeout = int(os.environ.get("PLAYWRIGHT_TIMEOUT", "30000"))
        
        # Screenshot output directory
        self._screenshot_dir = Path(self.config.get("screenshot_dir", "/tmp/playwright_screenshots"))
        self._screenshot_dir.mkdir(parents=True, exist_ok=True)
        
        # PDF output directory
        self._pdf_dir = Path(self.config.get("pdf_dir", "/tmp/playwright_pdfs"))
        self._pdf_dir.mkdir(parents=True, exist_ok=True)
        
        # Visual debugging
        self._visual_debugger: Optional[VisualDebugger] = None
        self._visual_agent_bridge: Optional[VisualAgentBridge] = None
        self._visual_debugger_port = int(os.environ.get("PLAYWRIGHT_VISUAL_PORT", "8021"))
        self._visual_debugger_enabled = os.environ.get("PLAYWRIGHT_VISUAL_DEBUGGER", "false").lower() == "true"
        self._visual_debugger_host = os.environ.get("PLAYWRIGHT_VISUAL_HOST", "127.0.0.1")

    async def _register_all_capabilities(self):
        """Register all capabilities."""
        await super()._register_all_capabilities()

    async def _ensure_browser(self) -> 'Browser':
        """Ensure browser is launched and initialize session manager."""
        if self._browser is None or not self._browser.is_connected():
            if not PLAYWRIGHT_AVAILABLE:
                raise RuntimeError("Playwright not installed. Run: pip install playwright && playwright install chromium")
            
            self._playwright = await async_playwright().start()
            browser_type = getattr(self._playwright, self._browser_type)
            self._browser = await browser_type.launch(headless=self._headless)
            logger.info(f"Launched {self._browser_type} browser (headless={self._headless})")
            
            # Initialize session manager
            if VISUAL_MODULES_AVAILABLE and self._session_manager is None:
                self._session_manager = SessionManager(
                    max_sessions=self.config.get("max_sessions", 50),
                    default_timeout=self._default_timeout,
                    cleanup_interval=self.config.get("cleanup_interval", 300),
                    max_session_age=self.config.get("max_session_age", 3600),
                    max_idle_time=self.config.get("max_idle_time", 1800),
                    screenshot_dir=str(self._screenshot_dir),
                    persist_sessions=self.config.get("persist_sessions", False),
                    persist_path=self.config.get("persist_path", "/tmp/playwright_sessions.json")
                )
                await self._session_manager.initialize(
                    self._playwright,
                    self._browser,
                    headless=self._headless,
                    browser_type=self._browser_type
                )
                set_session_manager(self._session_manager)
                
                # Initialize visual debugger if enabled
                if self._visual_debugger_enabled:
                    self._visual_debugger = await create_visual_debugger(
                        session_manager=self._session_manager,
                        host=self._visual_debugger_host,
                        port=self._visual_debugger_port,
                        max_fps=self.config.get("visual_max_fps", 10),
                        screenshot_quality=self.config.get("visual_screenshot_quality", 80),
                        enable_dom_tracking=self.config.get("visual_enable_dom", True),
                        enable_console_tracking=self.config.get("visual_enable_console", True),
                        enable_network_tracking=self.config.get("visual_enable_network", True)
                    )
                    
                    # Initialize visual agent bridge
                    self._visual_agent_bridge = create_visual_agent_bridge(
                        session_manager=self._session_manager,
                        visual_debugger=self._visual_debugger,
                        screenshot_dir=str(self._screenshot_dir / "visual_agent")
                    )
                    
                    logger.info(f"Visual debugger started on http://{self._visual_debugger_host}:{self._visual_debugger_port}")
        
        return self._browser

    async def _get_or_create_session(self, session_id: Optional[str] = None) -> BrowserSession:
        """Get existing session or create new one."""
        # Ensure browser and session manager are initialized
        await self._ensure_browser()
        
        # Use new session manager if available
        if self._session_manager:
            session_state = await self._session_manager.get_or_create_session(session_id)
            
            # Convert to BrowserSession for backward compatibility
            return BrowserSession(
                session_id=session_state.session_id,
                browser=session_state.browser,
                context=session_state.context,
                page=session_state.page,
                created_at=session_state.metadata.created_at,
                last_used=session_state.metadata.last_used
            )
        
        # Fallback to legacy session management
        if session_id and session_id in self._sessions:
            session = self._sessions[session_id]
            session.last_used = __import__('time').time()
            return session
        
        # Create new session
        browser = await self._ensure_browser()
        context = await browser.new_context()
        page = await context.new_page()
        page.set_default_timeout(self._default_timeout)
        
        new_session_id = session_id or str(uuid.uuid4())[:8]
        session = BrowserSession(
            session_id=new_session_id,
            browser=browser,
            context=context,
            page=page
        )
        self._sessions[new_session_id] = session
        logger.info(f"Created new browser session: {new_session_id}")
        return session

    async def _close_session(self, session_id: str):
        """Close a specific session."""
        if self._session_manager:
            await self._session_manager.close_session(session_id)
        elif session_id in self._sessions:
            session = self._sessions[session_id]
            try:
                await session.context.close()
            except Exception as e:
                logger.warning(f"Error closing context for session {session_id}: {e}")
            del self._sessions[session_id]
            logger.info(f"Closed browser session: {session_id}")

    async def _cleanup_old_sessions(self, max_age: int = 3600):
        """Clean up sessions older than max_age seconds."""
        import time
        now = time.time()
        to_remove = [
            sid for sid, session in self._sessions.items()
            if now - session.last_used > max_age
        ]
        for sid in to_remove:
            await self._close_session(sid)

    async def register_tools(self):
        """Register all browser automation tools."""

        @self.tool(
            "browser_navigate",
            "Navigate to a URL",
            {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to navigate to"},
                    "session_id": {"type": "string", "description": "Session ID (optional, creates new if not provided)"},
                    "wait_until": {
                        "type": "string",
                        "enum": ["load", "domcontentloaded", "networkidle", "commit"],
                        "description": "When to consider navigation succeeded",
                        "default": "load"
                    },
                    "timeout": {"type": "integer", "description": "Navigation timeout in milliseconds", "default": 30000}
                },
                "required": ["url"]
            }
        )
        async def browser_navigate(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            page = session.page
            
            url = args["url"]
            wait_until = args.get("wait_until", "load")
            timeout = args.get("timeout", self._default_timeout)
            
            try:
                response = await page.goto(url, wait_until=wait_until, timeout=timeout)
                session.last_used = __import__('time').time()
                
                return {
                    "session_id": session.session_id,
                    "url": page.url,
                    "title": await page.title(),
                    "status": response.status if response else None,
                    "success": True
                }
            except Exception as e:
                logger.error(f"Navigation failed: {e}")
                return {
                    "session_id": session.session_id,
                    "error": str(e),
                    "success": False
                }

        @self.tool(
            "browser_click",
            "Click an element",
            {
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "CSS selector of element to click"},
                    "session_id": {"type": "string", "description": "Session ID"},
                    "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                    "count": {"type": "integer", "enum": [1, 2], "default": 1, "description": "Number of clicks (1 or 2 for double-click)"},
                    "timeout": {"type": "integer", "description": "Click timeout in milliseconds", "default": 30000},
                    "force": {"type": "boolean", "default": False, "description": "Force click bypassing actionability checks"}
                },
                "required": ["selector", "session_id"]
            }
        )
        async def browser_click(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            page = session.page
            
            selector = args["selector"]
            button = args.get("button", "left")
            count = args.get("count", 1)
            timeout = args.get("timeout", self._default_timeout)
            force = args.get("force", False)
            
            try:
                await page.click(selector, button=button, click_count=count, timeout=timeout, force=force)
                session.last_used = __import__('time').time()
                return {"success": True, "session_id": session.session_id}
            except Exception as e:
                logger.error(f"Click failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_type",
            "Type text into an element",
            {
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "CSS selector of element to type into"},
                    "text": {"type": "string", "description": "Text to type"},
                    "session_id": {"type": "string", "description": "Session ID"},
                    "delay": {"type": "integer", "description": "Delay between keystrokes in milliseconds", "default": 0},
                    "clear_first": {"type": "boolean", "default": True, "description": "Clear field before typing"},
                    "timeout": {"type": "integer", "description": "Type timeout in milliseconds", "default": 30000}
                },
                "required": ["selector", "text", "session_id"]
            }
        )
        async def browser_type(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            page = session.page
            
            selector = args["selector"]
            text = args["text"]
            delay = args.get("delay", 0)
            clear_first = args.get("clear_first", True)
            timeout = args.get("timeout", self._default_timeout)
            
            try:
                if clear_first:
                    await page.fill(selector, "", timeout=timeout)
                await page.type(selector, text, delay=delay, timeout=timeout)
                session.last_used = __import__('time').time()
                return {"success": True, "session_id": session.session_id}
            except Exception as e:
                logger.error(f"Type failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_screenshot",
            "Take a screenshot",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "path": {"type": "string", "description": "Optional file path to save screenshot"},
                    "full_page": {"type": "boolean", "default": False, "description": "Capture full page"},
                    "selector": {"type": "string", "description": "Optional CSS selector to screenshot specific element"},
                    "return_base64": {"type": "boolean", "default": True, "description": "Return base64 encoded PNG"}
                },
                "required": ["session_id"]
            }
        )
        async def browser_screenshot(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            page = session.page
            
            path = args.get("path")
            full_page = args.get("full_page", False)
            selector = args.get("selector")
            return_base64 = args.get("return_base64", True)
            
            try:
                if selector:
                    element = await page.wait_for_selector(selector)
                    screenshot_bytes = await element.screenshot()
                else:
                    screenshot_bytes = await page.screenshot(full_page=full_page)
                
                session.last_used = __import__('time').time()
                
                result = {"success": True, "session_id": session.session_id}
                
                if path:
                    full_path = Path(path)
                    full_path.parent.mkdir(parents=True, exist_ok=True)
                    full_path.write_bytes(screenshot_bytes)
                    result["path"] = str(full_path)
                else:
                    # Generate default path
                    import time
                    timestamp = int(time.time() * 1000)
                    default_path = self._screenshot_dir / f"screenshot_{session.session_id}_{timestamp}.png"
                    default_path.write_bytes(screenshot_bytes)
                    result["path"] = str(default_path)
                
                if return_base64:
                    result["base64"] = base64.b64encode(screenshot_bytes).decode('utf-8')
                
                return result
            except Exception as e:
                logger.error(f"Screenshot failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_evaluate",
            "Execute JavaScript in the browser context",
            {
                "type": "object",
                "properties": {
                    "script": {"type": "string", "description": "JavaScript code to execute"},
                    "session_id": {"type": "string", "description": "Session ID"},
                    "args": {"type": "array", "description": "Arguments to pass to the script", "default": []},
                    "timeout": {"type": "integer", "description": "Execution timeout in milliseconds", "default": 30000}
                },
                "required": ["script", "session_id"]
            }
        )
        async def browser_evaluate(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            page = session.page
            
            script = args["script"]
            js_args = args.get("args", [])
            timeout = args.get("timeout", self._default_timeout)
            
            try:
                result = await page.evaluate(script, *js_args, timeout=timeout)
                session.last_used = __import__('time').time()
                
                # Ensure result is JSON serializable
                def make_serializable(obj):
                    if obj is None or isinstance(obj, (str, int, float, bool)):
                        return obj
                    if isinstance(obj, (list, tuple)):
                        return [make_serializable(item) for item in obj]
                    if isinstance(obj, dict):
                        return {k: make_serializable(v) for k, v in obj.items()}
                    # For other objects, try to convert to string
                    return str(obj)
                
                return {
                    "success": True,
                    "result": make_serializable(result),
                    "session_id": session.session_id
                }
            except Exception as e:
                logger.error(f"Evaluate failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_pdf",
            "Generate PDF from page",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "path": {"type": "string", "description": "File path to save PDF"},
                    "format": {"type": "string", "enum": ["A4", "Letter", "Legal", "Tabloid", "A3", "A5"], "default": "A4"},
                    "margin": {
                        "type": "object",
                        "properties": {
                            "top": {"type": "string", "default": "20mm"},
                            "right": {"type": "string", "default": "20mm"},
                            "bottom": {"type": "string", "default": "20mm"},
                            "left": {"type": "string", "default": "20mm"}
                        },
                        "default": {"top": "20mm", "right": "20mm", "bottom": "20mm", "left": "20mm"}
                    },
                    "print_background": {"type": "boolean", "default": True},
                    "landscape": {"type": "boolean", "default": False},
                    "scale": {"type": "number", "default": 1.0}
                },
                "required": ["session_id", "path"]
            }
        )
        async def browser_pdf(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            page = session.page
            
            path = args["path"]
            format_ = args.get("format", "A4")
            margin = args.get("margin", {"top": "20mm", "right": "20mm", "bottom": "20mm", "left": "20mm"})
            print_background = args.get("print_background", True)
            landscape = args.get("landscape", False)
            scale = args.get("scale", 1.0)
            
            try:
                full_path = Path(path)
                full_path.parent.mkdir(parents=True, exist_ok=True)
                
                await page.pdf(
                    path=str(full_path),
                    format=format_,
                    margin=margin,
                    print_background=print_background,
                    landscape=landscape,
                    scale=scale
                )
                
                session.last_used = __import__('time').time()
                return {
                    "success": True,
                    "path": str(full_path),
                    "session_id": session.session_id
                }
            except Exception as e:
                logger.error(f"PDF generation failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_wait",
            "Wait for element or state",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "selector": {"type": "string", "description": "CSS selector to wait for"},
                    "state": {
                        "type": "string",
                        "enum": ["attached", "detached", "visible", "hidden"],
                        "default": "visible",
                        "description": "State to wait for"
                    },
                    "timeout": {"type": "integer", "description": "Wait timeout in milliseconds", "default": 30000}
                },
                "required": ["session_id"]
            }
        )
        async def browser_wait(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            page = session.page
            
            selector = args.get("selector")
            state = args.get("state", "visible")
            timeout = args.get("timeout", self._default_timeout)
            
            try:
                if selector:
                    await page.wait_for_selector(selector, state=state, timeout=timeout)
                else:
                    # Wait for network idle if no selector
                    await page.wait_for_load_state("networkidle", timeout=timeout)
                
                session.last_used = __import__('time').time()
                return {"success": True, "session_id": session.session_id}
            except Exception as e:
                logger.error(f"Wait failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_get_content",
            "Get page content (HTML or text)",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "selector": {"type": "string", "description": "Optional CSS selector to get content of specific element"},
                    "type": {"type": "string", "enum": ["html", "text", "inner_html", "outer_html"], "default": "html"}
                },
                "required": ["session_id"]
            }
        )
        async def browser_get_content(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            page = session.page
            
            selector = args.get("selector")
            content_type = args.get("type", "html")
            
            try:
                if selector:
                    element = await page.wait_for_selector(selector)
                    if content_type == "html":
                        content = await element.inner_html()
                    elif content_type == "outer_html":
                        content = await element.evaluate("el => el.outerHTML")
                    elif content_type == "text":
                        content = await element.inner_text()
                    else:
                        content = await element.inner_html()
                else:
                    if content_type == "html":
                        content = await page.content()
                    elif content_type == "text":
                        content = await page.inner_text("body")
                    else:
                        content = await page.content()
                
                session.last_used = __import__('time').time()
                return {
                    "success": True,
                    "content": content,
                    "session_id": session.session_id
                }
            except Exception as e:
                logger.error(f"Get content failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        # Additional utility tools
        @self.tool(
            "browser_new_session",
            "Create a new browser session",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Optional custom session ID"}
                }
            }
        )
        async def browser_new_session(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            return {
                "success": True,
                "session_id": session.session_id,
                "url": session.page.url
            }

        @self.tool(
            "browser_close_session",
            "Close a browser session",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID to close"}
                },
                "required": ["session_id"]
            }
        )
        async def browser_close_session(args: Dict[str, Any]) -> Dict[str, Any]:
            session_id = args["session_id"]
            await self._close_session(session_id)
            return {"success": True, "session_id": session_id}

        @self.tool(
            "browser_list_sessions",
            "List all active browser sessions",
            {
                "type": "object",
                "properties": {}
            }
        )
        async def browser_list_sessions(args: Dict[str, Any]) -> Dict[str, Any]:
            import time
            now = time.time()
            
            # Use session manager if available
            if self._session_manager:
                sessions_info = await self._session_manager.list_sessions()
                return {"success": True, "sessions": sessions_info}
            
            sessions_info = []
            for sid, session in self._sessions.items():
                sessions_info.append({
                    "session_id": sid,
                    "url": session.page.url,
                    "title": await session.page.title() if not session.page.is_closed() else "closed",
                    "created_at": session.created_at,
                    "last_used": session.last_used,
                    "age_seconds": now - session.created_at,
                    "idle_seconds": now - session.last_used
                })
            return {"success": True, "sessions": sessions_info}

        # ==================== Visual Tools ====================
        
        @self.tool(
            "browser_find_elements",
            "Find elements with visual metadata (bounding box, visibility, interactivity)",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "selector": {"type": "string", "description": "CSS selector", "default": "*"},
                    "filter_visible": {"type": "boolean", "default": True, "description": "Only return visible elements"},
                    "filter_interactive": {"type": "boolean", "default": False, "description": "Only return interactive elements"},
                    "max_elements": {"type": "integer", "default": 100, "description": "Maximum elements to return"}
                },
                "required": ["session_id"]
            }
        )
        async def browser_find_elements(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            
            if not self._visual_agent_bridge:
                return {"success": False, "error": "Visual agent bridge not initialized. Enable PLAYWRIGHT_VISUAL_DEBUGGER=true"}
            
            selector = args.get("selector", "*")
            filter_visible = args.get("filter_visible", True)
            filter_interactive = args.get("filter_interactive", False)
            max_elements = args.get("max_elements", 100)
            
            try:
                elements = await self._visual_agent_bridge.find_elements(
                    session.session_id,
                    selector=selector,
                    filter_visible=filter_visible,
                    filter_interactive=filter_interactive,
                    max_elements=max_elements
                )
                return {
                    "success": True,
                    "session_id": session.session_id,
                    "elements": elements,
                    "count": len(elements)
                }
            except Exception as e:
                logger.error(f"Find elements failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_describe_page",
            "Get comprehensive visual description of page including interactive elements",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "detail_level": {"type": "string", "enum": ["low", "medium", "high"], "default": "medium", "description": "Level of detail for page structure"}
                },
                "required": ["session_id"]
            }
        )
        async def browser_describe_page(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            
            if not self._visual_agent_bridge:
                return {"success": False, "error": "Visual agent bridge not initialized. Enable PLAYWRIGHT_VISUAL_DEBUGGER=true"}
            
            detail_level = args.get("detail_level", "medium")
            
            try:
                description = await self._visual_agent_bridge.describe_page(session.session_id, detail_level)
                return {
                    "success": True,
                    "session_id": session.session_id,
                    **description
                }
            except Exception as e:
                logger.error(f"Describe page failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_assert_visual",
            "Run visual assertions on page elements",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "assertions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "Assertion name"},
                                "selector": {"type": "string", "description": "CSS selector"},
                                "assertion_type": {
                                    "type": "string",
                                    "enum": ["visible", "hidden", "text_equals", "text_contains", "attribute_equals", "count", "screenshot_match"],
                                    "description": "Type of assertion"
                                },
                                "expected": {"description": "Expected value"},
                                "tolerance": {"type": "number", "default": 0.1, "description": "Tolerance for screenshot matching"},
                                "description": {"type": "string", "default": "", "description": "Assertion description"}
                            },
                            "required": ["name", "selector", "assertion_type", "expected"]
                        }
                    }
                },
                "required": ["session_id", "assertions"]
            }
        )
        async def browser_assert_visual(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            
            if not self._visual_agent_bridge:
                return {"success": False, "error": "Visual agent bridge not initialized. Enable PLAYWRIGHT_VISUAL_DEBUGGER=true"}
            
            assertions_data = args.get("assertions", [])
            assertions = []
            for a in assertions_data:
                assertions.append(VisualAssertion(
                    name=a["name"],
                    selector=a["selector"],
                    assertion_type=a["assertion_type"],
                    expected=a["expected"],
                    tolerance=a.get("tolerance", 0.1),
                    description=a.get("description", "")
                ))
            
            try:
                results = await self._visual_agent_bridge.assert_visual(session.session_id, assertions)
                all_passed = all(r.get("success", False) for r in results)
                return {
                    "success": all_passed,
                    "session_id": session.session_id,
                    "results": results,
                    "passed": sum(1 for r in results if r.get("success")),
                    "failed": sum(1 for r in results if not r.get("success"))
                }
            except Exception as e:
                logger.error(f"Visual assertion failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_record_start",
            "Start recording interactions for visual report",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "name": {"type": "string", "description": "Report name"}
                },
                "required": ["session_id", "name"]
            }
        )
        async def browser_record_start(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            
            if not self._visual_agent_bridge:
                return {"success": False, "error": "Visual agent bridge not initialized. Enable PLAYWRIGHT_VISUAL_DEBUGGER=true"}
            
            name = args.get("name", "visual_report")
            
            # Start recording context
            self._visual_agent_bridge._current_report = None  # Will be set by context manager
            # Note: Actual recording is done via context manager in visual_agent_bridge
            # This tool just marks the session for recording
            
            return {
                "success": True,
                "session_id": session.session_id,
                "report_name": name,
                "message": "Recording started. Use browser_click, browser_type, browser_wait, browser_navigate to record steps. Call browser_record_stop to finish."
            }

        @self.tool(
            "browser_record_stop",
            "Stop recording and generate visual report",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "format": {"type": "string", "enum": ["json", "html"], "default": "json", "description": "Report format"},
                    "output_path": {"type": "string", "description": "Optional output file path"}
                },
                "required": ["session_id"]
            }
        )
        async def browser_record_stop(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            
            if not self._visual_agent_bridge:
                return {"success": False, "error": "Visual agent bridge not initialized. Enable PLAYWRIGHT_VISUAL_DEBUGGER=true"}
            
            format_ = args.get("format", "json")
            output_path = args.get("output_path")
            
            # Get current report (if any)
            # In practice, the report is managed by the context manager
            # This is a simplified version
            
            return {
                "success": True,
                "session_id": session.session_id,
                "message": "Recording stopped. Report generation requires context manager usage."
            }

        @self.tool(
            "browser_annotate_screenshot",
            "Capture screenshot with visual annotations (boxes, points, text, arrows)",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "full_page": {"type": "boolean", "default": False, "description": "Capture full page"},
                    "selector": {"type": "string", "description": "Optional selector to capture specific element"},
                    "annotations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string", "enum": ["box", "point", "text", "arrow", "highlight", "mask"], "description": "Annotation type"},
                                "selector": {"type": "string", "description": "CSS selector for box/point annotations"},
                                "x": {"type": "number", "description": "X coordinate for point/text/arrow"},
                                "y": {"type": "number", "description": "Y coordinate for point/text/arrow"},
                                "width": {"type": "number", "description": "Width for box/highlight"},
                                "height": {"type": "number", "description": "Height for box/highlight"},
                                "color": {"type": "string", "default": "#ff0000", "description": "Annotation color"},
                                "label": {"type": "string", "default": "", "description": "Text label"},
                                "font_size": {"type": "integer", "default": 12, "description": "Font size for text"}
                            },
                            "required": ["type"]
                        }
                    }
                },
                "required": ["session_id"]
            }
        )
        async def browser_annotate_screenshot(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            
            if not self._visual_agent_bridge:
                return {"success": False, "error": "Visual agent bridge not initialized. Enable PLAYWRIGHT_VISUAL_DEBUGGER=true"}
            
            full_page = args.get("full_page", False)
            selector = args.get("selector")
            annotations_data = args.get("annotations", [])
            
            # Convert annotations
            annotations = []
            for a in annotations_data:
                annotations.append(VisualAnnotation(
                    type=AnnotationType(a["type"]),
                    selector=a.get("selector", ""),
                    x=a.get("x", 0),
                    y=a.get("y", 0),
                    width=a.get("width", 0),
                    height=a.get("height", 0),
                    color=a.get("color", "#ff0000"),
                    label=a.get("label", ""),
                    font_size=a.get("font_size", 12)
                ))
            
            try:
                # Capture base screenshot
                screenshot = await self._visual_agent_bridge.capture_screenshot(
                    session.session_id,
                    full_page=full_page,
                    selector=selector
                )
                
                if not screenshot:
                    return {"success": False, "error": "Failed to capture screenshot", "session_id": session.session_id}
                
                # Apply annotations
                if annotations:
                    annotated = await self._visual_agent_bridge.annotate_screenshot(screenshot, annotations)
                else:
                    annotated = screenshot
                
                return {
                    "success": True,
                    "session_id": session.session_id,
                    "screenshot": annotated,
                    "annotations_applied": len(annotations)
                }
            except Exception as e:
                logger.error(f"Annotate screenshot failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_highlight_element",
            "Highlight element in live view (requires visual debugger)",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "selector": {"type": "string", "description": "CSS selector of element to highlight"},
                    "color": {"type": "string", "default": "#ff0000", "description": "Highlight color"}
                },
                "required": ["session_id", "selector"]
            }
        )
        async def browser_highlight_element(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            
            if not self._visual_agent_bridge:
                return {"success": False, "error": "Visual agent bridge not initialized. Enable PLAYWRIGHT_VISUAL_DEBUGGER=true"}
            
            selector = args["selector"]
            color = args.get("color", "#ff0000")
            
            try:
                result = await self._visual_agent_bridge.highlight_element(session.session_id, selector, color)
                return {"success": result, "session_id": session.session_id, "selector": selector}
            except Exception as e:
                logger.error(f"Highlight element failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_live_view_start",
            "Start live screenshot streaming for visual debugging",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"},
                    "fps": {"type": "integer", "default": 5, "description": "Frames per second (max 10)"}
                },
                "required": ["session_id"]
            }
        )
        async def browser_live_view_start(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            
            if not self._visual_agent_bridge:
                return {"success": False, "error": "Visual agent bridge not initialized. Enable PLAYWRIGHT_VISUAL_DEBUGGER=true"}
            
            fps = args.get("fps", 5)
            
            try:
                result = await self._visual_agent_bridge.start_live_view(session.session_id, fps)
                return {
                    "success": result,
                    "session_id": session.session_id,
                    "fps": fps,
                    "message": f"Live view started at {fps} FPS. Connect to WebSocket at ws://{self._visual_debugger_host}:{self._visual_debugger_port}/ws"
                }
            except Exception as e:
                logger.error(f"Live view start failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

        @self.tool(
            "browser_live_view_stop",
            "Stop live screenshot streaming",
            {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Session ID"}
                },
                "required": ["session_id"]
            }
        )
        async def browser_live_view_stop(args: Dict[str, Any]) -> Dict[str, Any]:
            session = await self._get_or_create_session(args.get("session_id"))
            
            if not self._visual_agent_bridge:
                return {"success": False, "error": "Visual agent bridge not initialized. Enable PLAYWRIGHT_VISUAL_DEBUGGER=true"}
            
            try:
                result = await self._visual_agent_bridge.stop_live_view(session.session_id)
                return {"success": result, "session_id": session.session_id, "message": "Live view stopped"}
            except Exception as e:
                logger.error(f"Live view stop failed: {e}")
                return {"success": False, "error": str(e), "session_id": session.session_id}

    async def register_resources(self):
        """Register resources."""
        @self.resource("playwright://sessions", "sessions", "Active browser sessions", "application/json")
        async def sessions_resource(args):
            import time
            now = time.time()
            sessions_info = []
            for sid, session in self._sessions.items():
                sessions_info.append({
                    "session_id": sid,
                    "url": session.page.url,
                    "created_at": session.created_at,
                    "last_used": session.last_used
                })
            return json.dumps({"sessions": sessions_info}, indent=2)

    async def shutdown(self):
        """Graceful shutdown - close all sessions, visual debugger, and browser."""
        logger.info("Shutting down Playwright MCP server...")
        
        # Shutdown visual debugger
        if self._visual_debugger:
            try:
                await self._visual_debugger.shutdown()
            except Exception as e:
                logger.warning(f"Error shutting down visual debugger: {e}")
        
        # Shutdown session manager (handles all sessions)
        if self._session_manager:
            try:
                await self._session_manager.shutdown()
            except Exception as e:
                logger.warning(f"Error shutting down session manager: {e}")
        
        # Close legacy sessions if any
        if hasattr(self, '_sessions') and self._sessions:
            for session_id in list(self._sessions.keys()):
                await self._close_session(session_id)
        
        # Close browser
        if self._browser:
            try:
                await self._browser.close()
            except Exception as e:
                logger.warning(f"Error closing browser: {e}")
        
        # Stop playwright
        if self._playwright:
            try:
                await self._playwright.stop()
            except Exception as e:
                logger.warning(f"Error stopping playwright: {e}")
        
        await super().shutdown()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Playwright MCP Server")
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--headful", action="store_false", dest="headless")
    args = parser.parse_args()
    
    # Set headless mode via env var
    os.environ["PLAYWRIGHT_HEADLESS"] = "true" if args.headless else "false"
    
    config = {
        "screenshot_dir": "/tmp/playwright_screenshots",
        "pdf_dir": "/tmp/playwright_pdfs"
    }
    
    server = PlaywrightMCPServer(
        name="playwright-mcp",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port,
        config=config
    )
    
    asyncio.run(run_server(server))