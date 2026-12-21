#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visual Debugger for Playwright MCP - WebSocket Live View Server.

Provides real-time browser visualization via WebSocket:
- Live screenshot streaming
- DOM tree inspection
- Console log streaming
- Network request monitoring
- Element highlighting and selection
- Session state synchronization
"""

import asyncio
import json
import base64
import time
import uuid
import logging
from typing import Dict, Any, Optional, List, Set, Callable
from dataclasses import dataclass, field, asdict
from pathlib import Path
from contextlib import asynccontextmanager

try:
    from aiohttp import web, WSMsgType
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    web = None
    WSMsgType = None

logger = logging.getLogger("mcp-server.playwright.visual_debugger")


@dataclass
class DebuggerClient:
    """Connected debugger client."""
    client_id: str
    websocket: Any
    session_id: Optional[str] = None
    subscriptions: Set[str] = field(default_factory=set)  # Event types to receive
    connected_at: float = field(default_factory=time.time)
    last_ping: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VisualEvent:
    """Visual debugger event."""
    event_type: str
    session_id: str
    data: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    client_id: Optional[str] = None  # Originating client (for echo prevention)


class VisualDebugger:
    """
    WebSocket-based visual debugger for browser sessions.
    
    Features:
    - Live screenshot streaming (configurable FPS)
    - DOM tree with real-time updates
    - Console log forwarding
    - Network request/response monitoring
    - Element inspection and highlighting
    - JavaScript execution with visual feedback
    - Session state synchronization
    - Multi-client support with session isolation
    """
    
    # Event types
    EVENT_TYPES = {
        "screenshot": "Screenshot update",
        "dom_tree": "DOM tree update",
        "dom_mutation": "DOM mutation",
        "console": "Console message",
        "network_request": "Network request",
        "network_response": "Network response",
        "page_load": "Page load event",
        "page_error": "Page error",
        "element_hover": "Element hover",
        "element_click": "Element click",
        "selection_change": "Element selection change",
        "session_state": "Session state change",
        "viewport_change": "Viewport change",
        "custom": "Custom event",
    }
    
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8021,
        session_manager=None,
        max_fps: int = 10,
        screenshot_quality: int = 80,
        max_screenshot_size: tuple = (1920, 1080),
        enable_dom_tracking: bool = True,
        enable_console_tracking: bool = True,
        enable_network_tracking: bool = True,
        ping_interval: int = 30,
        client_timeout: int = 120
    ):
        self.host = host
        self.port = port
        self.session_manager = session_manager
        self.max_fps = max_fps
        self.screenshot_quality = screenshot_quality
        self.max_screenshot_size = max_screenshot_size
        self.enable_dom_tracking = enable_dom_tracking
        self.enable_console_tracking = enable_console_tracking
        self.enable_network_tracking = enable_network_tracking
        self.ping_interval = ping_interval
        self.client_timeout = client_timeout
        
        self._clients: Dict[str, DebuggerClient] = {}
        self._session_subscriptions: Dict[str, Set[str]] = {}  # session_id -> client_ids
        self._running = False
        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None
        self._screenshot_tasks: Dict[str, asyncio.Task] = {}
        self._dom_observers: Dict[str, Any] = {}
        self._event_queue: asyncio.Queue = asyncio.Queue()
        self._broadcast_task: Optional[asyncio.Task] = None
        self._cleanup_task: Optional[asyncio.Task] = None
        self._page_listeners: Dict[str, List[Callable]] = {}
        
        # Statistics
        self._stats = {
            "total_connections": 0,
            "active_connections": 0,
            "events_broadcast": 0,
            "screenshots_sent": 0,
            "bytes_sent": 0
        }
    
    async def initialize(self):
        """Initialize the visual debugger server."""
        if not AIOHTTP_AVAILABLE:
            raise RuntimeError("aiohttp required for visual debugger: pip install aiohttp")
        
        self._app = web.Application()
        self._setup_routes()
        
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        
        self._running = True
        self._broadcast_task = asyncio.create_task(self._broadcast_loop())
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        
        logger.info(f"Visual Debugger started on http://{self.host}:{self.port}")
    
    async def shutdown(self):
        """Graceful shutdown."""
        self._running = False
        
        # Stop screenshot tasks
        for task in self._screenshot_tasks.values():
            task.cancel()
        for task in self._screenshot_tasks.values():
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._screenshot_tasks.clear()
        
        # Stop background tasks
        if self._broadcast_task:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except asyncio.CancelledError:
                pass
        
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        
        # Close all WebSocket connections
        for client in list(self._clients.values()):
            try:
                await client.websocket.close()
            except Exception:
                pass
        self._clients.clear()
        
        # Stop server
        if self._site:
            await self._site.stop()
        if self._runner:
            await self._runner.cleanup()
        
        logger.info("Visual Debugger shutdown complete")
    
    def _setup_routes(self):
        """Setup HTTP/WebSocket routes."""
        self._app.router.add_get('/ws', self._handle_websocket)
        self._app.router.add_get('/health', self._handle_health)
        self._app.router.add_get('/stats', self._handle_stats)
        self._app.router.add_get('/sessions', self._handle_sessions)
        self._app.router.add_get('/sessions/{session_id}', self._handle_session_info)
        self._app.router.add_post('/sessions/{session_id}/screenshot', self._handle_manual_screenshot)
        self._app.router.add_post('/sessions/{session_id}/highlight', self._handle_highlight_element)
        self._app.router.add_post('/sessions/{session_id}/evaluate', self._handle_evaluate)
    
    # ==================== WebSocket Handler ====================
    
    async def _handle_websocket(self, request):
        """Handle WebSocket connection."""
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        client_id = str(uuid.uuid4())[:8]
        client = DebuggerClient(
            client_id=client_id,
            websocket=ws
        )
        self._clients[client_id] = client
        self._stats["total_connections"] += 1
        self._stats["active_connections"] += 1
        
        logger.info(f"Debugger client connected: {client_id}")
        
        try:
            # Send welcome message
            await self._send_to_client(client, {
                "type": "welcome",
                "client_id": client_id,
                "server_version": "1.0.0",
                "event_types": self.EVENT_TYPES,
                "max_fps": self.max_fps
            })
            
            # Handle messages
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    await self._handle_client_message(client, msg.data)
                elif msg.type == WSMsgType.BINARY:
                    # Handle binary data if needed
                    pass
                elif msg.type == WSMsgType.ERROR:
                    logger.warning(f"WebSocket error: {ws.exception()}")
                    break
                elif msg.type == WSMsgType.CLOSE:
                    break
        except Exception as e:
            logger.error(f"WebSocket error for client {client_id}: {e}")
        finally:
            await self._disconnect_client(client_id)
        
        return ws
    
    async def _handle_client_message(self, client: DebuggerClient, data: str):
        """Handle message from debugger client."""
        try:
            message = json.loads(data)
            msg_type = message.get("type")
            payload = message.get("payload", {})
            
            if msg_type == "subscribe":
                await self._handle_subscribe(client, payload)
            elif msg_type == "unsubscribe":
                await self._handle_unsubscribe(client, payload)
            elif msg_type == "attach_session":
                await self._handle_attach_session(client, payload)
            elif msg_type == "detach_session":
                await self._handle_detach_session(client, payload)
            elif msg_type == "request_screenshot":
                await self._handle_request_screenshot(client, payload)
            elif msg_type == "request_dom":
                await self._handle_request_dom(client, payload)
            elif msg_type == "highlight_element":
                await self._handle_highlight_element_ws(client, payload)
            elif msg_type == "evaluate":
                await self._handle_evaluate_ws(client, payload)
            elif msg_type == "ping":
                client.last_ping = time.time()
                await self._send_to_client(client, {"type": "pong", "timestamp": time.time()})
            elif msg_type == "get_stats":
                await self._send_to_client(client, {"type": "stats", "data": self._stats})
            else:
                await self._send_to_client(client, {
                    "type": "error",
                    "message": f"Unknown message type: {msg_type}"
                })
        except json.JSONDecodeError:
            await self._send_to_client(client, {"type": "error", "message": "Invalid JSON"})
        except Exception as e:
            logger.error(f"Error handling client message: {e}")
            await self._send_to_client(client, {"type": "error", "message": str(e)})
    
    async def _handle_subscribe(self, client: DebuggerClient, payload: Dict):
        """Handle event subscription."""
        event_types = payload.get("events", [])
        for event_type in event_types:
            if event_type in self.EVENT_TYPES or event_type == "*":
                client.subscriptions.add(event_type)
        
        await self._send_to_client(client, {
            "type": "subscribed",
            "events": list(client.subscriptions)
        })
    
    async def _handle_unsubscribe(self, client: DebuggerClient, payload: Dict):
        """Handle event unsubscription."""
        event_types = payload.get("events", [])
        for event_type in event_types:
            client.subscriptions.discard(event_type)
        
        await self._send_to_client(client, {
            "type": "unsubscribed",
            "events": list(client.subscriptions)
        })
    
    async def _handle_attach_session(self, client: DebuggerClient, payload: Dict):
        """Attach to a browser session for live updates."""
        session_id = payload.get("session_id")
        if not session_id:
            await self._send_to_client(client, {"type": "error", "message": "session_id required"})
            return
        
        # Verify session exists
        if self.session_manager:
            session = await self.session_manager.get_session(session_id)
            if not session:
                await self._send_to_client(client, {"type": "error", "message": f"Session {session_id} not found"})
                return
        
        # Detach from previous session
        if client.session_id:
            await self._detach_from_session(client)
        
        client.session_id = session_id
        if session_id not in self._session_subscriptions:
            self._session_subscriptions[session_id] = set()
        self._session_subscriptions[session_id].add(client.client_id)
        
        # Start screenshot streaming if requested
        if payload.get("stream_screenshots", False):
            await self._start_screenshot_stream(session_id, payload.get("fps", self.max_fps))
        
        # Setup page listeners for this session
        await self._setup_page_listeners(session_id)
        
        # Send current session state
        await self._send_session_state(client, session_id)
        
        await self._send_to_client(client, {
            "type": "attached",
            "session_id": session_id,
            "streaming_screenshots": payload.get("stream_screenshots", False)
        })
        
        logger.info(f"Client {client.client_id} attached to session {session_id}")
    
    async def _handle_detach_session(self, client: DebuggerClient, payload: Dict):
        """Detach from current session."""
        await self._detach_from_session(client)
        await self._send_to_client(client, {"type": "detached"})
    
    async def _detach_from_session(self, client: DebuggerClient):
        """Detach client from session."""
        if client.session_id:
            session_id = client.session_id
            if session_id in self._session_subscriptions:
                self._session_subscriptions[session_id].discard(client.client_id)
                if not self._session_subscriptions[session_id]:
                    # Stop screenshot stream if no more subscribers
                    await self._stop_screenshot_stream(session_id)
                    # Cleanup page listeners
                    await self._cleanup_page_listeners(session_id)
                    del self._session_subscriptions[session_id]
            client.session_id = None
    
    async def _handle_request_screenshot(self, client: DebuggerClient, payload: Dict):
        """Handle manual screenshot request."""
        session_id = payload.get("session_id") or client.session_id
        if not session_id:
            await self._send_to_client(client, {"type": "error", "message": "No session attached"})
            return
        
        screenshot = await self._capture_screenshot(session_id, payload)
        if screenshot:
            await self._send_to_client(client, {
                "type": "screenshot",
                "session_id": session_id,
                "data": screenshot,
                "timestamp": time.time()
            })
    
    async def _handle_request_dom(self, client: DebuggerClient, payload: Dict):
        """Handle DOM tree request."""
        session_id = payload.get("session_id") or client.session_id
        if not session_id:
            await self._send_to_client(client, {"type": "error", "message": "No session attached"})
            return
        
        dom_tree = await self._capture_dom_tree(session_id, payload.get("selector"))
        if dom_tree:
            await self._send_to_client(client, {
                "type": "dom_tree",
                "session_id": session_id,
                "data": dom_tree,
                "timestamp": time.time()
            })
    
    async def _handle_highlight_element_ws(self, client: DebuggerClient, payload: Dict):
        """Handle element highlight via WebSocket."""
        session_id = payload.get("session_id") or client.session_id
        selector = payload.get("selector")
        if not session_id or not selector:
            await self._send_to_client(client, {"type": "error", "message": "session_id and selector required"})
            return
        
        result = await self._highlight_element(session_id, selector, payload.get("color", "#ff0000"))
        await self._send_to_client(client, {
            "type": "highlight_result",
            "session_id": session_id,
            "selector": selector,
            "success": result
        })
    
    async def _handle_evaluate_ws(self, client: DebuggerClient, payload: Dict):
        """Handle JavaScript evaluation via WebSocket."""
        session_id = payload.get("session_id") or client.session_id
        script = payload.get("script")
        args = payload.get("args", [])
        if not session_id or not script:
            await self._send_to_client(client, {"type": "error", "message": "session_id and script required"})
            return
        
        result = await self._evaluate_script(session_id, script, args)
        await self._send_to_client(client, {
            "type": "evaluate_result",
            "session_id": session_id,
            "result": result,
            "timestamp": time.time()
        })
    
    async def _disconnect_client(self, client_id: str):
        """Handle client disconnection."""
        client = self._clients.pop(client_id, None)
        if client:
            await self._detach_from_session(client)
            self._stats["active_connections"] -= 1
            logger.info(f"Debugger client disconnected: {client_id}")
    
    # ==================== Screenshot Streaming ====================
    
    async def _start_screenshot_stream(self, session_id: str, fps: int = 10):
        """Start screenshot streaming for a session."""
        if session_id in self._screenshot_tasks:
            return  # Already streaming
        
        interval = 1.0 / max(1, min(fps, self.max_fps))
        
        async def screenshot_loop():
            while session_id in self._screenshot_tasks:
                try:
                    screenshot = await self._capture_screenshot(session_id)
                    if screenshot:
                        await self._broadcast_to_session(session_id, {
                            "type": "screenshot",
                            "session_id": session_id,
                            "data": screenshot,
                            "timestamp": time.time()
                        })
                        self._stats["screenshots_sent"] += 1
                except Exception as e:
                    logger.debug(f"Screenshot capture error for {session_id}: {e}")
                await asyncio.sleep(interval)
        
        self._screenshot_tasks[session_id] = asyncio.create_task(screenshot_loop())
        logger.debug(f"Started screenshot stream for session {session_id} at {fps} FPS")
    
    async def _stop_screenshot_stream(self, session_id: str):
        """Stop screenshot streaming for a session."""
        task = self._screenshot_tasks.pop(session_id, None)
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            logger.debug(f"Stopped screenshot stream for session {session_id}")
    
    async def _capture_screenshot(self, session_id: str, options: Dict = None) -> Optional[str]:
        """Capture screenshot as base64."""
        if not self.session_manager:
            return None
        
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return None
        
        options = options or {}
        full_page = options.get("full_page", False)
        selector = options.get("selector")
        
        try:
            if selector:
                element = await session.page.wait_for_selector(selector, timeout=5000)
                screenshot_bytes = await element.screenshot()
            else:
                screenshot_bytes = await session.page.screenshot(
                    full_page=full_page,
                    type="jpeg",
                    quality=self.screenshot_quality
                )
            
            # Update session manager's last screenshot
            await self.session_manager.update_screenshot(session_id, screenshot_bytes)
            
            return base64.b64encode(screenshot_bytes).decode('utf-8')
        except Exception as e:
            logger.debug(f"Screenshot capture failed: {e}")
            return None
    
    # ==================== DOM Capture ====================
    
    async def _capture_dom_tree(self, session_id: str, selector: str = None) -> Optional[Dict]:
        """Capture DOM tree as JSON."""
        if not self.session_manager:
            return None
        
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return None
        
        try:
            script = """
            (selector) => {
                const root = selector ? document.querySelector(selector) : document.documentElement;
                if (!root) return null;
                
                function serializeNode(node, depth = 0) {
                    if (depth > 50) return null; // Prevent infinite recursion
                    
                    const result = {
                        tagName: node.tagName?.toLowerCase() || node.nodeName,
                        nodeType: node.nodeType,
                        nodeValue: node.nodeType === 3 ? node.textContent?.substring(0, 200) : undefined,
                        attributes: {},
                        children: [],
                        xpath: '',
                        selector: '',
                        boundingBox: null,
                        computedStyle: {}
                    };
                    
                    // Attributes
                    if (node.attributes) {
                        for (const attr of node.attributes) {
                            result.attributes[attr.name] = attr.value;
                        }
                    }
                    
                    // Bounding box for elements
                    if (node.nodeType === 1 && node.getBoundingClientRect) {
                        const rect = node.getBoundingClientRect();
                        result.boundingBox = {
                            x: rect.x,
                            y: rect.y,
                            width: rect.width,
                            height: rect.height,
                            top: rect.top,
                            left: rect.left,
                            bottom: rect.bottom,
                            right: rect.right
                        };
                    }
                    
                    // Computed style (limited)
                    if (node.nodeType === 1 && window.getComputedStyle) {
                        const style = window.getComputedStyle(node);
                        result.computedStyle = {
                            display: style.display,
                            visibility: style.visibility,
                            opacity: style.opacity,
                            position: style.position,
                            zIndex: style.zIndex,
                            backgroundColor: style.backgroundColor,
                            color: style.color,
                            fontSize: style.fontSize
                        };
                    }
                    
                    // Children
                    for (const child of node.childNodes) {
                        const serialized = serializeNode(child, depth + 1);
                        if (serialized) {
                            result.children.push(serialized);
                        }
                    }
                    
                    return result;
                }
                
                return serializeNode(root);
            }
            """
            result = await session.page.evaluate(script, selector)
            return result
        except Exception as e:
            logger.debug(f"DOM capture failed: {e}")
            return None
    
    # ==================== Page Listeners ====================
    
    async def _setup_page_listeners(self, session_id: str):
        """Setup page event listeners for a session."""
        if not self.session_manager:
            return
        
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return
        
        page = session.page
        listeners = []
        
        # Console messages
        if self.enable_console_tracking:
            def on_console(msg):
                asyncio.create_task(self._broadcast_to_session(session_id, {
                    "type": "console",
                    "session_id": session_id,
                    "data": {
                        "type": msg.type,
                        "text": msg.text,
                        "location": msg.location,
                        "args": [str(arg) for arg in msg.args]
                    },
                    "timestamp": time.time()
                }))
            page.on("console", on_console)
            listeners.append(("console", on_console))
        
        # Page errors
        def on_page_error(error):
            asyncio.create_task(self._broadcast_to_session(session_id, {
                "type": "page_error",
                "session_id": session_id,
                "data": {
                    "message": str(error),
                    "stack": getattr(error, 'stack', '')
                },
                "timestamp": time.time()
            }))
        page.on("pageerror", on_page_error)
        listeners.append(("pageerror", on_page_error))
        
        # Network requests
        if self.enable_network_tracking:
            def on_request(request):
                asyncio.create_task(self._broadcast_to_session(session_id, {
                    "type": "network_request",
                    "session_id": session_id,
                    "data": {
                        "url": request.url,
                        "method": request.method,
                        "headers": dict(request.headers),
                        "resourceType": request.resource_type
                    },
                    "timestamp": time.time()
                }))
            page.on("request", on_request)
            listeners.append(("request", on_request))
            
            def on_response(response):
                asyncio.create_task(self._broadcast_to_session(session_id, {
                    "type": "network_response",
                    "session_id": session_id,
                    "data": {
                        "url": response.url,
                        "status": response.status,
                        "statusText": response.status_text,
                        "headers": dict(response.headers),
                        "resourceType": response.request.resource_type
                    },
                    "timestamp": time.time()
                }))
            page.on("response", on_response)
            listeners.append(("response", on_response))
        
        # Load events
        def on_load():
            asyncio.create_task(self._broadcast_to_session(session_id, {
                "type": "page_load",
                "session_id": session_id,
                "data": {"url": page.url},
                "timestamp": time.time()
            }))
        page.on("load", on_load)
        listeners.append(("load", on_load))
        
        def on_domcontentloaded():
            asyncio.create_task(self._broadcast_to_session(session_id, {
                "type": "dom_content_loaded",
                "session_id": session_id,
                "data": {"url": page.url},
                "timestamp": time.time()
            }))
        page.on("domcontentloaded", on_domcontentloaded)
        listeners.append(("domcontentloaded", on_domcontentloaded))
        
        self._page_listeners[session_id] = listeners
    
    async def _cleanup_page_listeners(self, session_id: str):
        """Cleanup page event listeners."""
        if not self.session_manager:
            return
        
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page:
            return
        
        page = session.page
        listeners = self._page_listeners.pop(session_id, [])
        for event_name, handler in listeners:
            try:
                page.remove_listener(event_name, handler)
            except Exception:
                pass
    
    # ==================== Element Interaction ====================
    
    async def _highlight_element(self, session_id: str, selector: str, color: str = "#ff0000") -> bool:
        """Highlight an element in the browser."""
        if not self.session_manager:
            return False
        
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return False
        
        try:
            await session.page.evaluate(f"""
                (selector, color) => {{
                    const el = document.querySelector(selector);
                    if (!el) return false;
                    
                    // Remove existing highlights
                    document.querySelectorAll('[data-playwright-highlight]').forEach(e => {{
                        e.removeAttribute('data-playwright-highlight');
                        e.style.outline = '';
                        e.style.boxShadow = '';
                    }});
                    
                    // Add highlight
                    el.setAttribute('data-playwright-highlight', 'true');
                    el.style.outline = `3px solid ${color}`;
                    el.style.boxShadow = `0 0 0 4px ${color}40`;
                    el.scrollIntoView({{behavior: 'smooth', block: 'center'}});
                    return true;
                }}
            """, selector, color)
            return True
        except Exception as e:
            logger.debug(f"Highlight failed: {e}")
            return False
    
    async def _evaluate_script(self, session_id: str, script: str, args: List = None) -> Any:
        """Evaluate JavaScript in browser context."""
        if not self.session_manager:
            return {"error": "No session manager"}
        
        session = await self.session_manager.get_session(session_id)
        if not session or not session.page or session.page.is_closed():
            return {"error": "Session not found or closed"}
        
        try:
            result = await session.page.evaluate(script, *args) if args else await session.page.evaluate(script)
            return {"success": True, "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    # ==================== Broadcast ====================
    
    async def _broadcast_to_session(self, session_id: str, event: Dict):
        """Broadcast event to all clients subscribed to a session."""
        client_ids = self._session_subscriptions.get(session_id, set())
        if not client_ids:
            return
        
        event_data = json.dumps(event)
        self._stats["events_broadcast"] += 1
        self._stats["bytes_sent"] += len(event_data)
        
        for client_id in client_ids:
            client = self._clients.get(client_id)
            if client and client.websocket and not client.websocket.closed:
                # Check subscription
                if "*" in client.subscriptions or event["type"] in client.subscriptions:
                    try:
                        await client.websocket.send_str(event_data)
                    except Exception:
                        pass
    
    async def _broadcast_loop(self):
        """Background broadcast loop for queued events."""
        while self._running:
            try:
                event = await asyncio.wait_for(self._event_queue.get(), timeout=1.0)
                session_id = event.get("session_id")
                if session_id:
                    await self._broadcast_to_session(session_id, event)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Broadcast loop error: {e}")
    
    async def broadcast_event(self, event_type: str, session_id: str, data: Dict):
        """Queue event for broadcast."""
        event = VisualEvent(
            event_type=event_type,
            session_id=session_id,
            data=data
        )
        await self._event_queue.put(asdict(event))
    
    # ==================== Session State ====================
    
    async def _send_session_state(self, client: DebuggerClient, session_id: str):
        """Send current session state to client."""
        if not self.session_manager:
            return
        
        session = await self.session_manager.get_session(session_id)
        if not session:
            return
        
        state = {
            "session_id": session_id,
            "url": session.page.url if session.page and not session.page.is_closed() else "closed",
            "title": await session.page.title() if session.page and not session.page.is_closed() else "",
            "viewport": session.metadata.viewport,
            "is_active": session.metadata.is_active,
            "metadata": session.metadata.to_dict()
        }
        
        await self._send_to_client(client, {
            "type": "session_state",
            "data": state
        })
    
    # ==================== HTTP Handlers ====================
    
    async def _handle_health(self, request):
        """Health check endpoint."""
        return web.json_response({
            "status": "healthy" if self._running else "unhealthy",
            "server": "visual-debugger",
            "active_connections": self._stats["active_connections"],
            "sessions_tracked": len(self._session_subscriptions),
            "uptime_seconds": time.time() - getattr(self, '_start_time', time.time())
        })
    
    async def _handle_stats(self, request):
        """Statistics endpoint."""
        return web.json_response(self._stats)
    
    async def _handle_sessions(self, request):
        """List tracked sessions."""
        sessions = []
        for session_id, client_ids in self._session_subscriptions.items():
            info = {
                "session_id": session_id,
                "connected_clients": len(client_ids),
                "streaming_screenshots": session_id in self._screenshot_tasks
            }
            if self.session_manager:
                session = await self.session_manager.get_session(session_id)
                if session:
                    info["url"] = session.page.url if session.page and not session.page.is_closed() else "closed"
                    info["title"] = await session.page.title() if session.page and not session.page.is_closed() else ""
            sessions.append(info)
        
        return web.json_response({"sessions": sessions})
    
    async def _handle_session_info(self, request):
        """Get detailed session info."""
        session_id = request.match_info['session_id']
        if self.session_manager:
            info = await self.session_manager.get_session_info(session_id)
            if info:
                return web.json_response(info)
        return web.json_response({"error": "Session not found"}, status=404)
    
    async def _handle_manual_screenshot(self, request):
        """Take manual screenshot via HTTP."""
        session_id = request.match_info['session_id']
        data = await request.json() if request.content_type == 'application/json' else {}
        
        screenshot = await self._capture_screenshot(session_id, data)
        if screenshot:
            return web.json_response({
                "success": True,
                "session_id": session_id,
                "screenshot": screenshot,
                "timestamp": time.time()
            })
        return web.json_response({"success": False, "error": "Failed to capture screenshot"}, status=500)
    
    async def _handle_highlight_element(self, request):
        """Highlight element via HTTP."""
        session_id = request.match_info['session_id']
        data = await request.json()
        selector = data.get("selector")
        color = data.get("color", "#ff0000")
        
        if not selector:
            return web.json_response({"success": False, "error": "selector required"}, status=400)
        
        result = await self._highlight_element(session_id, selector, color)
        return web.json_response({"success": result, "session_id": session_id, "selector": selector})
    
    async def _handle_evaluate(self, request):
        """Evaluate script via HTTP."""
        session_id = request.match_info['session_id']
        data = await request.json()
        script = data.get("script")
        args = data.get("args", [])
        
        if not script:
            return web.json_response({"success": False, "error": "script required"}, status=400)
        
        result = await self._evaluate_script(session_id, script, args)
        return web.json_response(result)
    
    # ==================== Utility ====================
    
    async def _send_to_client(self, client: DebuggerClient, message: Dict):
        """Send message to client."""
        if client.websocket and not client.websocket.closed:
            try:
                await client.websocket.send_str(json.dumps(message))
            except Exception as e:
                logger.debug(f"Send to client failed: {e}")
    
    async def _cleanup_loop(self):
        """Cleanup stale clients."""
        while self._running:
            try:
                await asyncio.sleep(self.ping_interval)
                now = time.time()
                stale_clients = []
                
                for client_id, client in self._clients.items():
                    if now - client.last_ping > self.client_timeout:
                        stale_clients.append(client_id)
                
                for client_id in stale_clients:
                    client = self._clients.get(client_id)
                    if client:
                        try:
                            await client.websocket.close()
                        except Exception:
                            pass
                        await self._disconnect_client(client_id)
                        logger.info(f"Cleaned up stale client: {client_id}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Cleanup loop error: {e}")
    
    def get_stats(self) -> Dict:
        """Get debugger statistics."""
        return self._stats.copy()


# ==================== Integration Helper ====================

class VisualDebuggerIntegration:
    """Helper to integrate visual debugger with PlaywrightMCPServer."""
    
    def __init__(self, playwright_server, debugger: VisualDebugger):
        self.server = playwright_server
        self.debugger = debugger
        self._original_get_session = playwright_server._get_or_create_session
    
    async def setup(self):
        """Setup integration."""
        # Wrap session creation to notify debugger
        original_create = self.server._get_or_create_session
        
        async def wrapped_get_session(session_id=None):
            session = await original_create(session_id)
            # Notify debugger of new session
            await self.debugger.broadcast_event("session_created", session.session_id, {
                "session_id": session.session_id,
                "url": session.page.url
            })
            return session
        
        self.server._get_or_create_session = wrapped_get_session
        
        # Wrap session close
        original_close = self.server._close_session
        
        async def wrapped_close(session_id):
            await original_close(session_id)
            await self.debugger.broadcast_event("session_closed", session_id, {
                "session_id": session_id
            })
        
        self.server._close_session = wrapped_close
        
        logger.info("Visual debugger integration enabled")


async def create_visual_debugger(
    session_manager,
    host: str = "127.0.0.1",
    port: int = 8021,
    **kwargs
) -> VisualDebugger:
    """Factory function to create and initialize visual debugger."""
    debugger = VisualDebugger(
        host=host,
        port=port,
        session_manager=session_manager,
        **kwargs
    )
    await debugger.initialize()
    return debugger