"""
P17-T2: Chrome DevTools Protocol (CDP) Client

Provides high-level API for CDP operations:
- Runtime.evaluate for JavaScript execution
- Network.request interception and modification
- DOM mutation observation
- Console message capture
"""

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union, Awaitable
from playwright.async_api import BrowserContext, Page, CDPSession


@dataclass
class CDPEvent:
    """Represents a CDP event."""
    method: str
    params: Dict[str, Any]
    session_id: Optional[str] = None


@dataclass
class InterceptedRequest:
    """Represents an intercepted network request."""
    request_id: str
    url: str
    method: str
    headers: Dict[str, str]
    post_data: Optional[str]
    resource_type: str
    frame_id: str
    timestamp: float


@dataclass
class InterceptedResponse:
    """Represents an intercepted network response."""
    request_id: str
    url: str
    status: int
    headers: Dict[str, str]
    body: Optional[bytes]
    mime_type: str
    timestamp: float


class CDPClient:
    """
    High-level Chrome DevTools Protocol client for browser automation.

    Provides simplified APIs for:
    - JavaScript evaluation in page context
    - Network request/response interception
    - DOM mutation observation
    - Console message capture
    """

    def __init__(self, context: BrowserContext, page: Optional[Page] = None):
        """
        Initialize CDP client.

        Args:
            context: Playwright browser context
            page: Optional specific page (uses first page if not provided)
        """
        self._context = context
        self._page = page
        self._cdp: Optional[CDPSession] = None
        self._event_handlers: Dict[str, List[Callable]] = {}
        self._request_interceptors: Dict[str, Callable] = {}
        self._response_interceptors: Dict[str, Callable] = {}
        self._console_handlers: List[Callable] = []
        self._dom_mutation_handlers: List[Callable] = []
        self._enabled_domains: set = set()
        self._request_paused: Dict[str, asyncio.Event] = {}

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.disconnect()

    async def connect(self, page: Optional[Page] = None):
        """Establish CDP session."""
        target_page = page or self._page
        if not target_page:
            if self._context.pages:
                target_page = self._context.pages[0]
            else:
                target_page = await self._context.new_page()

        self._page = target_page
        self._cdp = await self._context.new_cdp_session(target_page)

        # Enable default domains
        await self._enable_domain("Runtime")
        await self._enable_domain("Network")
        await self._enable_domain("Console")
        await self._enable_domain("DOM")
        await self._enable_domain("Page")

        # Set up event listeners
        self._cdp.on("Network.requestIntercepted", self._on_request_intercepted)
        self._cdp.on("Network.responseReceived", self._on_response_received)
        self._cdp.on("Console.messageAdded", self._on_console_message)
        self._cdp.on("DOM.characterDataModified", self._on_dom_mutation)
        self._cdp.on("DOM.childNodeInserted", self._on_dom_mutation)
        self._cdp.on("DOM.childNodeRemoved", self._on_dom_mutation)
        self._cdp.on("DOM.attributeModified", self._on_dom_mutation)
        self._cdp.on("DOM.attributeRemoved", self._on_dom_mutation)

        return self

    async def disconnect(self):
        """Close CDP session."""
        if self._cdp:
            await self._cdp.detach()
            self._cdp = None

    async def _enable_domain(self, domain: str):
        """Enable a CDP domain."""
        if domain not in self._enabled_domains:
            await self._cdp.send(f"{domain}.enable")
            self._enabled_domains.add(domain)

    async def _send(self, method: str, params: Optional[Dict] = None) -> Dict:
        """Send a CDP command."""
        if not self._cdp:
            raise RuntimeError("CDP session not connected. Call connect() first.")
        return await self._cdp.send(method, params or {})

    # ==================== Runtime Evaluation ====================

    async def evaluate(
        self,
        expression: str,
        await_promise: bool = True,
        return_by_value: bool = True,
        user_gesture: bool = False,
        context_id: Optional[int] = None,
    ) -> Any:
        """
        Evaluate JavaScript expression in page context.

        Args:
            expression: JavaScript expression to evaluate
            await_promise: Whether to await promise resolution
            return_by_value: Return result by value (not remote object)
            user_gesture: Execute as user gesture
            context_id: Specific execution context ID

        Returns:
            Evaluation result
        """
        params = {
            "expression": expression,
            "awaitPromise": await_promise,
            "returnByValue": return_by_value,
            "userGesture": user_gesture,
        }
        if context_id is not None:
            params["contextId"] = context_id

        result = await self._send("Runtime.evaluate", params)

        if "exceptionDetails" in result:
            raise RuntimeError(f"JS Evaluation error: {result['exceptionDetails']}")

        return result.get("result", {}).get("value")

    async def evaluate_handle(
        self,
        expression: str,
        context_id: Optional[int] = None,
    ) -> Dict:
        """
        Evaluate and return a remote object handle.

        Args:
            expression: JavaScript expression
            context_id: Execution context ID

        Returns:
            Remote object handle
        """
        params = {"expression": expression, "returnByValue": False}
        if context_id is not None:
            params["contextId"] = context_id

        result = await self._send("Runtime.evaluate", params)
        return result.get("result", {})

    async def call_function_on(
        self,
        object_id: str,
        function_declaration: str,
        arguments: Optional[List[Dict]] = None,
        return_by_value: bool = True,
    ) -> Any:
        """Call function on a remote object."""
        params = {
            "objectId": object_id,
            "functionDeclaration": function_declaration,
            "returnByValue": return_by_value,
        }
        if arguments:
            params["arguments"] = arguments

        result = await self._send("Runtime.callFunctionOn", params)
        return result.get("result", {}).get("value")

    async def get_properties(self, object_id: str, own_properties: bool = True) -> List[Dict]:
        """Get properties of a remote object."""
        result = await self._send("Runtime.getProperties", {
            "objectId": object_id,
            "ownProperties": own_properties,
        })
        return result.get("result", [])

    async def release_object(self, object_id: str):
        """Release a remote object handle."""
        await self._send("Runtime.releaseObject", {"objectId": object_id})

    # ==================== Network Interception ====================

    async def intercept_request(
        self,
        url_pattern: str,
        handler: Callable[[InterceptedRequest], Awaitable[Optional[Dict]]],
        resource_types: Optional[List[str]] = None,
    ) -> str:
        """
        Register a request interception handler.

        Args:
            url_pattern: URL pattern to match (supports wildcards)
            handler: Async function(request) -> response override or None
            resource_types: List of resource types to intercept

        Returns:
            Interceptor ID for removal
        """
        interceptor_id = str(uuid.uuid4())
        self._request_interceptors[interceptor_id] = {
            "pattern": url_pattern,
            "handler": handler,
            "resource_types": resource_types or [],
        }

        # Enable request interception if not already enabled
        if not self._request_interceptors:
            await self._enable_domain("Network")
            await self._send("Network.setRequestInterception", {
                "patterns": [{"urlPattern": "*", "resourceType": "Document"}]
            })

        return interceptor_id

    async def intercept_response(
        self,
        url_pattern: str,
        handler: Callable[[InterceptedResponse], Awaitable[None]],
    ) -> str:
        """Register a response interception handler."""
        interceptor_id = str(uuid.uuid4())
        self._response_interceptors[interceptor_id] = {
            "pattern": url_pattern,
            "handler": handler,
        }
        return interceptor_id

    def remove_interceptor(self, interceptor_id: str):
        """Remove a request/response interceptor."""
        self._request_interceptors.pop(interceptor_id, None)
        self._response_interceptors.pop(interceptor_id, None)

    async def mock_response(
        self,
        url_pattern: str,
        response_body: Union[str, Dict, bytes],
        status: int = 200,
        headers: Optional[Dict[str, str]] = None,
        content_type: str = "application/json",
    ) -> str:
        """
        Mock a network response for matching requests.

        Args:
            url_pattern: URL pattern to match
            response_body: Response body (string, dict, or bytes)
            status: HTTP status code
            headers: Response headers
            content_type: Content-Type header

        Returns:
            Interceptor ID
        """
        if isinstance(response_body, dict):
            body = json.dumps(response_body).encode()
        elif isinstance(response_body, str):
            body = response_body.encode()
        else:
            body = response_body

        default_headers = {
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
        }
        if headers:
            default_headers.update(headers)

        async def handler(request: InterceptedRequest) -> Dict:
            return {
                "response": {
                    "status": status,
                    "headers": default_headers,
                    "body": body,
                }
            }

        return await self.intercept_request(url_pattern, handler)

    async def modify_request(
        self,
        url_pattern: str,
        modifier: Callable[[InterceptedRequest], Awaitable[Dict]],
    ) -> str:
        """
        Modify outgoing requests matching pattern.

        Args:
            url_pattern: URL pattern to match
            modifier: Async function(request) -> modified request params

        Returns:
            Interceptor ID
        """
        async def handler(request: InterceptedRequest) -> Optional[Dict]:
            modified = await modifier(request)
            return {"request": modified} if modified else None

        return await self.intercept_request(url_pattern, handler)

    async def _on_request_intercepted(self, event: Dict):
        """Handle intercepted request."""
        params = event.get("params", {})
        request = params.get("request", {})
        request_id = params.get("interceptionId")

        intercepted = InterceptedRequest(
            request_id=request_id,
            url=request.get("url", ""),
            method=request.get("method", "GET"),
            headers=request.get("headers", {}),
            post_data=request.get("postData"),
            resource_type=request.get("resourceType", "Other"),
            frame_id=request.get("frameId", ""),
            timestamp=params.get("timestamp", 0),
        )

        # Check interceptors
        for interceptor_id, interceptor in self._request_interceptors.items():
            if self._match_pattern(intercepted.url, interceptor["pattern"]):
                if interceptor["resource_types"] and intercepted.resource_type not in interceptor["resource_types"]:
                    continue

                handler = interceptor["handler"]
                try:
                    result = await handler(intercepted)
                    if result:
                        await self._continue_request(request_id, result)
                        return
                except Exception as e:
                    print(f"Intercept handler error: {e}")

        # Continue normally
        await self._continue_request(request_id)

    async def _continue_request(self, interception_id: str, override: Optional[Dict] = None):
        """Continue an intercepted request."""
        params = {"interceptionId": interception_id}
        if override:
            params.update(override)
        await self._send("Network.continueInterceptedRequest", params)

    async def _on_response_received(self, event: Dict):
        """Handle response received."""
        params = event.get("params", {})
        response = params.get("response", {})
        request_id = params.get("requestId")

        intercepted = InterceptedResponse(
            request_id=request_id,
            url=response.get("url", ""),
            status=response.get("status", 0),
            headers=response.get("headers", {}),
            body=None,  # Need to fetch separately
            mime_type=response.get("mimeType", ""),
            timestamp=params.get("timestamp", 0),
        )

        # Fetch response body if needed
        for interceptor_id, interceptor in self._response_interceptors.items():
            if self._match_pattern(intercepted.url, interceptor["pattern"]):
                try:
                    body = await self._get_response_body(request_id)
                    intercepted.body = body
                    await interceptor["handler"](intercepted)
                except Exception as e:
                    print(f"Response handler error: {e}")

    async def _get_response_body(self, request_id: str) -> Optional[bytes]:
        """Get response body for a request."""
        try:
            result = await self._send("Network.getResponseBody", {"requestId": request_id})
            body = result.get("body", "")
            if result.get("base64Encoded"):
                import base64
                return base64.b64decode(body)
            return body.encode() if isinstance(body, str) else body
        except Exception:
            return None

    def _match_pattern(self, url: str, pattern: str) -> bool:
        """Simple pattern matching with wildcards."""
        import fnmatch
        return fnmatch.fnmatch(url, pattern)

    # ==================== DOM Mutation ====================

    async def observe_dom_mutations(self, callback: Callable[[Dict], Awaitable[None]]):
        """Register a DOM mutation callback."""
        self._dom_mutation_handlers.append(callback)
        await self._enable_domain("DOM")
        # Ensure we have a document to observe
        await self._send("DOM.getDocument", {"depth": -1, "pierce": True})

    def remove_dom_observer(self, callback: Callable):
        """Remove a DOM mutation callback."""
        if callback in self._dom_mutation_handlers:
            self._dom_mutation_handlers.remove(callback)

    async def _on_dom_mutation(self, event: Dict):
        """Handle DOM mutation events."""
        for handler in self._dom_mutation_handlers:
            try:
                await handler(event.get("params", {}))
            except Exception as e:
                print(f"DOM mutation handler error: {e}")

    async def query_selector(self, selector: str, pierce_shadow_dom: bool = True) -> Optional[Dict]:
        """Find element via CDP (pierces shadow DOM)."""
        await self._enable_domain("DOM")
        doc = await self._send("DOM.getDocument", {"depth": 1, "pierce": pierce_shadow_dom})
        root_id = doc.get("root", {}).get("nodeId")

        result = await self._send("DOM.querySelector", {
            "nodeId": root_id,
            "selector": selector,
        })
        return result.get("nodeId")

    async def get_outer_html(self, node_id: int) -> str:
        """Get outer HTML of a node."""
        result = await self._send("DOM.getOuterHTML", {"nodeId": node_id})
        return result.get("outerHTML", "")

    async def set_attribute(self, node_id: int, name: str, value: str):
        """Set attribute on a node."""
        await self._send("DOM.setAttribute", {
            "nodeId": node_id,
            "name": name,
            "value": value,
        })

    async def remove_attribute(self, node_id: int, name: str):
        """Remove attribute from a node."""
        await self._send("DOM.removeAttribute", {
            "nodeId": node_id,
            "name": name,
        })

    # ==================== Console ====================

    def on_console(self, callback: Callable[[Dict], Awaitable[None]]):
        """Register a console message handler."""
        self._console_handlers.append(callback)

    def remove_console_handler(self, callback: Callable):
        """Remove a console message handler."""
        if callback in self._console_handlers:
            self._console_handlers.remove(callback)

    async def _on_console_message(self, event: Dict):
        """Handle console messages."""
        params = event.get("params", {})
        message = params.get("message", {})

        for handler in self._console_handlers:
            try:
                await handler(message)
            except Exception as e:
                print(f"Console handler error: {e}")

    async def get_console_messages(self) -> List[Dict]:
        """Get collected console messages (requires Console domain enabled)."""
        result = await self._send("Console.getMessages")
        return result.get("messages", [])

    # ==================== Page Navigation ====================

    async def navigate(self, url: str, wait_until: str = "networkidle") -> Dict:
        """Navigate page via CDP."""
        await self._enable_domain("Page")
        result = await self._send("Page.navigate", {"url": url})
        return result

    async def reload(self, ignore_cache: bool = False):
        """Reload page."""
        await self._send("Page.reload", {"ignoreCache": ignore_cache})

    async def get_navigation_history(self) -> List[Dict]:
        """Get navigation history."""
        result = await self._send("Page.getNavigationHistory")
        return result.get("entries", [])

    # ==================== Screenshot & PDF ====================

    async def capture_screenshot(
        self,
        format: str = "png",
        quality: int = 90,
        clip: Optional[Dict] = None,
        from_surface: bool = True,
    ) -> bytes:
        """Capture screenshot via CDP."""
        params = {"format": format, "quality": quality, "fromSurface": from_surface}
        if clip:
            params["clip"] = clip

        result = await self._send("Page.captureScreenshot", params)
        import base64
        return base64.b64decode(result.get("data", ""))

    async def print_to_pdf(
        self,
        landscape: bool = False,
        display_header_footer: bool = False,
        print_background: bool = True,
        paper_width: float = 8.5,
        paper_height: float = 11,
        margin_top: float = 0.4,
        margin_bottom: float = 0.4,
        margin_left: float = 0.4,
        margin_right: float = 0.4,
    ) -> bytes:
        """Generate PDF via CDP."""
        params = {
            "landscape": landscape,
            "displayHeaderFooter": display_header_footer,
            "printBackground": print_background,
            "paperWidth": paper_width,
            "paperHeight": paper_height,
            "marginTop": margin_top,
            "marginBottom": margin_bottom,
            "marginLeft": margin_left,
            "marginRight": margin_right,
        }
        result = await self._send("Page.printToPDF", params)
        import base64
        return base64.b64decode(result.get("data", ""))

    # ==================== Emulation ====================

    async def set_user_agent(self, user_agent: str):
        """Override user agent."""
        await self._enable_domain("Network")
        await self._send("Network.setUserAgentOverride", {"userAgent": user_agent})

    async def set_geolocation(self, latitude: float, longitude: float, accuracy: float = 100):
        """Override geolocation."""
        await self._send("Emulation.setGeolocationOverride", {
            "latitude": latitude,
            "longitude": longitude,
            "accuracy": accuracy,
        })

    async def set_device_metrics(
        self,
        width: int,
        height: int,
        device_scale_factor: float = 1,
        mobile: bool = False,
        screen_width: Optional[int] = None,
        screen_height: Optional[int] = None,
    ):
        """Override device metrics."""
        params = {
            "width": width,
            "height": height,
            "deviceScaleFactor": device_scale_factor,
            "mobile": mobile,
        }
        if screen_width:
            params["screenWidth"] = screen_width
        if screen_height:
            params["screenHeight"] = screen_height

        await self._send("Emulation.setDeviceMetricsOverride", params)

    async def set_touch_emulation(self, enabled: bool = True, max_touch_points: int = 5):
        """Enable/disable touch emulation."""
        await self._send("Emulation.setTouchEmulationEnabled", {
            "enabled": enabled,
            "maxTouchPoints": max_touch_points,
        })

    # ==================== Storage ====================

    async def get_cookies(self, urls: Optional[List[str]] = None) -> List[Dict]:
        """Get all cookies."""
        await self._enable_domain("Network")
        params = {}
        if urls:
            params["urls"] = urls
        result = await self._send("Network.getCookies", params)
        return result.get("cookies", [])

    async def set_cookie(
        self,
        name: str,
        value: str,
        domain: str,
        path: str = "/",
        expires: Optional[float] = None,
        http_only: bool = False,
        secure: bool = False,
        same_site: str = "Lax",
    ):
        """Set a cookie."""
        await self._enable_domain("Network")
        params = {
            "name": name,
            "value": value,
            "domain": domain,
            "path": path,
            "httpOnly": http_only,
            "secure": secure,
            "sameSite": same_site,
        }
        if expires:
            params["expires"] = expires
        await self._send("Network.setCookie", params)

    async def delete_cookie(self, name: str, domain: str, path: str = "/"):
        """Delete a cookie."""
        await self._enable_domain("Network")
        await self._send("Network.deleteCookie", {
            "name": name,
            "domain": domain,
            "path": path,
        })

    async def clear_cookies(self):
        """Clear all cookies."""
        await self._enable_domain("Network")
        await self._send("Network.clearBrowserCookies")

    # ==================== Event System ====================

    def on(self, event: str, callback: Callable):
        """Register generic event handler."""
        if event not in self._event_handlers:
            self._event_handlers[event] = []
        self._event_handlers[event].append(callback)

    def off(self, event: str, callback: Callable):
        """Remove generic event handler."""
        if event in self._event_handlers:
            if callback in self._event_handlers[event]:
                self._event_handlers[event].remove(callback)

    async def _emit(self, event: str, data: Any):
        """Emit event to handlers."""
        for handler in self._event_handlers.get(event, []):
            try:
                await handler(data)
            except Exception as e:
                print(f"Event handler error ({event}): {e}")