"""
P17-T4: Network Interception

Request/response interception with mocking, modification, and sniffing.
Integrates Playwright's native interception with mitmproxy for advanced scenarios.
"""

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union, Awaitable, Pattern
from playwright.async_api import Page, Route, Request, Response, BrowserContext
import re


@dataclass
class InterceptedRequest:
    """Captured request details."""
    id: str
    url: str
    method: str
    headers: Dict[str, str]
    post_data: Optional[str]
    resource_type: str
    frame_url: str
    timestamp: float
    is_navigation_request: bool = False


@dataclass
class InterceptedResponse:
    """Captured response details."""
    request_id: str
    url: str
    status: int
    status_text: str
    headers: Dict[str, str]
    body: Optional[bytes]
    mime_type: str
    timestamp: float
    from_cache: bool = False


@dataclass
class MockRule:
    """Rule for mocking responses."""
    pattern: Union[str, Pattern]
    response: Union[Dict, str, bytes, Callable]
    status: int = 200
    headers: Dict[str, str] = field(default_factory=dict)
    delay: float = 0
    priority: int = 0


@dataclass
class ModifyRule:
    """Rule for modifying requests/responses."""
    pattern: Union[str, Pattern]
    request_modifier: Optional[Callable[[InterceptedRequest], Awaitable[Dict]]] = None
    response_modifier: Optional[Callable[[InterceptedResponse], Awaitable[Dict]]] = None
    priority: int = 0


class NetworkInterceptor:
    """
    Network request/response interception and manipulation.

    Features:
    - Request/response mocking
    - Request/response modification
    - Traffic capture and inspection
    - XHR/Fetch/WebSocket sniffing
    - Integration with mitmproxy for advanced scenarios
    """

    def __init__(self, context: BrowserContext):
        self._context = context
        self._page: Optional[Page] = None
        self._mock_rules: List[MockRule] = []
        self._modify_rules: List[ModifyRule] = []
        self._captured_requests: List[InterceptedRequest] = []
        self._captured_responses: List[InterceptedResponse] = []
        self._request_handlers: Dict[str, asyncio.Event] = {}
        self._response_handlers: Dict[str, asyncio.Event] = {}
        self._interception_enabled = False
        self._mitmproxy_process = None
        self._mitmproxy_port = None

    def attach_page(self, page: Page):
        """Attach to a specific page for interception."""
        self._page = page

    async def enable(self, patterns: Optional[List[str]] = None):
        """Enable network interception."""
        if not self._page:
            raise ValueError("No page attached. Call attach_page() first.")

        if self._interception_enabled:
            return

        # Set up route interception
        await self._page.route("**/*", self._on_route)

        # Set up request/response listeners
        self._page.on("request", self._on_request)
        self._page.on("response", self._on_response)
        self._page.on("requestfailed", self._on_request_failed)
        self._page.on("websocket", self._on_websocket)

        self._interception_enabled = True

    async def disable(self):
        """Disable network interception."""
        if self._page and self._interception_enabled:
            await self._page.unroute("**/*", self._on_route)
            self._page.remove_listener("request", self._on_request)
            self._page.remove_listener("response", self._on_response)
            self._page.remove_listener("requestfailed", self._on_request_failed)
            self._page.remove_listener("websocket", self._on_websocket)
            self._interception_enabled = False

    # ==================== Mocking ====================

    def mock(
        self,
        url_pattern: Union[str, Pattern],
        response: Union[Dict, str, bytes, Callable],
        status: int = 200,
        headers: Optional[Dict[str, str]] = None,
        delay: float = 0,
    ) -> str:
        """
        Mock a response for matching requests.

        Args:
            url_pattern: URL pattern (string with wildcards or regex Pattern)
            response: Response body (dict->JSON, string, bytes, or callable)
            status: HTTP status code
            headers: Response headers
            delay: Artificial delay in seconds

        Returns:
            Rule ID for removal
        """
        rule_id = str(uuid.uuid4())
        rule = MockRule(
            pattern=url_pattern,
            response=response,
            status=status,
            headers=headers or {},
            delay=delay,
        )
        self._mock_rules.append(rule)
        # Sort by priority (higher first)
        self._mock_rules.sort(key=lambda r: r.priority, reverse=True)
        return rule_id

    def mock_json(self, url_pattern: Union[str, Pattern], data: Dict, **kwargs) -> str:
        """Mock a JSON response."""
        return self.mock(url_pattern, data, headers={"Content-Type": "application/json"}, **kwargs)

    def mock_html(self, url_pattern: Union[str, Pattern], html: str, **kwargs) -> str:
        """Mock an HTML response."""
        return self.mock(url_pattern, html, headers={"Content-Type": "text/html"}, **kwargs)

    def mock_error(self, url_pattern: Union[str, Pattern], status: int = 500, **kwargs) -> str:
        """Mock an error response."""
        return self.mock(url_pattern, {"error": "Mocked error"}, status=status, **kwargs)

    def mock_delay(self, url_pattern: Union[str, Pattern], delay: float, **kwargs) -> str:
        """Mock a delayed response."""
        return self.mock(url_pattern, {}, delay=delay, **kwargs)

    def unmock(self, rule_id: str) -> bool:
        """Remove a mock rule."""
        for i, rule in enumerate(self._mock_rules):
            if rule_id in str(id(rule)):
                self._mock_rules.pop(i)
                return True
        return False

    def clear_mocks(self):
        """Clear all mock rules."""
        self._mock_rules.clear()

    # ==================== Modification ====================

    def modify_request(
        self,
        url_pattern: Union[str, Pattern],
        modifier: Callable[[InterceptedRequest], Awaitable[Dict]],
    ) -> str:
        """
        Register a request modifier.

        Args:
            url_pattern: URL pattern to match
            modifier: Async function(request) -> modified request dict

        Returns:
            Rule ID
        """
        rule_id = str(uuid.uuid4())
        rule = ModifyRule(pattern=url_pattern, request_modifier=modifier)
        self._modify_rules.append(rule)
        self._modify_rules.sort(key=lambda r: r.priority, reverse=True)
        return rule_id

    def modify_response(
        self,
        url_pattern: Union[str, Pattern],
        modifier: Callable[[InterceptedResponse], Awaitable[Dict]],
    ) -> str:
        """Register a response modifier."""
        rule_id = str(uuid.uuid4())
        rule = ModifyRule(pattern=url_pattern, response_modifier=modifier)
        self._modify_rules.append(rule)
        self._modify_rules.sort(key=lambda r: r.priority, reverse=True)
        return rule_id

    def add_header(self, url_pattern: Union[str, Pattern], name: str, value: str) -> str:
        """Add a header to matching requests."""
        async def modifier(req: InterceptedRequest) -> Dict:
            headers = dict(req.headers)
            headers[name] = value
            return {"headers": headers}
        return self.modify_request(url_pattern, modifier)

    def remove_header(self, url_pattern: Union[str, Pattern], name: str) -> str:
        """Remove a header from matching requests."""
        async def modifier(req: InterceptedRequest) -> Dict:
            headers = {k: v for k, v in req.headers.items() if k.lower() != name.lower()}
            return {"headers": headers}
        return self.modify_request(url_pattern, modifier)

    def replace_header(self, url_pattern: Union[str, Pattern], name: str, value: str) -> str:
        """Replace a header value."""
        return self.add_header(url_pattern, name, value)

    def modify_query_params(self, url_pattern: Union[str, Pattern], params: Dict[str, str]) -> str:
        """Modify query parameters."""
        from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

        async def modifier(req: InterceptedRequest) -> Dict:
            parsed = urlparse(req.url)
            query = parse_qs(parsed.query)
            query.update(params)
            new_query = urlencode(query, doseq=True)
            new_url = urlunparse(parsed._replace(query=new_query))
            return {"url": new_url}

        return self.modify_request(url_pattern, modifier)

    def modify_post_data(self, url_pattern: Union[str, Pattern], modifier: Callable[[str], str]) -> str:
        """Modify POST data."""
        async def mod(req: InterceptedRequest) -> Dict:
            if req.post_data:
                new_data = modifier(req.post_data)
                return {"postData": new_data}
            return {}

        return self.modify_request(url_pattern, mod)

    def clear_modifiers(self):
        """Clear all modification rules."""
        self._modify_rules.clear()

    # ==================== Capture ====================

    def capture_requests(self, url_pattern: Optional[Union[str, Pattern]] = None) -> List[InterceptedRequest]:
        """Get captured requests, optionally filtered."""
        if url_pattern:
            return [r for r in self._captured_requests if self._match(r.url, url_pattern)]
        return self._captured_requests.copy()

    def capture_responses(self, url_pattern: Optional[Union[str, Pattern]] = None) -> List[InterceptedResponse]:
        """Get captured responses, optionally filtered."""
        if url_pattern:
            return [r for r in self._captured_responses if self._match(r.url, url_pattern)]
        return self._captured_responses.copy()

    def get_xhr_requests(self) -> List[InterceptedRequest]:
        """Get captured XHR/Fetch requests."""
        return [r for r in self._captured_requests if r.resource_type in ("XHR", "Fetch")]

    def get_websocket_messages(self) -> List[Dict]:
        """Get captured WebSocket messages."""
        # Would need to track websocket frames separately
        return []

    def clear_capture(self):
        """Clear captured traffic."""
        self._captured_requests.clear()
        self._captured_responses.clear()

    async def wait_for_request(
        self,
        url_pattern: Union[str, Pattern],
        timeout: float = 30,
    ) -> InterceptedRequest:
        """Wait for a matching request."""
        event = asyncio.Event()
        request_id = str(uuid.uuid4())
        self._request_handlers[request_id] = event

        # Check existing captures
        for req in self._captured_requests:
            if self._match(req.url, url_pattern):
                del self._request_handlers[request_id]
                return req

        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            # Find the matched request
            for req in self._captured_requests:
                if self._match(req.url, url_pattern):
                    return req
            raise TimeoutError("Request matched but not found in capture")
        except asyncio.TimeoutError:
            raise TimeoutError(f"Timeout waiting for request matching {url_pattern}")
        finally:
            self._request_handlers.pop(request_id, None)

    async def wait_for_response(
        self,
        url_pattern: Union[str, Pattern],
        timeout: float = 30,
    ) -> InterceptedResponse:
        """Wait for a matching response."""
        event = asyncio.Event()
        response_id = str(uuid.uuid4())
        self._response_handlers[response_id] = event

        # Check existing captures
        for resp in self._captured_responses:
            if self._match(resp.url, url_pattern):
                del self._response_handlers[response_id]
                return resp

        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            for resp in self._captured_responses:
                if self._match(resp.url, url_pattern):
                    return resp
            raise TimeoutError("Response matched but not found in capture")
        except asyncio.TimeoutError:
            raise TimeoutError(f"Timeout waiting for response matching {url_pattern}")
        finally:
            self._response_handlers.pop(response_id, None)

    # ==================== Internal Handlers ====================

    async def _on_route(self, route: Route):
        """Handle intercepted route."""
        request = route.request
        url = request.url

        # Check mock rules
        for rule in self._mock_rules:
            if self._match(url, rule.pattern):
                if rule.delay > 0:
                    await asyncio.sleep(rule.delay)

                # Build response
                if callable(rule.response):
                    response_data = await rule.response(request)
                elif isinstance(rule.response, dict):
                    response_data = json.dumps(rule.response).encode()
                elif isinstance(rule.response, str):
                    response_data = rule.response.encode()
                else:
                    response_data = rule.response

                await route.fulfill(
                    status=rule.status,
                    headers=rule.headers,
                    body=response_data,
                )
                return

        # Check modify rules
        for rule in self._modify_rules:
            if self._match(url, rule.pattern) and rule.request_modifier:
                intercepted = self._build_intercepted_request(request)
                modified = await rule.request_modifier(intercepted)

                if modified:
                    await route.continue_(
                        url=modified.get("url"),
                        method=modified.get("method"),
                        headers=modified.get("headers"),
                        post_data=modified.get("postData"),
                    )
                    return

        # Continue normally
        await route.continue_()

    def _on_request(self, request: Request):
        """Capture request."""
        intercepted = self._build_intercepted_request(request)
        self._captured_requests.append(intercepted)

        # Notify waiters
        for event in self._request_handlers.values():
            event.set()

    def _on_response(self, response: Response):
        """Capture response."""
        asyncio.create_task(self._capture_response(response))

    async def _capture_response(self, response: Response):
        """Async capture of response with body."""
        try:
            body = await response.body()
        except Exception:
            body = None

        intercepted = InterceptedResponse(
            request_id="",  # Would need to correlate
            url=response.url,
            status=response.status,
            status_text=response.status_text,
            headers=dict(response.headers),
            body=body,
            mime_type=response.headers.get("content-type", ""),
            timestamp=asyncio.get_event_loop().time(),
            from_cache=response.from_cache,
        )
        self._captured_responses.append(intercepted)

        # Notify waiters
        for event in self._response_handlers.values():
            event.set()

    def _on_request_failed(self, request: Request):
        """Capture failed request."""
        intercepted = self._build_intercepted_request(request)
        intercepted.resource_type = "Failed"
        self._captured_requests.append(intercepted)

    def _on_websocket(self, websocket):
        """Handle WebSocket connection."""
        # Could track frames here
        pass

    def _build_intercepted_request(self, request: Request) -> InterceptedRequest:
        """Build InterceptedRequest from Playwright Request."""
        return InterceptedRequest(
            id=str(uuid.uuid4()),
            url=request.url,
            method=request.method,
            headers=dict(request.headers),
            post_data=request.post_data,
            resource_type=request.resource_type,
            frame_url=request.frame.url if request.frame else "",
            timestamp=asyncio.get_event_loop().time(),
            is_navigation_request=request.is_navigation_request(),
        )

    def _match(self, url: str, pattern: Union[str, Pattern]) -> bool:
        """Match URL against pattern."""
        if isinstance(pattern, Pattern):
            return bool(pattern.search(url))
        # Support wildcards
        import fnmatch
        return fnmatch.fnmatch(url, pattern)

    # ==================== mitmproxy Integration ====================

    async def start_mitmproxy(
        self,
        port: int = 8080,
        addon_script: Optional[str] = None,
        upstream_proxy: Optional[str] = None,
    ) -> int:
        """
        Start mitmproxy for advanced interception.

        Args:
            port: Port to run mitmproxy on
            addon_script: Path to mitmproxy addon script
            upstream_proxy: Upstream proxy (host:port)

        Returns:
            Actual port mitmproxy is running on
        """
        try:
            from mitmproxy import proxy, options
            from mitmproxy.tools.dump import DumpMaster
        except ImportError:
            raise RuntimeError("mitmproxy not installed. Run: pip install mitmproxy")

        opts = options.Options(listen_port=port)
        if upstream_proxy:
            host, p = upstream_proxy.split(":")
            opts.upstream_server = (host, int(p))

        master = DumpMaster(opts)

        if addon_script:
            # Load custom addon
            import importlib.util
            spec = importlib.util.spec_from_file_location("addon", addon_script)
            addon = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(addon)
            master.addons.add(addon)

        # Run in background
        async def run_proxy():
            await master.run()

        self._mitmproxy_process = asyncio.create_task(run_proxy())
        self._mitmproxy_port = port

        # Configure browser to use proxy
        await self._context.set_proxy({
            "server": f"http://localhost:{port}",
            "bypass": "localhost,127.0.0.1",
        })

        return port

    async def stop_mitmproxy(self):
        """Stop mitmproxy."""
        if self._mitmproxy_process:
            self._mitmproxy_process.cancel()
            try:
                await self._mitmproxy_process
            except asyncio.CancelledError:
                pass
            self._mitmproxy_process = None
            self._mitmproxy_port = None

    # ==================== Export/Import ====================

    def export_har(self, filepath: str):
        """Export captured traffic as HAR file."""
        har = {
            "log": {
                "version": "1.2",
                "creator": {"name": "AI-Swarm NetworkInterceptor", "version": "1.0"},
                "entries": [],
            }
        }

        for req in self._captured_requests:
            resp = next((r for r in self._captured_responses if r.url == req.url), None)
            entry = {
                "startedDateTime": "",
                "time": 0,
                "request": {
                    "method": req.method,
                    "url": req.url,
                    "headers": [{"name": k, "value": v} for k, v in req.headers.items()],
                    "postData": {"text": req.post_data} if req.post_data else None,
                },
                "response": {
                    "status": resp.status if resp else 0,
                    "statusText": resp.status_text if resp else "",
                    "headers": [{"name": k, "value": v} for k, v in resp.headers.items()] if resp else [],
                    "content": {
                        "mimeType": resp.mime_type if resp else "",
                        "text": resp.body.decode() if resp and resp.body else "",
                    },
                },
            }
            har["log"]["entries"].append(entry)

        with open(filepath, "w") as f:
            json.dump(har, f, indent=2)

    def get_stats(self) -> Dict[str, Any]:
        """Get interception statistics."""
        return {
            "total_requests": len(self._captured_requests),
            "total_responses": len(self._captured_responses),
            "xhr_requests": len(self.get_xhr_requests()),
            "mock_rules": len(self._mock_rules),
            "modify_rules": len(self._modify_rules),
            "resource_types": self._count_resource_types(),
            "status_codes": self._count_status_codes(),
        }

    def _count_resource_types(self) -> Dict[str, int]:
        counts = {}
        for req in self._captured_requests:
            counts[req.resource_type] = counts.get(req.resource_type, 0) + 1
        return counts

    def _count_status_codes(self) -> Dict[int, int]:
        counts = {}
        for resp in self._captured_responses:
            counts[resp.status] = counts.get(resp.status, 0) + 1
        return counts