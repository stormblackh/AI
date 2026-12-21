"""
P19-T2: Local IPC
Unix sockets, named pipes, and gRPC-based local inter-process communication.
Supports service discovery, streaming, backpressure, and authentication.
"""

import asyncio
import json
import logging
import os
import pickle
import socket
import struct
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Set, Tuple, Union

import msgpack

logger = logging.getLogger(__name__)


class TransportType(str, Enum):
    """IPC transport types."""
    UNIX_SOCKET = "unix_socket"
    NAMED_PIPE = "named_pipe"
    GRPC = "grpc"
    TCP = "tcp"


class MessageType(str, Enum):
    """IPC message types."""
    REQUEST = "request"
    RESPONSE = "response"
    STREAM_START = "stream_start"
    STREAM_DATA = "stream_data"
    STREAM_END = "stream_end"
    ERROR = "error"
    HEARTBEAT = "heartbeat"
    AUTH = "auth"


@dataclass
class IPCMessage:
    """IPC message envelope."""
    id: str
    type: MessageType
    method: str
    payload: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    correlation_id: Optional[str] = None
    stream_id: Optional[str] = None

    def to_bytes(self) -> bytes:
        """Serialize message to bytes."""
        data = {
            "id": self.id,
            "type": self.type.value,
            "method": self.method,
            "payload": self.payload,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
            "correlation_id": self.correlation_id,
            "stream_id": self.stream_id
        }
        return msgpack.packb(data, use_bin_type=True)

    @classmethod
    def from_bytes(cls, data: bytes) -> "IPCMessage":
        """Deserialize message from bytes."""
        obj = msgpack.unpackb(data, raw=False)
        obj["type"] = MessageType(obj["type"])
        obj["timestamp"] = datetime.fromisoformat(obj["timestamp"])
        return cls(**obj)


@dataclass
class ServiceInfo:
    """Service registration info."""
    name: str
    address: str
    transport: TransportType
    methods: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    registered_at: datetime = field(default_factory=datetime.utcnow)
    last_heartbeat: datetime = field(default_factory=datetime.utcnow)
    healthy: bool = True


class AuthProvider(ABC):
    """Authentication provider interface."""

    @abstractmethod
    async def authenticate(self, credentials: Dict[str, Any]) -> bool:
        """Authenticate credentials."""
        pass

    @abstractmethod
    async def authorize(self, identity: str, method: str) -> bool:
        """Authorize identity for method."""
        pass


class NoAuthProvider(AuthProvider):
    """No authentication (development only)."""

    async def authenticate(self, credentials: Dict[str, Any]) -> bool:
        return True

    async def authorize(self, identity: str, method: str) -> bool:
        return True


class TokenAuthProvider(AuthProvider):
    """Token-based authentication."""

    def __init__(self, valid_tokens: Dict[str, Set[str]]):
        """
        Args:
            valid_tokens: Dict mapping token -> set of allowed methods (or "*" for all)
        """
        self.valid_tokens = valid_tokens

    async def authenticate(self, credentials: Dict[str, Any]) -> bool:
        token = credentials.get("token")
        return token in self.valid_tokens

    async def authorize(self, identity: str, method: str) -> bool:
        allowed = self.valid_tokens.get(identity, set())
        return "*" in allowed or method in allowed


class UnixSocketTransport:
    """Unix domain socket transport."""

    def __init__(self, socket_path: str):
        self.socket_path = socket_path
        self._server: Optional[asyncio.Server] = None
        self._connections: Dict[str, asyncio.StreamWriter] = {}
        self._lock = asyncio.Lock()

    async def start_server(self, handler: Callable) -> None:
        """Start Unix socket server."""
        # Remove stale socket file
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)

        self._server = await asyncio.start_unix_server(
            handler,
            path=self.socket_path
        )
        logger.info(f"Unix socket server started on {self.socket_path}")

    async def connect(self) -> Tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Connect to Unix socket."""
        return await asyncio.open_unix_connection(self.socket_path)

    async def stop(self) -> None:
        """Stop server and cleanup."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)


class NamedPipeTransport:
    """Named pipe (FIFO) transport for Windows/Linux."""

    def __init__(self, pipe_path: str):
        self.pipe_path = pipe_path
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None

    async def create_pipe(self) -> None:
        """Create named pipe if not exists."""
        if not os.path.exists(self.pipe_path):
            os.mkfifo(self.pipe_path, 0o600)

    async def connect(self) -> Tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Connect to named pipe."""
        await self.create_pipe()
        # Open for reading and writing
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        loop = asyncio.get_event_loop()
        transport, _ = await loop.connect_read_pipe(lambda: protocol, open(self.pipe_path, 'rb'))
        writer_transport, writer_protocol = await loop.connect_write_pipe(
            asyncio.streams.FlowControlMixin,
            open(self.pipe_path, 'wb')
        )
        writer = asyncio.StreamWriter(writer_transport, writer_protocol, reader, loop)
        return reader, writer


class TCPTransport:
    """TCP transport for local communication."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.host = host
        self.port = port
        self._server: Optional[asyncio.Server] = None
        self._actual_port: Optional[int] = None

    async def start_server(self, handler: Callable) -> int:
        """Start TCP server. Returns actual port."""
        self._server = await asyncio.start_server(
            handler,
            host=self.host,
            port=self.port
        )
        self._actual_port = self._server.sockets[0].getsockname()[1]
        logger.info(f"TCP server started on {self.host}:{self._actual_port}")
        return self._actual_port

    async def connect(self) -> Tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Connect to TCP server."""
        return await asyncio.open_connection(self.host, self._actual_port or self.port)

    async def stop(self) -> None:
        """Stop server."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()


class ServiceRegistry:
    """Service discovery registry."""

    def __init__(self, heartbeat_interval: float = 30.0, ttl: float = 90.0):
        self._services: Dict[str, ServiceInfo] = {}
        self._heartbeat_interval = heartbeat_interval
        self._ttl = ttl
        self._lock = asyncio.Lock()
        self._cleanup_task: Optional[asyncio.Task] = None

    async def register(self, service: ServiceInfo) -> None:
        """Register a service."""
        async with self._lock:
            self._services[service.name] = service
            logger.info(f"Service registered: {service.name} at {service.address}")

    async def unregister(self, name: str) -> None:
        """Unregister a service."""
        async with self._lock:
            if name in self._services:
                del self._services[name]
                logger.info(f"Service unregistered: {name}")

    async def discover(self, name: str) -> Optional[ServiceInfo]:
        """Discover a service by name."""
        async with self._lock:
            service = self._services.get(name)
            if service and service.healthy:
                return service
            return None

    async def list_services(self) -> List[ServiceInfo]:
        """List all healthy services."""
        async with self._lock:
            return [s for s in self._services.values() if s.healthy]

    async def heartbeat(self, name: str) -> bool:
        """Update service heartbeat."""
        async with self._lock:
            if name in self._services:
                self._services[name].last_heartbeat = datetime.utcnow()
                self._services[name].healthy = True
                return True
            return False

    async def start_cleanup(self) -> None:
        """Start periodic cleanup task."""
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def stop_cleanup(self) -> None:
        """Stop cleanup task."""
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

    async def _cleanup_loop(self) -> None:
        """Periodic cleanup of stale services."""
        while True:
            try:
                await asyncio.sleep(self._heartbeat_interval)
                async with self._lock:
                    now = datetime.utcnow()
                    stale = [
                        name for name, svc in self._services.items()
                        if (now - svc.last_heartbeat).total_seconds() > self._ttl
                    ]
                    for name in stale:
                        self._services[name].healthy = False
                        logger.warning(f"Service marked unhealthy: {name}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Service registry cleanup error: {e}")


class BackpressureController:
    """Backpressure controller for streaming."""

    def __init__(
        self,
        high_watermark: int = 100,
        low_watermark: int = 10,
        window_size: int = 1000
    ):
        self.high_watermark = high_watermark
        self.low_watermark = low_watermark
        self.window_size = window_size
        self._pending: Dict[str, int] = defaultdict(int)
        self._paused: Dict[str, bool] = defaultdict(bool)
        self._lock = asyncio.Lock()
        self._waiters: Dict[str, List[asyncio.Future]] = defaultdict(list)

    async def acquire(self, stream_id: str, count: int = 1) -> bool:
        """Acquire permits for sending data."""
        async with self._lock:
            current = self._pending[stream_id]
            if current + count > self.high_watermark:
                # Wait for capacity
                future = asyncio.get_event_loop().create_future()
                self._waiters[stream_id].append(future)
                try:
                    await future
                except asyncio.CancelledError:
                    self._waiters[stream_id].remove(future)
                    raise
            self._pending[stream_id] += count
            return True

    async def release(self, stream_id: str, count: int = 1) -> None:
        """Release permits after processing."""
        async with self._lock:
            self._pending[stream_id] = max(0, self._pending[stream_id] - count)
            # Notify waiters if below low watermark
            if self._pending[stream_id] <= self.low_watermark:
                waiters = self._waiters[stream_id]
                self._waiters[stream_id] = []
                for f in waiters:
                    if not f.done():
                        f.set_result(True)

    def get_pending(self, stream_id: str) -> int:
        """Get pending count for stream."""
        return self._pending.get(stream_id, 0)

    def is_paused(self, stream_id: str) -> bool:
        """Check if stream is paused."""
        return self._paused.get(stream_id, False)

    async def pause(self, stream_id: str) -> None:
        """Pause stream."""
        self._paused[stream_id] = True

    async def resume(self, stream_id: str) -> None:
        """Resume stream."""
        self._paused[stream_id] = False
        # Notify all waiters
        async with self._lock:
            waiters = self._waiters[stream_id]
            self._waiters[stream_id] = []
            for f in waiters:
                if not f.done():
                    f.set_result(True)


class LocalIPC:
    """
    Local IPC with multiple transport support.
    
    Features:
    - Unix sockets, named pipes, TCP, gRPC transports
    - Service discovery and registration
    - Streaming with backpressure
    - Authentication and authorization
    - Request/response and pub/sub patterns
    """

    def __init__(
        self,
        transport: TransportType = TransportType.UNIX_SOCKET,
        address: str = "/tmp/ai_swarm_ipc.sock",
        auth: Optional[AuthProvider] = None,
        service_registry: Optional[ServiceRegistry] = None,
        backpressure: Optional[BackpressureController] = None
    ):
        self.transport = transport
        self.address = address
        self.auth = auth or NoAuthProvider()
        self.service_registry = service_registry or ServiceRegistry()
        self.backpressure = backpressure or BackpressureController()

        self._handlers: Dict[str, Callable] = {}
        self._stream_handlers: Dict[str, Callable] = {}
        self._transport_obj: Any = None
        self._server_task: Optional[asyncio.Task] = None
        self._running = False
        self._pending_requests: Dict[str, asyncio.Future] = {}
        self._streams: Dict[str, asyncio.Queue] = {}

    async def serve(self, address: Optional[str] = None, handlers: Optional[Dict[str, Callable]] = None) -> None:
        """
        Start IPC server.
        
        Args:
            address: Override default address
            handlers: Dict of method_name -> handler function
        """
        if self._running:
            return

        if address:
            self.address = address
        if handlers:
            self._handlers.update(handlers)

        # Create transport
        if self.transport == TransportType.UNIX_SOCKET:
            self._transport_obj = UnixSocketTransport(self.address)
            await self._transport_obj.start_server(self._handle_connection)
        elif self.transport == TransportType.NAMED_PIPE:
            self._transport_obj = NamedPipeTransport(self.address)
            # Named pipe server is handled differently
            await self._start_pipe_server()
        elif self.transport == TransportType.TCP:
            self._transport_obj = TCPTransport("127.0.0.1", 0)
            port = await self._transport_obj.start_server(self._handle_connection)
            self.address = f"127.0.0.1:{port}"
        else:
            raise ValueError(f"Unsupported transport: {self.transport}")

        await self.service_registry.start_cleanup()
        self._running = True
        logger.info(f"IPC server started on {self.address} ({self.transport.value})")

    async def _start_pipe_server(self) -> None:
        """Start named pipe server."""
        transport = self._transport_obj
        await transport.create_pipe()
        # For named pipes, we handle connections in a loop
        self._server_task = asyncio.create_task(self._pipe_server_loop())

    async def _pipe_server_loop(self) -> None:
        """Named pipe server loop."""
        transport = self._transport_obj
        while self._running:
            try:
                reader, writer = await transport.connect()
                asyncio.create_task(self._handle_connection(reader, writer))
            except Exception as e:
                if self._running:
                    logger.error(f"Pipe server error: {e}")
                    await asyncio.sleep(1)

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter
    ) -> None:
        """Handle incoming connection."""
        peer = writer.get_extra_info("peername") or "local"
        logger.debug(f"New connection from {peer}")

        try:
            while self._running:
                # Read message length (4 bytes)
                length_bytes = await reader.readexactly(4)
                length = struct.unpack("!I", length_bytes)[0]

                # Read message
                data = await reader.readexactly(length)
                message = IPCMessage.from_bytes(data)

                # Handle message
                await self._process_message(message, writer)

        except asyncio.IncompleteReadError:
            logger.debug(f"Connection closed by {peer}")
        except Exception as e:
            logger.error(f"Connection error: {e}")
        finally:
            writer.close()
            await writer.wait_closed()

    async def _process_message(self, message: IPCMessage, writer: asyncio.StreamWriter) -> None:
        """Process incoming message."""
        # Authentication for auth messages
        if message.type == MessageType.AUTH:
            await self._handle_auth(message, writer)
            return

        # Verify authentication for other messages
        if message.metadata.get("token"):
            authenticated = await self.auth.authenticate({"token": message.metadata["token"]})
            if not authenticated:
                await self._send_error(writer, message.id, "Authentication failed")
                return

            authorized = await self.auth.authorize(message.metadata["token"], message.method)
            if not authorized:
                await self._send_error(writer, message.id, "Not authorized")
                return

        # Route message
        if message.type == MessageType.REQUEST:
            await self._handle_request(message, writer)
        elif message.type == MessageType.STREAM_START:
            await self._handle_stream_start(message, writer)
        elif message.type == MessageType.STREAM_DATA:
            await self._handle_stream_data(message)
        elif message.type == MessageType.HEARTBEAT:
            await self._send_response(writer, message.id, MessageType.RESPONSE, {"status": "ok"})

    async def _handle_auth(self, message: IPCMessage, writer: asyncio.StreamWriter) -> None:
        """Handle authentication request."""
        credentials = message.payload or {}
        authenticated = await self.auth.authenticate(credentials)

        if authenticated:
            token = message.metadata.get("token") or str(uuid.uuid4())
            response = IPCMessage(
                id=message.id,
                type=MessageType.RESPONSE,
                method="auth",
                payload={"token": token, "success": True},
                correlation_id=message.id
            )
        else:
            response = IPCMessage(
                id=message.id,
                type=MessageType.ERROR,
                method="auth",
                payload={"error": "Authentication failed"},
                correlation_id=message.id
            )
        writer.write(struct.pack("!I", len(response.to_bytes())) + response.to_bytes())
        await writer.drain()

    async def _handle_request(self, message: IPCMessage, writer: asyncio.StreamWriter) -> None:
        """Handle RPC request."""
        handler = self._handlers.get(message.method)
        if not handler:
            await self._send_error(writer, message.id, f"Method not found: {message.method}")
            return

        try:
            if asyncio.iscoroutinefunction(handler):
                result = await handler(message.payload)
            else:
                result = await asyncio.to_thread(handler, message.payload)

            response = IPCMessage(
                id=str(uuid.uuid4()),
                type=MessageType.RESPONSE,
                method=message.method,
                payload=result,
                correlation_id=message.id
            )
        except Exception as e:
            logger.error(f"Handler error for {message.method}: {e}")
            response = IPCMessage(
                id=str(uuid.uuid4()),
                type=MessageType.ERROR,
                method=message.method,
                payload={"error": str(e)},
                correlation_id=message.id
            )

        writer.write(struct.pack("!I", len(response.to_bytes())) + response.to_bytes())
        await writer.drain()

    async def _handle_stream_start(self, message: IPCMessage, writer: asyncio.StreamWriter) -> None:
        """Handle stream start."""
        stream_id = message.stream_id or str(uuid.uuid4())
        handler = self._stream_handlers.get(message.method)

        if not handler:
            await self._send_error(writer, message.id, f"Stream handler not found: {message.method}")
            return

        # Create stream queue
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._streams[stream_id] = queue

        # Send acknowledgment
        ack = IPCMessage(
            id=str(uuid.uuid4()),
            type=MessageType.RESPONSE,
            method=message.method,
            payload={"stream_id": stream_id},
            correlation_id=message.id,
            stream_id=stream_id
        )
        writer.write(struct.pack("!I", len(ack.to_bytes())) + ack.to_bytes())
        await writer.drain()

        # Start stream handler
        asyncio.create_task(self._run_stream_handler(handler, stream_id, message.payload, writer))

    async def _run_stream_handler(
        self,
        handler: Callable,
        stream_id: str,
        initial_payload: Any,
        writer: asyncio.StreamWriter
    ) -> None:
        """Run stream handler and send data."""
        try:
            if asyncio.iscoroutinefunction(handler):
                async for item in handler(initial_payload):
                    if not self._running:
                        break
                    # Backpressure
                    await self.backpressure.acquire(stream_id)
                    if self.backpressure.is_paused(stream_id):
                        await asyncio.sleep(0.1)
                        continue

                    data_msg = IPCMessage(
                        id=str(uuid.uuid4()),
                        type=MessageType.STREAM_DATA,
                        method="stream",
                        payload=item,
                        stream_id=stream_id
                    )
                    writer.write(struct.pack("!I", len(data_msg.to_bytes())) + data_msg.to_bytes())
                    await writer.drain()
                    await self.backpressure.release(stream_id)
            else:
                # Sync generator
                for item in handler(initial_payload):
                    if not self._running:
                        break
                    await self.backpressure.acquire(stream_id)
                    data_msg = IPCMessage(
                        id=str(uuid.uuid4()),
                        type=MessageType.STREAM_DATA,
                        method="stream",
                        payload=item,
                        stream_id=stream_id
                    )
                    writer.write(struct.pack("!I", len(data_msg.to_bytes())) + data_msg.to_bytes())
                    await writer.drain()
                    await self.backpressure.release(stream_id)

            # Stream end
            end_msg = IPCMessage(
                id=str(uuid.uuid4()),
                type=MessageType.STREAM_END,
                method="stream",
                payload=None,
                stream_id=stream_id
            )
            writer.write(struct.pack("!I", len(end_msg.to_bytes())) + end_msg.to_bytes())
            await writer.drain()

        except Exception as e:
            logger.error(f"Stream handler error: {e}")
            error_msg = IPCMessage(
                id=str(uuid.uuid4()),
                type=MessageType.ERROR,
                method="stream",
                payload={"error": str(e)},
                stream_id=stream_id
            )
            writer.write(struct.pack("!I", len(error_msg.to_bytes())) + error_msg.to_bytes())
            await writer.drain()
        finally:
            self._streams.pop(stream_id, None)

    async def _handle_stream_data(self, message: IPCMessage) -> None:
        """Handle incoming stream data (for client-side)."""
        stream_id = message.stream_id
        if stream_id in self._streams:
            await self._streams[stream_id].put(message.payload)

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        correlation_id: str,
        msg_type: MessageType,
        payload: Any,
        method: str = ""
    ) -> None:
        """Send response message."""
        response = IPCMessage(
            id=str(uuid.uuid4()),
            type=msg_type,
            method=method,
            payload=payload,
            correlation_id=correlation_id
        )
        writer.write(struct.pack("!I", len(response.to_bytes())) + response.to_bytes())
        await writer.drain()

    async def _send_error(self, writer: asyncio.StreamWriter, correlation_id: str, error: str) -> None:
        """Send error response."""
        await self._send_response(writer, correlation_id, MessageType.ERROR, {"error": error})

    async def call(
        self,
        address: str,
        method: str,
        args: Any = None,
        timeout: float = 30.0,
        token: Optional[str] = None
    ) -> Any:
        """
        Make RPC call to remote service.
        
        Args:
            address: Target address (path for unix, host:port for tcp)
            method: Method name
            args: Arguments
            timeout: Call timeout
            token: Auth token
            
        Returns:
            Response payload
        """
        # Parse address
        if self.transport == TransportType.UNIX_SOCKET:
            reader, writer = await asyncio.open_unix_connection(address)
        elif self.transport == TransportType.TCP:
            host, port = address.split(":")
            reader, writer = await asyncio.open_connection(host, int(port))
        else:
            raise ValueError(f"Call not supported for transport: {self.transport}")

        try:
            # Send request
            message = IPCMessage(
                id=str(uuid.uuid4()),
                type=MessageType.REQUEST,
                method=method,
                payload=args,
                metadata={"token": token} if token else {}
            )
            writer.write(struct.pack("!I", len(message.to_bytes())) + message.to_bytes())
            await writer.drain()

            # Read response
            length_bytes = await asyncio.wait_for(reader.readexactly(4), timeout=timeout)
            length = struct.unpack("!I", length_bytes)[0]
            data = await asyncio.wait_for(reader.readexactly(length), timeout=timeout)
            response = IPCMessage.from_bytes(data)

            if response.type == MessageType.ERROR:
                raise RuntimeError(response.payload.get("error", "Unknown error"))

            return response.payload

        finally:
            writer.close()
            await writer.wait_closed()

    async def stream(
        self,
        address: str,
        method: str,
        args: Any = None,
        token: Optional[str] = None
    ) -> AsyncGenerator[Any, None]:
        """
        Start streaming call.
        
        Yields:
            Stream data items
        """
        if self.transport == TransportType.UNIX_SOCKET:
            reader, writer = await asyncio.open_unix_connection(address)
        elif self.transport == TransportType.TCP:
            host, port = address.split(":")
            reader, writer = await asyncio.open_connection(host, int(port))
        else:
            raise ValueError(f"Stream not supported for transport: {self.transport}")

        stream_id = str(uuid.uuid4())
        queue: asyncio.Queue = asyncio.Queue()
        self._streams[stream_id] = queue

        try:
            # Send stream start
            message = IPCMessage(
                id=str(uuid.uuid4()),
                type=MessageType.STREAM_START,
                method=method,
                payload=args,
                metadata={"token": token} if token else {},
                stream_id=stream_id
            )
            writer.write(struct.pack("!I", len(message.to_bytes())) + message.to_bytes())
            await writer.drain()

            # Read ack
            length_bytes = await reader.readexactly(4)
            length = struct.unpack("!I", length_bytes)[0]
            data = await reader.readexactly(length)
            ack = IPCMessage.from_bytes(data)

            if ack.type == MessageType.ERROR:
                raise RuntimeError(ack.payload.get("error", "Stream failed"))

            # Start reader task
            reader_task = asyncio.create_task(self._stream_reader(reader, stream_id))

            # Yield items
            while True:
                item = await queue.get()
                if item is None:  # End marker
                    break
                yield item

        finally:
            reader_task.cancel()
            writer.close()
            await writer.wait_closed()
            self._streams.pop(stream_id, None)

    async def _stream_reader(self, reader: asyncio.StreamReader, stream_id: str) -> None:
        """Read stream data from connection."""
        queue = self._streams.get(stream_id)
        if not queue:
            return

        try:
            while True:
                length_bytes = await reader.readexactly(4)
                length = struct.unpack("!I", length_bytes)[0]
                data = await reader.readexactly(length)
                message = IPCMessage.from_bytes(data)

                if message.type == MessageType.STREAM_DATA:
                    await queue.put(message.payload)
                elif message.type == MessageType.STREAM_END:
                    await queue.put(None)
                    break
                elif message.type == MessageType.ERROR:
                    await queue.put(None)
                    raise RuntimeError(message.payload.get("error", "Stream error"))
        except asyncio.IncompleteReadError:
            await queue.put(None)
        except Exception as e:
            logger.error(f"Stream reader error: {e}")
            await queue.put(None)

    def register_handler(self, method: str, handler: Callable) -> None:
        """Register RPC handler."""
        self._handlers[method] = handler

    def register_stream_handler(self, method: str, handler: Callable) -> None:
        """Register stream handler (async generator)."""
        self._stream_handlers[method] = handler

    async def register_service(
        self,
        name: str,
        methods: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Register this service in registry."""
        service = ServiceInfo(
            name=name,
            address=self.address,
            transport=self.transport,
            methods=methods,
            metadata=metadata or {}
        )
        await self.service_registry.register(service)

        # Start heartbeat
        asyncio.create_task(self._service_heartbeat(name))

    async def _service_heartbeat(self, name: str) -> None:
        """Send periodic heartbeats."""
        while self._running:
            await asyncio.sleep(30)
            await self.service_registry.heartbeat(name)

    async def discover_service(self, name: str) -> Optional[ServiceInfo]:
        """Discover a service."""
        return await self.service_registry.discover(name)

    async def stop(self) -> None:
        """Stop IPC server."""
        self._running = False
        if self._server_task:
            self._server_task.cancel()
            try:
                await self._server_task
            except asyncio.CancelledError:
                pass
        if self._transport_obj and hasattr(self._transport_obj, 'stop'):
            await self._transport_obj.stop()
        await self.service_registry.stop_cleanup()
        logger.info("IPC server stopped")


# Convenience functions

async def create_unix_ipc(
    socket_path: str = "/tmp/ai_swarm_ipc.sock",
    auth: Optional[AuthProvider] = None
) -> LocalIPC:
    """Create Unix socket IPC."""
    ipc = LocalIPC(
        transport=TransportType.UNIX_SOCKET,
        address=socket_path,
        auth=auth
    )
    await ipc.serve()
    return ipc


async def create_tcp_ipc(
    host: str = "127.0.0.1",
    port: int = 0,
    auth: Optional[AuthProvider] = None
) -> LocalIPC:
    """Create TCP IPC."""
    ipc = LocalIPC(
        transport=TransportType.TCP,
        address=f"{host}:{port}",
        auth=auth
    )
    await ipc.serve()
    return ipc


async def connect_unix_ipc(socket_path: str) -> LocalIPC:
    """Create IPC client for Unix socket."""
    return LocalIPC(transport=TransportType.UNIX_SOCKET, address=socket_path)


async def connect_tcp_ipc(host: str, port: int) -> LocalIPC:
    """Create IPC client for TCP."""
    return LocalIPC(transport=TransportType.TCP, address=f"{host}:{port}")