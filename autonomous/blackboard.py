"""
P18-T9: Blackboard - Shared blackboard

Redis pub/sub, topics, TTL, structured messages (JSON Schema)

API:
- post(topic, message)
- subscribe(topic, handler)
- query(topic, filter)
"""

from __future__ import annotations

import abc
import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Pattern
from collections import defaultdict
import re


class MessagePriority(Enum):
    """Message priority."""
    LOW = 0
    NORMAL = 50
    HIGH = 100
    CRITICAL = 200


@dataclass
class BlackboardMessage:
    """Message on the blackboard."""
    message_id: str
    topic: str
    payload: Dict[str, Any]
    priority: MessagePriority = MessagePriority.NORMAL
    sender: str = "system"
    timestamp: float = field(default_factory=time.time)
    ttl_seconds: Optional[float] = None  # Time to live
    schema_version: str = "1.0"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_expired(self) -> bool:
        """Check if message has expired."""
        if self.ttl_seconds is None:
            return False
        return time.time() > self.timestamp + self.ttl_seconds

    def to_json(self) -> str:
        """Serialize to JSON."""
        return json.dumps({
            "message_id": self.message_id,
            "topic": self.topic,
            "payload": self.payload,
            "priority": self.priority.value,
            "sender": self.sender,
            "timestamp": self.timestamp,
            "ttl_seconds": self.ttl_seconds,
            "schema_version": self.schema_version,
            "metadata": self.metadata,
        })

    @classmethod
    def from_json(cls, json_str: str) -> 'BlackboardMessage':
        """Deserialize from JSON."""
        data = json.loads(json_str)
        return cls(
            message_id=data["message_id"],
            topic=data["topic"],
            payload=data["payload"],
            priority=MessagePriority(data["priority"]),
            sender=data["sender"],
            timestamp=data["timestamp"],
            ttl_seconds=data.get("ttl_seconds"),
            schema_version=data.get("schema_version", "1.0"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class TopicSchema:
    """JSON Schema for a topic."""
    topic: str
    schema: Dict[str, Any]  # JSON Schema
    required_fields: List[str] = field(default_factory=list)
    version: str = "1.0"


class BlackboardBackend(abc.ABC):
    """Abstract blackboard backend."""

    @abc.abstractmethod
    async def publish(self, topic: str, message: BlackboardMessage) -> None:
        pass

    @abc.abstractmethod
    async def subscribe(self, topic: str, callback: Callable[[BlackboardMessage], Any]) -> str:
        """Returns subscription ID."""
        pass

    @abc.abstractmethod
    async def unsubscribe(self, subscription_id: str) -> bool:
        pass

    @abc.abstractmethod
    async def query(
        self,
        topic: str,
        filter_dict: Optional[Dict[str, Any]] = None,
        limit: int = 100,
    ) -> List[BlackboardMessage]:
        pass

    @abc.abstractmethod
    async def get_latest(self, topic: str) -> Optional[BlackboardMessage]:
        pass

    @abc.abstractmethod
    async def health_check(self) -> bool:
        pass


class InMemoryBackend(BlackboardBackend):
    """In-memory blackboard backend."""

    def __init__(self):
        self._topics: Dict[str, List[BlackboardMessage]] = defaultdict(list)
        self._subscriptions: Dict[str, Dict[str, Callable]] = defaultdict(dict)  # topic -> sub_id -> callback
        self._schemas: Dict[str, TopicSchema] = {}
        self._lock = asyncio.Lock()
        self._sub_id_counter = 0

    async def publish(self, topic: str, message: BlackboardMessage) -> None:
        async with self._lock:
            # Validate against schema if exists
            if topic in self._schemas:
                self._validate_message(message, self._schemas[topic])

            self._topics[topic].append(message)
            # Keep only last 10000 messages per topic
            if len(self._topics[topic]) > 10000:
                self._topics[topic] = self._topics[topic][-10000:]

            # Notify subscribers
            for sub_id, callback in self._subscriptions[topic].items():
                try:
                    if asyncio.iscoroutinefunction(callback):
                        asyncio.create_task(callback(message))
                    else:
                        callback(message)
                except Exception as e:
                    print(f"[Blackboard] Subscriber {sub_id} error: {e}")

    def _validate_message(self, message: BlackboardMessage, schema: TopicSchema) -> None:
        """Validate message against schema (basic)."""
        try:
            import jsonschema
            jsonschema.validate(message.payload, schema.schema)
        except ImportError:
            pass  # jsonschema not available
        except Exception as e:
            raise ValueError(f"Message validation failed: {e}")

    async def subscribe(self, topic: str, callback: Callable[[BlackboardMessage], Any]) -> str:
        async with self._lock:
            self._sub_id_counter += 1
            sub_id = f"sub_{self._sub_id_counter}_{uuid.uuid4().hex[:8]}"
            self._subscriptions[topic][sub_id] = callback
            return sub_id

    async def unsubscribe(self, subscription_id: str) -> bool:
        async with self._lock:
            for topic in self._subscriptions:
                if subscription_id in self._subscriptions[topic]:
                    del self._subscriptions[topic][subscription_id]
                    return True
            return False

    async def query(
        self,
        topic: str,
        filter_dict: Optional[Dict[str, Any]] = None,
        limit: int = 100,
    ) -> List[BlackboardMessage]:
        async with self._lock:
            messages = self._topics.get(topic, [])
            
            # Filter expired
            messages = [m for m in messages if not m.is_expired()]

            # Apply filter
            if filter_dict:
                filtered = []
                for msg in messages:
                    match = True
                    for key, value in filter_dict.items():
                        if key not in msg.payload or msg.payload[key] != value:
                            match = False
                            break
                    if match:
                        filtered.append(msg)
                messages = filtered

            # Sort by timestamp (newest first) and limit
            messages.sort(key=lambda m: m.timestamp, reverse=True)
            return messages[:limit]

    async def get_latest(self, topic: str) -> Optional[BlackboardMessage]:
        async with self._lock:
            messages = self._topics.get(topic, [])
            valid = [m for m in messages if not m.is_expired()]
            return valid[-1] if valid else None

    async def health_check(self) -> bool:
        return True

    def register_schema(self, schema: TopicSchema) -> None:
        """Register a topic schema."""
        self._schemas[schema.topic] = schema


class RedisBackend(BlackboardBackend):
    """Redis-backed blackboard (requires redis-py)."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        key_prefix: str = "blackboard",
        max_connections: int = 10,
    ):
        self.redis_url = redis_url
        self.key_prefix = key_prefix
        self._redis = None
        self._pubsub = None
        self._subscriptions: Dict[str, str] = {}  # sub_id -> topic
        self._callbacks: Dict[str, Callable] = {}  # sub_id -> callback
        self._listener_task: Optional[asyncio.Task] = None

    async def _get_redis(self):
        if self._redis is None:
            try:
                import redis.asyncio as redis
                self._redis = redis.from_url(self.redis_url, max_connections=max_connections)
            except ImportError:
                raise RuntimeError("redis-py not installed. Run: pip install redis")
        return self._redis

    def _topic_key(self, topic: str) -> str:
        return f"{self.key_prefix}:topic:{topic}"

    def _schema_key(self, topic: str) -> str:
        return f"{self.key_prefix}:schema:{topic}"

    async def publish(self, topic: str, message: BlackboardMessage) -> None:
        r = await self._get_redis()
        topic_key = self._topic_key(topic)

        # Store message in list (trim to 10000)
        await r.lpush(topic_key, message.to_json())
        await r.ltrim(topic_key, 0, 9999)

        # Publish to pub/sub for real-time subscribers
        await r.publish(f"{self.key_prefix}:pubsub:{topic}", message.to_json())

    async def subscribe(self, topic: str, callback: Callable[[BlackboardMessage], Any]) -> str:
        r = await self._get_redis()
        sub_id = f"sub_{uuid.uuid4().hex[:12]}"
        self._subscriptions[sub_id] = topic
        self._callbacks[sub_id] = callback

        # Start listener if not running
        if self._listener_task is None or self._listener_task.done():
            self._listener_task = asyncio.create_task(self._listen())

        # Subscribe to pub/sub
        pubsub = r.pubsub()
        await pubsub.subscribe(f"{self.key_prefix}:pubsub:{topic}")

        return sub_id

    async def _listen(self):
        r = await self._get_redis()
        pubsub = r.pubsub()
        
        # Subscribe to all topics we're interested in
        topics = set(self._subscriptions.values())
        for topic in topics:
            await pubsub.subscribe(f"{self.key_prefix}:pubsub:{topic}")

        try:
            async for message in pubsub.listen():
                if message["type"] == "message":
                    data = message["data"]
                    if isinstance(data, bytes):
                        data = data.decode()
                    
                    try:
                        msg = BlackboardMessage.from_json(data)
                        topic = msg.topic
                        
                        # Find matching subscriptions
                        for sub_id, sub_topic in self._subscriptions.items():
                            if sub_topic == topic:
                                callback = self._callbacks.get(sub_id)
                                if callback:
                                    try:
                                        if asyncio.iscoroutinefunction(callback):
                                            await callback(msg)
                                        else:
                                            callback(msg)
                                    except Exception as e:
                                        print(f"[Blackboard] Callback error: {e}")
                    except Exception as e:
                        print(f"[Blackboard] Message parse error: {e}")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[Blackboard] Listener error: {e}")

    async def unsubscribe(self, subscription_id: str) -> bool:
        if subscription_id in self._subscriptions:
            topic = self._subscriptions.pop(subscription_id)
            self._callbacks.pop(subscription_id, None)
            # Note: Redis pub/sub doesn't easily support unsubscribe per pattern
            # Would need to restart listener or use different approach
            return True
        return False

    async def query(
        self,
        topic: str,
        filter_dict: Optional[Dict[str, Any]] = None,
        limit: int = 100,
    ) -> List[BlackboardMessage]:
        r = await self._get_redis()
        topic_key = self._topic_key(topic)
        
        # Get messages from list
        messages_json = await r.lrange(topic_key, 0, limit - 1)
        messages = []
        for msg_json in messages_json:
            try:
                msg = BlackboardMessage.from_json(msg_json)
                if not msg.is_expired():
                    if filter_dict:
                        match = all(msg.payload.get(k) == v for k, v in filter_dict.items())
                        if match:
                            messages.append(msg)
                    else:
                        messages.append(msg)
            except Exception:
                continue
        
        return messages

    async def get_latest(self, topic: str) -> Optional[BlackboardMessage]:
        r = await self._get_redis()
        topic_key = self._topic_key(topic)
        msg_json = await r.lindex(topic_key, 0)
        if msg_json:
            try:
                msg = BlackboardMessage.from_json(msg_json)
                if not msg.is_expired():
                    return msg
            except Exception:
                pass
        return None

    async def health_check(self) -> bool:
        try:
            r = await self._get_redis()
            await r.ping()
            return True
        except Exception:
            return False

    async def register_schema(self, schema: TopicSchema) -> None:
        r = await self._get_redis()
        await r.set(self._schema_key(schema.topic), json.dumps(schema.schema))


class Blackboard:
    """
    Shared blackboard for agent communication.
    
    Features:
    - Topic-based pub/sub
    - Message TTL
    - JSON Schema validation
    - Query with filters
    - Multiple backends (in-memory, Redis)
    
    API:
    - post(topic, message) -> message_id
    - subscribe(topic, handler) -> subscription_id
    - query(topic, filter) -> List[Message]
    - get_latest(topic) -> Message
    """

    def __init__(
        self,
        backend: Optional[BlackboardBackend] = None,
        default_ttl_seconds: Optional[float] = 3600.0,  # 1 hour
        on_message: Optional[Callable[[BlackboardMessage], Any]] = None,
    ):
        self.backend = backend or InMemoryBackend()
        self.default_ttl_seconds = default_ttl_seconds
        self.on_message = on_message

        self._subscriptions: Dict[str, str] = {}  # sub_id -> topic
        self._topic_schemas: Dict[str, TopicSchema] = {}

    async def post(
        self,
        topic: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL,
        sender: str = "system",
        ttl_seconds: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Post a message to a topic.
        
        Returns:
            message_id
        """
        message = BlackboardMessage(
            message_id=f"msg_{uuid.uuid4().hex[:12]}",
            topic=topic,
            payload=payload,
            priority=priority,
            sender=sender,
            ttl_seconds=ttl_seconds or self.default_ttl_seconds,
            metadata=metadata or {},
        )

        await self.backend.publish(topic, message)

        if self.on_message:
            if asyncio.iscoroutinefunction(self.on_message):
                await self.on_message(message)
            else:
                self.on_message(message)

        return message.message_id

    async def subscribe(
        self,
        topic: str,
        handler: Callable[[BlackboardMessage], Any],
    ) -> str:
        """
        Subscribe to a topic.
        
        Returns:
            subscription_id
        """
        sub_id = await self.backend.subscribe(topic, handler)
        self._subscriptions[sub_id] = topic
        return sub_id

    async def unsubscribe(self, subscription_id: str) -> bool:
        """Unsubscribe from a topic."""
        success = await self.backend.unsubscribe(subscription_id)
        if success:
            self._subscriptions.pop(subscription_id, None)
        return success

    async def query(
        self,
        topic: str,
        filter_dict: Optional[Dict[str, Any]] = None,
        limit: int = 100,
    ) -> List[BlackboardMessage]:
        """Query messages from a topic."""
        return await self.backend.query(topic, filter_dict, limit)

    async def get_latest(self, topic: str) -> Optional[BlackboardMessage]:
        """Get the latest message from a topic."""
        return await self.backend.get_latest(topic)

    def register_schema(self, schema: TopicSchema) -> None:
        """Register a JSON schema for a topic."""
        self._topic_schemas[schema.topic] = schema
        if hasattr(self.backend, 'register_schema'):
            self.backend.register_schema(schema)

    def get_schema(self, topic: str) -> Optional[TopicSchema]:
        """Get registered schema for a topic."""
        return self._topic_schemas.get(topic)

    # -------------------------------------------------------------------------
    # Convenience Methods
    # -------------------------------------------------------------------------

    async def request_response(
        self,
        request_topic: str,
        response_topic: str,
        payload: Dict[str, Any],
        timeout: float = 30.0,
    ) -> Optional[BlackboardMessage]:
        """Send request and wait for response."""
        correlation_id = f"req_{uuid.uuid4().hex[:8]}"
        payload["correlation_id"] = correlation_id
        payload["response_topic"] = response_topic

        # Subscribe to response
        future = asyncio.Future()
        
        async def response_handler(msg: BlackboardMessage):
            if msg.payload.get("correlation_id") == correlation_id:
                future.set_result(msg)

        sub_id = await self.subscribe(response_topic, response_handler)

        try:
            # Send request
            await self.post(request_topic, payload)
            
            # Wait for response
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            await self.unsubscribe(sub_id)

    async def broadcast(
        self,
        topic: str,
        payload: Dict[str, Any],
        **kwargs,
    ) -> List[str]:
        """Broadcast to multiple topics (if topic is a pattern)."""
        # For now, single topic
        msg_id = await self.post(topic, payload, **kwargs)
        return [msg_id]

    # -------------------------------------------------------------------------
    # Management
    # -------------------------------------------------------------------------

    def get_subscriptions(self) -> Dict[str, str]:
        """Get active subscriptions."""
        return self._subscriptions.copy()

    async def health_check(self) -> bool:
        """Check backend health."""
        return await self.backend.health_check()


# -------------------------------------------------------------------------
# Convenience Functions
# -------------------------------------------------------------------------

def create_blackboard(
    backend_type: str = "memory",
    redis_url: str = "redis://localhost:6379",
    **kwargs,
) -> Blackboard:
    """Create a blackboard with specified backend."""
    if backend_type == "redis":
        backend = RedisBackend(redis_url)
    else:
        backend = InMemoryBackend()
    return Blackboard(backend, **kwargs)


if __name__ == "__main__":
    import asyncio

    async def demo():
        print("Blackboard Demo")
        print("="*60)

        board = create_blackboard("memory")

        # Register schema
        board.register_schema(TopicSchema(
            topic="tasks",
            schema={
                "type": "object",
                "required": ["task_id", "action"],
                "properties": {
                    "task_id": {"type": "string"},
                    "action": {"type": "string"},
                    "params": {"type": "object"},
                },
            },
        ))

        # Subscribe
        received = []

        async def handler(msg: BlackboardMessage):
            received.append(msg)
            print(f"Received: {msg.topic} - {msg.payload}")

        sub_id = await board.subscribe("tasks", handler)
        print(f"Subscribed: {sub_id}")

        # Post messages
        for i in range(3):
            await board.post("tasks", {
                "task_id": f"task_{i}",
                "action": "process",
                "params": {"value": i * 10},
            })

        await asyncio.sleep(0.1)

        # Query
        messages = await board.query("tasks", {"action": "process"})
        print(f"\nQuery results: {len(messages)} messages")

        # Get latest
        latest = await board.get_latest("tasks")
        print(f"Latest: {latest.payload if latest else None}")

        # Request-response
        print("\n--- Request/Response ---")
        response = await board.request_response(
            "requests",
            "responses",
            {"action": "compute", "data": [1, 2, 3]},
            timeout=1.0,
        )
        print(f"Response: {response}")

        await board.unsubscribe(sub_id)

    asyncio.run(demo())