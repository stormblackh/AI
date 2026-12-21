#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A2A v1 Protocol Implementation (Wave 1 - Agent D)
Agent-to-Agent communication protocol with Agent Card, Task/Message handling,
Push Notifications, Discovery, and Client.
"""
import asyncio
import json
import logging
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Optional, Union
from urllib.parse import urljoin

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None

try:
    from pydantic import BaseModel, Field, validator
    from pydantic.json_schema import model_json_schema
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    BaseModel = object
    Field = lambda *a, **k: None
    model_json_schema = lambda *a, **k: {}
    validator = lambda *a, **k: (lambda f: f)

logger = logging.getLogger(__name__)

# ============================================================
# Enums
# ============================================================
class TaskState(Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    INPUT_REQUIRED = "input-required"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"

class MessageRole(Enum):
    USER = "user"
    AGENT = "agent"

class PushNotificationAuthType(Enum):
    NONE = "none"
    BEARER = "bearer"
    BASIC = "basic"
    API_KEY = "api-key"

# ============================================================
# Data Models (Pydantic-based for validation)
# ============================================================
if PYDANTIC_AVAILABLE:
    class AgentSkill(BaseModel):
        id: str
        name: str
        description: str
        tags: list[str] = Field(default_factory=list)
        examples: list[str] = Field(default_factory=list)
        input_modes: list[str] = Field(default_factory=list)
        output_modes: list[str] = Field(default_factory=list)

    class AgentAuth(BaseModel):
        type: PushNotificationAuthType = PushNotificationAuthType.NONE
        credentials: Optional[str] = None

    class AgentCard(BaseModel):
        name: str
        description: str
        version: str
        url: str
        capabilities: dict = Field(default_factory=dict)
        skills: list[AgentSkill] = Field(default_factory=list)
        auth: Optional[AgentAuth] = None
        provider: Optional[dict] = None
        documentation_url: Optional[str] = None

    class TaskId(BaseModel):
        id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    class MessageId(BaseModel):
        id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    class TextPart(BaseModel):
        type: str = "text"
        text: str

    class FilePart(BaseModel):
        type: str = "file"
        file: dict  # {name, mime_type, bytes or uri}

    class DataPart(BaseModel):
        type: str = "data"
        data: dict

    MessagePart = Union[TextPart, FilePart, DataPart]

    class Message(BaseModel):
        role: MessageRole
        parts: list[MessagePart]
        message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        context_id: Optional[str] = None
        task_id: Optional[str] = None

    class TaskStatus(BaseModel):
        state: TaskState
        message: Optional[Message] = None
        timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    class TaskArtifact(BaseModel):
        artifact_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        name: str
        description: Optional[str] = None
        parts: list[MessagePart]
        metadata: dict = Field(default_factory=dict)

    class Task(BaseModel):
        id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        context_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        status: TaskStatus
        artifacts: list[TaskArtifact] = Field(default_factory=list)
        history: list[Message] = Field(default_factory=list)
        metadata: dict = Field(default_factory=dict)

    class SendTaskRequest(BaseModel):
        id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        params: "TaskSendParams"

    class TaskSendParams(BaseModel):
        id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        message: Message
        history_length: Optional[int] = None
        metadata: dict = Field(default_factory=dict)

    class SendTaskResponse(BaseModel):
        id: str
        result: Task
        jsonrpc: str = "2.0"

    class GetTaskRequest(BaseModel):
        id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        params: "TaskQueryParams"

    class TaskQueryParams(BaseModel):
        id: str
        history_length: Optional[int] = None

    class GetTaskResponse(BaseModel):
        id: str
        result: Task
        jsonrpc: str = "2.0"

    class CancelTaskRequest(BaseModel):
        id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        params: "TaskIdParams"

    class TaskIdParams(BaseModel):
        id: str

    class CancelTaskResponse(BaseModel):
        id: str
        result: Task
        jsonrpc: str = "2.0"

    class PushNotificationConfig(BaseModel):
        url: str
        token: Optional[str] = None
        auth: Optional[AgentAuth] = None

    class SetPushNotificationRequest(BaseModel):
        id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        params: "SetPushNotificationParams"

    class SetPushNotificationParams(BaseModel):
        task_id: str
        push_notification_config: PushNotificationConfig

    class GetPushNotificationRequest(BaseModel):
        id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        params: "GetPushNotificationParams"

    class GetPushNotificationParams(BaseModel):
        task_id: str

    class PushNotificationResponse(BaseModel):
        id: str
        result: PushNotificationConfig
        jsonrpc: str = "2.0"

    class TaskStatusUpdateEvent(BaseModel):
        task_id: str
        context_id: str
        status: TaskStatus
        final: bool = False

    class TaskArtifactUpdateEvent(BaseModel):
        task_id: str
        context_id: str
        artifact: TaskArtifact
        append: bool = False
        last_chunk: bool = True

else:
    # Fallback dataclasses without pydantic
    @dataclass
    class AgentSkill:
        id: str
        name: str
        description: str
        tags: list[str] = field(default_factory=list)
        examples: list[str] = field(default_factory=list)
        input_modes: list[str] = field(default_factory=list)
        output_modes: list[str] = field(default_factory=list)

    @dataclass
    class AgentAuth:
        type: PushNotificationAuthType = PushNotificationAuthType.NONE
        credentials: Optional[str] = None

    @dataclass
    class AgentCard:
        name: str
        description: str
        version: str
        url: str
        capabilities: dict = field(default_factory=dict)
        skills: list[AgentSkill] = field(default_factory=list)
        auth: Optional[AgentAuth] = None
        provider: Optional[dict] = None
        documentation_url: Optional[str] = None

    @dataclass
    class TextPart:
        type: str = "text"
        text: str

    @dataclass
    class FilePart:
        type: str = "file"
        file: dict

    @dataclass
    class DataPart:
        type: str = "data"
        data: dict

    MessagePart = Union[TextPart, FilePart, DataPart]

    @dataclass
    class Message:
        role: MessageRole
        parts: list[MessagePart]
        message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
        context_id: Optional[str] = None
        task_id: Optional[str] = None

    @dataclass
    class TaskStatus:
        state: TaskState
        message: Optional[Message] = None
        timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @dataclass
    class TaskArtifact:
        artifact_id: str = field(default_factory=lambda: str(uuid.uuid4()))
        name: str
        description: Optional[str] = None
        parts: list[MessagePart] = field(default_factory=list)
        metadata: dict = field(default_factory=dict)

    @dataclass
    class Task:
        id: str = field(default_factory=lambda: str(uuid.uuid4()))
        context_id: str = field(default_factory=lambda: str(uuid.uuid4()))
        status: TaskStatus = field(default_factory=lambda: TaskStatus(state=TaskState.SUBMITTED))
        artifacts: list[TaskArtifact] = field(default_factory=list)
        history: list[Message] = field(default_factory=list)
        metadata: dict = field(default_factory=dict)

    @dataclass
    class TaskSendParams:
        id: str = field(default_factory=lambda: str(uuid.uuid4()))
        message: Message = None
        history_length: Optional[int] = None
        metadata: dict = field(default_factory=dict)

    @dataclass
    class SendTaskRequest:
        id: str = field(default_factory=lambda: str(uuid.uuid4()))
        params: TaskSendParams = None

    @dataclass
    class SendTaskResponse:
        id: str
        result: Task
        jsonrpc: str = "2.0"

    @dataclass
    class TaskQueryParams:
        id: str
        history_length: Optional[int] = None

    @dataclass
    class GetTaskRequest:
        id: str = field(default_factory=lambda: str(uuid.uuid4()))
        params: TaskQueryParams = None

    @dataclass
    class GetTaskResponse:
        id: str
        result: Task
        jsonrpc: str = "2.0"

    @dataclass
    class TaskIdParams:
        id: str

    @dataclass
    class CancelTaskRequest:
        id: str = field(default_factory=lambda: str(uuid.uuid4()))
        params: TaskIdParams = None

    @dataclass
    class CancelTaskResponse:
        id: str
        result: Task
        jsonrpc: str = "2.0"

    @dataclass
    class PushNotificationConfig:
        url: str
        token: Optional[str] = None
        auth: Optional[AgentAuth] = None

    @dataclass
    class SetPushNotificationParams:
        task_id: str
        push_notification_config: PushNotificationConfig

    @dataclass
    class SetPushNotificationRequest:
        id: str = field(default_factory=lambda: str(uuid.uuid4()))
        params: SetPushNotificationParams = None

    @dataclass
    class GetPushNotificationParams:
        task_id: str

    @dataclass
    class GetPushNotificationRequest:
        id: str = field(default_factory=lambda: str(uuid.uuid4()))
        params: GetPushNotificationParams = None

    @dataclass
    class PushNotificationResponse:
        id: str
        result: PushNotificationConfig
        jsonrpc: str = "2.0"

    @dataclass
    class TaskStatusUpdateEvent:
        task_id: str
        context_id: str
        status: TaskStatus
        final: bool = False

    @dataclass
    class TaskArtifactUpdateEvent:
        task_id: str
        context_id: str
        artifact: TaskArtifact
        append: bool = False
        last_chunk: bool = True

# ============================================================
# Agent Card Management
# ============================================================
class AgentCardManager:
    """Manages agent card discovery and serving."""
    
    WELL_KNOWN_PATH = "/.well-known/agent-card.json"
    
    def __init__(self, agent_card: AgentCard):
        self.agent_card = agent_card
        self._card_cache: Optional[dict] = None

    def get_card(self) -> AgentCard:
        return self.agent_card

    def to_json(self) -> dict:
        if PYDANTIC_AVAILABLE:
            return self.agent_card.model_dump()
        return asdict(self.agent_card)

    def to_json_string(self) -> str:
        return json.dumps(self.to_json(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, data: dict) -> "AgentCardManager":
        if PYDANTIC_AVAILABLE:
            card = AgentCard(**data)
        else:
            card = AgentCard(**data)
        return cls(card)

    @classmethod
    def from_file(cls, path: str) -> "AgentCardManager":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_json(data)

    def serve_card(self) -> dict:
        """Return card data for HTTP serving at /.well-known/agent-card.json"""
        return self.to_json()

# ============================================================
# Task Manager
# ============================================================
class TaskManager:
    """Manages task lifecycle and state."""
    
    def __init__(self):
        self._tasks: dict[str, Task] = {}
        self._push_configs: dict[str, PushNotificationConfig] = {}
        self._event_handlers: list[Callable] = []

    def create_task(self, message: Message, metadata: Optional[dict] = None) -> Task:
        task = Task(
            message=message,
            status=TaskStatus(state=TaskState.SUBMITTED),
            metadata=metadata or {}
        )
        if message.context_id:
            task.context_id = message.context_id
        if message.task_id:
            task.id = message.task_id
        self._tasks[task.id] = task
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    def update_task_status(self, task_id: str, status: TaskStatus) -> Optional[Task]:
        task = self._tasks.get(task_id)
        if task:
            task.status = status
            self._emit_event(TaskStatusUpdateEvent(
                task_id=task.id,
                context_id=task.context_id,
                status=status,
                final=status.state in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELED)
            ))
        return task

    def add_artifact(self, task_id: str, artifact: TaskArtifact) -> Optional[Task]:
        task = self._tasks.get(task_id)
        if task:
            task.artifacts.append(artifact)
            self._emit_event(TaskArtifactUpdateEvent(
                task_id=task.id,
                context_id=task.context_id,
                artifact=artifact
            ))
        return task

    def add_message(self, task_id: str, message: Message) -> Optional[Task]:
        task = self._tasks.get(task_id)
        if task:
            task.history.append(message)
        return task

    def cancel_task(self, task_id: str) -> Optional[Task]:
        task = self._tasks.get(task_id)
        if task:
            task.status = TaskStatus(state=TaskState.CANCELED)
            self._emit_event(TaskStatusUpdateEvent(
                task_id=task.id,
                context_id=task.context_id,
                status=task.status,
                final=True
            ))
        return task

    def set_push_config(self, task_id: str, config: PushNotificationConfig) -> None:
        self._push_configs[task_id] = config

    def get_push_config(self, task_id: str) -> Optional[PushNotificationConfig]:
        return self._push_configs.get(task_id)

    def register_event_handler(self, handler: Callable) -> None:
        self._event_handlers.append(handler)

    def _emit_event(self, event: Union[TaskStatusUpdateEvent, TaskArtifactUpdateEvent]) -> None:
        for handler in self._event_handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    asyncio.create_task(handler(event))
                else:
                    handler(event)
            except Exception as e:
                logger.error(f"Event handler error: {e}")

    async def send_push_notification(self, task_id: str, event: dict) -> bool:
        config = self._push_configs.get(task_id)
        if not config or not HTTPX_AVAILABLE:
            return False
        
        try:
            headers = {"Content-Type": "application/json"}
            if config.auth and config.auth.type == PushNotificationAuthType.BEARER:
                headers["Authorization"] = f"Bearer {config.auth.credentials}"
            elif config.auth and config.auth.type == PushNotificationAuthType.API_KEY:
                headers["X-API-Key"] = config.auth.credentials
            
            async with httpx.AsyncClient() as client:
                response = await client.post(config.url, json=event, headers=headers, timeout=30.0)
                return response.status_code < 400
        except Exception as e:
            logger.error(f"Push notification failed: {e}")
            return False

# ============================================================
# A2A Server
# ============================================================
class A2AServer:
    """A2A Protocol Server implementation."""
    
    def __init__(self, agent_card: AgentCard):
        self.card_manager = AgentCardManager(agent_card)
        self.task_manager = TaskManager()
        self._handlers: dict[str, Callable] = {}
        self._running = False

    def register_handler(self, method: str, handler: Callable) -> None:
        self._handlers[method] = handler

    async def handle_send_task(self, request: SendTaskRequest) -> SendTaskResponse:
        params = request.params
        task = self.task_manager.create_task(params.message, params.metadata)
        
        # Process the task (override in subclass or via handler)
        if "send_task" in self._handlers:
            task = await self._handlers["send_task"](task, params.message)
        else:
            # Default: echo back
            task = self.task_manager.update_task_status(
                task.id,
                TaskStatus(state=TaskState.COMPLETED, message=Message(
                    role=MessageRole.AGENT,
                    parts=[TextPart(text=f"Received: {params.message.parts[0].text if params.message.parts else ''}")]
                ))
            )
        
        return SendTaskResponse(id=request.id, result=task)

    async def handle_get_task(self, request: GetTaskRequest) -> GetTaskResponse:
        params = request.params
        task = self.task_manager.get_task(params.id)
        if not task:
            raise ValueError(f"Task not found: {params.id}")
        
        # Limit history if requested
        if params.history_length and params.history_length > 0:
            task = Task(
                **{**task.__dict__, "history": task.history[-params.history_length:]}
            )
        
        return GetTaskResponse(id=request.id, result=task)

    async def handle_cancel_task(self, request: CancelTaskRequest) -> CancelTaskResponse:
        params = request.params
        task = self.task_manager.cancel_task(params.id)
        if not task:
            raise ValueError(f"Task not found: {params.id}")
        return CancelTaskResponse(id=request.id, result=task)

    async def handle_set_push_notification(self, request: SetPushNotificationRequest) -> PushNotificationResponse:
        params = request.params
        self.task_manager.set_push_config(params.task_id, params.push_notification_config)
        return PushNotificationResponse(id=request.id, result=params.push_notification_config)

    async def handle_get_push_notification(self, request: GetPushNotificationRequest) -> PushNotificationResponse:
        params = request.params
        config = self.task_manager.get_push_config(params.task_id)
        if not config:
            raise ValueError(f"Push notification config not found for task: {params.task_id}")
        return PushNotificationResponse(id=request.id, result=config)

    async def handle_request(self, method: str, params: dict, request_id: str) -> dict:
        """Handle incoming JSON-RPC request."""
        try:
            if method == "sendTask":
                request = SendTaskRequest(id=request_id, params=TaskSendParams(**params))
                response = await self.handle_send_task(request)
            elif method == "getTask":
                request = GetTaskRequest(id=request_id, params=TaskQueryParams(**params))
                response = await self.handle_get_task(request)
            elif method == "cancelTask":
                request = CancelTaskRequest(id=request_id, params=TaskIdParams(**params))
                response = await self.handle_cancel_task(request)
            elif method == "setPushNotification":
                request = SetPushNotificationRequest(id=request_id, params=SetPushNotificationParams(**params))
                response = await self.handle_set_push_notification(request)
            elif method == "getPushNotification":
                request = GetPushNotificationRequest(id=request_id, params=GetPushNotificationParams(**params))
                response = await self.handle_get_push_notification(request)
            else:
                raise ValueError(f"Unknown method: {method}")
            
            if PYDANTIC_AVAILABLE:
                return response.model_dump()
            return asdict(response)
        except Exception as e:
            logger.exception(f"Error handling {method}: {e}")
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32603, "message": str(e)}
            }

    def get_agent_card(self) -> dict:
        return self.card_manager.serve_card()

# ============================================================
# A2A Client
# ============================================================
class A2AClient:
    """A2A Protocol Client for calling other agents."""
    
    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self):
        if HTTPX_AVAILABLE:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._client:
            await self._client.aclose()

    def _ensure_client(self):
        if not self._client:
            if not HTTPX_AVAILABLE:
                raise RuntimeError("httpx required for A2AClient. Install: pip install httpx")
            self._client = httpx.AsyncClient(timeout=self.timeout)

    async def _post(self, method: str, params: dict) -> dict:
        self._ensure_client()
        request_id = str(uuid.uuid4())
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params
        }
        response = await self._client.post(self.base_url, json=payload)
        response.raise_for_status()
        return response.json()

    async def get_agent_card(self) -> AgentCard:
        """Fetch agent card from /.well-known/agent-card.json"""
        self._ensure_client()
        card_url = urljoin(self.base_url, AgentCardManager.WELL_KNOWN_PATH)
        response = await self._client.get(card_url)
        response.raise_for_status()
        data = response.json()
        if PYDANTIC_AVAILABLE:
            return AgentCard(**data)
        return AgentCard(**data)

    async def send_task(self, message: Message, 
                        history_length: Optional[int] = None,
                        metadata: Optional[dict] = None) -> Task:
        params = TaskSendParams(
            message=message,
            history_length=history_length,
            metadata=metadata or {}
        )
        result = await self._post("sendTask", params.__dict__ if not PYDANTIC_AVAILABLE else params.model_dump())
        if "result" in result:
            if PYDANTIC_AVAILABLE:
                return Task(**result["result"])
            return Task(**result["result"])
        raise RuntimeError(f"Task failed: {result.get('error')}")

    async def get_task(self, task_id: str, history_length: Optional[int] = None) -> Task:
        params = TaskQueryParams(id=task_id, history_length=history_length)
        result = await self._post("getTask", params.__dict__ if not PYDANTIC_AVAILABLE else params.model_dump())
        if "result" in result:
            if PYDANTIC_AVAILABLE:
                return Task(**result["result"])
            return Task(**result["result"])
        raise RuntimeError(f"Get task failed: {result.get('error')}")

    async def cancel_task(self, task_id: str) -> Task:
        params = TaskIdParams(id=task_id)
        result = await self._post("cancelTask", params.__dict__ if not PYDANTIC_AVAILABLE else params.model_dump())
        if "result" in result:
            if PYDANTIC_AVAILABLE:
                return Task(**result["result"])
            return Task(**result["result"])
        raise RuntimeError(f"Cancel task failed: {result.get('error')}")

    async def set_push_notification(self, task_id: str, config: PushNotificationConfig) -> PushNotificationConfig:
        params = SetPushNotificationParams(task_id=task_id, push_notification_config=config)
        result = await self._post("setPushNotification", params.__dict__ if not PYDANTIC_AVAILABLE else params.model_dump())
        if "result" in result:
            if PYDANTIC_AVAILABLE:
                return PushNotificationConfig(**result["result"])
            return PushNotificationConfig(**result["result"])
        raise RuntimeError(f"Set push notification failed: {result.get('error')}")

    async def get_push_notification(self, task_id: str) -> PushNotificationConfig:
        params = GetPushNotificationParams(task_id=task_id)
        result = await self._post("getPushNotification", params.__dict__ if not PYDANTIC_AVAILABLE else params.model_dump())
        if "result" in result:
            if PYDANTIC_AVAILABLE:
                return PushNotificationConfig(**result["result"])
            return PushNotificationConfig(**result["result"])
        raise RuntimeError(f"Get push notification failed: {result.get('error')}")

# ============================================================
# Discovery
# ============================================================
class AgentDiscovery:
    """Agent discovery via well-known URIs."""
    
    @staticmethod
    async def discover_agent(base_url: str) -> AgentCard:
        """Discover agent by fetching its agent card."""
        async with A2AClient(base_url) as client:
            return await client.get_agent_card()

    @staticmethod
    async def discover_agents(base_urls: list[str]) -> list[AgentCard]:
        """Discover multiple agents concurrently."""
        tasks = [AgentDiscovery.discover_agent(url) for url in base_urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [r for r in results if not isinstance(r, Exception)]

# ============================================================
# Example Usage
# ============================================================
def create_example_agent_card() -> AgentCard:
    """Create an example agent card."""
    return AgentCard(
        name="Example A2A Agent",
        description="An example A2A v1 compliant agent",
        version="1.0.0",
        url="http://localhost:8001",
        capabilities={
            "streaming": True,
            "push_notifications": True,
            "state_transition_history": True
        },
        skills=[
            AgentSkill(
                id="echo",
                name="Echo",
                description="Echo back the input message",
                tags=["utility"],
                examples=["echo hello", "echo world"],
                input_modes=["text"],
                output_modes=["text"]
            ),
            AgentSkill(
                id="calculate",
                name="Calculate",
                description="Perform basic calculations",
                tags=["math"],
                examples=["calculate 2+2", "calculate 10*5"],
                input_modes=["text"],
                output_modes=["text"]
            )
        ],
        auth=AgentAuth(type=PushNotificationAuthType.NONE),
        provider={"name": "Example Corp", "url": "https://example.com"},
        documentation_url="https://example.com/docs"
    )

async def example_server():
    """Run example A2A server."""
    card = create_example_agent_card()
    server = A2AServer(card)
    
    @server.register_handler("send_task")
    async def handle_send_task(task: Task, message: Message) -> Task:
        # Process message
        text = message.parts[0].text if message.parts else ""
        
        if text.startswith("echo "):
            response_text = text[5:]
        elif text.startswith("calculate "):
            try:
                response_text = str(eval(text[10:]))
            except Exception:
                response_text = "Invalid calculation"
        else:
            response_text = f"Unknown command: {text}"
        
        # Update task status
        task = server.task_manager.update_task_status(
            task.id,
            TaskStatus(
                state=TaskState.COMPLETED,
                message=Message(
                    role=MessageRole.AGENT,
                    parts=[TextPart(text=response_text)]
                )
            )
        )
        return task

    print(f"Agent Card: {server.get_agent_card()}")
    print("A2A Server ready (example implementation)")

async def example_client():
    """Run example A2A client."""
    async with A2AClient("http://localhost:8001") as client:
        card = await client.get_agent_card()
        print(f"Discovered agent: {card.name} v{card.version}")
        
        # Send a task
        message = Message(
            role=MessageRole.USER,
            parts=[TextPart(text="echo Hello A2A!")]
        )
        task = await client.send_task(message)
        print(f"Task result: {task.status.message.parts[0].text if task.status.message else 'No response'}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Run example
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "client":
        asyncio.run(example_client())
    else:
        asyncio.run(example_server())