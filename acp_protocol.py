#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ACP Protocol Implementation (Wave 1 - Agent D)
Agent Communication Protocol with Agent Cards, Conversation/Turn/Message,
Handoff with context transfer, Capability Negotiation, and MCP Bridge.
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
from typing import Any, Optional, Union, Generic, TypeVar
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
class ConversationState(Enum):
    ACTIVE = "active"
    ENDED = "ended"
    TRANSFERRED = "transferred"
    PAUSED = "paused"

class MessageType(Enum):
    TEXT = "text"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    HANDOFF = "handoff"
    SYSTEM = "system"

class HandoffStatus(Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    COMPLETED = "completed"
    FAILED = "failed"

# ============================================================
# Data Models
# ============================================================
if PYDANTIC_AVAILABLE:
    class AgentCardACP(BaseModel):
        """ACP Agent Card - simplified from A2A"""
        agent_id: str
        name: str
        description: str
        version: str
        capabilities: list[str] = Field(default_factory=list)
        supported_content_types: list[str] = Field(default_factory=lambda: ["text/plain", "application/json"])
        endpoint: str
        metadata: dict = Field(default_factory=dict)

    class MessageContent(BaseModel):
        type: MessageType = MessageType.TEXT
        text: Optional[str] = None
        data: Optional[dict] = None
        tool_name: Optional[str] = None
        tool_args: Optional[dict] = None
        tool_result: Optional[Any] = None

    class MessageACP(BaseModel):
        message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        conversation_id: str
        turn_id: Optional[str] = None
        sender_id: str
        recipient_id: Optional[str] = None
        content: MessageContent
        timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
        metadata: dict = Field(default_factory=dict)

    class Turn(BaseModel):
        turn_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        conversation_id: str
        messages: list[MessageACP] = Field(default_factory=list)
        started_at: str = Field(default_factory=lambda: datetime.now().isoformat())
        ended_at: Optional[str] = None
        active_agent_id: str

    class Conversation(BaseModel):
        conversation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        participants: list[str] = Field(default_factory=list)
        state: ConversationState = ConversationState.ACTIVE
        turns: list[Turn] = Field(default_factory=list)
        created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
        updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
        context: dict = Field(default_factory=dict)
        metadata: dict = Field(default_factory=dict)

    class HandoffContext(BaseModel):
        conversation_id: str
        turn_id: str
        messages: list[MessageACP] = Field(default_factory=list)
        active_agent_id: str
        target_agent_id: str
        reason: str
        context_data: dict = Field(default_factory=dict)

    class HandoffRequest(BaseModel):
        request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        source_agent_id: str
        target_agent_id: str
        conversation_id: str
        context: HandoffContext
        timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    class HandoffResponse(BaseModel):
        request_id: str
        status: HandoffStatus
        target_agent_id: str
        message: Optional[str] = None
        timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    class Capability(BaseModel):
        name: str
        version: str
        description: str
        parameters: dict = Field(default_factory=dict)

    class NegotiateRequest(BaseModel):
        request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
        agent_id: str
        requested_capabilities: list[Capability]
        timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    class NegotiateResponse(BaseModel):
        request_id: str
        agent_id: str
        accepted_capabilities: list[Capability]
        rejected_capabilities: list[Capability] = Field(default_factory=list)
        timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

else:
    @dataclass
    class AgentCardACP:
        agent_id: str
        name: str
        description: str
        version: str
        capabilities: list[str] = field(default_factory=list)
        supported_content_types: list[str] = field(default_factory=lambda: ["text/plain", "application/json"])
        endpoint: str = ""
        metadata: dict = field(default_factory=dict)

    @dataclass
    class MessageContent:
        type: MessageType = MessageType.TEXT
        text: Optional[str] = None
        data: Optional[dict] = None
        tool_name: Optional[str] = None
        tool_args: Optional[dict] = None
        tool_result: Optional[Any] = None

    @dataclass
    class MessageACP:
        message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
        conversation_id: str = ""
        turn_id: Optional[str] = None
        sender_id: str = ""
        recipient_id: Optional[str] = None
        content: MessageContent = None
        timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
        metadata: dict = field(default_factory=dict)

    @dataclass
    class Turn:
        turn_id: str = field(default_factory=lambda: str(uuid.uuid4()))
        conversation_id: str = ""
        messages: list[MessageACP] = field(default_factory=list)
        started_at: str = field(default_factory=lambda: datetime.now().isoformat())
        ended_at: Optional[str] = None
        active_agent_id: str = ""

    @dataclass
    class Conversation:
        conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
        participants: list[str] = field(default_factory=list)
        state: ConversationState = ConversationState.ACTIVE
        turns: list[Turn] = field(default_factory=list)
        created_at: str = field(default_factory=lambda: datetime.now().isoformat())
        updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
        context: dict = field(default_factory=dict)
        metadata: dict = field(default_factory=dict)

    @dataclass
    class HandoffContext:
        conversation_id: str
        turn_id: str
        messages: list[MessageACP] = field(default_factory=list)
        active_agent_id: str = ""
        target_agent_id: str = ""
        reason: str = ""
        context_data: dict = field(default_factory=dict)

    @dataclass
    class HandoffRequest:
        request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
        source_agent_id: str = ""
        target_agent_id: str = ""
        conversation_id: str = ""
        context: HandoffContext = None
        timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @dataclass
    class HandoffResponse:
        request_id: str = ""
        status: HandoffStatus = HandoffStatus.PENDING
        target_agent_id: str = ""
        message: Optional[str] = None
        timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @dataclass
    class Capability:
        name: str
        version: str
        description: str
        parameters: dict = field(default_factory=dict)

    @dataclass
    class NegotiateRequest:
        request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
        agent_id: str = ""
        requested_capabilities: list[Capability] = field(default_factory=list)
        timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @dataclass
    class NegotiateResponse:
        request_id: str = ""
        agent_id: str = ""
        accepted_capabilities: list[Capability] = field(default_factory=list)
        rejected_capabilities: list[Capability] = field(default_factory=list)
        timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

# ============================================================
# Conversation Manager
# ============================================================
class ConversationManager:
    """Manages conversations, turns, and messages."""
    
    def __init__(self):
        self._conversations: dict[str, Conversation] = {}
        self._agents: dict[str, AgentCardACP] = {}

    def register_agent(self, agent: AgentCardACP) -> None:
        self._agents[agent.agent_id] = agent

    def get_agent(self, agent_id: str) -> Optional[AgentCardACP]:
        return self._agents.get(agent_id)

    def create_conversation(self, participants: list[str], 
                          initial_context: Optional[dict] = None) -> Conversation:
        conv = Conversation(
            participants=participants,
            context=initial_context or {}
        )
        self._conversations[conv.conversation_id] = conv
        return conv

    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        return self._conversations.get(conversation_id)

    def add_turn(self, conversation_id: str, turn: Turn) -> Optional[Conversation]:
        conv = self._conversations.get(conversation_id)
        if conv:
            conv.turns.append(turn)
            conv.updated_at = datetime.now().isoformat()
            conv.active_agent_id = turn.active_agent_id
        return conv

    def add_message(self, conversation_id: str, turn_id: str, 
                    message: MessageACP) -> Optional[Conversation]:
        conv = self._conversations.get(conversation_id)
        if conv:
            for turn in conv.turns:
                if turn.turn_id == turn_id:
                    turn.messages.append(message)
                    conv.updated_at = datetime.now().isoformat()
                    break
        return conv

    def end_conversation(self, conversation_id: str) -> Optional[Conversation]:
        conv = self._conversations.get(conversation_id)
        if conv:
            conv.state = ConversationState.ENDED
            conv.updated_at = datetime.now().isoformat()
        return conv

    def transfer_conversation(self, conversation_id: str, 
                             new_agent_id: str) -> Optional[Conversation]:
        conv = self._conversations.get(conversation_id)
        if conv:
            conv.state = ConversationState.TRANSFERRED
            conv.updated_at = datetime.now().isoformat()
            if conv.turns:
                conv.turns[-1].ended_at = datetime.now().isoformat()
        return conv

# ============================================================
# Handoff Manager
# ============================================================
class HandoffManager:
    """Manages agent handoffs with context transfer."""
    
    def __init__(self, conversation_manager: ConversationManager):
        self.conversation_manager = conversation_manager
        self._pending_handoffs: dict[str, HandoffRequest] = {}
        self._handoff_handlers: dict[str, Callable] = {}

    def register_handoff_handler(self, agent_id: str, handler: Callable) -> None:
        self._handoff_handlers[agent_id] = handler

    async def initiate_handoff(self, request: HandoffRequest) -> HandoffResponse:
        """Initiate a handoff to another agent."""
        self._pending_handoffs[request.request_id] = request
        
        # Get target agent handler
        handler = self._handoff_handlers.get(request.target_agent_id)
        if not handler:
            return HandoffResponse(
                request_id=request.request_id,
                status=HandoffStatus.REJECTED,
                target_agent_id=request.target_agent_id,
                message=f"No handler registered for agent: {request.target_agent_id}"
            )
        
        try:
            # Call handler to process handoff
            if asyncio.iscoroutinefunction(handler):
                response = await handler(request)
            else:
                response = handler(request)
            
            if isinstance(response, HandoffResponse):
                if response.status == HandoffStatus.ACCEPTED:
                    # Transfer conversation
                    self.conversation_manager.transfer_conversation(
                        request.conversation_id, request.target_agent_id
                    )
                return response
            else:
                return HandoffResponse(
                    request_id=request.request_id,
                    status=HandoffStatus.FAILED,
                    target_agent_id=request.target_agent_id,
                    message="Handler returned invalid response"
                )
        except Exception as e:
            logger.exception(f"Handoff failed: {e}")
            return HandoffResponse(
                request_id=request.request_id,
                status=HandoffStatus.FAILED,
                target_agent_id=request.target_agent_id,
                message=str(e)
            )
        finally:
            self._pending_handoffs.pop(request.request_id, None)

    def get_pending_handoff(self, request_id: str) -> Optional[HandoffRequest]:
        return self._pending_handoffs.get(request_id)

# ============================================================
# Capability Negotiation
# ============================================================
class CapabilityNegotiator:
    """Handles capability negotiation between agents."""
    
    def __init__(self):
        self._agent_capabilities: dict[str, list[Capability]] = {}

    def register_capabilities(self, agent_id: str, capabilities: list[Capability]) -> None:
        self._agent_capabilities[agent_id] = capabilities

    def get_capabilities(self, agent_id: str) -> list[Capability]:
        return self._agent_capabilities.get(agent_id, [])

    async def negotiate(self, request: NegotiateRequest) -> NegotiateResponse:
        """Negotiate capabilities with another agent."""
        available = self._agent_capabilities.get(request.agent_id, [])
        accepted = []
        rejected = []
        
        for req_cap in request.requested_capabilities:
            match = next((c for c in available 
                         if c.name == req_cap.name and c.version == req_cap.version), None)
            if match:
                accepted.append(match)
            else:
                rejected.append(req_cap)
        
        return NegotiateResponse(
            request_id=request.request_id,
            agent_id=request.agent_id,
            accepted_capabilities=accepted,
            rejected_capabilities=rejected
        )

# ============================================================
# ACP Server
# ============================================================
class ACPServer:
    """ACP Protocol Server implementation."""
    
    def __init__(self, agent_card: AgentCardACP):
        self.agent_card = agent_card
        self.conversation_manager = ConversationManager()
        self.handoff_manager = HandoffManager(self.conversation_manager)
        self.capability_negotiator = CapabilityNegotiator()
        self._message_handlers: dict[str, Callable] = {}
        self._running = False

    def register_message_handler(self, message_type: MessageType, handler: Callable) -> None:
        self._message_handlers[message_type.value] = handler

    async def handle_message(self, message: MessageACP) -> MessageACP:
        """Handle incoming message."""
        handler = self._message_handlers.get(message.content.type.value)
        if handler:
            if asyncio.iscoroutinefunction(handler):
                return await handler(message)
            return handler(message)
        
        # Default echo response
        return MessageACP(
            conversation_id=message.conversation_id,
            turn_id=message.turn_id,
            sender_id=self.agent_card.agent_id,
            recipient_id=message.sender_id,
            content=MessageContent(
                type=MessageType.TEXT,
                text=f"Echo: {message.content.text or 'No text content'}"
            )
        )

    async def handle_handoff_request(self, request: HandoffRequest) -> HandoffResponse:
        return await self.handoff_manager.initiate_handoff(request)

    async def handle_negotiate(self, request: NegotiateRequest) -> NegotiateResponse:
        return await self.capability_negotiator.negotiate(request)

    def get_agent_card(self) -> AgentCardACP:
        return self.agent_card

# ============================================================
# ACP Client
# ============================================================
class ACPClient:
    """ACP Protocol Client for communicating with other agents."""
    
    def __init__(self, base_url: str, agent_id: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.agent_id = agent_id
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
        self._conversation_id: Optional[str] = None
        self._turn_id: Optional[str] = None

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
                raise RuntimeError("httpx required for ACPClient. Install: pip install httpx")
            self._client = httpx.AsyncClient(timeout=self.timeout)

    async def _post(self, endpoint: str, payload: dict) -> dict:
        self._ensure_client()
        url = urljoin(self.base_url, endpoint)
        response = await self._client.post(url, json=payload)
        response.raise_for_status()
        return response.json()

    async def get_agent_card(self) -> AgentCardACP:
        """Fetch agent card from remote agent."""
        self._ensure_client()
        response = await self._client.get(urljoin(self.base_url, "/agent-card"))
        response.raise_for_status()
        data = response.json()
        if PYDANTIC_AVAILABLE:
            return AgentCardACP(**data)
        return AgentCardACP(**data)

    async def send_message(self, content: MessageContent, 
                          recipient_id: Optional[str] = None,
                          conversation_id: Optional[str] = None,
                          turn_id: Optional[str] = None) -> MessageACP:
        """Send a message to another agent."""
        if conversation_id:
            self._conversation_id = conversation_id
        if turn_id:
            self._turn_id = turn_id
        
        message = MessageACP(
            conversation_id=self._conversation_id or str(uuid.uuid4()),
            turn_id=self._turn_id,
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            content=content
        )
        
        payload = message.model_dump() if PYDANTIC_AVAILABLE else asdict(message)
        result = await self._post("/message", payload)
        
        if PYDANTIC_AVAILABLE:
            return MessageACP(**result)
        return MessageACP(**result)

    async def start_conversation(self, participants: list[str], 
                                initial_context: Optional[dict] = None) -> Conversation:
        """Start a new conversation."""
        payload = {
            "participants": participants,
            "initial_context": initial_context or {}
        }
        result = await self._post("/conversation/start", payload)
        if PYDANTIC_AVAILABLE:
            conv = Conversation(**result)
        else:
            conv = Conversation(**result)
        self._conversation_id = conv.conversation_id
        return conv

    async def end_conversation(self, conversation_id: Optional[str] = None) -> Conversation:
        """End a conversation."""
        conv_id = conversation_id or self._conversation_id
        if not conv_id:
            raise ValueError("No conversation ID provided")
        
        result = await self._post(f"/conversation/{conv_id}/end", {})
        if PYDANTIC_AVAILABLE:
            return Conversation(**result)
        return Conversation(**result)

    async def request_handoff(self, target_agent_id: str, 
                             conversation_id: str, turn_id: str,
                             reason: str, context_data: Optional[dict] = None) -> HandoffResponse:
        """Request handoff to another agent."""
        # Get conversation context
        conv = await self._get_conversation_context(conversation_id)
        
        handoff_context = HandoffContext(
            conversation_id=conversation_id,
            turn_id=turn_id,
            messages=conv.turns[-1].messages if conv.turns else [],
            active_agent_id=self.agent_id,
            target_agent_id=target_agent_id,
            reason=reason,
            context_data=context_data or {}
        )
        
        request = HandoffRequest(
            source_agent_id=self.agent_id,
            target_agent_id=target_agent_id,
            conversation_id=conversation_id,
            context=handoff_context
        )
        
        payload = request.model_dump() if PYDANTIC_AVAILABLE else asdict(request)
        result = await self._post("/handoff", payload)
        
        if PYDANTIC_AVAILABLE:
            return HandoffResponse(**result)
        return HandoffResponse(**result)

    async def negotiate_capabilities(self, requested_capabilities: list[Capability]) -> NegotiateResponse:
        """Negotiate capabilities with remote agent."""
        request = NegotiateRequest(
            agent_id=self.agent_id,
            requested_capabilities=requested_capabilities
        )
        
        payload = request.model_dump() if PYDANTIC_AVAILABLE else asdict(request)
        result = await self._post("/negotiate", payload)
        
        if PYDANTIC_AVAILABLE:
            return NegotiateResponse(**result)
        return NegotiateResponse(**result)

    async def _get_conversation_context(self, conversation_id: str) -> Conversation:
        result = await self._post(f"/conversation/{conversation_id}", {})
        if PYDANTIC_AVAILABLE:
            return Conversation(**result)
        return Conversation(**result)

# ============================================================
# MCP Bridge
# ============================================================
class MCPBridge:
    """Bridge between ACP and MCP protocols."""
    
    def __init__(self, mcp_client: Any = None):
        self.mcp_client = mcp_client
        self._tool_mapping: dict[str, str] = {}  # ACP tool name -> MCP tool name

    def register_tool_mapping(self, acp_tool: str, mcp_tool: str) -> None:
        self._tool_mapping[acp_tool] = mcp_tool

    async def call_mcp_tool(self, acp_tool_name: str, arguments: dict) -> Any:
        """Call an MCP tool from ACP."""
        mcp_tool_name = self._tool_mapping.get(acp_tool_name, acp_tool_name)
        
        if not self.mcp_client:
            raise RuntimeError("MCP client not configured")
        
        # Assuming MCP client has a call_tool method
        if hasattr(self.mcp_client, 'call_tool'):
            return await self.mcp_client.call_tool(mcp_tool_name, arguments)
        elif hasattr(self.mcp_client, 'tool'):
            return await self.mcp_client.tool(mcp_tool_name, arguments)
        else:
            raise RuntimeError("MCP client does not support tool calling")

    def convert_mcp_tool_to_acp(self, mcp_tool_schema: dict) -> Capability:
        """Convert MCP tool schema to ACP capability."""
        return Capability(
            name=mcp_tool_schema.get("name", ""),
            version="1.0.0",
            description=mcp_tool_schema.get("description", ""),
            parameters=mcp_tool_schema.get("inputSchema", {})
        )

    async def handle_acp_tool_call(self, message: MessageACP) -> MessageACP:
        """Handle ACP tool call message by bridging to MCP."""
        if message.content.type != MessageType.TOOL_CALL:
            return MessageACP(
                conversation_id=message.conversation_id,
                turn_id=message.turn_id,
                sender_id=self.mcp_client.name if hasattr(self.mcp_client, 'name') else "mcp-bridge",
                recipient_id=message.sender_id,
                content=MessageContent(
                    type=MessageType.TOOL_RESULT,
                    tool_name=message.content.tool_name,
                    tool_result={"error": "Not a tool call message"}
                )
            )
        
        try:
            result = await self.call_mcp_tool(message.content.tool_name, message.content.tool_args or {})
            return MessageACP(
                conversation_id=message.conversation_id,
                turn_id=message.turn_id,
                sender_id=self.mcp_client.name if hasattr(self.mcp_client, 'name') else "mcp-bridge",
                recipient_id=message.sender_id,
                content=MessageContent(
                    type=MessageType.TOOL_RESULT,
                    tool_name=message.content.tool_name,
                    tool_result=result
                )
            )
        except Exception as e:
            return MessageACP(
                conversation_id=message.conversation_id,
                turn_id=message.turn_id,
                sender_id=self.mcp_client.name if hasattr(self.mcp_client, 'name') else "mcp-bridge",
                recipient_id=message.sender_id,
                content=MessageContent(
                    type=MessageType.TOOL_RESULT,
                    tool_name=message.content.tool_name,
                    tool_result={"error": str(e)}
                )
            )

# ============================================================
# Example Usage
# ============================================================
def create_example_agent_card() -> AgentCardACP:
    """Create an example ACP agent card."""
    return AgentCardACP(
        agent_id="agent-example-001",
        name="Example ACP Agent",
        description="An example ACP compliant agent with handoff support",
        version="1.0.0",
        capabilities=["text", "handoff", "negotiation", "tool_calling"],
        supported_content_types=["text/plain", "application/json"],
        endpoint="http://localhost:8002",
        metadata={"team": "example", "environment": "development"}
    )

async def example_server():
    """Run example ACP server."""
    card = create_example_agent_card()
    server = ACPServer(card)
    
    # Register capabilities
    server.capability_negotiator.register_capabilities(card.agent_id, [
        Capability(name="text_processing", version="1.0", description="Process text messages"),
        Capability(name="calculation", version="1.0", description="Perform calculations"),
        Capability(name="handoff", version="1.0", description="Support agent handoff")
    ])
    
    # Register message handlers
    async def handle_text(message: MessageACP) -> MessageACP:
        text = message.content.text or ""
        if text.startswith("calc "):
            try:
                result = eval(text[5:])
                return MessageACP(
                    conversation_id=message.conversation_id,
                    turn_id=message.turn_id,
                    sender_id=card.agent_id,
                    recipient_id=message.sender_id,
                    content=MessageContent(type=MessageType.TEXT, text=f"Result: {result}")
                )
            except Exception:
                pass
        return MessageACP(
            conversation_id=message.conversation_id,
            turn_id=message.turn_id,
            sender_id=card.agent_id,
            recipient_id=message.sender_id,
            content=MessageContent(type=MessageType.TEXT, text=f"You said: {text}")
        )
    
    server.register_message_handler(MessageType.TEXT, handle_text)
    
    # Register handoff handler
    async def handle_handoff(request: HandoffRequest) -> HandoffResponse:
        logger.info(f"Handoff requested from {request.source_agent_id} to {request.target_agent_id}")
        return HandoffResponse(
            request_id=request.request_id,
            status=HandoffStatus.ACCEPTED,
            target_agent_id=request.target_agent_id,
            message="Handoff accepted"
        )
    
    server.handoff_manager.register_handoff_handler(card.agent_id, handle_handoff)
    
    print(f"ACP Agent Card: {card.agent_id} - {card.name}")
    print("ACP Server ready (example implementation)")

async def example_client():
    """Run example ACP client."""
    async with ACPClient("http://localhost:8002", "client-agent-001") as client:
        card = await client.get_agent_card()
        print(f"Connected to: {card.name} ({card.agent_id})")
        
        # Start conversation
        conv = await client.start_conversation(["client-agent-001", card.agent_id])
        print(f"Started conversation: {conv.conversation_id}")
        
        # Send message
        response = await client.send_message(
            MessageContent(type=MessageType.TEXT, text="calc 2 + 2"),
            recipient_id=card.agent_id,
            conversation_id=conv.conversation_id
        )
        print(f"Response: {response.content.text}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "client":
        asyncio.run(example_client())
    else:
        asyncio.run(example_server())