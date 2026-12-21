"""
P5-T9: Swarm Handoff - Decentralized Swarm Coordination

Implements decentralized agent swarm with:
- Agent registry and capability advertising
- Handoff protocol for context transfer
- Dynamic task distribution
- Peer-to-peer communication
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from collections import defaultdict
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class AgentStatus(Enum):
    """Agent status in swarm"""
    ONLINE = "online"
    BUSY = "busy"
    OFFLINE = "offline"
    DEGRADED = "degraded"


class HandoffStatus(Enum):
    """Handoff status"""
    INITIATED = "initiated"
    CONTEXT_TRANSFER = "context_transfer"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AgentCapability:
    """Agent capability description"""
    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    cost_estimate: float = 0.0
    latency_estimate_ms: float = 0.0
    reliability: float = 1.0
    tags: Set[str] = field(default_factory=set)


@dataclass
class AgentInfo:
    """Agent registration info"""
    id: str
    name: str
    endpoint: str  # Communication endpoint
    capabilities: List[AgentCapability]
    status: AgentStatus = AgentStatus.ONLINE
    metadata: Dict[str, Any] = field(default_factory=dict)
    last_heartbeat: float = field(default_factory=time.time)
    current_load: int = 0
    max_load: int = 5


@dataclass
class HandoffContext:
    """Context transferred during handoff"""
    task_id: str
    original_agent: str
    target_agent: str
    payload: Dict[str, Any]
    conversation_history: List[Dict[str, Any]] = field(default_factory=list)
    shared_memory: Dict[str, Any] = field(default_factory=dict)
    constraints: Dict[str, Any] = field(default_factory=dict)
    priority: int = 0
    deadline: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HandoffRequest:
    """Handoff request message"""
    id: str
    source_agent: str
    target_agent: str
    context: HandoffContext
    status: HandoffStatus = HandoffStatus.INITIATED
    created_at: float = field(default_factory=time.time)
    responded_at: Optional[float] = None
    response: Optional[Dict[str, Any]] = None


@dataclass
class SwarmMessage:
    """Generic swarm message"""
    id: str
    type: str  # "handoff", "broadcast", "query", "response", "heartbeat"
    sender: str
    recipient: Optional[str] = None  # None = broadcast
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    ttl: int = 3  # Time to live (hops)


class CapabilityRegistry:
    """Registry of agent capabilities"""

    def __init__(self):
        self.agents: Dict[str, AgentInfo] = {}
        self.capability_index: Dict[str, Set[str]] = defaultdict(set)  # capability -> agent_ids

    def register(self, agent: AgentInfo):
        """Register an agent"""
        self.agents[agent.id] = agent
        for cap in agent.capabilities:
            self.capability_index[cap.name].add(agent.id)
        logger.info(f"Registered agent: {agent.name} ({agent.id}) with capabilities: {[c.name for c in agent.capabilities]}")

    def unregister(self, agent_id: str):
        """Unregister an agent"""
        if agent_id in self.agents:
            agent = self.agents[agent_id]
            for cap in agent.capabilities:
                self.capability_index[cap.name].discard(agent_id)
            del self.agents[agent_id]
            logger.info(f"Unregistered agent: {agent_id}")

    def find_agents(
        self,
        capability: str,
        status: AgentStatus = AgentStatus.ONLINE,
        max_load: Optional[float] = None,
        tags: Optional[Set[str]] = None,
    ) -> List[AgentInfo]:
        """Find agents with a capability"""
        agent_ids = self.capability_index.get(capability, set())
        results = []

        for aid in agent_ids:
            agent = self.agents.get(aid)
            if not agent:
                continue
            if agent.status != status:
                continue
            if max_load is not None and agent.current_load >= agent.max_load * max_load:
                continue
            if tags and not tags.issubset(set().union(*[c.tags for c in agent.capabilities])):
                continue
            results.append(agent)

        # Sort by load (ascending) then reliability (descending)
        results.sort(key=lambda a: (a.current_load / max(a.max_load, 1), -a.capabilities[0].reliability if a.capabilities else 0))
        return results

    def get_agent(self, agent_id: str) -> Optional[AgentInfo]:
        return self.agents.get(agent_id)

    def update_heartbeat(self, agent_id: str, load: int = None):
        """Update agent heartbeat and load"""
        if agent_id in self.agents:
            self.agents[agent_id].last_heartbeat = time.time()
            if load is not None:
                self.agents[agent_id].current_load = load

    def cleanup_stale(self, max_age: float = 60.0):
        """Remove agents that haven't sent heartbeat"""
        now = time.time()
        stale = [
            aid for aid, agent in self.agents.items()
            if now - agent.last_heartbeat > max_age
        ]
        for aid in stale:
            self.unregister(aid)


class HandoffProtocol:
    """Protocol for agent-to-agent handoff"""

    def __init__(
        self,
        registry: CapabilityRegistry,
        message_sender: Callable[[SwarmMessage], Any],
        timeout: float = 30.0,
    ):
        self.registry = registry
        self.message_sender = message_sender
        self.timeout = timeout
        self.pending_handoffs: Dict[str, HandoffRequest] = {}
        self.handoff_handlers: Dict[str, Callable[[HandoffContext], Any]] = {}

    async def initiate_handoff(
        self,
        source_agent: str,
        target_agent: str,
        context: HandoffContext,
    ) -> HandoffRequest:
        """Initiate handoff to target agent"""
        request = HandoffRequest(
            id=str(uuid.uuid4())[:8],
            source_agent=source_agent,
            target_agent=target_agent,
            context=context,
            status=HandoffStatus.INITIATED,
        )

        self.pending_handoffs[request.id] = request

        # Send handoff request
        message = SwarmMessage(
            id=str(uuid.uuid4())[:8],
            type="handoff",
            sender=source_agent,
            recipient=target_agent,
            payload={
                "request_id": request.id,
                "context": context.__dict__,
            },
        )

        await self.message_sender(message)
        request.status = HandoffStatus.CONTEXT_TRANSFER

        # Wait for response
        try:
            response = await asyncio.wait_for(
                self._wait_for_response(request.id),
                timeout=self.timeout
            )
            request.responded_at = time.time()
            request.response = response

            if response.get("accepted", False):
                request.status = HandoffStatus.ACCEPTED
                request.context.metadata["handoff_accepted_at"] = time.time()
            else:
                request.status = HandoffStatus.REJECTED

        except asyncio.TimeoutError:
            request.status = HandoffStatus.FAILED
            request.response = {"error": "Timeout waiting for response"}

        return request

    async def _wait_for_response(self, request_id: str) -> Dict[str, Any]:
        """Wait for handoff response"""
        while request_id in self.pending_handoffs:
            request = self.pending_handoffs[request_id]
            if request.responded_at:
                return request.response or {}
            await asyncio.sleep(0.1)
        return {}

    def handle_handoff_request(self, message: SwarmMessage) -> Dict[str, Any]:
        """Handle incoming handoff request (called by target agent)"""
        payload = message.payload
        request_id = payload["request_id"]
        context_data = payload["context"]

        # Reconstruct context
        context = HandoffContext(**context_data)

        # Check if we can handle
        agent = self.registry.get_agent(message.recipient)
        can_handle = False
        if agent:
            for cap in agent.capabilities:
                if cap.name == context.payload.get("required_capability"):
                    can_handle = True
                    break

        if can_handle:
            # Execute handoff handler if registered
            handler = self.handoff_handlers.get(context.payload.get("task_type"))
            if handler:
                try:
                    result = handler(context)
                    if asyncio.iscoroutinefunction(handler):
                        result = asyncio.run(handler(context))
                    return {"accepted": True, "result": result}
                except Exception as e:
                    logger.error(f"Handoff handler failed: {e}")
                    return {"accepted": False, "error": str(e)}

            return {"accepted": True, "message": "Handoff accepted"}
        else:
            return {"accepted": False, "error": "Capability not available"}

    def register_handoff_handler(self, task_type: str, handler: Callable[[HandoffContext], Any]):
        """Register handler for specific task type"""
        self.handoff_handlers[task_type] = handler

    def respond_to_handoff(self, request_id: str, response: Dict[str, Any]):
        """Respond to a pending handoff (called by target agent)"""
        if request_id in self.pending_handoffs:
            request = self.pending_handoffs[request_id]
            request.responded_at = time.time()
            request.response = response
            request.status = HandoffStatus.ACCEPTED if response.get("accepted") else HandoffStatus.REJECTED


class SwarmHandoff:
    """
    Main swarm coordination class for decentralized handoff.
    """

    def __init__(
        self,
        agent_id: str,
        agent_name: str,
        capabilities: List[AgentCapability],
        message_bus: Optional[Callable[[SwarmMessage], Any]] = None,
        heartbeat_interval: float = 10.0,
    ):
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.capabilities = capabilities
        self.message_bus = message_bus or self._default_message_bus
        self.heartbeat_interval = heartbeat_interval

        self.registry = CapabilityRegistry()
        self.protocol = HandoffProtocol(self.registry, self.message_bus)

        # Register self
        self.registry.register(AgentInfo(
            id=agent_id,
            name=agent_name,
            endpoint="local",
            capabilities=capabilities,
        ))

        self.running = False
        self.heartbeat_task: Optional[asyncio.Task] = None
        self.message_queue: asyncio.Queue = asyncio.Queue()

    async def start(self):
        """Start swarm participation"""
        self.running = True
        self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info(f"Swarm agent {self.agent_name} started")

    async def stop(self):
        """Stop swarm participation"""
        self.running = False
        if self.heartbeat_task:
            self.heartbeat_task.cancel()
            try:
                await self.heartbeat_task
            except asyncio.CancelledError:
                pass
        self.registry.unregister(self.agent_id)
        logger.info(f"Swarm agent {self.agent_name} stopped")

    async def _heartbeat_loop(self):
        """Send periodic heartbeats"""
        while self.running:
            try:
                await self._send_heartbeat()
                await asyncio.sleep(self.heartbeat_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Heartbeat error: {e}")

    async def _send_heartbeat(self):
        """Send heartbeat to message bus"""
        message = SwarmMessage(
            id=str(uuid.uuid4())[:8],
            type="heartbeat",
            sender=self.agent_id,
            payload={
                "name": self.agent_name,
                "capabilities": [c.name for c in self.capabilities],
                "status": AgentStatus.ONLINE.value,
                "load": 0,  # Would track actual load
            },
        )
        await self.message_bus(message)

    async def _default_message_bus(self, message: SwarmMessage):
        """Default message bus (local queue)"""
        await self.message_queue.put(message)

    async def discover_agents(self, capability: str) -> List[AgentInfo]:
        """Discover agents with a capability"""
        self.registry.cleanup_stale()
        return self.registry.find_agents(capability)

    async def handoff_task(
        self,
        target_agent: str,
        task_type: str,
        payload: Dict[str, Any],
        conversation_history: List[Dict[str, Any]] = None,
        priority: int = 0,
        deadline: Optional[float] = None,
    ) -> HandoffRequest:
        """Handoff a task to another agent"""
        context = HandoffContext(
            task_id=str(uuid.uuid4())[:8],
            original_agent=self.agent_id,
            target_agent=target_agent,
            payload={"task_type": task_type, **payload},
            conversation_history=conversation_history or [],
            priority=priority,
            deadline=deadline,
        )

        return await self.protocol.initiate_handoff(self.agent_id, target_agent, context)

    async def auto_handoff(
        self,
        task_type: str,
        payload: Dict[str, Any],
        required_capability: str,
        **kwargs,
    ) -> Optional[HandoffRequest]:
        """Automatically find best agent and handoff"""
        agents = await self.discover_agents(required_capability)
        if not agents:
            logger.warning(f"No agents found for capability: {required_capability}")
            return None

        # Select best agent (lowest load, highest reliability)
        best_agent = agents[0]
        return await self.handoff_task(best_agent.id, task_type, payload, **kwargs)

    def register_capability(self, capability: AgentCapability):
        """Add a capability to this agent"""
        self.capabilities.append(capability)
        # Re-register with updated capabilities
        self.registry.unregister(self.agent_id)
        self.registry.register(AgentInfo(
            id=self.agent_id,
            name=self.agent_name,
            endpoint="local",
            capabilities=self.capabilities,
        ))

    def register_handoff_handler(self, task_type: str, handler: Callable[[HandoffContext], Any]):
        """Register handler for incoming handoffs"""
        self.protocol.register_handoff_handler(task_type, handler)

    async def broadcast(self, message_type: str, payload: Dict[str, Any], ttl: int = 3):
        """Broadcast message to swarm"""
        message = SwarmMessage(
            id=str(uuid.uuid4())[:8],
            type=message_type,
            sender=self.agent_id,
            payload=payload,
            ttl=ttl,
        )
        await self.message_bus(message)

    async def query_capability(self, capability: str) -> List[AgentInfo]:
        """Query agents with capability"""
        return await self.discover_agents(capability)

    def get_swarm_status(self) -> Dict[str, Any]:
        """Get current swarm status"""
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "capabilities": [c.name for c in self.capabilities],
            "known_agents": len(self.registry.agents),
            "agents": {
                aid: {
                    "name": a.name,
                    "status": a.status.value,
                    "capabilities": [c.name for c in a.capabilities],
                    "load": a.current_load,
                }
                for aid, a in self.registry.agents.items()
            },
            "pending_handoffs": len(self.protocol.pending_handoffs),
        }


class SwarmCoordinator:
    """
    High-level coordinator for swarm task distribution.
    """

    def __init__(self, swarm: SwarmHandoff):
        self.swarm = swarm
        self.task_queue: asyncio.Queue = asyncio.Queue()
        self.active_tasks: Dict[str, HandoffRequest] = {}
        self.task_handlers: Dict[str, Callable] = {}

    async def submit_task(
        self,
        task_type: str,
        payload: Dict[str, Any],
        required_capability: str,
        priority: int = 0,
    ) -> str:
        """Submit task for distributed execution"""
        task_id = str(uuid.uuid4())[:8]

        # Auto-handoff to best agent
        request = await self.swarm.auto_handoff(
            task_type=task_type,
            payload=payload,
            required_capability=required_capability,
            priority=priority,
        )

        if request:
            self.active_tasks[task_id] = request
            return task_id
        else:
            raise RuntimeError(f"No agent available for capability: {required_capability}")

    async def wait_for_task(self, task_id: str, timeout: float = 60.0) -> Dict[str, Any]:
        """Wait for task completion"""
        if task_id not in self.active_tasks:
            raise ValueError(f"Unknown task: {task_id}")

        request = self.active_tasks[task_id]

        start = time.time()
        while request.status not in (HandoffStatus.COMPLETED, HandoffStatus.FAILED, HandoffStatus.REJECTED):
            if time.time() - start > timeout:
                raise TimeoutError(f"Task {task_id} timed out")
            await asyncio.sleep(0.5)

        if request.status == HandoffStatus.COMPLETED:
            return request.response or {}
        else:
            raise RuntimeError(f"Task failed: {request.response}")

    def register_task_handler(self, task_type: str, handler: Callable):
        """Register local handler for task type"""
        self.task_handlers[task_type] = handler
        self.swarm.register_handoff_handler(task_type, handler)