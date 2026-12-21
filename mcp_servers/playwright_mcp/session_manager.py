#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared Session Management for Playwright MCP.

Provides centralized session handling with:
- Session persistence and sharing across connections
- Session lifecycle management (create, get, close, cleanup)
- Session metadata and state tracking
- Thread-safe operations
- Session serialization for debugging/visualization
"""

import asyncio
import time
import uuid
import json
from typing import Dict, Any, Optional, List, Set
from dataclasses import dataclass, field, asdict
from pathlib import Path
from contextlib import asynccontextmanager
import logging

logger = logging.getLogger("mcp-server.playwright.session_manager")


@dataclass
class SessionMetadata:
    """Metadata for a browser session."""
    session_id: str
    created_at: float
    last_used: float
    url: str = "about:blank"
    title: str = ""
    viewport: Dict[str, int] = field(default_factory=lambda: {"width": 1280, "height": 720})
    user_agent: str = ""
    cookies: List[Dict] = field(default_factory=list)
    local_storage: Dict[str, str] = field(default_factory=dict)
    session_storage: Dict[str, str] = field(default_factory=dict)
    is_active: bool = True
    is_headless: bool = True
    browser_type: str = "chromium"
    tags: List[str] = field(default_factory=list)
    custom_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)
    
    def age_seconds(self) -> float:
        """Return session age in seconds."""
        return time.time() - self.created_at
    
    def idle_seconds(self) -> float:
        """Return idle time in seconds."""
        return time.time() - self.last_used


@dataclass
class SessionState:
    """Runtime state for a session."""
    session_id: str
    page: Any = None  # Playwright Page object
    context: Any = None  # Playwright BrowserContext object
    browser: Any = None  # Playwright Browser object
    metadata: SessionMetadata = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _event_subscribers: Set[asyncio.Queue] = field(default_factory=set)
    _last_screenshot: bytes = field(default=None, repr=False)
    _last_screenshot_ts: float = 0
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = SessionMetadata(
                session_id=self.session_id,
                created_at=time.time(),
                last_used=time.time()
            )


class SessionManager:
    """
    Centralized session manager for Playwright browser sessions.
    
    Features:
    - Create/get/close sessions with optional custom IDs
    - Session sharing across multiple clients
    - Automatic cleanup of stale sessions
    - Event subscription for real-time updates
    - Session serialization for debugging
    - Tag-based session organization
    """
    
    def __init__(
        self,
        max_sessions: int = 50,
        default_timeout: int = 30000,
        cleanup_interval: int = 300,
        max_session_age: int = 3600,
        max_idle_time: int = 1800,
        screenshot_dir: str = "/tmp/playwright_screenshots",
        persist_sessions: bool = False,
        persist_path: str = "/tmp/playwright_sessions.json"
    ):
        self.max_sessions = max_sessions
        self.default_timeout = default_timeout
        self.cleanup_interval = cleanup_interval
        self.max_session_age = max_session_age
        self.max_idle_time = max_idle_time
        self.screenshot_dir = Path(screenshot_dir)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        
        self.persist_sessions = persist_sessions
        self.persist_path = Path(persist_path)
        
        self._sessions: Dict[str, SessionState] = {}
        self._lock = asyncio.Lock()
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False
        self._browser = None
        self._playwright = None
        self._headless = True
        self._browser_type = "chromium"
        
        # Event callbacks
        self._on_session_created: List[callable] = []
        self._on_session_closed: List[callable] = []
        self._on_session_updated: List[callable] = []
        
    async def initialize(self, playwright, browser, headless: bool = True, browser_type: str = "chromium"):
        """Initialize with playwright browser instance."""
        self._playwright = playwright
        self._browser = browser
        self._headless = headless
        self._browser_type = browser_type
        self._running = True
        
        # Load persisted sessions if enabled
        if self.persist_sessions and self.persist_path.exists():
            await self._load_persisted_sessions()
        
        # Start cleanup task
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("SessionManager initialized")
    
    async def shutdown(self):
        """Graceful shutdown - close all sessions."""
        self._running = False
        
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        
        # Save sessions if persistence enabled
        if self.persist_sessions:
            await self._persist_sessions()
        
        # Close all sessions
        async with self._lock:
            session_ids = list(self._sessions.keys())
            for session_id in session_ids:
                await self._close_session_internal(session_id)
        
        logger.info("SessionManager shutdown complete")
    
    # ==================== Session Operations ====================
    
    async def create_session(
        self,
        session_id: Optional[str] = None,
        viewport: Optional[Dict[str, int]] = None,
        user_agent: Optional[str] = None,
        tags: Optional[List[str]] = None,
        custom_data: Optional[Dict[str, Any]] = None,
        headless: Optional[bool] = None
    ) -> SessionState:
        """Create a new browser session."""
        async with self._lock:
            if len(self._sessions) >= self.max_sessions:
                # Try to clean up stale sessions first
                await self._cleanup_stale_sessions()
                if len(self._sessions) >= self.max_sessions:
                    raise RuntimeError(f"Maximum sessions ({self.max_sessions}) reached")
            
            # Generate session ID
            new_session_id = session_id or str(uuid.uuid4())[:8]
            if new_session_id in self._sessions:
                raise ValueError(f"Session {new_session_id} already exists")
            
            # Create browser context
            context = await self._browser.new_context(
                viewport=viewport or {"width": 1280, "height": 720},
                user_agent=user_agent
            )
            page = await context.new_page()
            page.set_default_timeout(self.default_timeout)
            
            # Create metadata
            metadata = SessionMetadata(
                session_id=new_session_id,
                created_at=time.time(),
                last_used=time.time(),
                viewport=viewport or {"width": 1280, "height": 720},
                user_agent=user_agent or "",
                is_headless=headless if headless is not None else self._headless,
                browser_type=self._browser_type,
                tags=tags or [],
                custom_data=custom_data or {}
            )
            
            # Create session state
            session_state = SessionState(
                session_id=new_session_id,
                page=page,
                context=context,
                browser=self._browser,
                metadata=metadata
            )
            
            self._sessions[new_session_id] = session_state
            
            # Trigger callbacks
            for callback in self._on_session_created:
                try:
                    await callback(session_state)
                except Exception as e:
                    logger.warning(f"Session created callback error: {e}")
            
            logger.info(f"Created session: {new_session_id}")
            return session_state
    
    async def get_session(self, session_id: str) -> Optional[SessionState]:
        """Get existing session by ID."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.metadata.last_used = time.time()
            return session
    
    async def get_or_create_session(self, session_id: Optional[str] = None) -> SessionState:
        """Get existing session or create new one."""
        if session_id:
            session = await self.get_session(session_id)
            if session:
                return session
        return await self.create_session(session_id)
    
    async def close_session(self, session_id: str) -> bool:
        """Close a specific session."""
        async with self._lock:
            return await self._close_session_internal(session_id)
    
    async def _close_session_internal(self, session_id: str) -> bool:
        """Internal close session (must hold lock)."""
        session = self._sessions.get(session_id)
        if not session:
            return False
        
        try:
            if session.context:
                await session.context.close()
        except Exception as e:
            logger.warning(f"Error closing context for session {session_id}: {e}")
        
        # Notify subscribers
        for queue in session._event_subscribers:
            try:
                await queue.put({"type": "session_closed", "session_id": session_id})
            except Exception:
                pass
        
        del self._sessions[session_id]
        
        # Trigger callbacks
        for callback in self._on_session_closed:
            try:
                await callback(session_id)
            except Exception as e:
                logger.warning(f"Session closed callback error: {e}")
        
        logger.info(f"Closed session: {session_id}")
        return True
    
    async def close_all_sessions(self):
        """Close all sessions."""
        async with self._lock:
            session_ids = list(self._sessions.keys())
            for session_id in session_ids:
                await self._close_session_internal(session_id)
    
    # ==================== Session Queries ====================
    
    async def list_sessions(self, tags: Optional[List[str]] = None, active_only: bool = True) -> List[Dict[str, Any]]:
        """List all sessions with optional filtering."""
        async with self._lock:
            sessions_info = []
            for session in self._sessions.values():
                if active_only and not session.metadata.is_active:
                    continue
                if tags and not any(tag in session.metadata.tags for tag in tags):
                    continue
                
                info = session.metadata.to_dict()
                info["has_page"] = session.page is not None and not session.page.is_closed()
                info["page_url"] = session.page.url if session.page and not session.page.is_closed() else "closed"
                sessions_info.append(info)
            
            return sessions_info
    
    async def get_session_info(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed session information."""
        session = await self.get_session(session_id)
        if not session:
            return None
        
        info = session.metadata.to_dict()
        info["has_page"] = session.page is not None and not session.page.is_closed()
        info["page_url"] = session.page.url if session.page and not session.page.is_closed() else "closed"
        info["page_title"] = await session.page.title() if session.page and not session.page.is_closed() else ""
        return info
    
    async def update_session_metadata(self, session_id: str, **kwargs) -> bool:
        """Update session metadata."""
        session = await self.get_session(session_id)
        if not session:
            return False
        
        metadata = session.metadata
        for key, value in kwargs.items():
            if hasattr(metadata, key):
                setattr(metadata, key, value)
        
        metadata.last_used = time.time()
        
        # Trigger callbacks
        for callback in self._on_session_updated:
            try:
                await callback(session)
            except Exception as e:
                logger.warning(f"Session updated callback error: {e}")
        
        return True
    
    async def add_session_tag(self, session_id: str, tag: str) -> bool:
        """Add tag to session."""
        session = await self.get_session(session_id)
        if not session:
            return False
        if tag not in session.metadata.tags:
            session.metadata.tags.append(tag)
            session.metadata.last_used = time.time()
        return True
    
    async def remove_session_tag(self, session_id: str, tag: str) -> bool:
        """Remove tag from session."""
        session = await self.get_session(session_id)
        if not session:
            return False
        if tag in session.metadata.tags:
            session.metadata.tags.remove(tag)
            session.metadata.last_used = time.time()
        return True
    
    # ==================== Event Subscription ====================
    
    @asynccontextmanager
    async def subscribe_events(self, session_id: str):
        """Subscribe to session events (async context manager)."""
        session = await self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        
        queue = asyncio.Queue()
        session._event_subscribers.add(queue)
        
        try:
            yield queue
        finally:
            session._event_subscribers.discard(queue)
    
    async def broadcast_event(self, session_id: str, event_type: str, data: Dict[str, Any]):
        """Broadcast event to all subscribers of a session."""
        session = await self.get_session(session_id)
        if not session:
            return
        
        event = {"type": event_type, "session_id": session_id, "data": data, "timestamp": time.time()}
        for queue in session._event_subscribers:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
    
    # ==================== Screenshot Management ====================
    
    async def update_screenshot(self, session_id: str, screenshot_bytes: bytes):
        """Update session's last screenshot."""
        session = await self.get_session(session_id)
        if session:
            session._last_screenshot = screenshot_bytes
            session._last_screenshot_ts = time.time()
    
    async def get_last_screenshot(self, session_id: str) -> Optional[bytes]:
        """Get session's last screenshot."""
        session = await self.get_session(session_id)
        if session:
            return session._last_screenshot
        return None
    
    # ==================== Cleanup ====================
    
    async def _cleanup_loop(self):
        """Background cleanup loop."""
        while self._running:
            try:
                await asyncio.sleep(self.cleanup_interval)
                if self._running:
                    await self._cleanup_stale_sessions()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Cleanup loop error: {e}")
    
    async def _cleanup_stale_sessions(self):
        """Remove sessions that are too old or idle."""
        now = time.time()
        to_remove = []
        
        async with self._lock:
            for session_id, session in self._sessions.items():
                age = now - session.metadata.created_at
                idle = now - session.metadata.last_used
                
                if age > self.max_session_age or idle > self.max_idle_time:
                    to_remove.append(session_id)
            
            for session_id in to_remove:
                await self._close_session_internal(session_id)
        
        if to_remove:
            logger.info(f"Cleaned up {len(to_remove)} stale sessions")
    
    # ==================== Persistence ====================
    
    async def _persist_sessions(self):
        """Persist session metadata to disk."""
        try:
            async with self._lock:
                data = {
                    "sessions": [
                        session.metadata.to_dict() 
                        for session in self._sessions.values()
                    ],
                    "saved_at": time.time()
                }
            
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            self.persist_path.write_text(json.dumps(data, indent=2))
            logger.debug(f"Persisted {len(data['sessions'])} sessions")
        except Exception as e:
            logger.warning(f"Failed to persist sessions: {e}")
    
    async def _load_persisted_sessions(self):
        """Load persisted session metadata (sessions not restored, only metadata)."""
        try:
            data = json.loads(self.persist_path.read_text())
            logger.info(f"Loaded metadata for {len(data.get('sessions', []))} persisted sessions")
        except Exception as e:
            logger.warning(f"Failed to load persisted sessions: {e}")
    
    # ==================== Callback Registration ====================
    
    def on_session_created(self, callback: callable):
        """Register callback for session creation."""
        self._on_session_created.append(callback)
    
    def on_session_closed(self, callback: callable):
        """Register callback for session closure."""
        self._on_session_closed.append(callback)
    
    def on_session_updated(self, callback: callable):
        """Register callback for session updates."""
        self._on_session_updated.append(callback)
    
    # ==================== Utility ====================
    
    def get_session_count(self) -> int:
        """Get total session count."""
        return len(self._sessions)
    
    def get_active_session_count(self) -> int:
        """Get active session count."""
        return sum(1 for s in self._sessions.values() if s.metadata.is_active)


# ==================== Global Instance ====================

_session_manager: Optional[SessionManager] = None


def get_session_manager() -> SessionManager:
    """Get global session manager instance."""
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager


def set_session_manager(manager: SessionManager):
    """Set global session manager instance."""
    global _session_manager
    _session_manager = manager