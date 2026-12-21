"""
P19-T6: IDE Hooks
VS Code (LSP/DAP), Neovim (LSP), Zed - Diagnostics, refactor, code actions, inline completion.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import aiohttp

logger = logging.getLogger(__name__)


class IDEType(str, Enum):
    """Supported IDE types."""
    VSCODE = "vscode"
    NEOVIM = "neovim"
    ZED = "zed"
    CURSOR = "cursor"
    WINDSURF = "windsurf"


class LSPMethod(str, Enum):
    """LSP methods."""
    INITIALIZE = "initialize"
    INITIALIZED = "initialized"
    SHUTDOWN = "shutdown"
    EXIT = "exit"
    TEXT_DOCUMENT_DID_OPEN = "textDocument/didOpen"
    TEXT_DOCUMENT_DID_CHANGE = "textDocument/didChange"
    TEXT_DOCUMENT_DID_CLOSE = "textDocument/didClose"
    TEXT_DOCUMENT_DID_SAVE = "textDocument/didSave"
    TEXT_DOCUMENT_COMPLETION = "textDocument/completion"
    TEXT_DOCUMENT_HOVER = "textDocument/hover"
    TEXT_DOCUMENT_DEFINITION = "textDocument/definition"
    TEXT_DOCUMENT_REFERENCES = "textDocument/references"
    TEXT_DOCUMENT_RENAME = "textDocument/rename"
    TEXT_DOCUMENT_FORMATTING = "textDocument/formatting"
    TEXT_DOCUMENT_CODE_ACTION = "textDocument/codeAction"
    TEXT_DOCUMENT_DIAGNOSTIC = "textDocument/diagnostic"
    TEXT_DOCUMENT_INLINE_COMPLETION = "textDocument/inlineCompletion"
    WORKSPACE_DID_CHANGE_CONFIGURATION = "workspace/didChangeConfiguration"
    WORKSPACE_SYMBOL = "workspace/symbol"
    WORKSPACE_EXECUTE_COMMAND = "workspace/executeCommand"


class DiagnosticSeverity(int, Enum):
    """Diagnostic severity levels."""
    ERROR = 1
    WARNING = 2
    INFORMATION = 3
    HINT = 4


@dataclass
class Position:
    """Text position (0-indexed)."""
    line: int
    character: int

    def to_lsp(self) -> Dict[str, int]:
        return {"line": self.line, "character": self.character}

    @classmethod
    def from_lsp(cls, data: Dict[str, int]) -> "Position":
        return cls(line=data["line"], character=data["character"])


@dataclass
class Range:
    """Text range."""
    start: Position
    end: Position

    def to_lsp(self) -> Dict[str, Any]:
        return {"start": self.start.to_lsp(), "end": self.end.to_lsp()}

    @classmethod
    def from_lsp(cls, data: Dict[str, Any]) -> "Range":
        return cls(
            start=Position.from_lsp(data["start"]),
            end=Position.from_lsp(data["end"])
        )


@dataclass
class Diagnostic:
    """Diagnostic information."""
    range: Range
    severity: DiagnosticSeverity
    message: str
    source: str = ""
    code: Optional[Union[str, int]] = None
    tags: List[int] = field(default_factory=list)
    related_information: List[Dict[str, Any]] = field(default_factory=list)

    def to_lsp(self) -> Dict[str, Any]:
        result = {
            "range": self.range.to_lsp(),
            "severity": self.severity.value,
            "message": self.message
        }
        if self.source:
            result["source"] = self.source
        if self.code is not None:
            result["code"] = self.code
        if self.tags:
            result["tags"] = self.tags
        if self.related_information:
            result["relatedInformation"] = self.related_information
        return result


@dataclass
class CodeAction:
    """Code action (quick fix)."""
    title: str
    kind: Optional[str] = None
    diagnostics: List[Diagnostic] = field(default_factory=list)
    edit: Optional[Dict[str, Any]] = None
    command: Optional[Dict[str, Any]] = None
    is_preferred: bool = False
    disabled: Optional[Dict[str, Any]] = None

    def to_lsp(self) -> Dict[str, Any]:
        result = {"title": self.title}
        if self.kind:
            result["kind"] = self.kind
        if self.diagnostics:
            result["diagnostics"] = [d.to_lsp() for d in self.diagnostics]
        if self.edit:
            result["edit"] = self.edit
        if self.command:
            result["command"] = self.command
        if self.is_preferred:
            result["isPreferred"] = True
        if self.disabled:
            result["disabled"] = self.disabled
        return result


@dataclass
class CompletionItem:
    """Completion item."""
    label: str
    kind: Optional[int] = None
    detail: Optional[str] = None
    documentation: Optional[Union[str, Dict[str, Any]]] = None
    insert_text: Optional[str] = None
    insert_text_format: int = 1  # PlainText
    text_edit: Optional[Dict[str, Any]] = None
    filter_text: Optional[str] = None
    sort_text: Optional[str] = None
    preselect: bool = False

    def to_lsp(self) -> Dict[str, Any]:
        result = {"label": self.label}
        if self.kind is not None:
            result["kind"] = self.kind
        if self.detail:
            result["detail"] = self.detail
        if self.documentation:
            result["documentation"] = self.documentation
        if self.insert_text:
            result["insertText"] = self.insert_text
        if self.insert_text_format != 1:
            result["insertTextFormat"] = self.insert_text_format
        if self.text_edit:
            result["textEdit"] = self.text_edit
        if self.filter_text:
            result["filterText"] = self.filter_text
        if self.sort_text:
            result["sortText"] = self.sort_text
        if self.preselect:
            result["preselect"] = True
        return result


@dataclass
class InlineCompletionItem:
    """Inline completion item."""
    insert_text: str
    filter_text: Optional[str] = None
    range: Optional[Range] = None

    def to_lsp(self) -> Dict[str, Any]:
        result = {"insertText": self.insert_text}
        if self.filter_text:
            result["filterText"] = self.filter_text
        if self.range:
            result["range"] = self.range.to_lsp()
        return result


class LSPServer(ABC):
    """Abstract LSP server."""

    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version
        self._capabilities: Dict[str, Any] = {}
        self._handlers: Dict[str, Callable] = {}
        self._initialized = False

    @abstractmethod
    async def start(self) -> None:
        """Start the server."""
        pass

    @abstractmethod
    async def stop(self) -> None:
        """Stop the server."""
        pass

    def register_handler(self, method: str, handler: Callable) -> None:
        """Register request handler."""
        self._handlers[method] = handler

    def set_capability(self, key: str, value: Any) -> None:
        """Set server capability."""
        self._capabilities[key] = value

    def get_capabilities(self) -> Dict[str, Any]:
        """Get server capabilities."""
        return {
            "textDocumentSync": 2,  # Incremental
            "completionProvider": {"triggerCharacters": [".", ":", "@"]},
            "hoverProvider": True,
            "definitionProvider": True,
            "referencesProvider": True,
            "renameProvider": True,
            "documentFormattingProvider": True,
            "codeActionProvider": True,
            "diagnosticProvider": {"interFileDependencies": True},
            "inlineCompletionProvider": True,
            **self._capabilities
        }


class LSPClient:
    """LSP client for communicating with language servers."""

    def __init__(self, server_command: List[str], root_uri: str):
        self.server_command = server_command
        self.root_uri = root_uri
        self._process: Optional[asyncio.subprocess.Process] = None
        self._request_id = 0
        self._pending: Dict[int, asyncio.Future] = {}
        self._capabilities: Dict[str, Any] = {}
        self._initialized = False

    async def start(self) -> bool:
        """Start language server process."""
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self.server_command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            # Start reading loop
            asyncio.create_task(self._read_loop())
            # Initialize
            return await self.initialize()
        except Exception as e:
            logger.error(f"Failed to start LSP server: {e}")
            return False

    async def stop(self) -> None:
        """Stop language server."""
        if self._process:
            await self.shutdown()
            self._process.terminate()
            await self._process.wait()

    async def _read_loop(self) -> None:
        """Read messages from server."""
        if not self._process or not self._process.stdout:
            return

        buffer = b""
        while True:
            try:
                chunk = await self._process.stdout.read(4096)
                if not chunk:
                    break
                buffer += chunk

                # Parse Content-Length headers
                while b"\r\n\r\n" in buffer:
                    header_end = buffer.index(b"\r\n\r\n")
                    headers = buffer[:header_end].decode()
                    buffer = buffer[header_end + 4:]

                    content_length = 0
                    for line in headers.split("\r\n"):
                        if line.lower().startswith("content-length:"):
                            content_length = int(line.split(":")[1].strip())
                            break

                    if len(buffer) >= content_length:
                        message_data = buffer[:content_length]
                        buffer = buffer[content_length:]
                        await self._handle_message(message_data)
            except Exception as e:
                logger.error(f"LSP read error: {e}")
                break

    async def _handle_message(self, data: bytes) -> None:
        """Handle incoming message."""
        try:
            message = json.loads(data.decode())
            if "id" in message and message["id"] in self._pending:
                future = self._pending.pop(message["id"])
                if "error" in message:
                    future.set_exception(Exception(message["error"]))
                else:
                    future.set_result(message.get("result"))
            elif "method" in message:
                # Notification or request
                await self._handle_notification(message)
        except Exception as e:
            logger.error(f"Message handling error: {e}")

    async def _handle_notification(self, message: Dict[str, Any]) -> None:
        """Handle notification from server."""
        method = message.get("method")
        params = message.get("params", {})

        if method == "textDocument/publishDiagnostics":
            # Handle diagnostics
            pass
        elif method == "window/logMessage":
            logger.info(f"LSP: {params.get('message')}")

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    async def _send_request(self, method: str, params: Dict[str, Any]) -> Any:
        """Send request and wait for response."""
        if not self._process or not self._process.stdin:
            raise RuntimeError("Server not started")

        request_id = self._next_id()
        message = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params
        }

        future = asyncio.get_event_loop().create_future()
        self._pending[request_id] = future

        data = json.dumps(message).encode()
        header = f"Content-Length: {len(data)}\r\n\r\n".encode()
        self._process.stdin.write(header + data)
        await self._process.stdin.drain()

        try:
            return await asyncio.wait_for(future, timeout=30.0)
        except asyncio.TimeoutError:
            self._pending.pop(request_id, None)
            raise TimeoutError(f"Request {method} timed out")

    async def _send_notification(self, method: str, params: Dict[str, Any]) -> None:
        """Send notification (no response expected)."""
        if not self._process or not self._process.stdin:
            return

        message = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        }

        data = json.dumps(message).encode()
        header = f"Content-Length: {len(data)}\r\n\r\n".encode()
        self._process.stdin.write(header + data)
        await self._process.stdin.drain()

    async def initialize(self) -> bool:
        """Initialize LSP connection."""
        result = await self._send_request(LSPMethod.INITIALIZE, {
            "processId": os.getpid(),
            "rootUri": self.root_uri,
            "capabilities": {}
        })
        self._capabilities = result.get("capabilities", {})
        await self._send_notification(LSPMethod.INITIALIZED, {})
        self._initialized = True
        return True

    async def shutdown(self) -> None:
        """Shutdown server."""
        if self._initialized:
            await self._send_request(LSPMethod.SHUTDOWN, {})
            await self._send_notification(LSPMethod.EXIT, {})
            self._initialized = False

    # Text document methods

    async def did_open(self, uri: str, language_id: str, version: int, text: str) -> None:
        """Notify server of document open."""
        await self._send_notification(LSPMethod.TEXT_DOCUMENT_DID_OPEN, {
            "textDocument": {
                "uri": uri,
                "languageId": language_id,
                "version": version,
                "text": text
            }
        })

    async def did_change(self, uri: str, version: int, changes: List[Dict[str, Any]]) -> None:
        """Notify server of document change."""
        await self._send_notification(LSPMethod.TEXT_DOCUMENT_DID_CHANGE, {
            "textDocument": {"uri": uri, "version": version},
            "contentChanges": changes
        })

    async def did_close(self, uri: str) -> None:
        """Notify server of document close."""
        await self._send_notification(LSPMethod.TEXT_DOCUMENT_DID_CLOSE, {
            "textDocument": {"uri": uri}
        })

    async def did_save(self, uri: str, text: Optional[str] = None) -> None:
        """Notify server of document save."""
        params = {"textDocument": {"uri": uri}}
        if text is not None:
            params["textDocument"]["text"] = text
        await self._send_notification(LSPMethod.TEXT_DOCUMENT_DID_SAVE, params)

    async def completion(self, uri: str, position: Position, trigger_character: Optional[str] = None) -> List[CompletionItem]:
        """Request completions."""
        params = {
            "textDocument": {"uri": uri},
            "position": position.to_lsp(),
            "context": {"triggerKind": 1}
        }
        if trigger_character:
            params["context"]["triggerCharacter"] = trigger_character

        result = await self._send_request(LSPMethod.TEXT_DOCUMENT_COMPLETION, params)
        items = result.get("items", result) if result else []
        return [CompletionItem(**item) for item in items]

    async def hover(self, uri: str, position: Position) -> Optional[Dict[str, Any]]:
        """Request hover information."""
        return await self._send_request(LSPMethod.TEXT_DOCUMENT_HOVER, {
            "textDocument": {"uri": uri},
            "position": position.to_lsp()
        })

    async def definition(self, uri: str, position: Position) -> List[Dict[str, Any]]:
        """Request definition locations."""
        result = await self._send_request(LSPMethod.TEXT_DOCUMENT_DEFINITION, {
            "textDocument": {"uri": uri},
            "position": position.to_lsp()
        })
        return result if isinstance(result, list) else [result] if result else []

    async def references(self, uri: str, position: Position, include_declaration: bool = True) -> List[Dict[str, Any]]:
        """Request references."""
        return await self._send_request(LSPMethod.TEXT_DOCUMENT_REFERENCES, {
            "textDocument": {"uri": uri},
            "position": position.to_lsp(),
            "context": {"includeDeclaration": include_declaration}
        })

    async def rename(self, uri: str, position: Position, new_name: str) -> Optional[Dict[str, Any]]:
        """Request rename."""
        return await self._send_request(LSPMethod.TEXT_DOCUMENT_RENAME, {
            "textDocument": {"uri": uri},
            "position": position.to_lsp(),
            "newName": new_name
        })

    async def formatting(self, uri: str, options: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Request document formatting."""
        return await self._send_request(LSPMethod.TEXT_DOCUMENT_FORMATTING, {
            "textDocument": {"uri": uri},
            "options": options or {"tabSize": 4, "insertSpaces": True}
        })

    async def code_action(self, uri: str, range: Range, diagnostics: List[Diagnostic]) -> List[CodeAction]:
        """Request code actions."""
        result = await self._send_request(LSPMethod.TEXT_DOCUMENT_CODE_ACTION, {
            "textDocument": {"uri": uri},
            "range": range.to_lsp(),
            "context": {
                "diagnostics": [d.to_lsp() for d in diagnostics]
            }
        })
        return [CodeAction(**item) for item in result] if result else []

    async def inline_completion(self, uri: str, position: Position, context: Dict[str, Any] = None) -> List[InlineCompletionItem]:
        """Request inline completions."""
        params = {
            "textDocument": {"uri": uri},
            "position": position.to_lsp()
        }
        if context:
            params["context"] = context

        result = await self._send_request(LSPMethod.TEXT_DOCUMENT_INLINE_COMPLETION, params)
        items = result.get("items", result) if result else []
        return [InlineCompletionItem(**item) for item in items]


class IDEHooks:
    """
    IDE integration hooks for VS Code, Neovim, Zed.
    
    Features:
    - LSP server registration and management
    - DAP adapter registration
    - Diagnostics publishing
    - Code actions and refactoring
    - Inline completions
    - IDE-specific extensions
    """

    def __init__(self):
        self._lsp_servers: Dict[str, LSPClient] = {}
        self._dap_adapters: Dict[str, Dict[str, Any]] = {}
        self._ide_type: Optional[IDEType] = None
        self._ide_config: Dict[str, Any] = {}
        self._diagnostics: Dict[str, List[Diagnostic]] = {}
        self._callbacks: Dict[str, List[Callable]] = defaultdict(list)

    def detect_ide(self) -> IDEType:
        """Detect current IDE environment."""
        # Check environment variables
        if os.environ.get("TERM_PROGRAM") == "vscode" or os.environ.get("VSCODE_PID"):
            self._ide_type = IDEType.VSCODE
        elif os.environ.get("NVIM") or os.environ.get("NEOVIM"):
            self._ide_type = IDEType.NEOVIM
        elif os.environ.get("ZED"):
            self._ide_type = IDEType.ZED
        elif os.environ.get("CURSOR"):
            self._ide_type = IDEType.CURSOR
        elif os.environ.get("WINDSURF"):
            self._ide_type = IDEType.WINDSURF

        return self._ide_type or IDEType.VSCODE

    def set_ide(self, ide_type: IDEType, config: Dict[str, Any] = None) -> None:
        """Set IDE type and configuration."""
        self._ide_type = ide_type
        self._ide_config = config or {}

    # LSP Server Management

    async def register_lsp(
        self,
        name: str,
        command: List[str],
        root_path: Union[str, Path],
        languages: List[str] = None
    ) -> LSPClient:
        """
        Register and start LSP server.
        
        Args:
            name: Server identifier
            command: Server command (e.g., ["pyright-langserver", "--stdio"])
            root_path: Project root path
            languages: Supported language IDs
            
        Returns:
            LSPClient instance
        """
        root_uri = Path(root_path).resolve().as_uri()
        client = LSPClient(command, root_uri)

        if await client.start():
            self._lsp_servers[name] = client
            logger.info(f"Registered LSP server: {name}")
            return client
        else:
            raise RuntimeError(f"Failed to start LSP server: {name}")

    def get_lsp(self, name: str) -> Optional[LSPClient]:
        """Get LSP client by name."""
        return self._lsp_servers.get(name)

    async def unregister_lsp(self, name: str) -> bool:
        """Unregister and stop LSP server."""
        client = self._lsp_servers.pop(name, None)
        if client:
            await client.stop()
            return True
        return False

    async def stop_all_lsp(self) -> None:
        """Stop all LSP servers."""
        for name in list(self._lsp_servers.keys()):
            await self.unregister_lsp(name)

    # DAP Adapter Management

    def register_dap(self, name: str, adapter_config: Dict[str, Any]) -> None:
        """
        Register DAP (Debug Adapter Protocol) adapter.
        
        Args:
            name: Adapter name (e.g., "python", "node", "cpp")
            adapter_config: Adapter configuration
        """
        self._dap_adapters[name] = adapter_config
        logger.info(f"Registered DAP adapter: {name}")

    def get_dap_adapter(self, name: str) -> Optional[Dict[str, Any]]:
        """Get DAP adapter configuration."""
        return self._dap_adapters.get(name)

    def list_dap_adapters(self) -> List[str]:
        """List registered DAP adapters."""
        return list(self._dap_adapters.keys())

    # Diagnostics

    def publish_diagnostics(self, uri: str, diagnostics: List[Diagnostic]) -> None:
        """Publish diagnostics for a document."""
        self._diagnostics[uri] = diagnostics
        # Notify callbacks
        for callback in self._callbacks.get("diagnostics", []):
            try:
                callback(uri, diagnostics)
            except Exception as e:
                logger.error(f"Diagnostics callback error: {e}")

    def get_diagnostics(self, uri: str) -> List[Diagnostic]:
        """Get diagnostics for a document."""
        return self._diagnostics.get(uri, [])

    def clear_diagnostics(self, uri: str) -> None:
        """Clear diagnostics for a document."""
        self._diagnostics.pop(uri, None)

    # Code Actions

    async def request_code_actions(
        self,
        uri: str,
        range: Range,
        lsp_name: str = "default"
    ) -> List[CodeAction]:
        """Request code actions from LSP."""
        client = self._lsp_servers.get(lsp_name)
        if not client:
            return []

        diagnostics = self.get_diagnostics(uri)
        return await client.code_action(uri, range, diagnostics)

    async def apply_code_action(self, action: CodeAction) -> bool:
        """Apply code action (workspace edit)."""
        if action.edit:
            # Apply workspace edit
            for uri, edits in action.edit.get("changes", {}).items():
                await self._apply_text_edits(uri, edits)
            for edit in action.edit.get("documentChanges", []):
                if "textDocument" in edit:
                    uri = edit["textDocument"]["uri"]
                    edits = edit.get("edits", [])
                    await self._apply_text_edits(uri, edits)
            return True
        return False

    async def _apply_text_edits(self, uri: str, edits: List[Dict[str, Any]]) -> None:
        """Apply text edits to document."""
        # This would integrate with the IDE's document model
        pass

    # Inline Completion

    async def request_inline_completion(
        self,
        uri: str,
        position: Position,
        lsp_name: str = "default",
        context: Dict[str, Any] = None
    ) -> List[InlineCompletionItem]:
        """Request inline completion from LSP."""
        client = self._lsp_servers.get(lsp_name)
        if not client:
            return []
        return await client.inline_completion(uri, position, context)

    # IDE-specific methods

    async def setup_vscode_extension(self, extension_path: Union[str, Path]) -> bool:
        """Install VS Code extension."""
        try:
            result = subprocess.run(
                ["code", "--install-extension", str(extension_path)],
                capture_output=True,
                text=True
            )
            return result.returncode == 0
        except Exception as e:
            logger.error(f"VS Code extension install failed: {e}")
            return False

    async def setup_neovim_plugin(self, plugin_spec: str) -> bool:
        """Setup Neovim plugin (via packer/lazy)."""
        # This would modify Neovim config
        logger.info(f"Neovim plugin setup: {plugin_spec}")
        return True

    async def setup_zed_extension(self, extension_name: str) -> bool:
        """Setup Zed extension."""
        logger.info(f"Zed extension setup: {extension_name}")
        return True

    def generate_vscode_settings(self) -> Dict[str, Any]:
        """Generate VS Code settings.json for LSP/DAP."""
        settings = {
            "editor.inlineSuggest.enabled": True,
            "editor.quickSuggestions": {
                "other": True,
                "comments": True,
                "strings": True
            },
            "editor.suggest.snippetsPreventQuickSuggestions": False,
        }

        # Add LSP configurations
        for name, client in self._lsp_servers.items():
            settings[f"[{client._capabilities.get('languageId', '')}]"] = {
                "editor.defaultFormatter": name
            }

        # Add DAP configurations
        if self._dap_adapters:
            settings["launch"] = {
                "configurations": [
                    {"type": name, "request": "launch", **config}
                    for name, config in self._dap_adapters.items()
                ]
            }

        return settings

    def generate_neovim_lsp_config(self) -> str:
        """Generate Neovim LSP configuration (lua)."""
        lines = ["-- LSP Configuration", "local lspconfig = require('lspconfig')", ""]

        for name, client in self._lsp_servers.items():
            cmd = client.server_command
            lines.append(f"lspconfig.{name}.setup {{")
            lines.append(f"  cmd = {json.dumps(cmd)},")
            lines.append(f"  root_dir = lspconfig.util.root_pattern('.git'),")
            lines.append(f"}}")
            lines.append("")

        return "\n".join(lines)

    # Event callbacks

    def on_diagnostics(self, callback: Callable[[str, List[Diagnostic]], None]) -> None:
        """Register diagnostics callback."""
        self._callbacks["diagnostics"].append(callback)

    def on_completion(self, callback: Callable[[str, Position, List[CompletionItem]], None]) -> None:
        """Register completion callback."""
        self._callbacks["completion"].append(callback)

    # Utility

    async def format_document(self, uri: str, lsp_name: str = "default") -> List[Dict[str, Any]]:
        """Format document using LSP."""
        client = self._lsp_servers.get(lsp_name)
        if not client:
            return []
        return await client.formatting(uri)

    async def goto_definition(self, uri: str, position: Position, lsp_name: str = "default") -> List[Dict[str, Any]]:
        """Go to definition."""
        client = self._lsp_servers.get(lsp_name)
        if not client:
            return []
        return await client.definition(uri, position)

    async def find_references(self, uri: str, position: Position, lsp_name: str = "default") -> List[Dict[str, Any]]:
        """Find references."""
        client = self._lsp_servers.get(lsp_name)
        if not client:
            return []
        return await client.references(uri, position)

    async def rename_symbol(self, uri: str, position: Position, new_name: str, lsp_name: str = "default") -> Optional[Dict[str, Any]]:
        """Rename symbol."""
        client = self._lsp_servers.get(lsp_name)
        if not client:
            return None
        return await client.rename(uri, position, new_name)


# Predefined LSP server configurations

LSP_SERVERS = {
    "python": {
        "command": ["pyright-langserver", "--stdio"],
        "languages": ["python"]
    },
    "typescript": {
        "command": ["typescript-language-server", "--stdio"],
        "languages": ["typescript", "javascript", "typescriptreact", "javascriptreact"]
    },
    "rust": {
        "command": ["rust-analyzer"],
        "languages": ["rust"]
    },
    "go": {
        "command": ["gopls"],
        "languages": ["go"]
    },
    "cpp": {
        "command": ["clangd"],
        "languages": ["cpp", "c", "cuda"]
    },
    "lua": {
        "command": ["lua-language-server"],
        "languages": ["lua"]
    },
    "json": {
        "command": ["vscode-json-language-server", "--stdio"],
        "languages": ["json", "jsonc"]
    },
    "yaml": {
        "command": ["yaml-language-server", "--stdio"],
        "languages": ["yaml"]
    },
    "dockerfile": {
        "command": ["dockerfile-language-server-nodejs", "--stdio"],
        "languages": ["dockerfile"]
    },
}


def create_ide_hooks(ide_type: IDEType = None) -> IDEHooks:
    """Create IDEHooks instance."""
    hooks = IDEHooks()
    if ide_type:
        hooks.set_ide(ide_type)
    else:
        hooks.detect_ide()
    return hooks


async def setup_default_lsp_servers(hooks: IDEHooks, root_path: Union[str, Path]) -> Dict[str, LSPClient]:
    """Setup default LSP servers for project."""
    clients = {}
    for name, config in LSP_SERVERS.items():
        try:
            client = await hooks.register_lsp(name, config["command"], root_path, config["languages"])
            clients[name] = client
        except Exception as e:
            logger.warning(f"Failed to start {name} LSP: {e}")
    return clients