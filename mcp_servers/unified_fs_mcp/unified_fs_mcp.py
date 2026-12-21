#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified FS MCP Server - Unified filesystem abstraction via MCP.

Tools:
- fs_list: List files in a directory (any provider)
- fs_read: Read file content (any provider)
- fs_write: Write content to file (any provider)
- fs_stat: Get file/folder metadata
- fs_search: Search files matching query
- fs_mkdir: Create directory
- fs_delete: Delete file or directory
- fs_copy: Copy file (supports cross-provider)
- fs_move: Move file (supports cross-provider)

Auto-detects scheme from path prefix:
- file:// or /local/path -> Local filesystem
- gdrive://folder_id/... -> Google Drive
- s3://bucket/key -> AWS S3
- http://, https:// -> HTTP read-only
"""
import sys
import os
import asyncio
import json
import logging
from typing import Dict, Any, Optional, Union, List

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mcp_server_base import MCPServerBase, TransportType, create_server, run_server

# Import unified filesystem
try:
    from unified_fs import (
        UnifiedFS, FileInfo, get_unified_fs,
        fs_list, fs_read, fs_write, fs_stat, fs_search,
        fs_mkdir, fs_delete, fs_copy, fs_move
    )
    _UNIFIED_FS_AVAILABLE = True
except ImportError as e:
    _UNIFIED_FS_AVAILABLE = False
    _import_error = str(e)


class UnifiedFSMCPServer(MCPServerBase):
    """Unified Filesystem MCP Server."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fs: Optional[UnifiedFS] = None
        self._initialized = False
    
    async def initialize(self) -> Dict[str, Any]:
        """Initialize server and unified filesystem."""
        self._state = self._state.INITIALIZING
        self._logger.info(f"Initializing {self.name} v{self.version}")
        
        if not _UNIFIED_FS_AVAILABLE:
            raise RuntimeError(f"Unified FS not available: {_import_error}")
        
        try:
            # Initialize unified filesystem
            self.fs = get_unified_fs()
            
            # Register Google Drive provider if credentials available
            creds_json = os.environ.get('GOOGLE_DRIVE_CREDENTIALS_JSON')
            token_json = os.environ.get('GOOGLE_DRIVE_TOKEN_JSON')
            if creds_json:
                try:
                    from unified_fs import GoogleDriveFSProvider
                    gdrive_provider = GoogleDriveFSProvider(creds_json, token_json)
                    self.fs.register('gdrive', gdrive_provider)
                    self._logger.info("Registered Google Drive provider")
                except Exception as e:
                    self._logger.warning(f"Could not register Google Drive provider: {e}")
            
            # Register S3 provider if credentials available
            aws_key = os.environ.get('AWS_ACCESS_KEY_ID')
            aws_secret = os.environ.get('AWS_SECRET_ACCESS_KEY')
            if aws_key and aws_secret:
                try:
                    from unified_fs import S3FSProvider
                    s3_provider = S3FSProvider(
                        aws_access_key_id=aws_key,
                        aws_secret_access_key=aws_secret,
                        region_name=os.environ.get('AWS_REGION', 'us-east-1'),
                        endpoint_url=os.environ.get('AWS_S3_ENDPOINT')
                    )
                    self.fs.register('s3', s3_provider)
                    self._logger.info("Registered S3 provider")
                except Exception as e:
                    self._logger.warning(f"Could not register S3 provider: {e}")
            
            # Register capabilities
            await self._register_all_capabilities()
            
            self._initialized = True
            self._state = self._state.STARTED
            self._logger.info(f"{self.name} initialized successfully")
            
            return {
                "protocolVersion": "2024-11-05",
                "capabilities": self._capabilities.to_dict(),
                "serverInfo": {
                    "name": self.name,
                    "version": self.version,
                }
            }
        except Exception as e:
            self._state = self._state.ERROR
            self._logger.error(f"Initialization failed: {e}")
            raise
    
    async def register_tools(self):
        """Register all unified filesystem tools."""
        
        @self.tool(
            "fs_list",
            "List files in a directory (supports file://, gdrive://, s3://, http://, https://)",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path with scheme (e.g., gdrive://folder_id/, file:///home/user, s3://bucket/prefix/)"}
                },
                "required": ["path"]
            }
        )
        async def fs_list_tool(args: Dict[str, Any]) -> str:
            path = args.get("path", "")
            
            if not path:
                return "DITOLAK: path is required"
            
            try:
                files = await fs_list(path)
                return json.dumps({
                    "files": [f.to_dict() for f in files],
                    "count": len(files),
                    "path": path
                }, indent=2)
            except Exception as e:
                self._logger.error(f"fs_list error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "fs_read",
            "Read file content from any supported filesystem",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path with scheme (e.g., gdrive://file_id, file:///path/to/file.txt, s3://bucket/key, https://example.com/file.txt)"},
                    "encoding": {"type": "string", "description": "Text encoding (default: utf-8)", "default": "utf-8"}
                },
                "required": ["path"]
            }
        )
        async def fs_read_tool(args: Dict[str, Any]) -> str:
            path = args.get("path", "")
            encoding = args.get("encoding", "utf-8")
            
            if not path:
                return "DITOLAK: path is required"
            
            try:
                content = await fs_read(path, encoding)
                if isinstance(content, bytes):
                    # Return base64 for binary content
                    import base64
                    return json.dumps({
                        "content_base64": base64.b64encode(content).decode(),
                        "encoding": "base64",
                        "size": len(content),
                        "path": path
                    }, indent=2)
                return json.dumps({
                    "content": content,
                    "encoding": encoding,
                    "size": len(content),
                    "path": path
                }, indent=2)
            except Exception as e:
                self._logger.error(f"fs_read error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "fs_write",
            "Write content to file in any supported filesystem",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path with scheme (e.g., gdrive://folder_id/file.txt, file:///path/to/file.txt, s3://bucket/key)"},
                    "content": {"type": "string", "description": "Content to write (text)"},
                    "mode": {"type": "string", "description": "Write mode", "default": "overwrite", "enum": ["overwrite", "append"]}
                },
                "required": ["path", "content"]
            }
        )
        async def fs_write_tool(args: Dict[str, Any]) -> str:
            path = args.get("path", "")
            content = args.get("content", "")
            mode = args.get("mode", "overwrite")
            
            if not path:
                return "DITOLAK: path is required"
            
            try:
                result = await fs_write(path, content, mode)
                return json.dumps(result.to_dict(), indent=2)
            except Exception as e:
                self._logger.error(f"fs_write error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "fs_stat",
            "Get file/folder metadata from any supported filesystem",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path with scheme (e.g., gdrive://file_id, file:///path/to/file, s3://bucket/key)"}
                },
                "required": ["path"]
            }
        )
        async def fs_stat_tool(args: Dict[str, Any]) -> str:
            path = args.get("path", "")
            
            if not path:
                return "DITOLAK: path is required"
            
            try:
                info = await fs_stat(path)
                return json.dumps(info.to_dict(), indent=2)
            except Exception as e:
                self._logger.error(f"fs_stat error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "fs_search",
            "Search files in a directory matching query",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path with scheme to search in"},
                    "query": {"type": "string", "description": "Search query (glob pattern or content search)"}
                },
                "required": ["path", "query"]
            }
        )
        async def fs_search_tool(args: Dict[str, Any]) -> str:
            path = args.get("path", "")
            query = args.get("query", "")
            
            if not path:
                return "DITOLAK: path is required"
            if not query:
                return "DITOLAK: query is required"
            
            try:
                files = await fs_search(path, query)
                return json.dumps({
                    "files": [f.to_dict() for f in files],
                    "count": len(files),
                    "path": path,
                    "query": query
                }, indent=2)
            except Exception as e:
                self._logger.error(f"fs_search error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "fs_mkdir",
            "Create directory in any supported filesystem",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path with scheme (e.g., gdrive://parent_id/new_folder, file:///path/to/new_dir, s3://bucket/new_prefix/)"}
                },
                "required": ["path"]
            }
        )
        async def fs_mkdir_tool(args: Dict[str, Any]) -> str:
            path = args.get("path", "")
            
            if not path:
                return "DITOLAK: path is required"
            
            try:
                result = await fs_mkdir(path)
                return json.dumps(result.to_dict(), indent=2)
            except Exception as e:
                self._logger.error(f"fs_mkdir error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "fs_delete",
            "Delete file or directory from any supported filesystem",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path with scheme to delete"}
                },
                "required": ["path"]
            }
        )
        async def fs_delete_tool(args: Dict[str, Any]) -> str:
            path = args.get("path", "")
            
            if not path:
                return "DITOLAK: path is required"
            
            try:
                result = await fs_delete(path)
                return json.dumps({
                    "success": result,
                    "path": path
                }, indent=2)
            except Exception as e:
                self._logger.error(f"fs_delete error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "fs_copy",
            "Copy file from source to destination (supports cross-provider copy)",
            {
                "type": "object",
                "properties": {
                    "src": {"type": "string", "description": "Source path with scheme"},
                    "dst": {"type": "string", "description": "Destination path with scheme"}
                },
                "required": ["src", "dst"]
            }
        )
        async def fs_copy_tool(args: Dict[str, Any]) -> str:
            src = args.get("src", "")
            dst = args.get("dst", "")
            
            if not src or not dst:
                return "DITOLAK: src and dst are required"
            
            try:
                result = await fs_copy(src, dst)
                return json.dumps(result.to_dict(), indent=2)
            except Exception as e:
                self._logger.error(f"fs_copy error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "fs_move",
            "Move file from source to destination (supports cross-provider move)",
            {
                "type": "object",
                "properties": {
                    "src": {"type": "string", "description": "Source path with scheme"},
                    "dst": {"type": "string", "description": "Destination path with scheme"}
                },
                "required": ["src", "dst"]
            }
        )
        async def fs_move_tool(args: Dict[str, Any]) -> str:
            src = args.get("src", "")
            dst = args.get("dst", "")
            
            if not src or not dst:
                return "DITOLAK: src and dst are required"
            
            try:
                result = await fs_move(src, dst)
                return json.dumps(result.to_dict(), indent=2)
            except Exception as e:
                self._logger.error(f"fs_move error: {e}")
                return f"gagal: {str(e)}"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8040)
    args = parser.parse_args()
    
    server = UnifiedFSMCPServer(
        name="unified-fs-server",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    asyncio.run(run_server(server))