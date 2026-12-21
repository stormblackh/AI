#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filesystem Ripgrep MCP Server - Fast file search capabilities.

Tools:
- glob_search: Fast glob pattern file matching
- ripgrep_search: Fast regex search using ripgrep (rg) binary with Python fallback
- file_read: Read file contents with offset/limit support
"""
import sys
import os
import asyncio
import subprocess
import shutil
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_server_base import MCPServerBase, TransportType, create_server, run_server


class FilesystemRipgrepServer(MCPServerBase):
    """MCP Server for fast filesystem search operations."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rg_path = self._find_ripgrep()
        self._default_root = os.getcwd()
    
    def _find_ripgrep(self) -> Optional[str]:
        """Find ripgrep binary in PATH."""
        rg_path = shutil.which("rg")
        if rg_path:
            self._logger.info(f"Found ripgrep at: {rg_path}")
            return rg_path
        self._logger.warning("ripgrep (rg) not found in PATH, will use Python fallback")
        return None
    
    def _validate_path(self, path: str, root: Optional[str] = None) -> Path:
        """Validate and resolve path within allowed root directory."""
        root_path = Path(root or self._default_root).resolve()
        target_path = Path(path).resolve()
        
        # Security: ensure path is within root
        try:
            target_path.relative_to(root_path)
        except ValueError:
            raise ValueError(f"Path '{path}' is outside allowed root '{root_path}'")
        
        return target_path
    
    async def register_tools(self):
        """Register all filesystem search tools."""
        
        @self.tool(
            "glob_search",
            "Find files matching a glob pattern",
            {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern (e.g., '**/*.py', 'src/**/*.ts')"},
                    "root": {"type": "string", "description": "Root directory to search from (default: current working directory)"},
                    "max_results": {"type": "integer", "description": "Maximum number of results to return (default: 100)", "default": 100}
                },
                "required": ["pattern"]
            }
        )
        async def glob_search(args: Dict[str, Any]) -> str:
            pattern = args.get("pattern", "")
            root = args.get("root", self._default_root)
            max_results = args.get("max_results", 100)
            
            if not pattern:
                return "DITOLAK: pattern is required"
            
            try:
                root_path = Path(root).resolve()
                if not root_path.exists():
                    return f"DITOLAK: root directory '{root}' does not exist"
                
                # Use glob with recursive flag
                matches = list(root_path.rglob(pattern)) if "**" in pattern else list(root_path.glob(pattern))
                
                # Filter to files only and limit results
                files = [str(p.relative_to(root_path)) for p in matches if p.is_file()][:max_results]
                
                return json.dumps({
                    "files": files,
                    "count": len(files),
                    "truncated": len(matches) > max_results
                }, indent=2)
                
            except Exception as e:
                self._logger.error(f"glob_search error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "ripgrep_search",
            "Search file contents using ripgrep (fast regex search)",
            {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search pattern (regex by default)"},
                    "root": {"type": "string", "description": "Root directory to search from (default: current working directory)"},
                    "regex": {"type": "boolean", "description": "Treat pattern as regex (default: true)", "default": True},
                    "context_lines": {"type": "integer", "description": "Number of context lines before/after match (default: 2)", "default": 2},
                    "include": {"type": "string", "description": "File pattern to include (e.g., '*.py', '*.{js,ts}')"},
                    "exclude": {"type": "string", "description": "File pattern to exclude (e.g., '*.min.js', 'node_modules/**')"},
                    "max_results": {"type": "integer", "description": "Maximum matches to return (default: 50)", "default": 50}
                },
                "required": ["pattern"]
            }
        )
        async def ripgrep_search(args: Dict[str, Any]) -> str:
            pattern = args.get("pattern", "")
            root = args.get("root", self._default_root)
            use_regex = args.get("regex", True)
            context_lines = args.get("context_lines", 2)
            include = args.get("include")
            exclude = args.get("exclude")
            max_results = args.get("max_results", 50)
            
            if not pattern:
                return "DITOLAK: pattern is required"
            
            try:
                root_path = Path(root).resolve()
                if not root_path.exists():
                    return f"DITOLAK: root directory '{root}' does not exist"
                
                matches = []
                
                if self._rg_path:
                    # Use ripgrep binary for fast search
                    matches = await self._ripgrep_binary_search(
                        root_path, pattern, use_regex, context_lines, include, exclude, max_results
                    )
                else:
                    # Fallback to Python-based search
                    matches = await self._python_grep_search(
                        root_path, pattern, use_regex, context_lines, include, exclude, max_results
                    )
                
                return json.dumps({
                    "matches": matches,
                    "count": len(matches),
                    "used_ripgrep": self._rg_path is not None
                }, indent=2)
                
            except Exception as e:
                self._logger.error(f"ripgrep_search error: {e}")
                return f"gagal: {str(e)}"
        
        @self.tool(
            "file_read",
            "Read file contents with optional offset and limit",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                    "root": {"type": "string", "description": "Root directory (default: current working directory)"},
                    "offset": {"type": "integer", "description": "Line offset to start reading from (0-indexed, default: 0)", "default": 0},
                    "limit": {"type": "integer", "description": "Maximum number of lines to read (default: 2000)", "default": 2000}
                },
                "required": ["path"]
            }
        )
        async def file_read(args: Dict[str, Any]) -> str:
            path = args.get("path", "")
            root = args.get("root", self._default_root)
            offset = args.get("offset", 0)
            limit = args.get("limit", 2000)
            
            if not path:
                return "DITOLAK: path is required"
            
            try:
                root_path = Path(root).resolve()
                file_path = self._validate_path(path, root)
                
                if not file_path.exists():
                    return f"DITOLAK: file '{path}' does not exist"
                
                if not file_path.is_file():
                    return f"DITOLAK: '{path}' is not a file"
                
                # Check file size (max 10MB)
                file_size = file_path.stat().st_size
                if file_size > 10 * 1024 * 1024:
                    return f"DITOLAK: file too large ({file_size} bytes, max 10MB)"
                
                # Read file with offset/limit
                with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                    lines = f.readlines()
                
                total_lines = len(lines)
                start = max(0, offset)
                end = min(total_lines, offset + limit)
                content_lines = lines[start:end]
                
                return json.dumps({
                    "path": path,
                    "content": "".join(content_lines),
                    "total_lines": total_lines,
                    "offset": offset,
                    "limit": limit,
                    "lines_read": len(content_lines),
                    "truncated": end < total_lines
                }, indent=2)
                
            except ValueError as e:
                return f"DITOLAK: {str(e)}"
            except Exception as e:
                self._logger.error(f"file_read error: {e}")
                return f"gagal: {str(e)}"
    
    async def _ripgrep_binary_search(
        self,
        root_path: Path,
        pattern: str,
        use_regex: bool,
        context_lines: int,
        include: Optional[str],
        exclude: Optional[str],
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Search using ripgrep binary."""
        cmd = [
            self._rg_path,
            "--json",
            "--max-count", str(max_results),
            "--context", str(context_lines),
        ]
        
        if not use_regex:
            cmd.append("--fixed-strings")
        
        if include:
            for inc in include.split(","):
                cmd.extend(["--glob", inc.strip()])
        
        if exclude:
            for exc in exclude.split(","):
                cmd.extend(["--glob", f"!{exc.strip()}"])
        
        cmd.extend([pattern, str(root_path)])
        
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await proc.communicate()
            
            if proc.returncode not in (0, 1):  # 0 = matches, 1 = no matches
                self._logger.warning(f"ripgrep stderr: {stderr.decode()}")
                return []
            
            matches = []
            for line in stdout.decode().strip().split('\n'):
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if data.get("type") == "match":
                        match_data = data["data"]
                        matches.append({
                            "file": str(Path(match_data["path"]["text"]).relative_to(root_path)),
                            "line_num": match_data["line_number"],
                            "line": match_data["lines"]["text"].rstrip('\n'),
                            "context_before": [ctx["text"].rstrip('\n') for ctx in match_data.get("context_before", [])],
                            "context_after": [ctx["text"].rstrip('\n') for ctx in match_data.get("context_after", [])],
                        })
                except json.JSONDecodeError:
                    continue
            
            return matches
            
        except Exception as e:
            self._logger.error(f"ripgrep binary search failed: {e}")
            return []
    
    async def _python_grep_search(
        self,
        root_path: Path,
        pattern: str,
        use_regex: bool,
        context_lines: int,
        include: Optional[str],
        exclude: Optional[str],
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Fallback Python-based grep search."""
        import re
        import fnmatch
        
        # Compile pattern
        try:
            if use_regex:
                regex = re.compile(pattern)
            else:
                regex = re.compile(re.escape(pattern))
        except re.error as e:
            return [{"error": f"Invalid regex pattern: {e}"}]
        
        # Parse include/exclude patterns
        include_patterns = [p.strip() for p in include.split(",")] if include else ["*"]
        exclude_patterns = [p.strip() for p in exclude.split(",")] if exclude else []
        
        matches = []
        files_searched = 0
        
        for file_path in root_path.rglob("*"):
            if not file_path.is_file():
                continue
            
            # Check include/exclude
            rel_path = file_path.relative_to(root_path)
            rel_str = str(rel_path)
            
            # Check exclude first
            excluded = any(fnmatch.fnmatch(rel_str, exc) or fnmatch.fnmatch(file_path.name, exc) for exc in exclude_patterns)
            if excluded:
                continue
            
            # Check include
            included = any(fnmatch.fnmatch(rel_str, inc) or fnmatch.fnmatch(file_path.name, inc) for inc in include_patterns)
            if not included:
                continue
            
            # Skip binary files
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    first_chunk = f.read(1024)
                if '\x00' in first_chunk:
                    continue
            except UnicodeDecodeError:
                continue
            
            files_searched += 1
            if files_searched > 10000:  # Safety limit
                break
            
            # Search file
            try:
                with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                    lines = f.readlines()
                
                for i, line in enumerate(lines):
                    if regex.search(line):
                        start = max(0, i - context_lines)
                        end = min(len(lines), i + context_lines + 1)
                        
                        matches.append({
                            "file": rel_str,
                            "line_num": i + 1,
                            "line": line.rstrip('\n'),
                            "context_before": [l.rstrip('\n') for l in lines[start:i]],
                            "context_after": [l.rstrip('\n') for l in lines[i+1:end]],
                        })
                        
                        if len(matches) >= max_results:
                            return matches
                            
            except Exception:
                continue
        
        return matches


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()
    
    server = FilesystemRipgrepServer(
        name="filesystem-ripgrep-server",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    import asyncio
    asyncio.run(run_server(server))