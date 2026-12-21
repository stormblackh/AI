#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GitHub/GitLab API MCP Server - GitHub operations via REST API.

Tools:
- gh_issue: Manage GitHub issues (create, list, get, comment, close)
- gh_pr: Manage GitHub pull requests (create, list, get, merge, review, comment)
- gh_repo: Manage GitHub repositories (create, fork, list, get, delete)
- gh_action: Manage GitHub Actions (list_runs, get_run, rerun, cancel)
- gh_release: Manage GitHub releases (create, list, get, delete, upload_asset)

Auth: GITHUB_TOKEN env var or GitHub CLI (gh auth token)
Rate limit handling with retry/backoff
"""
import sys
import os
import asyncio
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from urllib.parse import urljoin

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_server_base import MCPServerBase, TransportType, create_server, run_server


@dataclass
class GitHubConfig:
    """GitHub API configuration."""
    token: str
    api_base: str = "https://api.github.com"
    user_agent: str = "mcp-github-server/1.0.0"
    max_retries: int = 3
    base_delay: float = 1.0


class GitHubAPIClient:
    """Async GitHub API client with rate limit handling."""
    
    def __init__(self, config: GitHubConfig, logger):
        self.config = config
        self._logger = logger
        self._session = None
        self._rate_limit_remaining = 5000
        self._rate_limit_reset = 0
    
    async def _get_session(self):
        """Get or create aiohttp session."""
        if self._session is None or self._session.closed:
            try:
                import aiohttp
                timeout = aiohttp.ClientTimeout(total=30)
                self._session = aiohttp.ClientSession(
                    timeout=timeout,
                    headers={
                        "Authorization": f"Bearer {self.config.token}",
                        "Accept": "application/vnd.github+json",
                        "User-Agent": self.config.user_agent,
                        "X-GitHub-Api-Version": "2022-11-28"
                    }
                )
            except ImportError:
                raise RuntimeError("aiohttp required for GitHub API: pip install aiohttp")
        return self._session
    
    async def close(self):
        """Close the session."""
        if self._session and not self._session.closed:
            await self._session.close()
    
    def _check_rate_limit(self, headers: Dict[str, str]):
        """Update rate limit info from response headers."""
        if "x-ratelimit-remaining" in headers:
            self._rate_limit_remaining = int(headers["x-ratelimit-remaining"])
        if "x-ratelimit-reset" in headers:
            self._rate_limit_reset = int(headers["x-ratelimit-reset"])
    
    async def _wait_for_rate_limit(self):
        """Wait if rate limit is exhausted."""
        if self._rate_limit_remaining <= 0:
            wait_time = max(0, self._rate_limit_reset - time.time()) + 1
            self._logger.warning(f"Rate limit exhausted, waiting {wait_time:.1f}s")
            await asyncio.sleep(wait_time)
    
    async def request(
        self,
        method: str,
        path: str,
        params: Optional[Dict] = None,
        json_data: Optional[Dict] = None,
        headers: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Make HTTP request with retry logic."""
        await self._wait_for_rate_limit()
        
        session = await self._get_session()
        url = urljoin(self.config.api_base, path.lstrip('/'))
        
        for attempt in range(self.config.max_retries):
            try:
                async with session.request(
                    method, url, params=params, json=json_data, headers=headers
                ) as response:
                    self._check_rate_limit(response.headers)
                    
                    if response.status == 403 and self._rate_limit_remaining <= 0:
                        # Rate limited, wait and retry
                        await self._wait_for_rate_limit()
                        continue
                    
                    if response.status == 401:
                        raise RuntimeError("Authentication failed: invalid or expired token")
                    
                    if response.status == 404:
                        raise RuntimeError(f"Resource not found: {path}")
                    
                    if response.status >= 400:
                        error_text = await response.text()
                        try:
                            error_data = json.loads(error_text)
                            message = error_data.get("message", error_text)
                        except:
                            message = error_text
                        raise RuntimeError(f"API error {response.status}: {message}")
                    
                    if response.status == 204:
                        return {"success": True}
                    
                    return await response.json()
                    
            except asyncio.TimeoutError:
                if attempt == self.config.max_retries - 1:
                    raise RuntimeError(f"Request timeout after {self.config.max_retries} retries")
                await asyncio.sleep(self.config.base_delay * (2 ** attempt))
            except Exception as e:
                if attempt == self.config.max_retries - 1:
                    raise
                await asyncio.sleep(self.config.base_delay * (2 ** attempt))
        
        raise RuntimeError("Max retries exceeded")


class GitHubServer(MCPServerBase):
    """MCP Server for GitHub API operations."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._client: Optional[GitHubAPIClient] = None
        self._config: Optional[GitHubConfig] = None
    
    def _get_token(self) -> str:
        """Get GitHub token from env or GitHub CLI."""
        # Try environment variable first
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            return token
        
        # Try GitHub CLI
        try:
            result = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except (subprocess.SubprocessError, FileNotFoundError):
            pass
        
        raise RuntimeError(
            "No GitHub token found. Set GITHUB_TOKEN environment variable "
            "or run 'gh auth login' to authenticate with GitHub CLI."
        )
    
    async def _ensure_client(self):
        """Initialize GitHub API client if needed."""
        if self._client is None:
            token = self._get_token()
            self._config = GitHubConfig(token=token)
            self._client = GitHubAPIClient(self._config, self._logger)
    
    async def shutdown(self):
        """Graceful shutdown - close HTTP session."""
        if self._client:
            await self._client.close()
        await super().shutdown()
    
    async def register_tools(self):
        """Register all GitHub API tools."""
        
        # ==================== gh_issue ====================
        @self.tool(
            "gh_issue",
            "Manage GitHub issues: create, list, get, comment, close",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "list", "get", "comment", "close", "reopen"],
                        "description": "Action to perform"
                    },
                    "repo": {"type": "string", "description": "Repository in format 'owner/repo'"},
                    "title": {"type": "string", "description": "Issue title (required for create)"},
                    "body": {"type": "string", "description": "Issue body/description"},
                    "labels": {"type": "array", "items": {"type": "string"}, "description": "Labels to apply"},
                    "assignees": {"type": "array", "items": {"type": "string"}, "description": "Assignees"},
                    "number": {"type": "integer", "description": "Issue number (required for get, comment, close, reopen)"},
                    "state": {"type": "string", "enum": ["open", "closed", "all"], "description": "Filter by state (for list)", "default": "open"},
                    "per_page": {"type": "integer", "description": "Results per page (for list)", "default": 30}
                },
                "required": ["action", "repo"]
            }
        )
        async def gh_issue(args: Dict[str, Any]) -> str:
            await self._ensure_client()
            action = args.get("action")
            repo = args.get("repo")
            
            try:
                if action == "create":
                    if not args.get("title"):
                        return "DITOLAK: title required for create"
                    data = {
                        "title": args["title"],
                        "body": args.get("body", ""),
                        "labels": args.get("labels", []),
                        "assignees": args.get("assignees", [])
                    }
                    result = await self._client.request("POST", f"/repos/{repo}/issues", json_data=data)
                    return json.dumps({"issue": result}, indent=2)
                
                elif action == "list":
                    params = {
                        "state": args.get("state", "open"),
                        "per_page": args.get("per_page", 30)
                    }
                    if "labels" in args and args["labels"]:
                        params["labels"] = ",".join(args["labels"])
                    result = await self._client.request("GET", f"/repos/{repo}/issues", params=params)
                    return json.dumps({"issues": result}, indent=2)
                
                elif action == "get":
                    if not args.get("number"):
                        return "DITOLAK: number required for get"
                    result = await self._client.request("GET", f"/repos/{repo}/issues/{args['number']}")
                    return json.dumps({"issue": result}, indent=2)
                
                elif action == "comment":
                    if not args.get("number") or not args.get("body"):
                        return "DITOLAK: number and body required for comment"
                    data = {"body": args["body"]}
                    result = await self._client.request(
                        "POST", f"/repos/{repo}/issues/{args['number']}/comments", json_data=data
                    )
                    return json.dumps({"comment": result}, indent=2)
                
                elif action in ("close", "reopen"):
                    if not args.get("number"):
                        return "DITOLAK: number required for close/reopen"
                    state = "closed" if action == "close" else "open"
                    data = {"state": state}
                    result = await self._client.request(
                        "PATCH", f"/repos/{repo}/issues/{args['number']}", json_data=data
                    )
                    return json.dumps({"issue": result}, indent=2)
                
                else:
                    return f"DITOLAK: unknown action '{action}'"
                    
            except Exception as e:
                self._logger.error(f"gh_issue error: {e}")
                return f"gagal: {str(e)}"
        
        # ==================== gh_pr ====================
        @self.tool(
            "gh_pr",
            "Manage GitHub pull requests: create, list, get, merge, review, comment",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "list", "get", "merge", "review", "comment", "close", "reopen"],
                        "description": "Action to perform"
                    },
                    "repo": {"type": "string", "description": "Repository in format 'owner/repo'"},
                    "title": {"type": "string", "description": "PR title (required for create)"},
                    "body": {"type": "string", "description": "PR description"},
                    "head": {"type": "string", "description": "Head branch (required for create)"},
                    "base": {"type": "string", "description": "Base branch (default: main)", "default": "main"},
                    "draft": {"type": "boolean", "description": "Create as draft PR", "default": False},
                    "number": {"type": "integer", "description": "PR number (required for get, merge, review, comment, close, reopen)"},
                    "state": {"type": "string", "enum": ["open", "closed", "all"], "description": "Filter by state (for list)", "default": "open"},
                    "per_page": {"type": "integer", "description": "Results per page (for list)", "default": 30},
                    "merge_method": {"type": "string", "enum": ["merge", "squash", "rebase"], "description": "Merge method", "default": "merge"},
                    "review_event": {"type": "string", "enum": ["APPROVE", "REQUEST_CHANGES", "COMMENT"], "description": "Review event type"},
                    "review_body": {"type": "string", "description": "Review comment body"}
                },
                "required": ["action", "repo"]
            }
        )
        async def gh_pr(args: Dict[str, Any]) -> str:
            await self._ensure_client()
            action = args.get("action")
            repo = args.get("repo")
            
            try:
                if action == "create":
                    if not args.get("title") or not args.get("head"):
                        return "DITOLAK: title and head required for create"
                    data = {
                        "title": args["title"],
                        "body": args.get("body", ""),
                        "head": args["head"],
                        "base": args.get("base", "main"),
                        "draft": args.get("draft", False)
                    }
                    result = await self._client.request("POST", f"/repos/{repo}/pulls", json_data=data)
                    return json.dumps({"pull_request": result}, indent=2)
                
                elif action == "list":
                    params = {
                        "state": args.get("state", "open"),
                        "per_page": args.get("per_page", 30)
                    }
                    result = await self._client.request("GET", f"/repos/{repo}/pulls", params=params)
                    return json.dumps({"pull_requests": result}, indent=2)
                
                elif action == "get":
                    if not args.get("number"):
                        return "DITOLAK: number required for get"
                    result = await self._client.request("GET", f"/repos/{repo}/pulls/{args['number']}")
                    return json.dumps({"pull_request": result}, indent=2)
                
                elif action == "merge":
                    if not args.get("number"):
                        return "DITOLAK: number required for merge"
                    data = {
                        "merge_method": args.get("merge_method", "merge")
                    }
                    result = await self._client.request(
                        "PUT", f"/repos/{repo}/pulls/{args['number']}/merge", json_data=data
                    )
                    return json.dumps({"merge": result}, indent=2)
                
                elif action == "review":
                    if not args.get("number") or not args.get("review_event"):
                        return "DITOLAK: number and review_event required for review"
                    data = {
                        "event": args["review_event"],
                        "body": args.get("review_body", "")
                    }
                    result = await self._client.request(
                        "POST", f"/repos/{repo}/pulls/{args['number']}/reviews", json_data=data
                    )
                    return json.dumps({"review": result}, indent=2)
                
                elif action == "comment":
                    if not args.get("number") or not args.get("body"):
                        return "DITOLAK: number and body required for comment"
                    data = {"body": args["body"]}
                    result = await self._client.request(
                        "POST", f"/repos/{repo}/pulls/{args['number']}/comments", json_data=data
                    )
                    return json.dumps({"comment": result}, indent=2)
                
                elif action in ("close", "reopen"):
                    if not args.get("number"):
                        return "DITOLAK: number required for close/reopen"
                    state = "closed" if action == "close" else "open"
                    data = {"state": state}
                    result = await self._client.request(
                        "PATCH", f"/repos/{repo}/pulls/{args['number']}", json_data=data
                    )
                    return json.dumps({"pull_request": result}, indent=2)
                
                else:
                    return f"DITOLAK: unknown action '{action}'"
                    
            except Exception as e:
                self._logger.error(f"gh_pr error: {e}")
                return f"gagal: {str(e)}"
        
        # ==================== gh_repo ====================
        @self.tool(
            "gh_repo",
            "Manage GitHub repositories: create, fork, list, get, delete",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "fork", "list", "get", "delete"],
                        "description": "Action to perform"
                    },
                    "name": {"type": "string", "description": "Repository name (required for create)"},
                    "description": {"type": "string", "description": "Repository description"},
                    "private": {"type": "boolean", "description": "Create as private repo", "default": False},
                    "auto_init": {"type": "boolean", "description": "Initialize with README", "default": True},
                    "owner": {"type": "string", "description": "Owner for list (default: authenticated user)"},
                    "repo": {"type": "string", "description": "Repository in format 'owner/repo' (required for fork, get, delete)"},
                    "fork_org": {"type": "string", "description": "Organization to fork to"},
                    "per_page": {"type": "integer", "description": "Results per page (for list)", "default": 30}
                },
                "required": ["action"]
            }
        )
        async def gh_repo(args: Dict[str, Any]) -> str:
            await self._ensure_client()
            action = args.get("action")
            
            try:
                if action == "create":
                    if not args.get("name"):
                        return "DITOLAK: name required for create"
                    data = {
                        "name": args["name"],
                        "description": args.get("description", ""),
                        "private": args.get("private", False),
                        "auto_init": args.get("auto_init", True)
                    }
                    result = await self._client.request("POST", "/user/repos", json_data=data)
                    return json.dumps({"repository": result}, indent=2)
                
                elif action == "fork":
                    if not args.get("repo"):
                        return "DITOLAK: repo required for fork"
                    data = {}
                    if args.get("fork_org"):
                        data["organization"] = args["fork_org"]
                    result = await self._client.request("POST", f"/repos/{args['repo']}/forks", json_data=data)
                    return json.dumps({"repository": result}, indent=2)
                
                elif action == "list":
                    params = {"per_page": args.get("per_page", 30)}
                    if args.get("owner"):
                        path = f"/users/{args['owner']}/repos"
                    else:
                        path = "/user/repos"
                    result = await self._client.request("GET", path, params=params)
                    return json.dumps({"repositories": result}, indent=2)
                
                elif action == "get":
                    if not args.get("repo"):
                        return "DITOLAK: repo required for get"
                    result = await self._client.request("GET", f"/repos/{args['repo']}")
                    return json.dumps({"repository": result}, indent=2)
                
                elif action == "delete":
                    if not args.get("repo"):
                        return "DITOLAK: repo required for delete"
                    await self._client.request("DELETE", f"/repos/{args['repo']}")
                    return json.dumps({"success": True, "message": f"Repository {args['repo']} deleted"}, indent=2)
                
                else:
                    return f"DITOLAK: unknown action '{action}'"
                    
            except Exception as e:
                self._logger.error(f"gh_repo error: {e}")
                return f"gagal: {str(e)}"
        
        # ==================== gh_action ====================
        @self.tool(
            "gh_action",
            "Manage GitHub Actions: list_runs, get_run, rerun, cancel",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list_runs", "get_run", "rerun", "cancel", "list_workflows"],
                        "description": "Action to perform"
                    },
                    "repo": {"type": "string", "description": "Repository in format 'owner/repo'"},
                    "run_id": {"type": "integer", "description": "Workflow run ID (required for get_run, rerun, cancel)"},
                    "workflow": {"type": "string", "description": "Workflow file name or ID (for list_runs filter)"},
                    "status": {"type": "string", "enum": ["completed", "in_progress", "queued", "waiting"], "description": "Filter by status"},
                    "branch": {"type": "string", "description": "Filter by branch"},
                    "per_page": {"type": "integer", "description": "Results per page", "default": 30}
                },
                "required": ["action", "repo"]
            }
        )
        async def gh_action(args: Dict[str, Any]) -> str:
            await self._ensure_client()
            action = args.get("action")
            repo = args.get("repo")
            
            try:
                if action == "list_runs":
                    params = {"per_page": args.get("per_page", 30)}
                    if args.get("workflow"):
                        params["workflow_id"] = args["workflow"]
                    if args.get("status"):
                        params["status"] = args["status"]
                    if args.get("branch"):
                        params["branch"] = args["branch"]
                    result = await self._client.request("GET", f"/repos/{repo}/actions/runs", params=params)
                    return json.dumps({"workflow_runs": result.get("workflow_runs", [])}, indent=2)
                
                elif action == "get_run":
                    if not args.get("run_id"):
                        return "DITOLAK: run_id required for get_run"
                    result = await self._client.request("GET", f"/repos/{repo}/actions/runs/{args['run_id']}")
                    return json.dumps({"workflow_run": result}, indent=2)
                
                elif action == "rerun":
                    if not args.get("run_id"):
                        return "DITOLAK: run_id required for rerun"
                    result = await self._client.request("POST", f"/repos/{repo}/actions/runs/{args['run_id']}/rerun")
                    return json.dumps({"success": True}, indent=2)
                
                elif action == "cancel":
                    if not args.get("run_id"):
                        return "DITOLAK: run_id required for cancel"
                    result = await self._client.request("POST", f"/repos/{repo}/actions/runs/{args['run_id']}/cancel")
                    return json.dumps({"success": True}, indent=2)
                
                elif action == "list_workflows":
                    result = await self._client.request("GET", f"/repos/{repo}/actions/workflows")
                    return json.dumps({"workflows": result.get("workflows", [])}, indent=2)
                
                else:
                    return f"DITOLAK: unknown action '{action}'"
                    
            except Exception as e:
                self._logger.error(f"gh_action error: {e}")
                return f"gagal: {str(e)}"
        
        # ==================== gh_release ====================
        @self.tool(
            "gh_release",
            "Manage GitHub releases: create, list, get, delete, upload_asset",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "list", "get", "delete", "upload_asset", "get_latest"],
                        "description": "Action to perform"
                    },
                    "repo": {"type": "string", "description": "Repository in format 'owner/repo'"},
                    "tag": {"type": "string", "description": "Tag name (required for create, get, delete, upload_asset)"},
                    "name": {"type": "string", "description": "Release name (required for create)"},
                    "body": {"type": "string", "description": "Release description"},
                    "draft": {"type": "boolean", "description": "Create as draft", "default": False},
                    "prerelease": {"type": "boolean", "description": "Mark as prerelease", "default": False},
                    "target_commitish": {"type": "string", "description": "Target branch/commit", "default": "main"},
                    "assets": {"type": "array", "items": {"type": "string"}, "description": "Asset file paths to upload (for create/upload_asset)"},
                    "per_page": {"type": "integer", "description": "Results per page (for list)", "default": 30}
                },
                "required": ["action", "repo"]
            }
        )
        async def gh_release(args: Dict[str, Any]) -> str:
            await self._ensure_client()
            action = args.get("action")
            repo = args.get("repo")
            
            try:
                if action == "create":
                    if not args.get("tag") or not args.get("name"):
                        return "DITOLAK: tag and name required for create"
                    data = {
                        "tag_name": args["tag"],
                        "name": args["name"],
                        "body": args.get("body", ""),
                        "draft": args.get("draft", False),
                        "prerelease": args.get("prerelease", False),
                        "target_commitish": args.get("target_commitish", "main")
                    }
                    result = await self._client.request("POST", f"/repos/{repo}/releases", json_data=data)
                    
                    # Upload assets if provided
                    if args.get("assets"):
                        upload_url = result["upload_url"].replace("{?name,label}", "")
                        for asset_path in args["assets"]:
                            await self._upload_asset(upload_url, asset_path)
                    
                    return json.dumps({"release": result}, indent=2)
                
                elif action == "list":
                    params = {"per_page": args.get("per_page", 30)}
                    result = await self._client.request("GET", f"/repos/{repo}/releases", params=params)
                    return json.dumps({"releases": result}, indent=2)
                
                elif action == "get":
                    if not args.get("tag"):
                        return "DITOLAK: tag required for get"
                    result = await self._client.request("GET", f"/repos/{repo}/releases/tags/{args['tag']}")
                    return json.dumps({"release": result}, indent=2)
                
                elif action == "get_latest":
                    result = await self._client.request("GET", f"/repos/{repo}/releases/latest")
                    return json.dumps({"release": result}, indent=2)
                
                elif action == "delete":
                    if not args.get("tag"):
                        return "DITOLAK: tag required for delete"
                    # First get release ID
                    release = await self._client.request("GET", f"/repos/{repo}/releases/tags/{args['tag']}")
                    await self._client.request("DELETE", f"/repos/{repo}/releases/{release['id']}")
                    return json.dumps({"success": True, "message": f"Release {args['tag']} deleted"}, indent=2)
                
                elif action == "upload_asset":
                    if not args.get("tag") or not args.get("assets"):
                        return "DITOLAK: tag and assets required for upload_asset"
                    release = await self._client.request("GET", f"/repos/{repo}/releases/tags/{args['tag']}")
                    upload_url = release["upload_url"].replace("{?name,label}", "")
                    
                    uploaded = []
                    for asset_path in args["assets"]:
                        result = await self._upload_asset(upload_url, asset_path)
                        uploaded.append(result)
                    
                    return json.dumps({"uploaded": uploaded}, indent=2)
                
                else:
                    return f"DITOLAK: unknown action '{action}'"
                    
            except Exception as e:
                self._logger.error(f"gh_release error: {e}")
                return f"gagal: {str(e)}"
        
        async def _upload_asset(self, upload_url: str, asset_path: str) -> Dict[str, Any]:
            """Upload a release asset."""
            import aiohttp
            import os
            
            path = Path(asset_path)
            if not path.exists():
                return {"error": f"File not found: {asset_path}"}
            
            filename = path.name
            file_size = path.stat().st_size
            
            session = await self._client._get_session()
            headers = {
                "Content-Type": "application/octet-stream",
                "Content-Length": str(file_size)
            }
            
            url = f"{upload_url}?name={filename}"
            
            with open(path, 'rb') as f:
                async with session.post(url, data=f, headers=headers) as response:
                    if response.status >= 400:
                        error_text = await response.text()
                        return {"error": f"Upload failed: {error_text}"}
                    return await response.json()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8030)
    args = parser.parse_args()
    
    server = GitHubServer(
        name="git-github-server",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    import asyncio
    asyncio.run(run_server(server))