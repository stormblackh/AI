"""
P19-T8: CI/CD Orchestrator
GitHub Actions/GitLab CI - Workflow dispatch, artifact, matrix, Docker Compose deploy.
"""

import asyncio
import base64
import json
import logging
import os
import subprocess
import yaml
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import aiohttp

logger = logging.getLogger(__name__)


class CIProvider(str, Enum):
    """CI/CD providers."""
    GITHUB_ACTIONS = "github_actions"
    GITLAB_CI = "gitlab_ci"
    DOCKER_COMPOSE = "docker_compose"


class WorkflowStatus(str, Enum):
    """Workflow run status."""
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class JobStatus(str, Enum):
    """Job status."""
    WAITING = "waiting"
    RUNNING = "running"
    SUCCESS = "success"
    FAILURE = "failure"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


@dataclass
class WorkflowRun:
    """Workflow run information."""
    id: str
    workflow_name: str
    status: WorkflowStatus
    conclusion: Optional[str] = None
    branch: str = ""
    commit_sha: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    url: str = ""
    jobs: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class GitHubActionsConfig:
    """GitHub Actions configuration."""
    token: str
    owner: str
    repo: str
    api_url: str = "https://api.github.com"


@dataclass
class GitLabCIConfig:
    """GitLab CI configuration."""
    token: str
    project_id: Union[int, str]
    api_url: str = "https://gitlab.com/api/v4"


@dataclass
class DockerComposeConfig:
    """Docker Compose configuration."""
    compose_file: str = "docker-compose.yml"
    project_name: Optional[str] = None
    env_file: Optional[str] = None


@dataclass
class WorkflowDispatchInput:
    """Workflow dispatch input."""
    key: str
    value: Any
    description: str = ""
    required: bool = False
    type: str = "string"


class GitHubActionsClient:
    """GitHub Actions API client."""

    def __init__(self, config: GitHubActionsConfig):
        self.config = config
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {
                "Authorization": f"Bearer {self.config.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28"
            }
            self._session = aiohttp.ClientSession(
                headers=headers,
                base_url=self.config.api_url
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    def _repo_path(self) -> str:
        return f"/repos/{self.config.owner}/{self.config.repo}"

    async def list_workflows(self) -> List[Dict[str, Any]]:
        """List repository workflows."""
        session = await self._get_session()
        async with session.get(f"{self._repo_path()}/actions/workflows") as resp:
            data = await resp.json()
            return data.get("workflows", [])

    async def get_workflow(self, workflow_id: Union[int, str]) -> Dict[str, Any]:
        """Get workflow details."""
        session = await self._get_session()
        async with session.get(f"{self._repo_path()}/actions/workflows/{workflow_id}") as resp:
            return await resp.json()

    async def trigger_workflow(
        self,
        workflow_id: Union[int, str],
        ref: str = "main",
        inputs: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Trigger workflow dispatch."""
        session = await self._get_session()
        payload = {"ref": ref}
        if inputs:
            payload["inputs"] = inputs

        async with session.post(
            f"{self._repo_path()}/actions/workflows/{workflow_id}/dispatches",
            json=payload
        ) as resp:
            if resp.status == 204:
                return {"success": True}
            return await resp.json()

    async def list_workflow_runs(
        self,
        workflow_id: Union[int, str] = None,
        branch: str = None,
        status: str = None,
        per_page: int = 30
    ) -> List[WorkflowRun]:
        """List workflow runs."""
        session = await self._get_session()

        if workflow_id:
            url = f"{self._repo_path()}/actions/workflows/{workflow_id}/runs"
        else:
            url = f"{self._repo_path()}/actions/runs"

        params = {"per_page": per_page}
        if branch:
            params["branch"] = branch
        if status:
            params["status"] = status

        async with session.get(url, params=params) as resp:
            data = await resp.json()
            runs = []
            for run_data in data.get("workflow_runs", []):
                runs.append(self._parse_run(run_data))
            return runs

    async def get_workflow_run(self, run_id: int) -> WorkflowRun:
        """Get workflow run details."""
        session = await self._get_session()
        async with session.get(f"{self._repo_path()}/actions/runs/{run_id}") as resp:
            data = await resp.json()
            return self._parse_run(data)

    async def get_workflow_run_logs(self, run_id: int) -> bytes:
        """Get workflow run logs."""
        session = await self._get_session()
        async with session.get(f"{self._repo_path()}/actions/runs/{run_id}/logs") as resp:
            return await resp.read()

    async def get_workflow_run_jobs(self, run_id: int) -> List[Dict[str, Any]]:
        """Get workflow run jobs."""
        session = await self._get_session()
        async with session.get(f"{self._repo_path()}/actions/runs/{run_id}/jobs") as resp:
            data = await resp.json()
            return data.get("jobs", [])

    async def get_workflow_run_artifacts(self, run_id: int) -> List[Dict[str, Any]]:
        """Get workflow run artifacts."""
        session = await self._get_session()
        async with session.get(f"{self._repo_path()}/actions/runs/{run_id}/artifacts") as resp:
            data = await resp.json()
            return data.get("artifacts", [])

    async def download_artifact(self, artifact_id: int, dest_path: Union[str, Path]) -> bool:
        """Download artifact."""
        session = await self._get_session()
        async with session.get(f"{self._repo_path()}/actions/artifacts/{artifact_id}/zip") as resp:
            if resp.status == 200:
                dest_path = Path(dest_path)
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with open(dest_path, "wb") as f:
                    async for chunk in resp.content.iter_chunked(8192):
                        f.write(chunk)
                return True
            return False

    async def cancel_workflow_run(self, run_id: int) -> bool:
        """Cancel workflow run."""
        session = await self._get_session()
        async with session.post(f"{self._repo_path()}/actions/runs/{run_id}/cancel") as resp:
            return resp.status == 202

    async def rerun_workflow_run(self, run_id: int, failed_only: bool = False) -> bool:
        """Rerun workflow run."""
        session = await self._get_session()
        url = f"{self._repo_path()}/actions/runs/{run_id}/rerun"
        if failed_only:
            url += "-failed-jobs"
        async with session.post(url) as resp:
            return resp.status == 201

    def _parse_run(self, data: Dict[str, Any]) -> WorkflowRun:
        """Parse workflow run data."""
        return WorkflowRun(
            id=str(data["id"]),
            workflow_name=data.get("name", ""),
            status=WorkflowStatus(data.get("status", "unknown")),
            conclusion=data.get("conclusion"),
            branch=data.get("head_branch", ""),
            commit_sha=data.get("head_sha", ""),
            created_at=datetime.fromisoformat(data["created_at"].replace("Z", "+00:00")),
            updated_at=datetime.fromisoformat(data["updated_at"].replace("Z", "+00:00")),
            url=data.get("html_url", "")
        )


class GitLabCIClient:
    """GitLab CI API client."""

    def __init__(self, config: GitLabCIConfig):
        self.config = config
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {
                "PRIVATE-TOKEN": self.config.token,
                "Content-Type": "application/json"
            }
            self._session = aiohttp.ClientSession(
                headers=headers,
                base_url=self.config.api_url
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    def _project_path(self) -> str:
        return f"/projects/{self.config.project_id}"

    async def list_pipelines(self, ref: str = None, status: str = None) -> List[Dict[str, Any]]:
        """List pipelines."""
        session = await self._get_session()
        params = {}
        if ref:
            params["ref"] = ref
        if status:
            params["status"] = status

        async with session.get(f"{self._project_path()}/pipelines", params=params) as resp:
            return await resp.json()

    async def trigger_pipeline(
        self,
        ref: str,
        token: str,
        variables: Dict[str, str] = None
    ) -> Dict[str, Any]:
        """Trigger pipeline."""
        session = await self._get_session()
        payload = {
            "ref": ref,
            "token": token
        }
        if variables:
            payload["variables"] = [{"key": k, "value": v} for k, v in variables.items()]

        async with session.post(f"{self._project_path()}/trigger/pipeline", json=payload) as resp:
            return await resp.json()

    async def get_pipeline(self, pipeline_id: int) -> Dict[str, Any]:
        """Get pipeline details."""
        session = await self._get_session()
        async with session.get(f"{self._project_path()}/pipelines/{pipeline_id}") as resp:
            return await resp.json()

    async def cancel_pipeline(self, pipeline_id: int) -> bool:
        """Cancel pipeline."""
        session = await self._get_session()
        async with session.post(f"{self._project_path()}/pipelines/{pipeline_id}/cancel") as resp:
            return resp.status == 200

    async def retry_pipeline(self, pipeline_id: int) -> bool:
        """Retry pipeline."""
        session = await self._get_session()
        async with session.post(f"{self._project_path()}/pipelines/{pipeline_id}/retry") as resp:
            return resp.status == 200

    async def get_pipeline_jobs(self, pipeline_id: int) -> List[Dict[str, Any]]:
        """Get pipeline jobs."""
        session = await self._get_session()
        async with session.get(f"{self._project_path()}/pipelines/{pipeline_id}/jobs") as resp:
            return await resp.json()

    async def get_job_logs(self, job_id: int) -> str:
        """Get job logs."""
        session = await self._get_session()
        async with session.get(f"{self._project_path()}/jobs/{job_id}/trace") as resp:
            return await resp.text()

    async def download_artifacts(self, job_id: int, dest_path: Union[str, Path]) -> bool:
        """Download job artifacts."""
        session = await self._get_session()
        async with session.get(f"{self._project_path()}/jobs/{job_id}/artifacts") as resp:
            if resp.status == 200:
                dest_path = Path(dest_path)
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with open(dest_path, "wb") as f:
                    async for chunk in resp.content.iter_chunked(8192):
                        f.write(chunk)
                return True
            return False


class DockerComposeManager:
    """Docker Compose deployment manager."""

    def __init__(self, config: DockerComposeConfig):
        self.config = config

    def _compose_cmd(self, *args: str) -> List[str]:
        """Build docker-compose command."""
        cmd = ["docker-compose"]
        if self.config.compose_file:
            cmd.extend(["-f", self.config.compose_file])
        if self.config.project_name:
            cmd.extend(["-p", self.config.project_name])
        if self.config.env_file:
            cmd.extend(["--env-file", self.config.env_file])
        cmd.extend(args)
        return cmd

    async def up(
        self,
        detach: bool = True,
        build: bool = False,
        services: List[str] = None,
        scale: Dict[str, int] = None
    ) -> Tuple[bool, str]:
        """Start services."""
        cmd = self._compose_cmd("up")
        if detach:
            cmd.append("-d")
        if build:
            cmd.append("--build")
        if services:
            cmd.extend(services)

        if scale:
            for service, count in scale.items():
                cmd.extend(["--scale", f"{service}={count}"])

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            return process.returncode == 0, stdout.decode() + stderr.decode()
        except Exception as e:
            return False, str(e)

    async def down(self, volumes: bool = False, remove_orphans: bool = True) -> Tuple[bool, str]:
        """Stop and remove services."""
        cmd = self._compose_cmd("down")
        if volumes:
            cmd.append("-v")
        if remove_orphans:
            cmd.append("--remove-orphans")

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            return process.returncode == 0, stdout.decode() + stderr.decode()
        except Exception as e:
            return False, str(e)

    async def ps(self, services: List[str] = None) -> Tuple[bool, List[Dict[str, Any]]]:
        """List containers."""
        cmd = self._compose_cmd("ps", "--format", "json")
        if services:
            cmd.extend(services)

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()

            if process.returncode == 0:
                lines = stdout.decode().strip().split("\n")
                containers = [json.loads(line) for line in lines if line]
                return True, containers
            return False, []
        except Exception as e:
            return False, []

    async def logs(
        self,
        services: List[str] = None,
        tail: int = 100,
        follow: bool = False
    ) -> Tuple[bool, str]:
        """Get service logs."""
        cmd = self._compose_cmd("logs", "--tail", str(tail))
        if follow:
            cmd.append("-f")
        if services:
            cmd.extend(services)

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            return process.returncode == 0, stdout.decode() + stderr.decode()
        except Exception as e:
            return False, str(e)

    async def exec(
        self,
        service: str,
        command: List[str],
        detach: bool = False
    ) -> Tuple[bool, str]:
        """Execute command in service container."""
        cmd = self._compose_cmd("exec")
        if detach:
            cmd.append("-d")
        cmd.append(service)
        cmd.extend(command)

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            return process.returncode == 0, stdout.decode() + stderr.decode()
        except Exception as e:
            return False, str(e)

    async def build(self, services: List[str] = None, no_cache: bool = False) -> Tuple[bool, str]:
        """Build images."""
        cmd = self._compose_cmd("build")
        if no_cache:
            cmd.append("--no-cache")
        if services:
            cmd.extend(services)

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            return process.returncode == 0, stdout.decode() + stderr.decode()
        except Exception as e:
            return False, str(e)

    async def pull(self, services: List[str] = None) -> Tuple[bool, str]:
        """Pull images."""
        cmd = self._compose_cmd("pull")
        if services:
            cmd.extend(services)

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            return process.returncode == 0, stdout.decode() + stderr.decode()
        except Exception as e:
            return False, str(e)

    async def config(self) -> Tuple[bool, Dict[str, Any]]:
        """Validate and view compose config."""
        cmd = self._compose_cmd("config", "--format", "yaml")

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()

            if process.returncode == 0:
                config = yaml.safe_load(stdout.decode())
                return True, config
            return False, {}
        except Exception as e:
            return False, {}


class CICDOrchestrator:
    """
    CI/CD Orchestrator for GitHub Actions, GitLab CI, and Docker Compose.
    
    Features:
    - Workflow/pipeline triggering
    - Status monitoring
    - Artifact management
    - Matrix builds
    - Docker Compose deployments
    """

    def __init__(
        self,
        github_config: Optional[GitHubActionsConfig] = None,
        gitlab_config: Optional[GitLabCIConfig] = None,
        docker_config: Optional[DockerComposeConfig] = None
    ):
        self.github = GitHubActionsClient(github_config) if github_config else None
        self.gitlab = GitLabCIClient(gitlab_config) if gitlab_config else None
        self.docker = DockerComposeManager(docker_config) if docker_config else None

    # GitHub Actions methods

    async def trigger_workflow(
        self,
        name: str,
        inputs: Dict[str, Any] = None,
        ref: str = "main",
        provider: CIProvider = CIProvider.GITHUB_ACTIONS
    ) -> Dict[str, Any]:
        """
        Trigger workflow/pipeline.
        
        Args:
            name: Workflow name or ID
            inputs: Workflow inputs
            ref: Git ref (branch/tag)
            provider: CI provider
            
        Returns:
            Dispatch result
        """
        if provider == CIProvider.GITHUB_ACTIONS:
            if not self.github:
                raise RuntimeError("GitHub Actions not configured")

            # Find workflow by name if not ID
            workflow_id = name
            if not str(name).isdigit():
                workflows = await self.github.list_workflows()
                for wf in workflows:
                    if wf["name"] == name or wf["path"].endswith(f"{name}.yml"):
                        workflow_id = wf["id"]
                        break

            return await self.github.trigger_workflow(workflow_id, ref, inputs)

        elif provider == CIProvider.GITLAB_CI:
            if not self.gitlab:
                raise RuntimeError("GitLab CI not configured")

            # For GitLab, name is usually trigger token
            return await self.gitlab.trigger_pipeline(ref, name, inputs)

        else:
            raise ValueError(f"Workflow trigger not supported for {provider}")

    async def get_status(
        self,
        run_id: Union[int, str],
        provider: CIProvider = CIProvider.GITHUB_ACTIONS
    ) -> WorkflowRun:
        """
        Get workflow/pipeline status.
        
        Args:
            run_id: Run/pipeline ID
            provider: CI provider
            
        Returns:
            WorkflowRun
        """
        if provider == CIProvider.GITHUB_ACTIONS:
            if not self.github:
                raise RuntimeError("GitHub Actions not configured")
            return await self.github.get_workflow_run(int(run_id))

        elif provider == CIProvider.GITLAB_CI:
            if not self.gitlab:
                raise RuntimeError("GitLab CI not configured")
            pipeline = await self.gitlab.get_pipeline(int(run_id))
            return self._parse_gitlab_pipeline(pipeline)

        else:
            raise ValueError(f"Status check not supported for {provider}")

    async def get_logs(
        self,
        run_id: Union[int, str],
        provider: CIProvider = CIProvider.GITHUB_ACTIONS
    ) -> str:
        """Get workflow/pipeline logs."""
        if provider == CIProvider.GITHUB_ACTIONS:
            if not self.github:
                raise RuntimeError("GitHub Actions not configured")
            logs_bytes = await self.github.get_workflow_run_logs(int(run_id))
            return logs_bytes.decode(errors="replace")

        elif provider == CIProvider.GITLAB_CI:
            if not self.gitlab:
                raise RuntimeError("GitLab CI not configured")
            jobs = await self.gitlab.get_pipeline_jobs(int(run_id))
            logs = []
            for job in jobs:
                if job.get("status") in ("running", "failed", "success"):
                    job_logs = await self.gitlab.get_job_logs(job["id"])
                    logs.append(f"=== Job: {job['name']} ===\n{job_logs}")
            return "\n\n".join(logs)

        else:
            raise ValueError(f"Logs not supported for {provider}")

    async def list_runs(
        self,
        workflow_name: str = None,
        branch: str = None,
        status: str = None,
        provider: CIProvider = CIProvider.GITHUB_ACTIONS,
        limit: int = 30
    ) -> List[WorkflowRun]:
        """List workflow/pipeline runs."""
        if provider == CIProvider.GITHUB_ACTIONS:
            if not self.github:
                raise RuntimeError("GitHub Actions not configured")

            workflow_id = None
            if workflow_name and not str(workflow_name).isdigit():
                workflows = await self.github.list_workflows()
                for wf in workflows:
                    if wf["name"] == workflow_name:
                        workflow_id = wf["id"]
                        break

            return await self.github.list_workflow_runs(
                workflow_id, branch, status, limit
            )

        elif provider == CIProvider.GITLAB_CI:
            if not self.gitlab:
                raise RuntimeError("GitLab CI not configured")
            pipelines = await self.gitlab.list_pipelines(branch, status)
            return [self._parse_gitlab_pipeline(p) for p in pipelines[:limit]]

        else:
            raise ValueError(f"List runs not supported for {provider}")

    async def cancel_run(
        self,
        run_id: Union[int, str],
        provider: CIProvider = CIProvider.GITHUB_ACTIONS
    ) -> bool:
        """Cancel workflow/pipeline run."""
        if provider == CIProvider.GITHUB_ACTIONS:
            if not self.github:
                raise RuntimeError("GitHub Actions not configured")
            return await self.github.cancel_workflow_run(int(run_id))

        elif provider == CIProvider.GITLAB_CI:
            if not self.gitlab:
                raise RuntimeError("GitLab CI not configured")
            return await self.gitlab.cancel_pipeline(int(run_id))

        else:
            raise ValueError(f"Cancel not supported for {provider}")

    async def rerun(
        self,
        run_id: Union[int, str],
        failed_only: bool = False,
        provider: CIProvider = CIProvider.GITHUB_ACTIONS
    ) -> bool:
        """Rerun workflow/pipeline."""
        if provider == CIProvider.GITHUB_ACTIONS:
            if not self.github:
                raise RuntimeError("GitHub Actions not configured")
            return await self.github.rerun_workflow_run(int(run_id), failed_only)

        elif provider == CIProvider.GITLAB_CI:
            if not self.gitlab:
                raise RuntimeError("GitLab CI not configured")
            return await self.gitlab.retry_pipeline(int(run_id))

        else:
            raise ValueError(f"Rerun not supported for {provider}")

    async def download_artifacts(
        self,
        run_id: Union[int, str],
        dest_dir: Union[str, Path],
        provider: CIProvider = CIProvider.GITHUB_ACTIONS
    ) -> List[str]:
        """Download workflow/pipeline artifacts."""
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        downloaded = []

        if provider == CIProvider.GITHUB_ACTIONS:
            if not self.github:
                raise RuntimeError("GitHub Actions not configured")
            artifacts = await self.github.get_workflow_run_artifacts(int(run_id))
            for artifact in artifacts:
                dest_file = dest_dir / f"{artifact['name']}.zip"
                if await self.github.download_artifact(artifact["id"], dest_file):
                    downloaded.append(str(dest_file))

        elif provider == CIProvider.GITLAB_CI:
            if not self.gitlab:
                raise RuntimeError("GitLab CI not configured")
            jobs = await self.gitlab.get_pipeline_jobs(int(run_id))
            for job in jobs:
                if job.get("artifacts_file") and job.get("artifacts", {}).get("size", 0) > 0:
                    dest_file = dest_dir / f"{job['name']}_artifacts.zip"
                    if await self.gitlab.download_artifacts(job["id"], dest_file):
                        downloaded.append(str(dest_file))

        return downloaded

    # Docker Compose methods

    async def deploy_compose(
        self,
        stack: str = "default",
        action: str = "up",
        **kwargs
    ) -> Tuple[bool, str]:
        """
        Deploy Docker Compose stack.
        
        Args:
            stack: Stack name (uses different compose file)
            action: up, down, build, pull, ps, logs
            **kwargs: Additional arguments
            
        Returns:
            Tuple of (success, output)
        """
        if not self.docker:
            raise RuntimeError("Docker Compose not configured")

        # Handle stack-specific compose file
        if stack != "default":
            stack_file = f"docker-compose.{stack}.yml"
            if Path(stack_file).exists():
                self.docker.config.compose_file = stack_file

        if action == "up":
            return await self.docker.up(**kwargs)
        elif action == "down":
            return await self.docker.down(**kwargs)
        elif action == "build":
            return await self.docker.build(**kwargs)
        elif action == "pull":
            return await self.docker.pull(**kwargs)
        elif action == "ps":
            success, containers = await self.docker.ps(**kwargs)
            return success, json.dumps(containers, indent=2)
        elif action == "logs":
            return await self.docker.logs(**kwargs)
        elif action == "exec":
            return await self.docker.exec(**kwargs)
        elif action == "config":
            success, config = await self.docker.config()
            return success, yaml.dump(config)
        else:
            raise ValueError(f"Unknown action: {action}")

    # Utility methods

    def _parse_gitlab_pipeline(self, data: Dict[str, Any]) -> WorkflowRun:
        """Parse GitLab pipeline to WorkflowRun."""
        status_map = {
            "created": WorkflowStatus.QUEUED,
            "pending": WorkflowStatus.QUEUED,
            "running": WorkflowStatus.IN_PROGRESS,
            "success": WorkflowStatus.COMPLETED,
            "failed": WorkflowStatus.FAILED,
            "canceled": WorkflowStatus.CANCELLED,
            "skipped": WorkflowStatus.SKIPPED
        }

        return WorkflowRun(
            id=str(data["id"]),
            workflow_name=data.get("ref", ""),
            status=status_map.get(data.get("status", ""), WorkflowStatus.QUEUED),
            conclusion=data.get("status"),
            branch=data.get("ref", ""),
            commit_sha=data.get("sha", ""),
            created_at=datetime.fromisoformat(data["created_at"].replace("Z", "+00:00")),
            updated_at=datetime.fromisoformat(data["updated_at"].replace("Z", "+00:00")),
            url=data.get("web_url", "")
        )

    async def wait_for_completion(
        self,
        run_id: Union[int, str],
        provider: CIProvider = CIProvider.GITHUB_ACTIONS,
        timeout: int = 3600,
        poll_interval: int = 30
    ) -> WorkflowRun:
        """Wait for workflow/pipeline to complete."""
        start_time = datetime.utcnow()

        while (datetime.utcnow() - start_time).total_seconds() < timeout:
            run = await self.get_status(run_id, provider)

            if run.status in (WorkflowStatus.COMPLETED, WorkflowStatus.FAILED,
                              WorkflowStatus.CANCELLED, WorkflowStatus.SKIPPED):
                return run

            await asyncio.sleep(poll_interval)

        # Timeout
        run = await self.get_status(run_id, provider)
        run.status = WorkflowStatus.FAILED
        run.conclusion = "timeout"
        return run

    async def close(self) -> None:
        """Close all clients."""
        if self.github:
            await self.github.close()
        if self.gitlab:
            await self.gitlab.close()


# Convenience functions

def create_github_orchestrator(
    token: str,
    owner: str,
    repo: str
) -> CICDOrchestrator:
    """Create orchestrator with GitHub Actions."""
    config = GitHubActionsConfig(token=token, owner=owner, repo=repo)
    return CICDOrchestrator(github_config=config)


def create_gitlab_orchestrator(
    token: str,
    project_id: Union[int, str]
) -> CICDOrchestrator:
    """Create orchestrator with GitLab CI."""
    config = GitLabCIConfig(token=token, project_id=project_id)
    return CICDOrchestrator(gitlab_config=config)


def create_docker_orchestrator(
    compose_file: str = "docker-compose.yml",
    project_name: str = None,
    env_file: str = None
) -> CICDOrchestrator:
    """Create orchestrator with Docker Compose."""
    config = DockerComposeConfig(
        compose_file=compose_file,
        project_name=project_name,
        env_file=env_file
    )
    return CICDOrchestrator(docker_config=config)