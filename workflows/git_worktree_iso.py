"""
P19-T5: Git Worktree Isolation
Git worktree management for agent isolation: create/switch/cleanup, branch per agent, merge strategy, conflict resolution.
"""

import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union  # +Union (perbaikan v11)

# Perbaikan v11: GitPython opsional (degradasi anggun bila tidak terpasang).
try:
    from git import Repo, GitCommandError, InvalidGitRepositoryError
    from git.refs import Head, RemoteReference
except ImportError:  # pragma: no cover
    Repo = GitCommandError = InvalidGitRepositoryError = None
    Head = RemoteReference = None

logger = logging.getLogger(__name__)


class MergeStrategy(str, Enum):
    """Merge strategies."""
    MERGE = "merge"
    REBASE = "rebase"
    SQUASH = "squash"
    FAST_FORWARD = "fast_forward"
    FAST_FORWARD_ONLY = "fast_forward_only"


class ConflictResolution(str, Enum):
    """Conflict resolution strategies."""
    MANUAL = "manual"
    OURS = "ours"
    THEIRS = "theirs"
    UNION = "union"
    ABORT = "abort"


@dataclass
class WorktreeInfo:
    """Worktree information."""
    name: str
    path: Path
    branch: str
    commit: str
    is_main: bool = False
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_used: datetime = field(default_factory=datetime.utcnow)
    locked: bool = False
    prunable: bool = False


@dataclass
class MergeResult:
    """Result of merge operation."""
    success: bool
    merge_commit: Optional[str] = None
    conflicts: List[str] = field(default_factory=list)
    error: Optional[str] = None
    strategy_used: MergeStrategy = MergeStrategy.MERGE


@dataclass
class BranchInfo:
    """Branch information."""
    name: str
    commit: str
    is_remote: bool = False
    upstream: Optional[str] = None
    last_commit_date: Optional[datetime] = None
    author: Optional[str] = None
    message: Optional[str] = None


class GitWorktreeManager:
    """
    Git worktree manager for agent isolation.
    
    Features:
    - Create/switch/cleanup worktrees
    - Branch per agent with naming conventions
    - Multiple merge strategies
    - Conflict detection and resolution
    - Worktree locking and pruning
    """

    def __init__(
        self,
        repo_path: Union[str, Path],
        worktrees_dir: Optional[Union[str, Path]] = None,
        default_branch: str = "main",
        naming_prefix: str = "agent"
    ):
        self.repo_path = Path(repo_path).resolve()
        self.worktrees_dir = Path(worktrees_dir).resolve() if worktrees_dir else self.repo_path.parent / f"{self.repo_path.name}_worktrees"
        self.default_branch = default_branch
        self.naming_prefix = naming_prefix

        # Initialize repo
        try:
            self.repo = Repo(self.repo_path)
        except InvalidGitRepositoryError:
            raise ValueError(f"Not a git repository: {self.repo_path}")

        # Create worktrees directory
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)

        # Track worktrees
        self._worktrees: Dict[str, WorktreeInfo] = {}
        self._load_worktrees()

    def _load_worktrees(self) -> None:
        """Load existing worktrees from git."""
        self._worktrees.clear()
        try:
            output = self.repo.git.worktree("list", "--porcelain")
            current = {}
            for line in output.splitlines():
                if not line:
                    if current:
                        self._register_worktree(current)
                        current = {}
                    continue

                if line.startswith("worktree "):
                    current["path"] = Path(line[9:])
                elif line.startswith("HEAD "):
                    current["commit"] = line[5:]
                elif line.startswith("branch "):
                    current["branch"] = line[7:]
                elif line == "bare":
                    current["bare"] = True
                elif line == "detached":
                    current["detached"] = True

            if current:
                self._register_worktree(current)

        except GitCommandError as e:
            logger.warning(f"Failed to load worktrees: {e}")

    def _register_worktree(self, data: Dict) -> None:
        """Register worktree from git data."""
        path = data.get("path")
        if not path:
            return

        name = path.name
        branch = data.get("branch", "").replace("refs/heads/", "")
        commit = data.get("commit", "")[:8]
        is_main = path == self.repo_path

        info = WorktreeInfo(
            name=name,
            path=path,
            branch=branch,
            commit=commit,
            is_main=is_main
        )
        self._worktrees[name] = info

    def _generate_worktree_name(self, branch: str) -> str:
        """Generate unique worktree name."""
        # Sanitize branch name
        safe_branch = branch.replace("/", "-").replace("_", "-")
        base_name = f"{self.naming_prefix}-{safe_branch}"

        # Check for conflicts
        counter = 1
        name = base_name
        while name in self._worktrees:
            counter += 1
            name = f"{base_name}-{counter}"

        return name

    def _get_branch_name(self, name: str) -> str:
        """Get branch name for worktree."""
        # If name looks like a branch, use it
        if name.startswith(self.naming_prefix + "-"):
            # Extract branch from worktree name
            suffix = name[len(self.naming_prefix) + 1:]
            return suffix.replace("-", "/")
        return name

    def create_worktree(
        self,
        branch: str,
        base_branch: Optional[str] = None,
        name: Optional[str] = None,
        track: bool = True,
        force: bool = False
    ) -> WorktreeInfo:
        """
        Create a new worktree.
        
        Args:
            branch: Branch name to create/checkout
            base_branch: Base branch for new branch (default: default_branch)
            name: Custom worktree name (auto-generated if not provided)
            track: Track upstream branch
            force: Force create even if branch exists
            
        Returns:
            WorktreeInfo for created worktree
        """
        base_branch = base_branch or self.default_branch

        # Generate worktree name
        if name is None:
            name = self._generate_worktree_name(branch)

        worktree_path = self.worktrees_dir / name

        if worktree_path.exists():
            raise ValueError(f"Worktree path already exists: {worktree_path}")

        # Check if branch exists locally
        branch_exists = branch in [h.name for h in self.repo.heads]

        try:
            if branch_exists and not force:
                # Checkout existing branch
                self.repo.git.worktree("add", str(worktree_path), branch)
            else:
                # Create new branch from base
                if track:
                    self.repo.git.worktree("add", "-b", branch, str(worktree_path), f"origin/{base_branch}")
                else:
                    self.repo.git.worktree("add", "-b", branch, str(worktree_path), base_branch)

            # Get commit hash
            wt_repo = Repo(worktree_path)
            commit = wt_repo.head.commit.hexsha[:8]

            info = WorktreeInfo(
                name=name,
                path=worktree_path,
                branch=branch,
                commit=commit
            )
            self._worktrees[name] = info

            logger.info(f"Created worktree: {name} at {worktree_path} (branch: {branch})")
            return info

        except GitCommandError as e:
            # Cleanup on failure
            if worktree_path.exists():
                shutil.rmtree(worktree_path, ignore_errors=True)
            raise RuntimeError(f"Failed to create worktree: {e}")

    def create_agent_worktree(
        self,
        agent_id: str,
        base_branch: Optional[str] = None,
        branch_prefix: str = "agent"
    ) -> WorktreeInfo:
        """
        Create worktree for specific agent.
        
        Args:
            agent_id: Unique agent identifier
            base_branch: Base branch
            branch_prefix: Prefix for branch name
            
        Returns:
            WorktreeInfo
        """
        branch = f"{branch_prefix}/{agent_id}"
        return self.create_worktree(branch, base_branch)

    def switch_worktree(self, name: str) -> WorktreeInfo:
        """
        Switch to a worktree (returns info, doesn't change process cwd).
        
        Args:
            name: Worktree name
            
        Returns:
            WorktreeInfo
        """
        if name not in self._worktrees:
            raise ValueError(f"Worktree not found: {name}")

        info = self._worktrees[name]
        info.last_used = datetime.utcnow()
        return info

    def get_worktree(self, name: str) -> Optional[WorktreeInfo]:
        """Get worktree info by name."""
        return self._worktrees.get(name)

    def list_worktrees(self) -> List[WorktreeInfo]:
        """List all worktrees."""
        return list(self._worktrees.values())

    def get_worktree_repo(self, name: str) -> Repo:
        """Get Repo object for worktree."""
        info = self.get_worktree(name)
        if not info:
            raise ValueError(f"Worktree not found: {name}")
        return Repo(info.path)

    def remove_worktree(self, name: str, force: bool = False) -> bool:
        """
        Remove a worktree.
        
        Args:
            name: Worktree name
            force: Force removal even with uncommitted changes
            
        Returns:
            True if removed
        """
        if name not in self._worktrees:
            raise ValueError(f"Worktree not found: {name}")

        info = self._worktrees[name]

        if info.is_main:
            raise ValueError("Cannot remove main worktree")

        try:
            if force:
                self.repo.git.worktree("remove", "--force", str(info.path))
            else:
                self.repo.git.worktree("remove", str(info.path))

            # Remove branch if it was created for this worktree
            # (optional - commented out to preserve branches)
            # if info.branch.startswith(self.naming_prefix + "/"):
            #     self._delete_branch(info.branch)

            del self._worktrees[name]
            logger.info(f"Removed worktree: {name}")
            return True

        except GitCommandError as e:
            logger.error(f"Failed to remove worktree: {e}")
            return False

    def cleanup_worktrees(self, prune: bool = True, older_than_days: int = 30) -> int:
        """
        Clean up unused worktrees.
        
        Args:
            prune: Prune worktree administrative files
            older_than_days: Remove worktrees not used for N days
            
        Returns:
            Number of worktrees cleaned up
        """
        removed = 0
        now = datetime.utcnow()

        # Prune git worktree admin files
        if prune:
            try:
                self.repo.git.worktree("prune")
            except GitCommandError:
                pass

        # Find stale worktrees
        stale = []
        for name, info in self._worktrees.items():
            if info.is_main:
                continue
            if info.locked:
                continue
            age = (now - info.last_used).days
            if age >= older_than_days:
                stale.append(name)

        for name in stale:
            if self.remove_worktree(name, force=True):
                removed += 1

        logger.info(f"Cleaned up {removed} stale worktrees")
        return removed

    def lock_worktree(self, name: str, reason: str = "") -> bool:
        """Lock worktree to prevent pruning."""
        if name not in self._worktrees:
            return False

        try:
            self.repo.git.worktree("lock", "--reason", reason, str(self._worktrees[name].path))
            self._worktrees[name].locked = True
            return True
        except GitCommandError:
            return False

    def unlock_worktree(self, name: str) -> bool:
        """Unlock worktree."""
        if name not in self._worktrees:
            return False

        try:
            self.repo.git.worktree("unlock", str(self._worktrees[name].path))
            self._worktrees[name].locked = False
            return True
        except GitCommandError:
            return False

    # Branch operations

    def list_branches(self, remote: bool = False) -> List[BranchInfo]:
        """List branches."""
        branches = []
        refs = self.repo.remote().refs if remote else self.repo.heads

        for ref in refs:
            if remote and not isinstance(ref, RemoteReference):
                continue
            if not remote and not isinstance(ref, Head):
                continue

            commit = ref.commit
            branches.append(BranchInfo(
                name=ref.name if not remote else ref.remote_name + "/" + ref.name,
                commit=commit.hexsha[:8],
                is_remote=remote,
                upstream=ref.tracking_branch().name if ref.tracking_branch() else None,
                last_commit_date=commit.committed_datetime,
                author=commit.author.name,
                message=commit.message.strip()
            ))

        return sorted(branches, key=lambda b: b.last_commit_date or datetime.min, reverse=True)

    def create_branch(self, name: str, base: Optional[str] = None, checkout: bool = False) -> Head:
        """Create new branch."""
        base = base or self.default_branch
        branch = self.repo.create_head(name, self.repo.refs[base])
        if checkout:
            branch.checkout()
        return branch

    def delete_branch(self, name: str, force: bool = False) -> bool:
        """Delete branch."""
        try:
            self.repo.delete_head(name, force=force)
            return True
        except GitCommandError:
            return False

    # Merge operations

    def merge_worktree(
        self,
        source: str,
        target: str,
        strategy: MergeStrategy = MergeStrategy.MERGE,
        conflict_resolution: ConflictResolution = ConflictResolution.MANUAL,
        message: Optional[str] = None
    ) -> MergeResult:
        """
        Merge source worktree into target worktree.
        
        Args:
            source: Source worktree name
            target: Target worktree name
            strategy: Merge strategy
            conflict_resolution: How to handle conflicts
            message: Custom merge commit message
            
        Returns:
            MergeResult
        """
        source_info = self.get_worktree(source)
        target_info = self.get_worktree(target)

        if not source_info or not target_info:
            return MergeResult(success=False, error="Worktree not found")

        # Ensure target is clean
        target_repo = Repo(target_info.path)
        if target_repo.is_dirty():
            return MergeResult(
                success=False,
                error="Target worktree has uncommitted changes. Commit or stash first."
            )

        try:
            # Fetch latest
            target_repo.remote().fetch()

            # Get source branch ref
            source_branch = source_info.branch

            # Perform merge based on strategy
            if strategy == MergeStrategy.FAST_FORWARD_ONLY:
                result = self._fast_forward_merge(target_repo, source_branch)
            elif strategy == MergeStrategy.FAST_FORWARD:
                result = self._fast_forward_merge(target_repo, source_branch, allow_ff=True)
            elif strategy == MergeStrategy.REBASE:
                result = self._rebase_merge(target_repo, source_branch)
            elif strategy == MergeStrategy.SQUASH:
                result = self._squash_merge(target_repo, source_branch, message)
            else:  # MERGE
                result = self._normal_merge(target_repo, source_branch, message, conflict_resolution)

            return result

        except Exception as e:
            logger.error(f"Merge failed: {e}")
            return MergeResult(success=False, error=str(e))

    def _normal_merge(
        self,
        repo: Repo,
        source_branch: str,
        message: Optional[str],
        conflict_resolution: ConflictResolution
    ) -> MergeResult:
        """Normal merge with conflict handling."""
        try:
            # Attempt merge
            merge_result = repo.git.merge(
                source_branch,
                "--no-ff",
                m=message or f"Merge branch '{source_branch}'",
                no_commit=False
            )

            # Check for conflicts
            if "CONFLICT" in merge_result:
                conflicts = self._get_conflict_files(repo)

                if conflict_resolution == ConflictResolution.ABORT:
                    repo.git.merge("--abort")
                    return MergeResult(success=False, conflicts=conflicts, error="Merge aborted due to conflicts")

                elif conflict_resolution == ConflictResolution.OURS:
                    self._resolve_conflicts(repo, "ours")
                elif conflict_resolution == ConflictResolution.THEIRS:
                    self._resolve_conflicts(repo, "theirs")
                elif conflict_resolution == ConflictResolution.UNION:
                    self._resolve_conflicts(repo, "union")

                # Commit resolution
                repo.git.commit("-m", message or f"Merge branch '{source_branch}' (resolved conflicts)")

            merge_commit = repo.head.commit.hexsha[:8]
            return MergeResult(
                success=True,
                merge_commit=merge_commit,
                strategy_used=MergeStrategy.MERGE
            )

        except GitCommandError as e:
            # Check if it's a conflict
            if "conflict" in str(e).lower():
                conflicts = self._get_conflict_files(repo)
                if conflict_resolution != ConflictResolution.MANUAL:
                    # Try auto-resolve
                    self._auto_resolve_conflicts(repo, conflict_resolution)
                    repo.git.commit("-m", message or f"Merge branch '{source_branch}' (auto-resolved)")
                    merge_commit = repo.head.commit.hexsha[:8]
                    return MergeResult(success=True, merge_commit=merge_commit, conflicts=conflicts)

                return MergeResult(success=False, conflicts=conflicts, error="Merge conflicts")

            return MergeResult(success=False, error=str(e))

    def _fast_forward_merge(
        self,
        repo: Repo,
        source_branch: str,
        allow_ff: bool = False
    ) -> MergeResult:
        """Fast-forward merge."""
        try:
            if allow_ff:
                repo.git.merge(source_branch, "--ff-only")
            else:
                repo.git.merge(source_branch, "--ff-only")
            merge_commit = repo.head.commit.hexsha[:8]
            return MergeResult(success=True, merge_commit=merge_commit, strategy_used=MergeStrategy.FAST_FORWARD)
        except GitCommandError as e:
            return MergeResult(success=False, error=f"Fast-forward not possible: {e}")

    def _rebase_merge(self, repo: Repo, source_branch: str) -> MergeResult:
        """Rebase merge."""
        try:
            # Save current branch
            current_branch = repo.active_branch.name

            # Rebase onto source
            repo.git.rebase(source_branch)

            merge_commit = repo.head.commit.hexsha[:8]
            return MergeResult(success=True, merge_commit=merge_commit, strategy_used=MergeStrategy.REBASE)
        except GitCommandError as e:
            # Try to abort rebase
            try:
                repo.git.rebase("--abort")
            except Exception:
                pass
            return MergeResult(success=False, error=f"Rebase failed: {e}")

    def _squash_merge(
        self,
        repo: Repo,
        source_branch: str,
        message: Optional[str]
    ) -> MergeResult:
        """Squash merge."""
        try:
            repo.git.merge(source_branch, "--squash", "--no-commit")
            repo.git.commit("-m", message or f"Squash merge of '{source_branch}'")
            merge_commit = repo.head.commit.hexsha[:8]
            return MergeResult(success=True, merge_commit=merge_commit, strategy_used=MergeStrategy.SQUASH)
        except GitCommandError as e:
            return MergeResult(success=False, error=f"Squash merge failed: {e}")

    def _get_conflict_files(self, repo: Repo) -> List[str]:
        """Get list of conflicted files."""
        try:
            output = repo.git.diff("--name-only", "--diff-filter=U")
            return [f.strip() for f in output.splitlines() if f.strip()]
        except Exception:
            return []

    def _resolve_conflicts(self, repo: Repo, strategy: str) -> None:
        """Resolve conflicts using strategy."""
        conflicts = self._get_conflict_files(repo)
        for file in conflicts:
            try:
                if strategy == "ours":
                    repo.git.checkout("--ours", file)
                elif strategy == "theirs":
                    repo.git.checkout("--theirs", file)
                elif strategy == "union":
                    # Union resolution requires manual merge
                    pass
                repo.git.add(file)
            except Exception:
                pass

    def _auto_resolve_conflicts(self, repo: Repo, strategy: ConflictResolution) -> None:
        """Auto-resolve conflicts."""
        if strategy == ConflictResolution.OURS:
            self._resolve_conflicts(repo, "ours")
        elif strategy == ConflictResolution.THEIRS:
            self._resolve_conflicts(repo, "theirs")
        elif strategy == ConflictResolution.UNION:
            self._resolve_conflicts(repo, "union")

    # Status and diff

    def get_worktree_status(self, name: str) -> Dict[str, Any]:
        """Get worktree status."""
        info = self.get_worktree(name)
        if not info:
            return {"error": "Worktree not found"}

        repo = Repo(info.path)
        return {
            "name": info.name,
            "path": str(info.path),
            "branch": info.branch,
            "commit": info.commit,
            "is_dirty": repo.is_dirty(),
            "untracked_files": repo.untracked_files,
            "staged_files": [item.a_path for item in repo.index.diff("HEAD")],
            "modified_files": [item.a_path for item in repo.index.diff(None)],
            "ahead": self._get_ahead_behind(repo, info.branch)[0],
            "behind": self._get_ahead_behind(repo, info.branch)[1],
        }

    def _get_ahead_behind(self, repo: Repo, branch: str) -> Tuple[int, int]:
        """Get ahead/behind counts vs upstream."""
        try:
            upstream = repo.refs[branch].tracking_branch()
            if not upstream:
                return (0, 0)

            ahead = list(repo.iter_commits(f"{upstream}..{branch}"))
            behind = list(repo.iter_commits(f"{branch}..{upstream}"))
            return (len(ahead), len(behind))
        except Exception:
            return (0, 0)

    def diff_worktrees(self, source: str, target: str) -> str:
        """Get diff between two worktrees."""
        source_info = self.get_worktree(source)
        target_info = self.get_worktree(target)

        if not source_info or not target_info:
            raise ValueError("Worktree not found")

        source_repo = Repo(source_info.path)
        target_repo = Repo(target_info.path)

        return source_repo.git.diff(f"{target_info.branch}..{source_info.branch}")

    # Utility

    def get_main_repo(self) -> Repo:
        """Get main repository."""
        return self.repo

    def get_main_branch(self) -> str:
        """Get default branch name."""
        return self.default_branch

    def sync_all(self) -> Dict[str, bool]:
        """Fetch all remotes for all worktrees."""
        results = {}
        for name, info in self._worktrees.items():
            try:
                repo = Repo(info.path)
                repo.remote().fetch()
                results[name] = True
            except Exception as e:
                logger.error(f"Sync failed for {name}: {e}")
                results[name] = False
        return results


# Convenience functions

def create_worktree_manager(
    repo_path: Union[str, Path],
    worktrees_dir: Optional[Union[str, Path]] = None,
    default_branch: str = "main"
) -> GitWorktreeManager:
    """Create GitWorktreeManager."""
    return GitWorktreeManager(repo_path, worktrees_dir, default_branch)


def get_worktree_manager(repo_path: Union[str, Path]) -> Optional[GitWorktreeManager]:
    """Get existing worktree manager for repo."""
    try:
        return GitWorktreeManager(repo_path)
    except Exception:
        return None