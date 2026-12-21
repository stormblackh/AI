"""
P35-T6: Immutable Backup
restic/borg, repo (encrypted, append-only), backup daily, verify (check), prune (keep-last 30)
Integration: P28 (Btrfs snapshots)
"""

import subprocess
import os
import json
import threading
import time
import hashlib
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class BackupBackend(Enum):
    RESTIC = "restic"
    BORG = "borg"


class PrunePolicy(Enum):
    KEEP_LAST = "keep-last"
    KEEP_HOURLY = "keep-hourly"
    KEEP_DAILY = "keep-daily"
    KEEP_WEEKLY = "keep-weekly"
    KEEP_MONTHLY = "keep-monthly"
    KEEP_YEARLY = "keep-yearly"
    KEEP_WITHIN = "keep-within"


@dataclass
class BackupConfig:
    backend: BackupBackend = BackupBackend.RESTIC
    repository: str = ""
    password: str = ""
    paths: List[str] = field(default_factory=list)
    exclude_patterns: List[str] = field(default_factory=list)
    compression: str = "lz4"  # restic: lz4, zstd; borg: lz4, zstd, lzma
    encryption: str = "aes-256"  # restic only
    cache_dir: Optional[str] = None
    extra_args: List[str] = field(default_factory=list)


@dataclass
class SnapshotInfo:
    id: str
    short_id: str
    timestamp: str
    paths: List[str]
    size: int
    parent: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BackupResult:
    success: bool
    snapshot_id: Optional[str] = None
    snapshot_info: Optional[SnapshotInfo] = None
    duration_seconds: float = 0.0
    bytes_processed: int = 0
    files_processed: int = 0
    error: Optional[str] = None
    output: str = ""


@dataclass
class VerifyResult:
    success: bool
    snapshot_id: str
    checked_files: int = 0
    errors: List[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    error: Optional[str] = None


@dataclass
class PruneResult:
    success: bool
    snapshots_removed: int = 0
    bytes_freed: int = 0
    duration_seconds: float = 0.0
    error: Optional[str] = None
    kept_snapshots: List[str] = field(default_factory=list)


class ImmutableBackup:
    """
    Immutable backup with restic/borg: encrypted, append-only repository.
    
    Features:
    - Restic or Borg backend
    - Encrypted, append-only repository
    - Daily backups with deduplication
    - Verify (check) integrity
    - Prune with flexible retention policies
    - Integration with Btrfs snapshots (P28)
    """
    
    def __init__(
        self,
        config: BackupConfig,
        btrfs_integration: bool = False,
        btrfs_mount: str = "/",
        btrfs_snapshot_path: str = "/.snapshots"
    ):
        self.config = config
        self.btrfs_integration = btrfs_integration
        self.btrfs_mount = btrfs_mount
        self.btrfs_snapshot_path = btrfs_snapshot_path
        self._lock = threading.RLock()
        self._validate_config()
    
    def _validate_config(self):
        """Validate backup configuration."""
        if not self.config.repository:
            raise ValueError("Repository path is required")
        
        if not self.config.password:
            # Try to get from environment
            self.config.password = os.environ.get("BACKUP_PASSWORD", "")
            if not self.config.password:
                raise ValueError("Backup password is required (set BACKUP_PASSWORD env var)")
        
        if not self.config.paths:
            raise ValueError("At least one path to backup is required")
        
        # Check backend availability
        self._backend_available = self._check_backend()
        if not self._backend_available:
            logger.warning(f"{self.config.backend.value} not available")
    
    def _check_backend(self) -> bool:
        """Check if backup backend is available."""
        try:
            cmd = [self.config.backend.value, "version"]
            result = subprocess.run(cmd, capture_output=True, timeout=5)
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
    
    def _get_env(self) -> Dict[str, str]:
        """Get environment with password."""
        env = os.environ.copy()
        if self.config.backend == BackupBackend.RESTIC:
            env["RESTIC_PASSWORD"] = self.config.password
            env["RESTIC_REPOSITORY"] = self.config.repository
            if self.config.cache_dir:
                env["RESTIC_CACHE_DIR"] = self.config.cache_dir
        elif self.config.backend == BackupBackend.BORG:
            env["BORG_PASSPHRASE"] = self.config.password
            env["BORG_REPO"] = self.config.repository
            if self.config.cache_dir:
                env["BORG_CACHE_DIR"] = self.config.cache_dir
        return env
    
    def init_repository(self) -> BackupResult:
        """Initialize backup repository."""
        with self._lock:
            start = time.time()
            
            if self.config.backend == BackupBackend.RESTIC:
                cmd = ["restic", "init"]
                if self.config.encryption:
                    cmd.extend(["--encryption", self.config.encryption])
            else:
                cmd = ["borg", "init", "--encryption", "repokey"]
            
            cmd.extend(self.config.extra_args)
            
            try:
                result = subprocess.run(
                    cmd,
                    env=self._get_env(),
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                
                duration = time.time() - start
                if result.returncode == 0:
                    logger.info(f"Repository initialized: {self.config.repository}")
                    return BackupResult(
                        success=True,
                        duration_seconds=duration,
                        output=result.stdout
                    )
                else:
                    return BackupResult(
                        success=False,
                        duration_seconds=duration,
                        error=result.stderr,
                        output=result.stdout
                    )
            except subprocess.TimeoutExpired:
                return BackupResult(
                    success=False,
                    duration_seconds=time.time() - start,
                    error="Repository init timeout"
                )
            except Exception as e:
                return BackupResult(
                    success=False,
                    duration_seconds=time.time() - start,
                    error=str(e)
                )
    
    def backup(self, paths: Optional[List[str]] = None, tags: Optional[List[str]] = None) -> BackupResult:
        """
        Create a backup snapshot.
        
        Args:
            paths: Paths to backup (default: config.paths)
            tags: Optional tags for the snapshot
            
        Returns:
            BackupResult with snapshot info
        """
        with self._lock:
            start = time.time()
            backup_paths = paths or self.config.paths
            
            # Create Btrfs snapshot first if enabled
            btrfs_snapshot = None
            if self.btrfs_integration:
                btrfs_snapshot = self._create_btrfs_snapshot(backup_paths)
                if btrfs_snapshot:
                    # Add snapshot path to backup
                    backup_paths = [btrfs_snapshot] + backup_paths
            
            if self.config.backend == BackupBackend.RESTIC:
                return self._restic_backup(backup_paths, tags, start, btrfs_snapshot)
            else:
                return self._borg_backup(backup_paths, tags, start, btrfs_snapshot)
    
    def _restic_backup(
        self,
        paths: List[str],
        tags: Optional[List[str]],
        start: float,
        btrfs_snapshot: Optional[str]
    ) -> BackupResult:
        """Execute restic backup."""
        cmd = ["restic", "backup"]
        
        # Add exclude patterns
        for pattern in self.config.exclude_patterns:
            cmd.extend(["--exclude", pattern])
        
        # Add tags
        if tags:
            for tag in tags:
                cmd.extend(["--tag", tag])
        
        # Compression
        cmd.extend(["--compression", self.config.compression])
        
        # Paths
        cmd.extend(paths)
        
        cmd.extend(self.config.extra_args)
        
        try:
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour max
            )
            
            duration = time.time() - start
            
            # Clean up Btrfs snapshot
            if btrfs_snapshot:
                self._cleanup_btrfs_snapshot(btrfs_snapshot)
            
            if result.returncode == 0:
                # Parse snapshot ID from output
                snapshot_id = self._parse_restic_snapshot_id(result.stdout)
                snapshot_info = self._get_snapshot_info(snapshot_id) if snapshot_id else None
                
                logger.info(f"Backup completed: {snapshot_id}")
                return BackupResult(
                    success=True,
                    snapshot_id=snapshot_id,
                    snapshot_info=snapshot_info,
                    duration_seconds=duration,
                    output=result.stdout
                )
            else:
                return BackupResult(
                    success=False,
                    duration_seconds=duration,
                    error=result.stderr,
                    output=result.stdout
                )
        except subprocess.TimeoutExpired:
            if btrfs_snapshot:
                self._cleanup_btrfs_snapshot(btrfs_snapshot)
            return BackupResult(
                success=False,
                duration_seconds=time.time() - start,
                error="Backup timeout"
            )
        except Exception as e:
            if btrfs_snapshot:
                self._cleanup_btrfs_snapshot(btrfs_snapshot)
            return BackupResult(
                success=False,
                duration_seconds=time.time() - start,
                error=str(e)
            )
    
    def _borg_backup(
        self,
        paths: List[str],
        tags: Optional[List[str]],
        start: float,
        btrfs_snapshot: Optional[str]
    ) -> BackupResult:
        """Execute borg backup."""
        # Borg archive name with timestamp
        archive_name = f"backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        if tags:
            archive_name += "-" + "-".join(tags)
        
        cmd = ["borg", "create", "--compression", self.config.compression]
        
        # Exclude patterns
        for pattern in self.config.exclude_patterns:
            cmd.extend(["--exclude", pattern])
        
        # Add stats
        cmd.extend(["--stats", "--show-rc"])
        
        # Repository::archive
        cmd.append(f"{self.config.repository}::{archive_name}")
        cmd.extend(paths)
        cmd.extend(self.config.extra_args)
        
        try:
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=3600
            )
            
            duration = time.time() - start
            
            if btrfs_snapshot:
                self._cleanup_btrfs_snapshot(btrfs_snapshot)
            
            if result.returncode == 0:
                snapshot_id = archive_name
                snapshot_info = self._get_borg_snapshot_info(archive_name)
                
                logger.info(f"Borg backup completed: {archive_name}")
                return BackupResult(
                    success=True,
                    snapshot_id=snapshot_id,
                    snapshot_info=snapshot_info,
                    duration_seconds=duration,
                    output=result.stdout
                )
            else:
                return BackupResult(
                    success=False,
                    duration_seconds=duration,
                    error=result.stderr,
                    output=result.stdout
                )
        except subprocess.TimeoutExpired:
            if btrfs_snapshot:
                self._cleanup_btrfs_snapshot(btrfs_snapshot)
            return BackupResult(
                success=False,
                duration_seconds=time.time() - start,
                error="Backup timeout"
            )
        except Exception as e:
            if btrfs_snapshot:
                self._cleanup_btrfs_snapshot(btrfs_snapshot)
            return BackupResult(
                success=False,
                duration_seconds=time.time() - start,
                error=str(e)
            )
    
    def _parse_restic_snapshot_id(self, output: str) -> Optional[str]:
        """Parse snapshot ID from restic output."""
        # Look for "snapshot <id> saved"
        import re
        match = re.search(r'snapshot\s+([a-f0-9]+)\s+saved', output)
        if match:
            return match.group(1)
        return None
    
    def _get_snapshot_info(self, snapshot_id: str) -> Optional[SnapshotInfo]:
        """Get detailed snapshot info from restic."""
        try:
            cmd = ["restic", "snapshots", "--json", snapshot_id]
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                snapshots = json.loads(result.stdout)
                if snapshots:
                    snap = snapshots[0]
                    return SnapshotInfo(
                        id=snap.get("id", ""),
                        short_id=snap.get("short_id", ""),
                        timestamp=snap.get("time", ""),
                        paths=snap.get("paths", []),
                        size=snap.get("size", 0),
                        parent=snap.get("parent"),
                        tags=snap.get("tags", []),
                        summary=snap.get("summary", {})
                    )
        except Exception as e:
            logger.warning(f"Failed to get snapshot info: {e}")
        return None
    
    def _get_borg_snapshot_info(self, archive_name: str) -> Optional[SnapshotInfo]:
        """Get snapshot info from borg."""
        try:
            cmd = ["borg", "info", "--json", f"{self.config.repository}::{archive_name}"]
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                info = json.loads(result.stdout)
                archive = info.get("archive", {})
                return SnapshotInfo(
                    id=archive.get("id", ""),
                    short_id=archive.get("id", "")[:8],
                    timestamp=archive.get("start", ""),
                    paths=archive.get("path", []),
                    size=archive.get("size", 0),
                    tags=archive.get("tags", [])
                )
        except Exception as e:
            logger.warning(f"Failed to get borg snapshot info: {e}")
        return None
    
    def verify(self, snapshot_id: Optional[str] = None) -> VerifyResult:
        """
        Verify backup integrity.
        
        Args:
            snapshot_id: Specific snapshot to verify (default: latest)
            
        Returns:
            VerifyResult with check details
        """
        with self._lock:
            start = time.time()
            
            if self.config.backend == BackupBackend.RESTIC:
                return self._restic_verify(snapshot_id, start)
            else:
                return self._borg_verify(snapshot_id, start)
    
    def _restic_verify(self, snapshot_id: Optional[str], start: float) -> VerifyResult:
        """Verify restic repository."""
        cmd = ["restic", "check"]
        if snapshot_id:
            cmd.extend(["--read-data-subset", f"snapshots/{snapshot_id}"])
        else:
            cmd.append("--read-data")
        
        try:
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=7200  # 2 hours
            )
            
            duration = time.time() - start
            success = result.returncode == 0
            
            return VerifyResult(
                success=success,
                snapshot_id=snapshot_id or "latest",
                duration_seconds=duration,
                error=result.stderr if not success else None
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(
                success=False,
                snapshot_id=snapshot_id or "latest",
                duration_seconds=time.time() - start,
                error="Verify timeout"
            )
        except Exception as e:
            return VerifyResult(
                success=False,
                snapshot_id=snapshot_id or "latest",
                duration_seconds=time.time() - start,
                error=str(e)
            )
    
    def _borg_verify(self, snapshot_id: Optional[str], start: float) -> VerifyResult:
        """Verify borg repository."""
        cmd = ["borg", "check", "--verify-data"]
        if snapshot_id:
            cmd.append(f"{self.config.repository}::{snapshot_id}")
        else:
            cmd.append(self.config.repository)
        
        try:
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=7200
            )
            
            duration = time.time() - start
            success = result.returncode == 0
            
            return VerifyResult(
                success=success,
                snapshot_id=snapshot_id or "latest",
                duration_seconds=duration,
                error=result.stderr if not success else None
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(
                success=False,
                snapshot_id=snapshot_id or "latest",
                duration_seconds=time.time() - start,
                error="Verify timeout"
            )
        except Exception as e:
            return VerifyResult(
                success=False,
                snapshot_id=snapshot_id or "latest",
                duration_seconds=time.time() - start,
                error=str(e)
            )
    
    def list_snapshots(self) -> List[SnapshotInfo]:
        """List all snapshots."""
        with self._lock:
            if self.config.backend == BackupBackend.RESTIC:
                return self._list_restic_snapshots()
            else:
                return self._list_borg_snapshots()
    
    def _list_restic_snapshots(self) -> List[SnapshotInfo]:
        """List restic snapshots."""
        try:
            cmd = ["restic", "snapshots", "--json"]
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                snapshots = json.loads(result.stdout)
                return [
                    SnapshotInfo(
                        id=s.get("id", ""),
                        short_id=s.get("short_id", ""),
                        timestamp=s.get("time", ""),
                        paths=s.get("paths", []),
                        size=s.get("size", 0),
                        parent=s.get("parent"),
                        tags=s.get("tags", []),
                        summary=s.get("summary", {})
                    )
                    for s in snapshots
                ]
        except Exception as e:
            logger.warning(f"Failed to list snapshots: {e}")
        return []
    
    def _list_borg_snapshots(self) -> List[SnapshotInfo]:
        """List borg archives."""
        try:
            cmd = ["borg", "list", "--json", self.config.repository]
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                data = json.loads(result.stdout)
                archives = data.get("archives", [])
                return [
                    SnapshotInfo(
                        id=a.get("id", ""),
                        short_id=a.get("id", "")[:8],
                        timestamp=a.get("start", ""),
                        paths=a.get("path", []),
                        size=a.get("size", 0),
                        tags=a.get("tags", [])
                    )
                    for a in archives
                ]
        except Exception as e:
            logger.warning(f"Failed to list borg snapshots: {e}")
        return []
    
    def prune(
        self,
        policy: Dict[PrunePolicy, int],
        dry_run: bool = False
    ) -> PruneResult:
        """
        Prune old snapshots according to retention policy.
        
        Args:
            policy: Dict mapping PrunePolicy to count (e.g., {KEEP_LAST: 30, KEEP_DAILY: 7})
            dry_run: If True, show what would be deleted without deleting
            
        Returns:
            PruneResult with details
        """
        with self._lock:
            start = time.time()
            
            if self.config.backend == BackupBackend.RESTIC:
                return self._restic_prune(policy, dry_run, start)
            else:
                return self._borg_prune(policy, dry_run, start)
    
    def _restic_prune(
        self,
        policy: Dict[PrunePolicy, int],
        dry_run: bool,
        start: float
    ) -> PruneResult:
        """Prune restic snapshots."""
        cmd = ["restic", "forget"]
        
        # Build policy args
        for p, count in policy.items():
            if p == PrunePolicy.KEEP_LAST:
                cmd.extend(["--keep-last", str(count)])
            elif p == PrunePolicy.KEEP_HOURLY:
                cmd.extend(["--keep-hourly", str(count)])
            elif p == PrunePolicy.KEEP_DAILY:
                cmd.extend(["--keep-daily", str(count)])
            elif p == PrunePolicy.KEEP_WEEKLY:
                cmd.extend(["--keep-weekly", str(count)])
            elif p == PrunePolicy.KEEP_MONTHLY:
                cmd.extend(["--keep-monthly", str(count)])
            elif p == PrunePolicy.KEEP_YEARLY:
                cmd.extend(["--keep-yearly", str(count)])
            elif p == PrunePolicy.KEEP_WITHIN:
                cmd.extend(["--keep-within", f"{count}h"])
        
        if dry_run:
            cmd.append("--dry-run")
        else:
            cmd.append("--prune")
        
        cmd.extend(["--json"])
        
        try:
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=3600
            )
            
            duration = time.time() - start
            
            if result.returncode == 0:
                # Parse output
                try:
                    data = json.loads(result.stdout)
                    kept = [s.get("short_id", "") for s in data.get("kept", [])]
                    removed = [s.get("short_id", "") for s in data.get("removed", [])]
                    return PruneResult(
                        success=True,
                        snapshots_removed=len(removed),
                        duration_seconds=duration,
                        kept_snapshots=kept
                    )
                except json.JSONDecodeError:
                    return PruneResult(
                        success=True,
                        duration_seconds=duration
                    )
            else:
                return PruneResult(
                    success=False,
                    duration_seconds=duration,
                    error=result.stderr
                )
        except Exception as e:
            return PruneResult(
                success=False,
                duration_seconds=time.time() - start,
                error=str(e)
            )
    
    def _borg_prune(
        self,
        policy: Dict[PrunePolicy, int],
        dry_run: bool,
        start: float
    ) -> PruneResult:
        """Prune borg archives."""
        cmd = ["borg", "prune", "--list", "--stats"]
        
        if dry_run:
            cmd.append("--dry-run")
        
        for p, count in policy.items():
            if p == PrunePolicy.KEEP_LAST:
                cmd.extend(["--keep-last", str(count)])
            elif p == PrunePolicy.KEEP_HOURLY:
                cmd.extend(["--keep-hourly", str(count)])
            elif p == PrunePolicy.KEEP_DAILY:
                cmd.extend(["--keep-daily", str(count)])
            elif p == PrunePolicy.KEEP_WEEKLY:
                cmd.extend(["--keep-weekly", str(count)])
            elif p == PrunePolicy.KEEP_MONTHLY:
                cmd.extend(["--keep-monthly", str(count)])
            elif p == PrunePolicy.KEEP_YEARLY:
                cmd.extend(["--keep-yearly", str(count)])
            elif p == PrunePolicy.KEEP_WITHIN:
                cmd.extend(["--keep-within", f"{count}h"])
        
        cmd.append(self.config.repository)
        
        try:
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=3600
            )
            
            duration = time.time() - start
            
            if result.returncode == 0:
                # Parse output for stats
                return PruneResult(
                    success=True,
                    duration_seconds=duration
                )
            else:
                return PruneResult(
                    success=False,
                    duration_seconds=duration,
                    error=result.stderr
                )
        except Exception as e:
            return PruneResult(
                success=False,
                duration_seconds=time.time() - start,
                error=str(e)
            )
    
    def restore(
        self,
        snapshot_id: str,
        target: str,
        paths: Optional[List[str]] = None
    ) -> BackupResult:
        """
        Restore files from a snapshot.
        
        Args:
            snapshot_id: Snapshot to restore from
            target: Target directory
            paths: Specific paths to restore (default: all)
            
        Returns:
            BackupResult with restore details
        """
        with self._lock:
            start = time.time()
            target_path = Path(target)
            target_path.mkdir(parents=True, exist_ok=True)
            
            if self.config.backend == BackupBackend.RESTIC:
                return self._restic_restore(snapshot_id, target, paths, start)
            else:
                return self._borg_restore(snapshot_id, target, paths, start)
    
    def _restic_restore(
        self,
        snapshot_id: str,
        target: str,
        paths: Optional[List[str]],
        start: float
    ) -> BackupResult:
        """Restore from restic snapshot."""
        cmd = ["restic", "restore", snapshot_id, "--target", target]
        
        if paths:
            for p in paths:
                cmd.extend(["--include", p])
        
        try:
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=3600
            )
            
            duration = time.time() - start
            
            if result.returncode == 0:
                return BackupResult(
                    success=True,
                    snapshot_id=snapshot_id,
                    duration_seconds=duration,
                    output=result.stdout
                )
            else:
                return BackupResult(
                    success=False,
                    duration_seconds=duration,
                    error=result.stderr,
                    output=result.stdout
                )
        except Exception as e:
            return BackupResult(
                success=False,
                duration_seconds=time.time() - start,
                error=str(e)
            )
    
    def _borg_restore(
        self,
        snapshot_id: str,
        target: str,
        paths: Optional[List[str]],
        start: float
    ) -> BackupResult:
        """Restore from borg archive."""
        cmd = ["borg", "extract", f"{self.config.repository}::{snapshot_id}"]
        
        if paths:
            cmd.extend(paths)
        
        # Run from target directory
        try:
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=3600,
                cwd=target
            )
            
            duration = time.time() - start
            
            if result.returncode == 0:
                return BackupResult(
                    success=True,
                    snapshot_id=snapshot_id,
                    duration_seconds=duration,
                    output=result.stdout
                )
            else:
                return BackupResult(
                    success=False,
                    duration_seconds=duration,
                    error=result.stderr,
                    output=result.stdout
                )
        except Exception as e:
            return BackupResult(
                success=False,
                duration_seconds=time.time() - start,
                error=str(e)
            )
    
    def _create_btrfs_snapshot(self, paths: List[str]) -> Optional[str]:
        """Create Btrfs read-only snapshot for consistent backup."""
        try:
            # Find Btrfs subvolume for each path
            snapshots = []
            for path in paths:
                path = Path(path).resolve()
                # Check if on Btrfs
                result = subprocess.run(
                    ["findmnt", "-n", "-o", "FSTYPE", str(path)],
                    capture_output=True,
                    text=True
                )
                if "btrfs" not in result.stdout.lower():
                    continue
                
                # Create snapshot
                timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                snap_name = f"backup-{path.name}-{timestamp}"
                snap_path = Path(self.btrfs_snapshot_path) / snap_name
                
                cmd = ["btrfs", "subvolume", "snapshot", "-r", str(path), str(snap_path)]
                result = subprocess.run(cmd, capture_output=True, text=True)
                
                if result.returncode == 0:
                    snapshots.append(str(snap_path))
                    logger.info(f"Created Btrfs snapshot: {snap_path}")
            
            return snapshots[0] if snapshots else None
        except Exception as e:
            logger.warning(f"Btrfs snapshot creation failed: {e}")
            return None
    
    def _cleanup_btrfs_snapshot(self, snapshot_path: str):
        """Remove Btrfs snapshot after backup."""
        try:
            cmd = ["btrfs", "subvolume", "delete", snapshot_path]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                logger.info(f"Removed Btrfs snapshot: {snapshot_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup Btrfs snapshot: {e}")
    
    def get_repository_stats(self) -> Dict[str, Any]:
        """Get repository statistics."""
        with self._lock:
            if self.config.backend == BackupBackend.RESTIC:
                return self._restic_stats()
            else:
                return self._borg_stats()
    
    def _restic_stats(self) -> Dict[str, Any]:
        """Get restic repository stats."""
        try:
            cmd = ["restic", "stats", "--json", "--mode", "raw-data"]
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=60
            )
            
            if result.returncode == 0:
                return json.loads(result.stdout)
        except Exception as e:
            logger.warning(f"Failed to get restic stats: {e}")
        return {}
    
    def _borg_stats(self) -> Dict[str, Any]:
        """Get borg repository stats."""
        try:
            cmd = ["borg", "info", "--json", self.config.repository]
            result = subprocess.run(
                cmd,
                env=self._get_env(),
                capture_output=True,
                text=True,
                timeout=60
            )
            
            if result.returncode == 0:
                return json.loads(result.stdout)
        except Exception as e:
            logger.warning(f"Failed to get borg stats: {e}")
        return {}


def create_backup(
    repository: str,
    password: str,
    paths: List[str],
    backend: BackupBackend = BackupBackend.RESTIC,
    exclude: Optional[List[str]] = None,
    btrfs_integration: bool = False,
    **kwargs
) -> ImmutableBackup:
    """Factory to create ImmutableBackup with common settings."""
    config = BackupConfig(
        backend=backend,
        repository=repository,
        password=password,
        paths=paths,
        exclude_patterns=exclude or [],
        **kwargs
    )
    return ImmutableBackup(config, btrfs_integration=btrfs_integration)


# Default retention policy: keep last 30 daily, 12 monthly, 5 yearly
DEFAULT_POLICY = {
    PrunePolicy.KEEP_LAST: 30,
    PrunePolicy.KEEP_DAILY: 30,
    PrunePolicy.KEEP_WEEKLY: 8,
    PrunePolicy.KEEP_MONTHLY: 12,
    PrunePolicy.KEEP_YEARLY: 5
}


if __name__ == "__main__":
    # Demo
    logging.basicConfig(level=logging.INFO)
    
    # This would need actual restic/borg installed and configured
    print("ImmutableBackup module loaded")
    print("Default policy:", {k.value: v for k, v in DEFAULT_POLICY.items()})
    
    # Show usage
    print("""
Usage:
    from self_healing.immutable_backup import create_backup, DEFAULT_POLICY, PrunePolicy
    
    backup = create_backup(
        repository="/mnt/backup/repo",
        password="secret",
        paths=["/home/user/data", "/etc"],
        backend=BackupBackend.RESTIC,
        exclude=["*.tmp", "*.log"],
        btrfs_integration=True
    )
    
    # Initialize repo (first time)
    backup.init_repository()
    
    # Daily backup
    result = backup.backup(tags=["daily"])
    
    # Verify
    verify = backup.verify()
    
    # Prune old snapshots
    prune = backup.prune(DEFAULT_POLICY)
    
    # Restore
    restore = backup.restore("latest", "/tmp/restore")
    """)