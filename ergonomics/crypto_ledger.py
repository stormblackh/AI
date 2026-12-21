"""
P36-T3: Crypto Ledger - Daily digest with cryptographic verification

Records:
- git diff --stat
- command log (structured JSON)
- network log (mitmproxy captures)
- merkle root of daily entries
- sigstore signing for tamper-evidence
"""

import hashlib
import json
import subprocess
import threading
import time
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from datetime import datetime, date
from enum import Enum
import logging
import base64

logger = logging.getLogger(__name__)


class EntryType(Enum):
    """Types of ledger entries"""
    GIT_DIFF = "git_diff"
    COMMAND = "command"
    NETWORK = "network"
    METADATA = "metadata"


@dataclass
class GitDiffEntry:
    """Git diff summary entry"""
    entry_type: str = EntryType.GIT_DIFF.value
    timestamp: float = field(default_factory=time.time)
    repo_path: str = ""
    commit_hash: str = ""
    commit_message: str = ""
    author: str = ""
    files_changed: int = 0
    insertions: int = 0
    deletions: int = 0
    diff_stat: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CommandEntry:
    """Command execution log entry"""
    entry_type: str = EntryType.COMMAND.value
    timestamp: float = field(default_factory=time.time)
    command: str = ""
    args: List[str] = field(default_factory=list)
    cwd: str = ""
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0
    user: str = ""
    pid: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NetworkEntry:
    """Network request/response log entry"""
    entry_type: str = EntryType.NETWORK.value
    timestamp: float = field(default_factory=time.time)
    method: str = ""
    url: str = ""
    request_headers: Dict[str, str] = field(default_factory=dict)
    request_body: str = ""
    response_status: int = 0
    response_headers: Dict[str, str] = field(default_factory=dict)
    response_body: str = ""
    duration_ms: int = 0
    client_ip: str = ""
    server_ip: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MetadataEntry:
    """Metadata entry for the ledger"""
    entry_type: str = EntryType.METADATA.value
    timestamp: float = field(default_factory=time.time)
    key: str = ""
    value: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)


LedgerEntry = Union[GitDiffEntry, CommandEntry, NetworkEntry, MetadataEntry]


@dataclass
class DailyDigest:
    """Daily digest of all ledger entries"""
    date: str  # YYYY-MM-DD
    entries: List[Dict[str, Any]] = field(default_factory=list)
    entry_count: int = 0
    git_diffs: int = 0
    commands: int = 0
    network_requests: int = 0
    merkle_root: str = ""
    signed: bool = False
    signature: str = ""
    signing_cert: str = ""
    signing_time: float = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CryptoLedgerConfig:
    """Configuration for CryptoLedger"""
    ledger_dir: str = "~/.ai-swarm/ledger"
    repo_path: str = "."
    mitmproxy_dump: str = "~/.mitmproxy/dump.json"
    sigstore_fulcio_url: str = "https://fulcio.sigstore.dev"
    sigstore_rekor_url: str = "https://rekor.sigstore.dev"
    auto_sign: bool = True
    max_entry_size: int = 1024 * 1024  # 1MB
    retention_days: int = 90


class CryptoLedger:
    """
    Crypto Ledger for daily digest with cryptographic verification.
    
    Features:
    - Records git diff --stat
    - Logs commands (structured JSON)
    - Captures network traffic (mitmproxy)
    - Computes merkle root of daily entries
    - Signs with sigstore (cosign/fulcio/rekor)
    """
    
    def __init__(self, config: Optional[CryptoLedgerConfig] = None):
        self.config = config or CryptoLedgerConfig()
        self._ledger_dir = Path(self.config.ledger_dir).expanduser()
        self._ledger_dir.mkdir(parents=True, exist_ok=True)
        self._current_entries: List[LedgerEntry] = []
        self._lock = threading.Lock()
        self._repo_path = Path(self.config.repo_path).resolve()
        self._mitmproxy_path = Path(self.config.mitmproxy_dump).expanduser()
        
    def record_git_diff(self, 
                       repo_path: Optional[str] = None,
                       since: Optional[str] = None) -> GitDiffEntry:
        """
        Record git diff --stat for the repository.
        
        Args:
            repo_path: Path to git repo (default: config.repo_path)
            since: Git ref to diff against (default: HEAD~1)
            
        Returns:
            GitDiffEntry with diff statistics
        """
        repo = Path(repo_path or self.config.repo_path).resolve()
        
        try:
            # Get current commit
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo, capture_output=True, text=True, check=True
            )
            commit_hash = result.stdout.strip()
            
            # Get commit message
            result = subprocess.run(
                ["git", "log", "-1", "--pretty=%B"],
                cwd=repo, capture_output=True, text=True, check=True
            )
            commit_message = result.stdout.strip()
            
            # Get author
            result = subprocess.run(
                ["git", "log", "-1", "--pretty=%an <%ae>"],
                cwd=repo, capture_output=True, text=True, check=True
            )
            author = result.stdout.strip()
            
            # Get diff stat
            since_ref = since or "HEAD~1"
            result = subprocess.run(
                ["git", "diff", "--stat", since_ref],
                cwd=repo, capture_output=True, text=True
            )
            diff_stat = result.stdout.strip()
            
            # Parse stat summary
            result = subprocess.run(
                ["git", "diff", "--shortstat", since_ref],
                cwd=repo, capture_output=True, text=True
            )
            shortstat = result.stdout.strip()
            
            files_changed = 0
            insertions = 0
            deletions = 0
            if shortstat:
                parts = shortstat.split(", ")
                for part in parts:
                    if "file" in part:
                        files_changed = int(part.split()[0])
                    elif "insertion" in part:
                        insertions = int(part.split()[0])
                    elif "deletion" in part:
                        deletions = int(part.split()[0])
            
            entry = GitDiffEntry(
                repo_path=str(repo),
                commit_hash=commit_hash,
                commit_message=commit_message,
                author=author,
                files_changed=files_changed,
                insertions=insertions,
                deletions=deletions,
                diff_stat=diff_stat,
            )
            
            self._add_entry(entry)
            logger.info(f"Recorded git diff: {files_changed} files, +{insertions}/-{deletions}")
            return entry
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Git diff failed: {e}")
            entry = GitDiffEntry(
                repo_path=str(repo),
                metadata={"error": str(e)},
            )
            self._add_entry(entry)
            return entry
    
    def record_command(self,
                      command: str,
                      args: Optional[List[str]] = None,
                      cwd: Optional[str] = None,
                      exit_code: int = 0,
                      stdout: str = "",
                      stderr: str = "",
                      duration_ms: int = 0,
                      **metadata) -> CommandEntry:
        """
        Record a command execution.
        
        Args:
            command: Command name
            args: Command arguments
            cwd: Working directory
            exit_code: Exit code
            stdout: Standard output
            stderr: Standard error
            duration_ms: Execution duration in milliseconds
            **metadata: Additional metadata
            
        Returns:
            CommandEntry
        """
        entry = CommandEntry(
            command=command,
            args=args or [],
            cwd=cwd or os.getcwd(),
            exit_code=exit_code,
            stdout=stdout[:self.config.max_entry_size],
            stderr=stderr[:self.config.max_entry_size],
            duration_ms=duration_ms,
            user=os.getenv("USER", "unknown"),
            pid=os.getpid(),
            metadata=metadata,
        )
        
        self._add_entry(entry)
        logger.debug(f"Recorded command: {command} {' '.join(args or [])} (exit={exit_code})")
        return entry
    
    def record_network(self,
                      method: str,
                      url: str,
                      request_headers: Optional[Dict[str, str]] = None,
                      request_body: str = "",
                      response_status: int = 0,
                      response_headers: Optional[Dict[str, str]] = None,
                      response_body: str = "",
                      duration_ms: int = 0,
                      client_ip: str = "",
                      server_ip: str = "",
                      **metadata) -> NetworkEntry:
        """
        Record a network request/response.
        
        Args:
            method: HTTP method
            url: Request URL
            request_headers: Request headers
            request_body: Request body
            response_status: Response status code
            response_headers: Response headers
            response_body: Response body
            duration_ms: Request duration in milliseconds
            client_ip: Client IP address
            server_ip: Server IP address
            **metadata: Additional metadata
            
        Returns:
            NetworkEntry
        """
        entry = NetworkEntry(
            method=method.upper(),
            url=url,
            request_headers=request_headers or {},
            request_body=request_body[:self.config.max_entry_size],
            response_status=response_status,
            response_headers=response_headers or {},
            response_body=response_body[:self.config.max_entry_size],
            duration_ms=duration_ms,
            client_ip=client_ip,
            server_ip=server_ip,
            metadata=metadata,
        )
        
        self._add_entry(entry)
        logger.debug(f"Recorded network: {method} {url} ({response_status})")
        return entry
    
    def record_metadata(self, key: str, value: Any, **metadata) -> MetadataEntry:
        """
        Record a metadata entry.
        
        Args:
            key: Metadata key
            value: Metadata value
            **metadata: Additional metadata
            
        Returns:
            MetadataEntry
        """
        entry = MetadataEntry(
            key=key,
            value=value,
            metadata=metadata,
        )
        
        self._add_entry(entry)
        logger.debug(f"Recorded metadata: {key}")
        return entry
    
    def _add_entry(self, entry: LedgerEntry) -> None:
        """Add entry to current buffer."""
        with self._lock:
            self._current_entries.append(entry)
    
    def generate_daily(self, target_date: Optional[date] = None) -> DailyDigest:
        """
        Generate daily digest for a specific date.
        
        Args:
            target_date: Date to generate digest for (default: today)
            
        Returns:
            DailyDigest with all entries and merkle root
        """
        target = target_date or date.today()
        date_str = target.isoformat()
        
        # Load existing entries for the date
        entries = self._load_entries_for_date(target)
        
        # Add current buffer entries if they belong to target date
        with self._lock:
            for entry in self._current_entries:
                entry_date = datetime.fromtimestamp(entry.timestamp).date()
                if entry_date == target:
                    entries.append(asdict(entry))
        
        # Count entry types
        git_diffs = sum(1 for e in entries if e.get("entry_type") == EntryType.GIT_DIFF.value)
        commands = sum(1 for e in entries if e.get("entry_type") == EntryType.COMMAND.value)
        network = sum(1 for e in entries if e.get("entry_type") == EntryType.NETWORK.value)
        
        # Compute merkle root
        merkle_root = self._compute_merkle_root(entries)
        
        digest = DailyDigest(
            date=date_str,
            entries=entries,
            entry_count=len(entries),
            git_diffs=git_diffs,
            commands=commands,
            network_requests=network,
            merkle_root=merkle_root,
            metadata={
                "generated_at": time.time(),
                "generator": "crypto_ledger",
            },
        )
        
        # Sign if configured
        if self.config.auto_sign:
            self.sign(digest)
        
        # Save digest
        self._save_digest(digest)
        
        logger.info(f"Generated daily digest for {date_str}: {len(entries)} entries, merkle_root={merkle_root[:16]}...")
        return digest
    
    def sign(self, digest: DailyDigest) -> DailyDigest:
        """
        Sign digest with sigstore (cosign/fulcio/rekor).
        
        Args:
            digest: DailyDigest to sign
            
        Returns:
            Signed DailyDigest
        """
        try:
            # Prepare payload
            payload = json.dumps({
                "date": digest.date,
                "merkle_root": digest.merkle_root,
                "entry_count": digest.entry_count,
            }, sort_keys=True).encode()
            
            # Try cosign first (most common)
            signature, cert = self._sign_with_cosign(payload)
            
            if signature:
                digest.signed = True
                digest.signature = signature
                digest.signing_cert = cert
                digest.signing_time = time.time()
                logger.info(f"Signed digest for {digest.date} with cosign")
            else:
                # Fallback to manual signing
                signature, cert = self._sign_manual(payload)
                if signature:
                    digest.signed = True
                    digest.signature = signature
                    digest.signing_cert = cert
                    digest.signing_time = time.time()
                    logger.info(f"Signed digest for {digest.date} manually")
                else:
                    logger.warning("Could not sign digest - no signing method available")
            
            # Re-save with signature
            self._save_digest(digest)
            return digest
            
        except Exception as e:
            logger.error(f"Signing failed: {e}")
            return digest
    
    def _sign_with_cosign(self, payload: bytes) -> tuple[str, str]:
        """Sign with cosign (sigstore)."""
        try:
            # Write payload to temp file
            import tempfile
            with tempfile.NamedTemporaryFile(mode='wb', delete=False) as f:
                f.write(payload)
                payload_file = f.name
            
            try:
                # Sign with cosign
                result = subprocess.run(
                    ["cosign", "sign-blob", "--yes", payload_file],
                    capture_output=True, text=True, timeout=60
                )
                
                if result.returncode == 0:
                    # Extract signature and cert from output
                    # cosign outputs base64 signature
                    sig_b64 = result.stdout.strip()
                    return sig_b64, "cosign"
            finally:
                os.unlink(payload_file)
                
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            logger.debug(f"cosign not available: {e}")
        
        return "", ""
    
    def _sign_manual(self, payload: bytes) -> tuple[str, str]:
        """Manual signing with local key (fallback)."""
        # This would use a local PGP key or similar
        # For now, return empty - implement based on available keys
        try:
            import gnupg
            gpg = gnupg.GPG()
            result = gpg.sign(payload, detach=True, binary=True)
            if result:
                return base64.b64encode(result.data).decode(), "gpg"
        except ImportError:
            pass
        return "", ""
    
    def verify(self, digest: DailyDigest) -> bool:
        """
        Verify a signed digest.
        
        Args:
            digest: DailyDigest to verify
            
        Returns:
            True if verification passes
        """
        if not digest.signed or not digest.signature:
            logger.warning("Digest not signed")
            return False
        
        try:
            # Recompute merkle root
            computed_root = self._compute_merkle_root(digest.entries)
            if computed_root != digest.merkle_root:
                logger.error(f"Merkle root mismatch: {computed_root} != {digest.merkle_root}")
                return False
            
            # Verify signature
            payload = json.dumps({
                "date": digest.date,
                "merkle_root": digest.merkle_root,
                "entry_count": digest.entry_count,
            }, sort_keys=True).encode()
            
            return self._verify_signature(payload, digest.signature, digest.signing_cert)
            
        except Exception as e:
            logger.error(f"Verification failed: {e}")
            return False
    
    def _verify_signature(self, payload: bytes, signature: str, cert_type: str) -> bool:
        """Verify signature based on type."""
        if cert_type == "cosign":
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(mode='wb', delete=False) as f:
                    f.write(payload)
                    payload_file = f.name
                with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
                    f.write(signature)
                    sig_file = f.name
                
                try:
                    result = subprocess.run(
                        ["cosign", "verify-blob", "--signature", sig_file, payload_file],
                        capture_output=True, text=True
                    )
                    return result.returncode == 0
                finally:
                    os.unlink(payload_file)
                    os.unlink(sig_file)
            except Exception:
                return False
        elif cert_type == "gpg":
            try:
                import gnupg
                gpg = gnupg.GPG()
                verified = gpg.verify(payload, base64.b64decode(signature))
                return verified.valid
            except Exception:
                return False
        
        return False
    
    def _compute_merkle_root(self, entries: List[Dict]) -> str:
        """Compute merkle root of entries."""
        if not entries:
            return hashlib.sha256(b"empty").hexdigest()
        
        # Hash each entry
        leaves = []
        for entry in entries:
            # Canonical JSON
            entry_json = json.dumps(entry, sort_keys=True).encode()
            leaf_hash = hashlib.sha256(entry_json).hexdigest()
            leaves.append(leaf_hash)
        
        # Build merkle tree
        while len(leaves) > 1:
            next_level = []
            for i in range(0, len(leaves), 2):
                left = leaves[i]
                right = leaves[i + 1] if i + 1 < len(leaves) else left
                combined = hashlib.sha256((left + right).encode()).hexdigest()
                next_level.append(combined)
            leaves = next_level
        
        return leaves[0]
    
    def _load_entries_for_date(self, target: date) -> List[Dict]:
        """Load all entries for a specific date from daily files."""
        entries = []
        
        # Load from daily entry files
        for entry_file in self._ledger_dir.glob(f"entries_{target.isoformat()}_*.jsonl"):
            try:
                with open(entry_file) as f:
                    for line in f:
                        if line.strip():
                            entries.append(json.loads(line))
            except Exception as e:
                logger.error(f"Failed to load {entry_file}: {e}")
        
        return entries
    
    def _save_digest(self, digest: DailyDigest) -> None:
        """Save digest to file."""
        digest_file = self._ledger_dir / f"digest_{digest.date}.json"
        try:
            with open(digest_file, 'w') as f:
                json.dump(asdict(digest), f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save digest: {e}")
    
    def flush_buffer(self) -> int:
        """
        Flush current buffer to daily entry file.
        
        Returns:
            Number of entries flushed
        """
        with self._lock:
            if not self._current_entries:
                return 0
            
            # Group by date
            by_date: Dict[date, List[LedgerEntry]] = {}
            for entry in self._current_entries:
                entry_date = datetime.fromtimestamp(entry.timestamp).date()
                by_date.setdefault(entry_date, []).append(entry)
            
            # Write to daily files
            for entry_date, entries in by_date.items():
                entry_file = self._ledger_dir / f"entries_{entry_date.isoformat()}_{int(time.time())}.jsonl"
                try:
                    with open(entry_file, 'w') as f:
                        for entry in entries:
                            f.write(json.dumps(asdict(entry)) + "\n")
                except Exception as e:
                    logger.error(f"Failed to flush entries: {e}")
            
            count = len(self._current_entries)
            self._current_entries.clear()
            logger.info(f"Flushed {count} entries to daily files")
            return count
    
    def load_digest(self, target_date: date) -> Optional[DailyDigest]:
        """Load a previously generated digest."""
        digest_file = self._ledger_dir / f"digest_{target_date.isoformat()}.json"
        if not digest_file.exists():
            return None
        
        try:
            with open(digest_file) as f:
                data = json.load(f)
            return DailyDigest(**data)
        except Exception as e:
            logger.error(f"Failed to load digest: {e}")
            return None
    
    def list_digests(self, limit: int = 30) -> List[DailyDigest]:
        """List recent digests."""
        digests = []
        for digest_file in sorted(self._ledger_dir.glob("digest_*.json"), reverse=True)[:limit]:
            try:
                with open(digest_file) as f:
                    data = json.load(f)
                digests.append(DailyDigest(**data))
            except Exception as e:
                logger.error(f"Failed to load {digest_file}: {e}")
        return digests
    
    def export_digest(self, target_date: date, output_path: str) -> bool:
        """Export digest to a portable file."""
        digest = self.load_digest(target_date)
        if not digest:
            return False
        
        try:
            with open(output_path, 'w') as f:
                json.dump(asdict(digest), f, indent=2)
            return True
        except Exception as e:
            logger.error(f"Export failed: {e}")
            return False
    
    def import_mitmproxy_dump(self, dump_path: Optional[str] = None) -> int:
        """
        Import network entries from mitmproxy dump file.
        
        Args:
            dump_path: Path to mitmproxy dump (default: config.mitmproxy_dump)
            
        Returns:
            Number of entries imported
        """
        path = Path(dump_path or self.config.mitmproxy_dump).expanduser()
        if not path.exists():
            logger.warning(f"mitmproxy dump not found: {path}")
            return 0
        
        try:
            with open(path) as f:
                data = json.load(f)
            
            count = 0
            for flow in data:
                if not isinstance(flow, dict):
                    continue
                
                request = flow.get("request", {})
                response = flow.get("response", {})
                
                self.record_network(
                    method=request.get("method", ""),
                    url=request.get("url", ""),
                    request_headers=request.get("headers", {}),
                    request_body=request.get("content", ""),
                    response_status=response.get("status_code", 0),
                    response_headers=response.get("headers", {}),
                    response_body=response.get("content", ""),
                    duration_ms=flow.get("duration_ms", 0),
                    metadata={"mitmproxy_id": flow.get("id", "")},
                )
                count += 1
            
            logger.info(f"Imported {count} network entries from mitmproxy")
            return count
            
        except Exception as e:
            logger.error(f"Failed to import mitmproxy dump: {e}")
            return 0


def create_ledger(
    ledger_dir: str = "~/.ai-swarm/ledger",
    repo_path: str = ".",
    auto_sign: bool = True,
) -> CryptoLedger:
    """Create and configure a CryptoLedger instance."""
    config = CryptoLedgerConfig(
        ledger_dir=ledger_dir,
        repo_path=repo_path,
        auto_sign=auto_sign,
    )
    return CryptoLedger(config)


if __name__ == "__main__":
    # Demo
    ledger = create_ledger(ledger_dir="/tmp/ai-swarm-ledger")
    
    # Record some entries
    ledger.record_git_diff()
    ledger.record_command("python", ["script.py"], exit_code=0, stdout="OK", duration_ms=150)
    ledger.record_network("GET", "https://api.example.com/data", response_status=200, duration_ms=50)
    ledger.record_metadata("session_id", "abc123")
    
    # Generate daily digest
    digest = ledger.generate_daily()
    print(f"Digest for {digest.date}:")
    print(f"  Entries: {digest.entry_count}")
    print(f"  Merkle root: {digest.merkle_root}")
    print(f"  Signed: {digest.signed}")
    
    # Verify
    print(f"  Verification: {ledger.verify(digest)}")