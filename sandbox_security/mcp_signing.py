"""
P24-T8: MCP Binary Signing

Implements binary signing and verification using cosign/sigstore:
- Binary signing with cosign (keyless or key-based)
- Hash pinning (SHA256)
- Rug-pull detection via manifest diff
"""

import hashlib
import json
import subprocess
import tempfile
import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class Signature:
    """Cosign signature result"""
    signature: str          # Base64 encoded signature
    certificate: str        # Base64 encoded certificate (keyless)
    chain: str              # Certificate chain
    signed_at: str          # RFC3339 timestamp
    payload: Dict[str, Any] # Signed payload
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "signature": self.signature,
            "certificate": self.certificate,
            "chain": self.chain,
            "signed_at": self.signed_at,
            "payload": self.payload
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Signature':
        return cls(
            signature=data["signature"],
            certificate=data["certificate"],
            chain=data["chain"],
            signed_at=data["signed_at"],
            payload=data["payload"]
        )
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'Signature':
        return cls.from_dict(json.loads(json_str))


@dataclass
class HashPin:
    """SHA256 hash pin for binary"""
    algorithm: str = "sha256"
    hash: str = ""
    file_path: str = ""
    file_size: int = 0
    pinned_at: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "hash": self.hash,
            "file_path": self.file_path,
            "file_size": self.file_size,
            "pinned_at": self.pinned_at
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HashPin':
        return cls(
            algorithm=data.get("algorithm", "sha256"),
            hash=data["hash"],
            file_path=data["file_path"],
            file_size=data["file_size"],
            pinned_at=data["pinned_at"]
        )


@dataclass
class RugPullChange:
    """Single change detected in rug-pull detection"""
    type: str               # "added", "removed", "modified", "permission_changed"
    path: str
    old_hash: Optional[str] = None
    new_hash: Optional[str] = None
    old_permissions: Optional[str] = None
    new_permissions: Optional[str] = None
    old_size: Optional[int] = None
    new_size: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "path": self.path,
            "old_hash": self.old_hash,
            "new_hash": self.new_hash,
            "old_permissions": self.old_permissions,
            "new_permissions": self.new_permissions,
            "old_size": self.old_size,
            "new_size": self.new_size
        }


@dataclass
class Manifest:
    """File manifest for rug-pull detection"""
    files: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    created_at: str = ""
    version: str = "1.0"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "created_at": self.created_at,
            "files": self.files
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Manifest':
        return cls(
            files=data.get("files", {}),
            created_at=data.get("created_at", ""),
            version=data.get("version", "1.0")
        )
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'Manifest':
        return cls.from_dict(json.loads(json_str))
    
    def add_file(self, path: str, hash_value: str, size: int, permissions: str) -> None:
        """Add file to manifest"""
        self.files[path] = {
            "hash": hash_value,
            "size": size,
            "permissions": permissions,
            "added_at": self.created_at
        }
    
    def remove_file(self, path: str) -> bool:
        """Remove file from manifest"""
        if path in self.files:
            del self.files[path]
            return True
        return False


class MCPSigner:
    """
    MCP Binary Signer using cosign/sigstore.
    
    Features:
    - Binary signing (keyless or with key pair)
    - Signature verification
    - SHA256 hash pinning
    - Rug-pull detection via manifest comparison
    
    Requirements:
    - cosign CLI installed (https://docs.sigstore.dev/cosign/installation/)
    - Optional: fulcio/rekor for keyless signing
    
    Usage:
        signer = MCPSigner(keyless=True)
        
        # Sign binary
        sig = signer.sign_binary("/path/to/binary")
        
        # Verify binary
        valid = signer.verify_binary("/path/to/binary", sig)
        
        # Pin hash
        pin = signer.pin_hash("/path/to/binary")
        
        # Detect rug pulls
        changes = signer.detect_rug_pull(old_manifest, new_manifest)
    """
    
    def __init__(
        self,
        keyless: bool = True,
        private_key_path: Optional[str] = None,
        public_key_path: Optional[str] = None,
        password: Optional[str] = None,
        cosign_path: str = "cosign",
        fulcio_url: Optional[str] = None,
        rekor_url: Optional[str] = None,
        oidc_issuer: Optional[str] = None
    ):
        """
        Initialize MCPSigner.
        
        Args:
            keyless: Use keyless signing (OIDC) instead of key pair
            private_key_path: Path to private key (for key-based signing)
            public_key_path: Path to public key (for verification)
            password: Password for private key
            cosign_path: Path to cosign binary
            fulcio_url: Custom Fulcio CA URL
            rekor_url: Custom Rekor transparency log URL
            oidc_issuer: OIDC issuer URL for keyless auth
        """
        self.keyless = keyless
        self.private_key_path = private_key_path
        self.public_key_path = public_key_path
        self.password = password
        self.cosign_path = cosign_path
        self.fulcio_url = fulcio_url
        self.rekor_url = rekor_url
        self.oidc_issuer = oidc_issuer
        
        # Verify cosign is available (lazy - only when needed)
        self._cosign_verified = False
        
        logger.info(f"MCPSigner initialized: keyless={keyless}, cosign={cosign_path}")
    
    def _verify_cosign(self) -> None:
        """Verify cosign is installed and accessible"""
        try:
            result = subprocess.run(
                [self.cosign_path, "version"],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode != 0:
                raise RuntimeError(f"cosign not working: {result.stderr}")
            logger.debug(f"cosign version: {result.stdout.strip()}")
        except FileNotFoundError:
            raise RuntimeError(
                "cosign not found. Install from https://docs.sigstore.dev/cosign/installation/"
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("cosign version check timed out")
    
    def _run_cosign(self, args: List[str], input_data: Optional[bytes] = None) -> subprocess.CompletedProcess:
        """Run cosign command with common flags"""
        if not self._cosign_verified:
            self._verify_cosign()
            self._cosign_verified = True
        
        cmd = [self.cosign_path]
        
        if self.fulcio_url:
            cmd.extend(["--fulcio-url", self.fulcio_url])
        if self.rekor_url:
            cmd.extend(["--rekor-url", self.rekor_url])
        if self.oidc_issuer:
            cmd.extend(["--oidc-issuer", self.oidc_issuer])
        
        cmd.extend(args)
        
        logger.debug(f"Running: {' '.join(cmd)}")
        
        return subprocess.run(
            cmd,
            input=input_data,
            capture_output=True,
            text=True,
            timeout=60
        )
    
    def sign_binary(
        self,
        binary_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        annotations: Optional[Dict[str, str]] = None
    ) -> Signature:
        """
        Sign a binary file with cosign.
        
        Args:
            binary_path: Path to binary to sign
            output_path: Optional path to write signature file
            annotations: Optional annotations to include in signature
            
        Returns:
            Signature object with signature details
            
        Raises:
            RuntimeError: If signing fails
        """
        binary_path = Path(binary_path)
        if not binary_path.exists():
            raise FileNotFoundError(f"Binary not found: {binary_path}")
        
        # Build cosign sign command
        args = ["sign-blob", "--yes"]
        
        if self.keyless:
            args.append("--keyless")
        else:
            if not self.private_key_path:
                raise ValueError("Private key required for key-based signing")
            args.extend(["--key", self.private_key_path])
            if self.password:
                args.extend(["--password", self.password])
        
        # Add annotations
        if annotations:
            for key, value in annotations.items():
                args.extend(["--annotation", f"{key}={value}"])
        
        # Add output if specified
        if output_path:
            args.extend(["--output-signature", str(output_path)])
        
        # Read binary content
        with open(binary_path, "rb") as f:
            binary_data = f.read()
        
        # Sign
        result = self._run_cosign(args, input_data=binary_data)
        
        if result.returncode != 0:
            raise RuntimeError(f"Signing failed: {result.stderr}")
        
        # Parse signature output
        # cosign outputs JSON to stdout when --output-signature not used
        if output_path:
            # Read signature file
            with open(output_path, "r") as f:
                sig_data = json.load(f)
        else:
            # Parse from stdout
            sig_data = json.loads(result.stdout)
        
        # Extract signature details
        signature = Signature(
            signature=sig_data.get("signature", ""),
            certificate=sig_data.get("certificate", ""),
            chain=sig_data.get("chain", ""),
            signed_at=sig_data.get("signedAt", ""),
            payload=sig_data.get("payload", {})
        )
        
        logger.info(f"Signed binary: {binary_path}")
        return signature
    
    def verify_binary(
        self,
        binary_path: Union[str, Path],
        signature: Union[Signature, str, Path],
        public_key_path: Optional[str] = None
    ) -> bool:
        """
        Verify a binary signature.
        
        Args:
            binary_path: Path to binary to verify
            signature: Signature object, path to signature file, or JSON string
            public_key_path: Optional public key path (overrides instance config)
            
        Returns:
            True if verification succeeds, False otherwise
        """
        binary_path = Path(binary_path)
        if not binary_path.exists():
            raise FileNotFoundError(f"Binary not found: {binary_path}")
        
        # Handle signature input
        sig_file = None
        if isinstance(signature, Signature):
            # Write signature to temp file
            with tempfile.NamedTemporaryFile(mode="w", suffix=".sig", delete=False) as f:
                json.dump(signature.to_dict(), f)
                sig_file = f.name
            sig_path = sig_file
        elif isinstance(signature, (str, Path)) and Path(signature).exists():
            sig_path = str(signature)
        else:
            # Assume it's JSON string
            with tempfile.NamedTemporaryFile(mode="w", suffix=".sig", delete=False) as f:
                f.write(str(signature))
                sig_file = f.name
            sig_path = sig_file
        
        try:
            # Build cosign verify command
            args = ["verify-blob", "--yes"]
            
            if self.keyless:
                args.append("--keyless")
            else:
                key_path = public_key_path or self.public_key_path
                if not key_path:
                    raise ValueError("Public key required for key-based verification")
                args.extend(["--key", key_path])
            
            args.extend(["--signature", sig_path])
            
            # Read binary content
            with open(binary_path, "rb") as f:
                binary_data = f.read()
            
            # Verify
            result = self._run_cosign(args, input_data=binary_data)
            
            success = result.returncode == 0
            if success:
                logger.info(f"Verification successful: {binary_path}")
            else:
                logger.warning(f"Verification failed: {binary_path} - {result.stderr}")
            
            return success
            
        finally:
            # Clean up temp file
            if sig_file and os.path.exists(sig_file):
                os.unlink(sig_file)
    
    def pin_hash(
        self,
        file_path: Union[str, Path],
        algorithm: str = "sha256"
    ) -> HashPin:
        """
        Generate SHA256 hash pin for a file.
        
        Args:
            file_path: Path to file
            algorithm: Hash algorithm (sha256, sha512, etc.)
            
        Returns:
            HashPin with hash and metadata
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Calculate hash
        hasher = hashlib.new(algorithm)
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        
        file_hash = hasher.hexdigest()
        file_size = file_path.stat().st_size
        permissions = oct(file_path.stat().st_mode)[-3:]
        pinned_at = self._current_timestamp()
        
        pin = HashPin(
            algorithm=algorithm,
            hash=file_hash,
            file_path=str(file_path),
            file_size=file_size,
            pinned_at=pinned_at
        )
        
        logger.info(f"Pinned hash for {file_path}: {file_hash[:16]}... ({algorithm})")
        return pin
    
    def verify_hash(self, file_path: Union[str, Path], pin: HashPin) -> bool:
        """
        Verify file matches hash pin.
        
        Args:
            file_path: Path to file
            pin: HashPin to verify against
            
        Returns:
            True if hash matches
        """
        current_pin = self.pin_hash(file_path, pin.algorithm)
        return current_pin.hash == pin.hash
    
    def create_manifest(
        self,
        directory: Union[str, Path],
        algorithm: str = "sha256",
        exclude_patterns: Optional[List[str]] = None
    ) -> Manifest:
        """
        Create file manifest for a directory.
        
        Args:
            directory: Directory to manifest
            algorithm: Hash algorithm
            exclude_patterns: Glob patterns to exclude
            
        Returns:
            Manifest with all files
        """
        import fnmatch
        
        directory = Path(directory)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        manifest = Manifest(
            created_at=self._current_timestamp()
        )
        
        exclude_patterns = exclude_patterns or [
            "*.sig", "*.pem", "*.key", "*.crt",  # Keys and certs
            ".git/**", "__pycache__/**", "*.pyc",  # VCS and cache
            "node_modules/**", ".venv/**", "venv/**"  # Dependencies
        ]
        
        for file_path in directory.rglob("*"):
            if not file_path.is_file():
                continue
            
            # Check exclusions
            rel_path = file_path.relative_to(directory)
            excluded = False
            for pattern in exclude_patterns:
                if fnmatch.fnmatch(str(rel_path), pattern) or \
                   fnmatch.fnmatch(file_path.name, pattern):
                    excluded = True
                    break
            
            if excluded:
                continue
            
            # Hash file
            pin = self.pin_hash(file_path, algorithm)
            manifest.add_file(
                str(rel_path),
                pin.hash,
                pin.file_size,
                oct(file_path.stat().st_mode)[-3:]
            )
        
        logger.info(f"Created manifest for {directory}: {len(manifest.files)} files")
        return manifest
    
    def detect_rug_pull(
        self,
        old_manifest: Union[Manifest, str, Path],
        new_manifest: Union[Manifest, str, Path]
    ) -> List[RugPullChange]:
        """
        Detect rug-pull changes between two manifests.
        
        Args:
            old_manifest: Previous manifest (Manifest object, JSON file, or JSON string)
            new_manifest: Current manifest (Manifest object, JSON file, or JSON string)
            
        Returns:
            List of RugPullChange objects describing differences
        """
        # Parse manifests
        if isinstance(old_manifest, (str, Path)):
            old_manifest = self._load_manifest(old_manifest)
        if isinstance(new_manifest, (str, Path)):
            new_manifest = self._load_manifest(new_manifest)
        
        changes = []
        old_files = old_manifest.files
        new_files = new_manifest.files
        
        all_paths = set(old_files.keys()) | set(new_files.keys())
        
        for path in sorted(all_paths):
            old_info = old_files.get(path)
            new_info = new_files.get(path)
            
            if old_info is None:
                # File added
                changes.append(RugPullChange(
                    type="added",
                    path=path,
                    new_hash=new_info["hash"],
                    new_size=new_info["size"],
                    new_permissions=new_info["permissions"]
                ))
            elif new_info is None:
                # File removed
                changes.append(RugPullChange(
                    type="removed",
                    path=path,
                    old_hash=old_info["hash"],
                    old_size=old_info["size"],
                    old_permissions=old_info["permissions"]
                ))
            else:
                # File exists in both - check for modifications
                file_changes = []
                
                if old_info["hash"] != new_info["hash"]:
                    file_changes.append("hash")
                    changes.append(RugPullChange(
                        type="modified",
                        path=path,
                        old_hash=old_info["hash"],
                        new_hash=new_info["hash"],
                        old_size=old_info["size"],
                        new_size=new_info["size"]
                    ))
                
                if old_info["permissions"] != new_info["permissions"]:
                    file_changes.append("permissions")
                    changes.append(RugPullChange(
                        type="permission_changed",
                        path=path,
                        old_permissions=old_info["permissions"],
                        new_permissions=new_info["permissions"]
                    ))
                
                if old_info["size"] != new_info["size"] and "hash" not in file_changes:
                    # Size changed but hash same (unlikely but possible)
                    changes.append(RugPullChange(
                        type="modified",
                        path=path,
                        old_hash=old_info["hash"],
                        new_hash=new_info["hash"],
                        old_size=old_info["size"],
                        new_size=new_info["size"]
                    ))
        
        logger.info(f"Rug-pull detection: {len(changes)} changes found")
        for change in changes:
            logger.warning(f"  {change.type}: {change.path}")
        
        return changes
    
    def _load_manifest(self, source: Union[str, Path]) -> Manifest:
        """Load manifest from file or JSON string"""
        path = Path(source)
        if path.exists():
            with open(path, "r") as f:
                return Manifest.from_json(f.read())
        else:
            # Assume JSON string
            return Manifest.from_json(str(source))
    
    def _current_timestamp(self) -> str:
        """Get current RFC3339 timestamp"""
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    
    # Convenience methods for common workflows
    
    def sign_and_pin(
        self,
        binary_path: Union[str, Path],
        signature_path: Optional[Union[str, Path]] = None
    ) -> tuple[Signature, HashPin]:
        """
        Sign binary and generate hash pin in one call.
        
        Returns:
            Tuple of (Signature, HashPin)
        """
        sig = self.sign_binary(binary_path, signature_path)
        pin = self.pin_hash(binary_path)
        return sig, pin
    
    def verify_and_check_pin(
        self,
        binary_path: Union[str, Path],
        signature: Union[Signature, str, Path],
        pin: HashPin
    ) -> tuple[bool, bool]:
        """
        Verify signature and check hash pin.
        
        Returns:
            Tuple of (signature_valid, pin_matches)
        """
        sig_valid = self.verify_binary(binary_path, signature)
        pin_matches = self.verify_hash(binary_path, pin)
        return sig_valid, pin_matches


# Convenience functions
def create_signer(
    keyless: bool = True,
    private_key: Optional[str] = None,
    public_key: Optional[str] = None
) -> MCPSigner:
    """Create MCPSigner with common defaults"""
    return MCPSigner(
        keyless=keyless,
        private_key_path=private_key,
        public_key_path=public_key
    )


def quick_sign(binary_path: str, keyless: bool = True) -> Signature:
    """Quick sign with default settings"""
    signer = MCPSigner(keyless=keyless)
    return signer.sign_binary(binary_path)


def quick_verify(binary_path: str, signature: Union[Signature, str], keyless: bool = True) -> bool:
    """Quick verify with default settings"""
    signer = MCPSigner(keyless=keyless)
    return signer.verify_binary(binary_path, signature)


def quick_pin(file_path: str) -> HashPin:
    """Quick hash pin with default settings"""
    signer = MCPSigner()
    return signer.pin_hash(file_path)


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("=== MCPSigner Test ===")
    
    # Test hash pinning (doesn't require cosign)
    signer = MCPSigner()
    
    # Create test file
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
        f.write("Hello, World! This is a test file for hashing.")
        test_file = f.name
    
    try:
        # Test pin_hash
        pin = signer.pin_hash(test_file)
        print(f"Hash pin: {pin.hash}")
        print(f"Algorithm: {pin.algorithm}")
        print(f"Size: {pin.file_size}")
        
        # Test verify_hash
        matches = signer.verify_hash(test_file, pin)
        print(f"Hash verification: {'PASS' if matches else 'FAIL'}")
        
        # Test manifest
        test_dir = tempfile.mkdtemp()
        test_file2 = os.path.join(test_dir, "test2.txt")
        with open(test_file2, "w") as f:
            f.write("Second test file")
        
        manifest = signer.create_manifest(test_dir)
        print(f"Manifest files: {list(manifest.files.keys())}")
        
        # Test rug-pull detection
        # Modify file
        with open(test_file2, "w") as f:
            f.write("Modified content")
        
        manifest2 = signer.create_manifest(test_dir)
        changes = signer.detect_rug_pull(manifest, manifest2)
        print(f"Rug-pull changes: {len(changes)}")
        for change in changes:
            print(f"  {change.type}: {change.path}")
        
        print("\nNote: Binary signing/verification requires cosign CLI")
        print("Install: https://docs.sigstore.dev/cosign/installation/")
        
    finally:
        # Cleanup
        os.unlink(test_file)
        import shutil
        if 'test_dir' in locals():
            shutil.rmtree(test_dir, ignore_errors=True)
    
    print("\n=== Tests Complete ===")