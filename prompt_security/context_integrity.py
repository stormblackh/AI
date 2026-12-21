"""
P22-T8: Context Integrity Verification
Merkle tree hashing for context window chunks.
Root hash verification on each turn to detect tampering.
"""

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


@dataclass
class MerkleNode:
    """A node in the Merkle tree."""
    hash: str
    left: Optional['MerkleNode'] = None
    right: Optional['MerkleNode'] = None
    data: Optional[str] = None  # Leaf data
    index: Optional[int] = None  # Leaf index
    is_leaf: bool = False


@dataclass
class ContextChunk:
    """A chunk of context with its hash."""
    index: int
    content: str
    hash: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IntegrityProof:
    """Merkle proof for a specific chunk."""
    chunk_index: int
    chunk_hash: str
    root_hash: str
    siblings: List[Tuple[str, str]]  # (hash, position: 'left' or 'right')
    verified: bool = False


@dataclass
class IntegrityResult:
    """Result of integrity verification."""
    is_valid: bool
    root_hash: str
    expected_root_hash: Optional[str]
    verified_chunks: int
    total_chunks: int
    failed_chunks: List[int] = field(default_factory=list)
    proofs: List[IntegrityProof] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "root_hash": self.root_hash,
            "expected_root_hash": self.expected_root_hash,
            "verified_chunks": self.verified_chunks,
            "total_chunks": self.total_chunks,
            "failed_chunks": self.failed_chunks,
            "proofs": [
                {
                    "chunk_index": p.chunk_index,
                    "chunk_hash": p.chunk_hash,
                    "root_hash": p.root_hash,
                    "siblings": p.siblings,
                    "verified": p.verified,
                }
                for p in self.proofs
            ],
            "metadata": self.metadata,
        }


class MerkleTree:
    """Merkle tree for context integrity verification."""
    
    def __init__(self, hash_function: str = "sha256"):
        """
        Initialize Merkle tree.
        
        Args:
            hash_function: Hash algorithm to use (sha256, sha512, blake2b, etc.)
        """
        self.hash_function = hash_function
        self._hasher = hashlib.new(hash_function)
        self.root: Optional[MerkleNode] = None
        self.leaves: List[MerkleNode] = []
        self.chunks: List[ContextChunk] = []
    
    def _hash(self, data: Union[str, bytes]) -> str:
        """Compute hash of data."""
        if isinstance(data, str):
            data = data.encode('utf-8')
        return hashlib.new(self.hash_function, data).hexdigest()
    
    def _hash_pair(self, left_hash: str, right_hash: str) -> str:
        """Hash two child hashes to create parent hash."""
        return self._hash(left_hash + right_hash)
    
    def build(self, chunks: List[ContextChunk]) -> MerkleNode:
        """
        Build Merkle tree from context chunks.
        
        Args:
            chunks: List of ContextChunk objects
            
        Returns:
            Root MerkleNode
        """
        self.chunks = chunks
        
        if not chunks:
            self.root = None
            self.leaves = []
            return None
        
        # Create leaf nodes
        self.leaves = []
        for chunk in chunks:
            leaf = MerkleNode(
                hash=chunk.hash,
                data=chunk.content,
                index=chunk.index,
                is_leaf=True,
            )
            self.leaves.append(leaf)
        
        # Build tree bottom-up
        current_level = self.leaves
        while len(current_level) > 1:
            next_level = []
            for i in range(0, len(current_level), 2):
                left = current_level[i]
                right = current_level[i + 1] if i + 1 < len(current_level) else left
                
                parent_hash = self._hash_pair(left.hash, right.hash)
                parent = MerkleNode(
                    hash=parent_hash,
                    left=left,
                    right=right,
                )
                next_level.append(parent)
            current_level = next_level
        
        self.root = current_level[0]
        return self.root
    
    def get_root_hash(self) -> Optional[str]:
        """Get the root hash of the tree."""
        return self.root.hash if self.root else None
    
    def get_proof(self, chunk_index: int) -> Optional[IntegrityProof]:
        """
        Generate Merkle proof for a specific chunk.
        
        Args:
            chunk_index: Index of chunk to prove
            
        Returns:
            IntegrityProof or None if not found
        """
        if chunk_index < 0 or chunk_index >= len(self.leaves):
            return None
        
        if not self.root:
            return None
        
        leaf = self.leaves[chunk_index]
        siblings = []
        current = leaf
        
        # Traverse up to root, collecting siblings
        def collect_siblings(node: MerkleNode, target: MerkleNode, path: List[Tuple[str, str]]) -> bool:
            if node.is_leaf:
                return node == target
            
            if node.left and collect_siblings(node.left, target, path):
                path.append((node.right.hash, 'right'))
                return True
            if node.right and collect_siblings(node.right, target, path):
                path.append((node.left.hash, 'left'))
                return True
            return False
        
        collect_siblings(self.root, leaf, siblings)
        siblings.reverse()  # Root to leaf order
        
        return IntegrityProof(
            chunk_index=chunk_index,
            chunk_hash=leaf.hash,
            root_hash=self.root.hash,
            siblings=siblings,
            verified=False,
        )
    
    def verify_proof(self, proof: IntegrityProof) -> bool:
        """
        Verify a Merkle proof.
        
        Args:
            proof: IntegrityProof to verify
            
        Returns:
            True if proof is valid
        """
        current_hash = proof.chunk_hash
        
        for sibling_hash, position in proof.siblings:
            if position == 'left':
                current_hash = self._hash_pair(sibling_hash, current_hash)
            else:
                current_hash = self._hash_pair(current_hash, sibling_hash)
        
        proof.verified = (current_hash == proof.root_hash)
        return proof.verified
    
    def verify_all(self) -> IntegrityResult:
        """Verify all chunks in the tree."""
        if not self.root or not self.leaves:
            return IntegrityResult(
                is_valid=True,
                root_hash="",
                expected_root_hash=None,
                verified_chunks=0,
                total_chunks=0,
            )
        
        verified = 0
        failed = []
        proofs = []
        
        for i, leaf in enumerate(self.leaves):
            proof = self.get_proof(i)
            if proof and self.verify_proof(proof):
                verified += 1
            else:
                failed.append(i)
            if proof:
                proofs.append(proof)
        
        return IntegrityResult(
            is_valid=len(failed) == 0,
            root_hash=self.root.hash,
            expected_root_hash=self.root.hash,
            verified_chunks=verified,
            total_chunks=len(self.leaves),
            failed_chunks=failed,
            proofs=proofs,
        )


class ContextIntegrity:
    """
    Context integrity verification using Merkle trees.
    
    Features:
    - Chunk context window into fixed-size segments
    - Build Merkle tree for tamper detection
    - Verify integrity on each turn
    - Incremental updates for streaming context
    - Proof generation for individual chunks
    - Integration with conversation history
    
    Usage:
        integrity = ContextIntegrity(chunk_size=1000)
        
        # Hash context
        root_hash = integrity.hash_context(context)
        
        # Later, verify
        result = integrity.verify_context(context, root_hash)
    """
    
    def __init__(
        self,
        chunk_size: int = 1024,
        overlap: int = 0,
        hash_function: str = "sha256",
        include_metadata: bool = True,
    ):
        """
        Initialize context integrity verifier.
        
        Args:
            chunk_size: Size of each context chunk (characters)
            overlap: Overlap between chunks (characters)
            hash_function: Hash algorithm
            include_metadata: Include chunk metadata in hash
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.hash_function = hash_function
        self.include_metadata = include_metadata
        self.tree = MerkleTree(hash_function)
        self._context_history: List[Dict[str, Any]] = []
    
    def _chunk_context(self, context: str) -> List[ContextChunk]:
        """Split context into overlapping chunks."""
        chunks = []
        step = self.chunk_size - self.overlap
        
        for i in range(0, len(context), step):
            chunk_content = context[i:i + self.chunk_size]
            if not chunk_content:
                continue
            
            # Create chunk with metadata
            chunk_index = len(chunks)
            metadata = {
                "start": i,
                "end": i + len(chunk_content),
                "length": len(chunk_content),
            }
            
            # Hash content (+ metadata if enabled)
            hash_input = chunk_content
            if self.include_metadata:
                hash_input = json.dumps({"content": chunk_content, "meta": metadata}, sort_keys=True)
            
            chunk_hash = hashlib.new(self.hash_function, hash_input.encode('utf-8')).hexdigest()
            
            chunks.append(ContextChunk(
                index=chunk_index,
                content=chunk_content,
                hash=chunk_hash,
                metadata=metadata,
            ))
        
        return chunks
    
    def hash_context(self, context: str) -> str:
        """
        Hash context and build Merkle tree.
        
        Args:
            context: Full context text
            
        Returns:
            Root hash of Merkle tree
        """
        chunks = self._chunk_context(context)
        self.tree.build(chunks)
        
        # Store in history
        self._context_history.append({
            "timestamp": time.time(),
            "root_hash": self.tree.get_root_hash(),
            "chunk_count": len(chunks),
            "context_length": len(context),
        })
        
        return self.tree.get_root_hash() or ""
    
    def verify_context(self, context: str, expected_root_hash: str) -> IntegrityResult:
        """
        Verify context integrity against expected root hash.
        
        Args:
            context: Current context text
            expected_root_hash: Expected root hash from previous turn
            
        Returns:
            IntegrityResult with verification details
        """
        # Hash current context
        current_root = self.hash_context(context)
        
        # Compare root hashes
        root_matches = (current_root == expected_root_hash)
        
        # Verify all chunks
        result = self.tree.verify_all()
        result.expected_root_hash = expected_root_hash
        result.root_hash = current_root
        result.is_valid = root_matches and result.is_valid
        
        # Add metadata
        result.metadata = {
            "root_matches": root_matches,
            "context_length": len(context),
            "chunk_count": len(self.tree.chunks),
            "history_length": len(self._context_history),
        }
        
        return result
    
    def get_chunk_proof(self, chunk_index: int) -> Optional[IntegrityProof]:
        """Get Merkle proof for a specific chunk."""
        return self.tree.get_proof(chunk_index)
    
    def verify_chunk(self, chunk_index: int, expected_root_hash: str) -> bool:
        """Verify a specific chunk against expected root."""
        proof = self.tree.get_proof(chunk_index)
        if not proof:
            return False
        proof.root_hash = expected_root_hash
        return self.tree.verify_proof(proof)
    
    def get_context_chunks(self) -> List[ContextChunk]:
        """Get current context chunks."""
        return self.tree.chunks
    
    def get_history(self) -> List[Dict[str, Any]]:
        """Get context history."""
        return self._context_history.copy()
    
    def clear_history(self):
        """Clear context history."""
        self._context_history.clear()
    
    def incremental_update(
        self,
        previous_context: str,
        new_content: str,
        expected_root_hash: str,
    ) -> IntegrityResult:
        """
        Incrementally verify context with new content appended.
        
        Args:
            previous_context: Context from previous turn
            new_content: New content appended
            expected_root_hash: Root hash from previous turn
            
        Returns:
            IntegrityResult
        """
        # Verify previous context hasn't changed
        prev_result = self.verify_context(previous_context, expected_root_hash)
        
        if not prev_result.is_valid:
            return IntegrityResult(
                is_valid=False,
                root_hash="",
                expected_root_hash=expected_root_hash,
                verified_chunks=0,
                total_chunks=0,
                failed_chunks=list(range(len(self.tree.chunks))),
                metadata={"error": "Previous context modified"},
            )
        
        # Hash full new context
        full_context = previous_context + new_content
        return self.verify_context(full_context, expected_root_hash)


class StreamingContextIntegrity:
    """
    Streaming context integrity for real-time verification.
    Maintains sliding window of context with Merkle tree.
    """
    
    def __init__(
        self,
        window_size: int = 8192,
        chunk_size: int = 1024,
        hash_function: str = "sha256",
    ):
        """
        Initialize streaming context integrity.
        
        Args:
            window_size: Maximum context window size
            chunk_size: Chunk size for Merkle tree
            hash_function: Hash algorithm
        """
        self.window_size = window_size
        self.integrity = ContextIntegrity(
            chunk_size=chunk_size,
            hash_function=hash_function,
        )
        self._buffer = ""
        self._root_hashes: List[str] = []
    
    def append(self, content: str) -> str:
        """
        Append content to context window.
        
        Args:
            content: New content to append
            
        Returns:
            New root hash
        """
        self._buffer += content
        
        # Trim to window size
        if len(self._buffer) > self.window_size:
            self._buffer = self._buffer[-self.window_size:]
        
        # Hash and store root
        root_hash = self.integrity.hash_context(self._buffer)
        self._root_hashes.append(root_hash)
        
        return root_hash
    
    def verify_current(self, expected_root_hash: Optional[str] = None) -> IntegrityResult:
        """
        Verify current context buffer.
        
        Args:
            expected_root_hash: Expected root (uses last if not provided)
            
        Returns:
            IntegrityResult
        """
        if expected_root_hash is None:
            if not self._root_hashes:
                return IntegrityResult(
                    is_valid=True,
                    root_hash="",
                    expected_root_hash=None,
                    verified_chunks=0,
                    total_chunks=0,
                )
            expected_root_hash = self._root_hashes[-2] if len(self._root_hashes) > 1 else self._root_hashes[-1]
        
        return self.integrity.verify_context(self._buffer, expected_root_hash)
    
    def get_buffer(self) -> str:
        """Get current context buffer."""
        return self._buffer
    
    def get_root_hashes(self) -> List[str]:
        """Get all root hashes in history."""
        return self._root_hashes.copy()
    
    def clear(self):
        """Clear buffer and history."""
        self._buffer = ""
        self._root_hashes.clear()
        self.integrity.clear_history()


# Convenience functions
def quick_hash_context(context: str, chunk_size: int = 1024) -> str:
    """Quick hash context with default settings."""
    integrity = ContextIntegrity(chunk_size=chunk_size)
    return integrity.hash_context(context)


def quick_verify_context(
    context: str,
    expected_root_hash: str,
    chunk_size: int = 1024,
) -> IntegrityResult:
    """Quick verify context."""
    integrity = ContextIntegrity(chunk_size=chunk_size)
    return integrity.verify_context(context, expected_root_hash)


def create_integrity_proof(
    context: str,
    chunk_index: int,
    chunk_size: int = 1024,
) -> Tuple[str, Optional[IntegrityProof]]:
    """Create integrity proof for a specific chunk."""
    integrity = ContextIntegrity(chunk_size=chunk_size)
    root_hash = integrity.hash_context(context)
    proof = integrity.get_chunk_proof(chunk_index)
    return root_hash, proof


def verify_integrity_proof(
    proof: IntegrityProof,
    hash_function: str = "sha256",
) -> bool:
    """Verify an integrity proof independently."""
    tree = MerkleTree(hash_function)
    return tree.verify_proof(proof)