"""
Phase 34 - P34-T1: MCP Tool Integrity
SRI hash (sha384) on tool manifest, verify pre/post exec, in-toto layout (link, verify)
Dependencies: cryptography, in-toto
"""
import hashlib
import json
import base64
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from datetime import datetime
import copy


@dataclass
class ToolManifest:
    """Tool manifest with metadata for integrity verification."""
    name: str
    version: str
    description: str
    entry_point: str
    parameters: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


@dataclass
class InTotoLink:
    """In-toto link metadata for supply chain verification."""
    name: str
    command: List[str]
    materials: Dict[str, str]  # path -> sha384 hash
    products: Dict[str, str]   # path -> sha384 hash
    byproducts: List[str] = field(default_factory=list)
    environment: Dict[str, str] = field(default_factory=dict)
    step_type: str = "run"


@dataclass
class InTotoLayout:
    """In-toto layout defining the expected supply chain steps."""
    _type: str = "layout"
    keys: Dict[str, Dict[str, str]] = field(default_factory=dict)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    inspect: List[Dict[str, Any]] = field(default_factory=list)
    expires: str = ""


class MCPToolIntegrity:
    """
    Tool integrity verification using SRI hash (sha384) and in-toto layout.
    
    Features:
    - Compute SRI hash (sha384) of tool manifest
    - Verify manifest integrity pre/post execution
    - Link in-toto layout for supply chain verification
    - Verify in-toto layout against actual execution
    """
    
    ALGORITHM = "sha384"
    SRI_PREFIX = f"{ALGORITHM}-"
    
    def __init__(self):
        self._known_hashes: Dict[str, str] = {}  # tool_name -> sri_hash
        self._layouts: Dict[str, InTotoLayout] = {}
        self._execution_log: List[Dict[str, Any]] = []
    
    def compute_hash(self, manifest: ToolManifest) -> str:
        """
        Compute SRI hash (sha384) of tool manifest.
        
        Args:
            manifest: ToolManifest object to hash
            
        Returns:
            SRI format hash string (e.g., "sha384-<base64>")
        """
        # Serialize manifest deterministically
        manifest_dict = {
            "name": manifest.name,
            "version": manifest.version,
            "description": manifest.description,
            "entry_point": manifest.entry_point,
            "parameters": manifest.parameters,
            "metadata": manifest.metadata,
        }
        # Sort keys for deterministic serialization
        manifest_json = json.dumps(manifest_dict, sort_keys=True, separators=(",", ":"))
        manifest_bytes = manifest_json.encode("utf-8")
        
        # Compute SHA384
        hash_bytes = hashlib.sha384(manifest_bytes).digest()
        
        # Base64 encode for SRI format
        b64_hash = base64.b64encode(hash_bytes).decode("ascii")
        
        sri_hash = f"{self.SRI_PREFIX}{b64_hash}"
        
        # Store for later verification
        self._known_hashes[manifest.name] = sri_hash
        
        return sri_hash
    
    def verify(self, manifest: ToolManifest, expected_hash: Optional[str] = None) -> bool:
        """
        Verify tool manifest against expected SRI hash.
        
        Args:
            manifest: ToolManifest to verify
            expected_hash: Expected SRI hash (optional, uses stored if not provided)
            
        Returns:
            True if verification passes, False otherwise
        """
        if expected_hash is None:
            expected_hash = self._known_hashes.get(manifest.name)
            if expected_hash is None:
                return False
        
        computed_hash = self.compute_hash(manifest)
        return self._constant_time_compare(computed_hash, expected_hash)
    
    def _constant_time_compare(self, a: str, b: str) -> bool:
        """Constant-time string comparison to prevent timing attacks."""
        if len(a) != len(b):
            return False
        result = 0
        for x, y in zip(a, b):
            result |= ord(x) ^ ord(y)
        return result == 0
    
    def link_layout(self, layout: InTotoLayout) -> InTotoLayout:
        """
        Link in-toto layout for supply chain verification.
        Registers the layout for later verification against actual execution.
        
        Args:
            layout: InTotoLayout to register
            
        Returns:
            The linked layout (with any normalization)
        """
        # Validate layout structure
        self._validate_layout(layout)
        
        # Store layout keyed by first step name or a generated ID
        layout_id = layout.steps[0]["name"] if layout.steps else "default"
        self._layouts[layout_id] = layout
        
        return layout
    
    def _validate_layout(self, layout: InTotoLayout) -> None:
        """Validate in-toto layout structure."""
        if layout._type != "layout":
            raise ValueError("Layout type must be 'layout'")
        
        if not layout.keys:
            raise ValueError("Layout must have at least one key")
        
        for step in layout.steps:
            if "name" not in step:
                raise ValueError("Each step must have a name")
            if "expected_command" not in step:
                raise ValueError(f"Step {step['name']} must have expected_command")
    
    def verify_layout(self, layout_id: str, actual_links: List[InTotoLink]) -> bool:
        """
        Verify actual execution links against registered in-toto layout.
        
        Args:
            layout_id: ID of the registered layout to verify against
            actual_links: List of actual InTotoLink objects from execution
            
        Returns:
            True if verification passes, False otherwise
        """
        layout = self._layouts.get(layout_id)
        if layout is None:
            return False
        
        if len(actual_links) != len(layout.steps):
            return False
        
        for i, (step, link) in enumerate(zip(layout.steps, actual_links)):
            # Verify step name matches
            if step["name"] != link.name:
                return False
            
            # Verify command matches (if specified in layout)
            expected_cmd = step.get("expected_command", [])
            if expected_cmd and link.command != expected_cmd:
                return False
            
            # Verify materials/products if specified
            if "expected_materials" in step:
                for path, expected_hash in step["expected_materials"].items():
                    if link.materials.get(path) != expected_hash:
                        return False
            
            if "expected_products" in step:
                for path, expected_hash in step["expected_products"].items():
                    if link.products.get(path) != expected_hash:
                        return False
        
        # Verify inspect steps if any
        for inspect in layout.inspect:
            # Find matching link
            matching_links = [l for l in actual_links if l.name == inspect["name"]]
            if not matching_links:
                return False
            link = matching_links[0]
            
            if "expected_materials" in inspect:
                for path, expected_hash in inspect["expected_materials"].items():
                    if link.materials.get(path) != expected_hash:
                        return False
            
            if "expected_products" in inspect:
                for path, expected_hash in inspect["expected_products"].items():
                    if link.products.get(path) != expected_hash:
                        return False
        
        return True
    
    def create_link(
        self,
        name: str,
        command: List[str],
        materials: Dict[str, str],
        products: Dict[str, str],
        byproducts: Optional[List[str]] = None,
        environment: Optional[Dict[str, str]] = None,
    ) -> InTotoLink:
        """
        Create an in-toto link from execution data.
        
        Args:
            name: Step name
            command: Command that was executed
            materials: Input files with their hashes
            products: Output files with their hashes
            byproducts: Optional byproducts (stdout, stderr, etc.)
            environment: Optional environment variables
            
        Returns:
            InTotoLink object
        """
        return InTotoLink(
            name=name,
            command=command,
            materials=materials,
            products=products,
            byproducts=byproducts or [],
            environment=environment or {},
        )
    
    def hash_file(self, filepath: str) -> str:
        """Compute sha384 hash of a file."""
        hasher = hashlib.sha384()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return base64.b64encode(hasher.digest()).decode("ascii")
    
    def record_execution(self, tool_name: str, link: InTotoLink, success: bool) -> None:
        """Record tool execution for audit trail."""
        self._execution_log.append({
            "tool_name": tool_name,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "link": {
                "name": link.name,
                "command": link.command,
                "materials": link.materials,
                "products": link.products,
                "byproducts": link.byproducts,
            },
            "success": success,
        })
    
    def get_execution_log(self) -> List[Dict[str, Any]]:
        """Get execution audit log."""
        return copy.deepcopy(self._execution_log)


# Convenience functions for direct use
def compute_sri_hash(manifest: ToolManifest) -> str:
    """Compute SRI hash for a tool manifest."""
    integrity = MCPToolIntegrity()
    return integrity.compute_hash(manifest)


def verify_sri_hash(manifest: ToolManifest, expected_hash: str) -> bool:
    """Verify SRI hash for a tool manifest."""
    integrity = MCPToolIntegrity()
    return integrity.verify(manifest, expected_hash)