"""
AI-BOM (AI Bill of Materials) Generator
Supports SPDX and CycloneDX formats for AI model lineage, data provenance, and licenses.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional


class LicenseType(Enum):
    """Supported license types for AI components."""
    APACHE_2_0 = "Apache-2.0"
    MIT = "MIT"
    BSD_3_CLAUSE = "BSD-3-Clause"
    GPL_3_0 = "GPL-3.0-only"
    LGPL_3_0 = "LGPL-3.0-only"
    CC_BY_4_0 = "CC-BY-4.0"
    CC_BY_SA_4_0 = "CC-BY-SA-4.0"
    CUSTOM = "Custom"
    UNKNOWN = "Unknown"


class ComponentType(Enum):
    """AI component types in the BOM."""
    BASE_MODEL = "base_model"
    FINE_TUNED_MODEL = "fine_tuned_model"
    MERGED_MODEL = "merged_model"
    DATASET = "dataset"
    PREPROCESSING_CODE = "preprocessing_code"
    TRAINING_CODE = "training_code"
    EVALUATION_CODE = "evaluation_code"
    DEPENDENCY = "dependency"


@dataclass
class License:
    """License information for a component."""
    spdx_id: str
    name: str
    url: Optional[str] = None
    full_text: Optional[str] = None

    @classmethod
    def from_type(cls, license_type: LicenseType, custom_text: Optional[str] = None) -> License:
        """Create license from known type."""
        license_map = {
            LicenseType.APACHE_2_0: ("Apache-2.0", "Apache License 2.0", "https://spdx.org/licenses/Apache-2.0.html"),
            LicenseType.MIT: ("MIT", "MIT License", "https://spdx.org/licenses/MIT.html"),
            LicenseType.BSD_3_CLAUSE: ("BSD-3-Clause", "BSD 3-Clause License", "https://spdx.org/licenses/BSD-3-Clause.html"),
            LicenseType.GPL_3_0: ("GPL-3.0-only", "GNU GPL v3.0", "https://spdx.org/licenses/GPL-3.0-only.html"),
            LicenseType.LGPL_3_0: ("LGPL-3.0-only", "GNU LGPL v3.0", "https://spdx.org/licenses/LGPL-3.0-only.html"),
            LicenseType.CC_BY_4_0: ("CC-BY-4.0", "Creative Commons Attribution 4.0", "https://spdx.org/licenses/CC-BY-4.0.html"),
            LicenseType.CC_BY_SA_4_0: ("CC-BY-SA-4.0", "Creative Commons Attribution ShareAlike 4.0", "https://spdx.org/licenses/CC-BY-SA-4.0.html"),
        }
        spdx_id, name, url = license_map.get(license_type, ("Unknown", "Unknown", None))
        return cls(spdx_id=spdx_id, name=name, url=url, full_text=custom_text)


@dataclass
class ModelInfo:
    """Information about an AI model."""
    name: str
    version: str
    component_type: ComponentType
    description: str = ""
    architecture: Optional[str] = None
    parameter_count: Optional[int] = None
    training_framework: Optional[str] = None
    base_model: Optional[str] = None  # Reference to base model name
    license: Optional[License] = None
    repository: Optional[str] = None
    commit_hash: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class DataInfo:
    """Information about training/evaluation data."""
    name: str
    version: str
    description: str = ""
    source: Optional[str] = None
    license: Optional[License] = None
    size_bytes: Optional[int] = None
    record_count: Optional[int] = None
    preprocessing_steps: list[str] = field(default_factory=list)
    checksum: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Dependency:
    """External dependency information."""
    name: str
    version: str
    package_manager: str  # pip, conda, npm, etc.
    license: Optional[License] = None
    repository: Optional[str] = None
    vulnerabilities: list[str] = field(default_factory=list)


@dataclass
class AIComponent:
    """Unified AI component for BOM."""
    id: str
    name: str
    version: str
    component_type: ComponentType
    description: str = ""
    license: Optional[License] = None
    supplier: Optional[str] = None
    author: Optional[str] = None
    repository: Optional[str] = None
    commit_hash: Optional[str] = None
    dependencies: list[Dependency] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


class AIBOM:
    """
    AI Bill of Materials generator supporting SPDX and CycloneDX formats.
    
    Tracks model lineage (base → fine-tuned → merged), data provenance, and licenses.
    """
    
    def __init__(self, name: str, version: str, author: Optional[str] = None):
        self.name = name
        self.version = version
        self.author = author or "AI-Swarm"
        self.components: list[AIComponent] = []
        self.bom_id = f"urn:uuid:{uuid.uuid4()}"
        self.created_at = datetime.utcnow().isoformat() + "Z"
        self.metadata: dict = {}
    
    def add_model(self, model_info: ModelInfo) -> AIComponent:
        """Add a model component to the BOM."""
        component = AIComponent(
            id=f"urn:uuid:{uuid.uuid4()}",
            name=model_info.name,
            version=model_info.version,
            component_type=model_info.component_type,
            description=model_info.description,
            license=model_info.license,
            repository=model_info.repository,
            commit_hash=model_info.commit_hash,
            metadata={
                "architecture": model_info.architecture,
                "parameter_count": model_info.parameter_count,
                "training_framework": model_info.training_framework,
                "base_model": model_info.base_model,
                **model_info.metadata,
            }
        )
        self.components.append(component)
        return component
    
    def add_data(self, data_info: DataInfo) -> AIComponent:
        """Add a dataset component to the BOM."""
        component = AIComponent(
            id=f"urn:uuid:{uuid.uuid4()}",
            name=data_info.name,
            version=data_info.version,
            component_type=ComponentType.DATASET,
            description=data_info.description,
            license=data_info.license,
            metadata={
                "source": data_info.source,
                "size_bytes": data_info.size_bytes,
                "record_count": data_info.record_count,
                "preprocessing_steps": data_info.preprocessing_steps,
                "checksum": data_info.checksum,
                **data_info.metadata,
            }
        )
        self.components.append(component)
        return component
    
    def add_dependency(self, dep: Dependency) -> AIComponent:
        """Add an external dependency to the BOM."""
        component = AIComponent(
            id=f"urn:uuid:{uuid.uuid4()}",
            name=dep.name,
            version=dep.version,
            component_type=ComponentType.DEPENDENCY,
            license=dep.license,
            supplier=dep.repository,
            metadata={
                "package_manager": dep.package_manager,
                "vulnerabilities": dep.vulnerabilities,
            }
        )
        self.components.append(component)
        return component
    
    def add_component(self, component: AIComponent) -> None:
        """Add a pre-built component."""
        self.components.append(component)
    
    def generate_spdx(self) -> dict:
        """Generate SPDX 2.3 compatible JSON."""
        packages = []
        relationships = []
        
        for i, comp in enumerate(self.components):
            pkg = {
                "SPDXID": f"SPDXRef-Package-{i}",
                "name": comp.name,
                "versionInfo": comp.version,
                "downloadLocation": comp.repository or "NOASSERTION",
                "licenseConcluded": comp.license.spdx_id if comp.license else "NOASSERTION",
                "licenseDeclared": comp.license.spdx_id if comp.license else "NOASSERTION",
                "copyrightText": "NOASSERTION",
                "supplier": f"Organization: {comp.supplier}" if comp.supplier else "NOASSERTION",
                "originator": f"Person: {comp.author}" if comp.author else "NOASSERTION",
                "description": comp.description,
                "comment": f"AI Component Type: {comp.component_type.value}",
            }
            if comp.license and comp.license.full_text:
                pkg["licenseInfoFromFiles"] = [comp.license.spdx_id]
            packages.append(pkg)
            
            # Relationships for model lineage
            if comp.metadata.get("base_model"):
                base_idx = next(
                    (j for j, c in enumerate(self.components) 
                     if c.name == comp.metadata["base_model"] and c.component_type in 
                     [ComponentType.BASE_MODEL, ComponentType.FINE_TUNED_MODEL]),
                    None
                )
                if base_idx is not None:
                    relationships.append({
                        "spdxElementId": f"SPDXRef-Package-{i}",
                        "relationshipType": "GENERATED_FROM",
                        "relatedSpdxElement": f"SPDXRef-Package-{base_idx}",
                    })
        
        return {
            "spdxVersion": "SPDX-2.3",
            "dataLicense": "CC0-1.0",
            "SPDXID": "SPDXRef-DOCUMENT",
            "name": self.name,
            "documentNamespace": f"https://ai-swarm.org/bom/{self.bom_id}",
            "creationInfo": {
                "created": self.created_at,
                "creators": [f"Tool: AI-Swarm AIBOM Generator"],
                "licenseListVersion": "3.20",
            },
            "packages": packages,
            "relationships": relationships,
        }
    
    def generate_cyclonedx(self) -> dict:
        """Generate CycloneDX 1.5 compatible JSON."""
        components = []
        
        for comp in self.components:
            licenses = []
            if comp.license:
                licenses.append({
                    "license": {
                        "id": comp.license.spdx_id,
                        "name": comp.license.name,
                    }
                })
            
            properties = []
            for key, value in comp.metadata.items():
                if value is not None:
                    properties.append({"name": key, "value": str(value)})
            
            cyclonedx_comp = {
                "type": _map_component_type(comp.component_type),
                "bom-ref": comp.id,
                "name": comp.name,
                "version": comp.version,
                "description": comp.description,
                "licenses": licenses,
                "publisher": comp.supplier,
                "author": comp.author,
                "properties": properties,
            }
            
            if comp.repository:
                cyclonedx_comp["repository"] = {
                    "type": "git",
                    "url": comp.repository,
                    "commit": comp.commit_hash,
                }
            
            if comp.dependencies:
                cyclonedx_comp["components"] = [
                    {
                        "type": "library",
                        "bom-ref": f"urn:uuid:{uuid.uuid4()}",
                        "name": dep.name,
                        "version": dep.version,
                        "licenses": [{"license": {"id": dep.license.spdx_id}}] if dep.license else [],
                        "purl": f"pkg:{dep.package_manager}/{dep.name}@{dep.version}",
                    }
                    for dep in comp.dependencies
                ]
            
            components.append(cyclonedx_comp)
        
        return {
            "bomFormat": "CycloneDX",
            "specVersion": "1.5",
            "serialNumber": self.bom_id,
            "version": 1,
            "metadata": {
                "timestamp": self.created_at,
                "tools": [{
                    "vendor": "AI-Swarm",
                    "name": "AIBOM Generator",
                    "version": "1.0.0",
                }],
                "component": {
                    "type": "application",
                    "name": self.name,
                    "version": self.version,
                },
            },
            "components": components,
        }
    
    def generate(self, format: str = "both") -> dict:
        """
        Generate BOM in specified format.
        
        Args:
            format: "spdx", "cyclonedx", or "both"
            
        Returns:
            Dictionary with requested format(s)
        """
        result = {}
        if format in ("spdx", "both"):
            result["spdx"] = self.generate_spdx()
        if format in ("cyclonedx", "both"):
            result["cyclonedx"] = self.generate_cyclonedx()
        return result
    
    def to_json(self, format: str = "both", indent: int = 2) -> str:
        """Generate BOM as JSON string."""
        return json.dumps(self.generate(format), indent=indent)
    
    def save(self, path: Path, format: str = "both") -> None:
        """Save BOM to file(s)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format in ("spdx", "both"):
            spdx_path = path.with_suffix(".spdx.json")
            spdx_path.write_text(json.dumps(self.generate_spdx(), indent=2))
        
        if format in ("cyclonedx", "both"):
            cdx_path = path.with_suffix(".cyclonedx.json")
            cdx_path.write_text(json.dumps(self.generate_cyclonedx(), indent=2))
    
    @classmethod
    def validate(cls, bom: dict) -> tuple[bool, list[str]]:
        """
        Validate a BOM document.
        
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        # Check SPDX
        if "spdxVersion" in bom:
            if bom.get("spdxVersion") != "SPDX-2.3":
                errors.append("Invalid SPDX version")
            if "packages" not in bom:
                errors.append("Missing packages array")
            if "relationships" not in bom:
                errors.append("Missing relationships array")
        
        # Check CycloneDX
        if "bomFormat" in bom:
            if bom.get("bomFormat") != "CycloneDX":
                errors.append("Invalid CycloneDX format")
            if bom.get("specVersion") != "1.5":
                errors.append("Unsupported CycloneDX version")
            if "components" not in bom:
                errors.append("Missing components array")
        
        return len(errors) == 0, errors
    
    @classmethod
    def from_file(cls, path: Path) -> "AIBOM":
        """Load BOM from file."""
        data = json.loads(Path(path).read_text())
        # This is a simplified loader - in practice you'd parse both formats
        bom = cls(name=data.get("name", "Unknown"), version=data.get("version", "1.0.0"))
        return bom


def _map_component_type(comp_type: ComponentType) -> str:
    """Map internal component type to CycloneDX type."""
    mapping = {
        ComponentType.BASE_MODEL: "application",
        ComponentType.FINE_TUNED_MODEL: "application",
        ComponentType.MERGED_MODEL: "application",
        ComponentType.DATASET: "data",
        ComponentType.PREPROCESSING_CODE: "application",
        ComponentType.TRAINING_CODE: "application",
        ComponentType.EVALUATION_CODE: "application",
        ComponentType.DEPENDENCY: "library",
    }
    return mapping.get(comp_type, "application")


def generate(model_info: ModelInfo, data_info: Optional[DataInfo] = None, 
             dependencies: Optional[list[Dependency]] = None,
             format: str = "both") -> dict:
    """
    Convenience function to generate AI-BOM from model and data info.
    
    Args:
        model_info: Model information
        data_info: Optional dataset information
        dependencies: Optional list of dependencies
        format: Output format ("spdx", "cyclonedx", "both")
        
    Returns:
        BOM dictionary in requested format
    """
    bom = AIBOM(name=model_info.name, version=model_info.version)
    bom.add_model(model_info)
    
    if data_info:
        bom.add_data(data_info)
    
    if dependencies:
        for dep in dependencies:
            bom.add_dependency(dep)
    
    return bom.generate(format)


def validate(bom: dict) -> bool:
    """
    Convenience function to validate a BOM.
    
    Args:
        bom: BOM dictionary
        
    Returns:
        True if valid, False otherwise
    """
    is_valid, _ = AIBOM.validate(bom)
    return is_valid