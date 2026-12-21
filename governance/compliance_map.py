"""
Compliance Map - Maps controls to OWASP Top 10 LLM, NIST AI RMF, ISO 42001.
Provides control mapping, evidence collection, and report generation.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional


class ComplianceStandard(Enum):
    """Supported compliance standards."""
    OWASP_TOP_10_LLM = "owasp_top_10_llm"
    NIST_AI_RMF = "nist_ai_rmf"
    ISO_42001 = "iso_42001"


class ControlStatus(Enum):
    """Control implementation status."""
    NOT_APPLICABLE = "not_applicable"
    NOT_IMPLEMENTED = "not_implemented"
    PARTIALLY_IMPLEMENTED = "partially_implemented"
    IMPLEMENTED = "implemented"
    VERIFIED = "verified"


class EvidenceType(Enum):
    """Types of evidence."""
    DOCUMENT = "document"
    CODE = "code"
    TEST_RESULT = "test_result"
    SCAN_REPORT = "scan_report"
    CONFIG = "config"
    LOG = "log"
    METRIC = "metric"
    ATTESTATION = "attestation"


@dataclass
class Control:
    """Compliance control."""
    id: str
    standard: ComplianceStandard
    title: str
    description: str
    category: str
    requirements: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    related_controls: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class Evidence:
    """Evidence for a control."""
    id: str
    control_id: str
    evidence_type: EvidenceType
    title: str
    description: str
    source: str  # file path, URL, tool name, etc.
    collected_at: str
    collected_by: str
    content: Optional[str] = None  # For inline content
    metadata: dict = field(default_factory=dict)
    verified: bool = False
    verified_at: Optional[str] = None
    verified_by: Optional[str] = None


@dataclass
class ControlAssessment:
    """Assessment of a control."""
    control_id: str
    status: ControlStatus
    evidence_ids: list[str] = field(default_factory=list)
    notes: str = ""
    assessed_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    assessed_by: str = "ComplianceMap"
    gaps: list[str] = field(default_factory=list)
    remediation: list[str] = field(default_factory=list)


@dataclass
class ComplianceReport:
    """Compliance assessment report."""
    report_id: str
    standard: ComplianceStandard
    generated_at: str
    generated_by: str
    scope: str
    controls_total: int
    controls_implemented: int
    controls_partial: int
    controls_not_implemented: int
    controls_not_applicable: int
    overall_score: float  # 0-100
    assessments: list[ControlAssessment] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


# OWASP Top 10 LLM Controls
OWASP_TOP_10_LLM_CONTROLS = {
    "LLM01": Control(
        id="LLM01",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Prompt Injection",
        description="Prevent prompt injection attacks that manipulate model behavior",
        category="Input Validation",
        requirements=[
            "Implement input validation and sanitization",
            "Use system prompts with clear boundaries",
            "Implement prompt injection detection",
            "Monitor for anomalous prompt patterns",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
            "https://github.com/owasp/www-project-top-10-for-large-language-model-applications",
        ],
    ),
    "LLM02": Control(
        id="LLM02",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Insecure Output Handling",
        description="Validate and sanitize model outputs before use",
        category="Output Validation",
        requirements=[
            "Implement output validation and sanitization",
            "Use allowlists for expected output formats",
            "Escape/encode outputs for target context",
            "Monitor for unexpected output patterns",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        ],
    ),
    "LLM03": Control(
        id="LLM03",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Training Data Poisoning",
        description="Protect training data integrity and detect poisoning",
        category="Data Integrity",
        requirements=[
            "Implement data provenance tracking",
            "Validate training data sources",
            "Monitor for data anomalies",
            "Implement data versioning and rollback",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        ],
    ),
    "LLM04": Control(
        id="LLM04",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Model Denial of Service",
        description="Prevent resource exhaustion via model interactions",
        category="Availability",
        requirements=[
            "Implement rate limiting",
            "Set token limits per request",
            "Monitor resource consumption",
            "Implement circuit breakers",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        ],
    ),
    "LLM05": Control(
        id="LLM05",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Supply Chain Vulnerabilities",
        description="Secure the AI/ML supply chain",
        category="Supply Chain",
        requirements=[
            "Scan dependencies for vulnerabilities",
            "Verify model provenance",
            "Implement SBOM generation",
            "Monitor for supply chain attacks",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        ],
    ),
    "LLM06": Control(
        id="LLM06",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Sensitive Information Disclosure",
        description="Prevent leakage of sensitive data through model outputs",
        category="Data Protection",
        requirements=[
            "Implement data loss prevention (DLP)",
            "Sanitize training data",
            "Filter model outputs for PII/secrets",
            "Monitor for data leakage",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        ],
    ),
    "LLM07": Control(
        id="LLM07",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Insecure Plugin Design",
        description="Secure plugin/extension interfaces",
        category="Plugin Security",
        requirements=[
            "Validate plugin inputs/outputs",
            "Implement plugin sandboxing",
            "Use least privilege for plugins",
            "Audit plugin code",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        ],
    ),
    "LLM08": Control(
        id="LLM08",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Excessive Agency",
        description="Limit autonomous actions by LLM systems",
        category="Autonomy Control",
        requirements=[
            "Implement human-in-the-loop for critical actions",
            "Define clear action boundaries",
            "Log all autonomous actions",
            "Implement approval workflows",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        ],
    ),
    "LLM09": Control(
        id="LLM09",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Overreliance",
        description="Prevent overreliance on LLM outputs without verification",
        category="Human Oversight",
        requirements=[
            "Implement output verification workflows",
            "Provide confidence scores",
            "Require human review for high-risk outputs",
            "Document model limitations",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        ],
    ),
    "LLM10": Control(
        id="LLM10",
        standard=ComplianceStandard.OWASP_TOP_10_LLM,
        title="Model Theft",
        description="Protect model intellectual property",
        category="IP Protection",
        requirements=[
            "Implement model access controls",
            "Monitor for extraction attempts",
            "Use model watermarking",
            "Implement rate limiting on API",
        ],
        references=[
            "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        ],
    ),
}

# NIST AI RMF Controls (simplified mapping)
NIST_AI_RMF_CONTROLS = {
    "GOVERN-1": Control(
        id="GOVERN-1",
        standard=ComplianceStandard.NIST_AI_RMF,
        title="AI Governance Policies",
        description="Establish and maintain AI governance policies",
        category="Govern",
        requirements=[
            "Define AI risk management policies",
            "Assign roles and responsibilities",
            "Establish oversight mechanisms",
            "Document governance framework",
        ],
        references=["https://airc.nist.gov/AI_RMF_Knowledge_Base/"],
    ),
    "GOVERN-2": Control(
        id="GOVERN-2",
        standard=ComplianceStandard.NIST_AI_RMF,
        title="AI Accountability",
        description="Establish accountability for AI systems",
        category="Govern",
        requirements=[
            "Define accountability structures",
            "Implement audit trails",
            "Establish escalation procedures",
            "Document decision-making processes",
        ],
        references=["https://airc.nist.gov/AI_RMF_Knowledge_Base/"],
    ),
    "MAP-1": Control(
        id="MAP-1",
        standard=ComplianceStandard.NIST_AI_RMF,
        title="Context Establishment",
        description="Establish and understand AI system context",
        category="Map",
        requirements=[
            "Define intended use cases",
            "Identify stakeholders",
            "Assess deployment environment",
            "Document system boundaries",
        ],
        references=["https://airc.nist.gov/AI_RMF_Knowledge_Base/"],
    ),
    "MAP-2": Control(
        id="MAP-2",
        standard=ComplianceStandard.NIST_AI_RMF,
        title="Risk Identification",
        description="Identify risks associated with AI system",
        category="Map",
        requirements=[
            "Conduct risk assessments",
            "Identify potential harms",
            "Map risk scenarios",
            "Prioritize risks",
        ],
        references=["https://airc.nist.gov/AI_RMF_Knowledge_Base/"],
    ),
    "MEASURE-1": Control(
        id="MEASURE-1",
        standard=ComplianceStandard.NIST_AI_RMF,
        title="Risk Measurement",
        description="Measure and monitor AI risks",
        category="Measure",
        requirements=[
            "Define metrics and thresholds",
            "Implement continuous monitoring",
            "Conduct regular assessments",
            "Document measurement results",
        ],
        references=["https://airc.nist.gov/AI_RMF_Knowledge_Base/"],
    ),
    "MEASURE-2": Control(
        id="MEASURE-2",
        standard=ComplianceStandard.NIST_AI_RMF,
        title="Model Evaluation",
        description="Evaluate model performance and behavior",
        category="Measure",
        requirements=[
            "Define evaluation criteria",
            "Test for bias and fairness",
            "Evaluate robustness",
            "Document evaluation results",
        ],
        references=["https://airc.nist.gov/AI_RMF_Knowledge_Base/"],
    ),
    "MANAGE-1": Control(
        id="MANAGE-1",
        standard=ComplianceStandard.NIST_AI_RMF,
        title="Risk Treatment",
        description="Implement risk mitigation strategies",
        category="Manage",
        requirements=[
            "Develop mitigation plans",
            "Implement controls",
            "Monitor control effectiveness",
            "Update mitigations as needed",
        ],
        references=["https://airc.nist.gov/AI_RMF_Knowledge_Base/"],
    ),
    "MANAGE-2": Control(
        id="MANAGE-2",
        standard=ComplianceStandard.NIST_AI_RMF,
        title="Incident Response",
        description="Establish AI incident response procedures",
        category="Manage",
        requirements=[
            "Define incident types",
            "Establish response procedures",
            "Test response plans",
            "Document lessons learned",
        ],
        references=["https://airc.nist.gov/AI_RMF_Knowledge_Base/"],
    ),
}

# ISO 42001 Controls (simplified mapping)
ISO_42001_CONTROLS = {
    "4.1": Control(
        id="4.1",
        standard=ComplianceStandard.ISO_42001,
        title="Understanding the Organization and Context",
        description="Determine external and internal issues relevant to AI management system",
        category="Context",
        requirements=[
            "Identify organizational context",
            "Determine interested parties",
            "Define AI management system scope",
        ],
        references=["https://www.iso.org/standard/81230.html"],
    ),
    "4.2": Control(
        id="4.2",
        standard=ComplianceStandard.ISO_42001,
        title="Understanding Interested Parties",
        description="Determine relevant interested parties and their requirements",
        category="Context",
        requirements=[
            "Identify interested parties",
            "Determine requirements",
            "Monitor and review requirements",
        ],
        references=["https://www.iso.org/standard/81230.html"],
    ),
    "5.1": Control(
        id="5.1",
        standard=ComplianceStandard.ISO_42001,
        title="Leadership and Commitment",
        description="Top management demonstrates leadership for AI management system",
        category="Leadership",
        requirements=[
            "Establish AI policy",
            "Assign roles and responsibilities",
            "Promote AI management system",
        ],
        references=["https://www.iso.org/standard/81230.html"],
    ),
    "6.1": Control(
        id="6.1",
        standard=ComplianceStandard.ISO_42001,
        title="Actions to Address Risks and Opportunities",
        description="Plan actions to address AI risks and opportunities",
        category="Planning",
        requirements=[
            "Conduct AI risk assessment",
            "Determine risk treatment",
            "Plan risk mitigation actions",
        ],
        references=["https://www.iso.org/standard/81230.html"],
    ),
    "7.1": Control(
        id="7.1",
        standard=ComplianceStandard.ISO_42001,
        title="Resources",
        description="Provide resources for AI management system",
        category="Support",
        requirements=[
            "Determine resource needs",
            "Ensure competence",
            "Provide awareness training",
        ],
        references=["https://www.iso.org/standard/81230.html"],
    ),
    "8.1": Control(
        id="8.1",
        standard=ComplianceStandard.ISO_42001,
        title="Operational Planning and Control",
        description="Plan and control AI system lifecycle processes",
        category="Operation",
        requirements=[
            "Define lifecycle processes",
            "Implement change control",
            "Manage suppliers",
        ],
        references=["https://www.iso.org/standard/81230.html"],
    ),
    "9.1": Control(
        id="9.1",
        standard=ComplianceStandard.ISO_42001,
        title="Monitoring, Measurement, Analysis and Evaluation",
        description="Monitor and evaluate AI management system performance",
        category="Performance Evaluation",
        requirements=[
            "Define monitoring metrics",
            "Conduct internal audits",
            "Perform management reviews",
        ],
        references=["https://www.iso.org/standard/81230.html"],
    ),
    "10.1": Control(
        id="10.1",
        standard=ComplianceStandard.ISO_42001,
        title="Continual Improvement",
        description="Continually improve AI management system",
        category="Improvement",
        requirements=[
            "Identify improvement opportunities",
            "Implement corrective actions",
            "Review effectiveness",
        ],
        references=["https://www.iso.org/standard/81230.html"],
    ),
}

ALL_CONTROLS = {
    ComplianceStandard.OWASP_TOP_10_LLM: OWASP_TOP_10_LLM_CONTROLS,
    ComplianceStandard.NIST_AI_RMF: NIST_AI_RMF_CONTROLS,
    ComplianceStandard.ISO_42001: ISO_42001_CONTROLS,
}


class ComplianceMap:
    """
    Compliance mapping for OWASP Top 10 LLM, NIST AI RMF, ISO 42001.
    
    Provides:
    - Control mapping per standard
    - Evidence collection and management
    - Assessment and gap analysis
    - Report generation
    """

    def __init__(self, organization: str = "AI-Swarm"):
        self.organization = organization
        self._evidence: dict[str, Evidence] = {}
        self._assessments: dict[str, ControlAssessment] = {}
        self._custom_controls: dict[str, Control] = {}

    def map_controls(self, standard: ComplianceStandard) -> list[Control]:
        """
        Get all controls for a standard.
        
        Args:
            standard: Compliance standard
            
        Returns:
            List of controls
        """
        controls = list(ALL_CONTROLS.get(standard, {}).values())
        controls.extend(self._custom_controls.values())
        return controls

    def get_control(self, standard: ComplianceStandard, control_id: str) -> Optional[Control]:
        """Get a specific control."""
        standard_controls = ALL_CONTROLS.get(standard, {})
        if control_id in standard_controls:
            return standard_controls[control_id]
        return self._custom_controls.get(control_id)

    def add_custom_control(self, control: Control) -> None:
        """Add a custom control."""
        self._custom_controls[control.id] = control

    def collect_evidence(
        self,
        control_id: str,
        evidence_type: EvidenceType,
        title: str,
        description: str,
        source: str,
        collected_by: str = "ComplianceMap",
        content: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> Evidence:
        """
        Collect evidence for a control.
        
        Args:
            control_id: Control ID
            evidence_type: Type of evidence
            title: Evidence title
            description: Evidence description
            source: Source (file path, URL, tool, etc.)
            collected_by: Who collected it
            content: Optional inline content
            metadata: Additional metadata
            
        Returns:
            Created Evidence object
        """
        evidence = Evidence(
            id=f"ev-{uuid.uuid4().hex[:8]}",
            control_id=control_id,
            evidence_type=evidence_type,
            title=title,
            description=description,
            source=source,
            collected_at=datetime.utcnow().isoformat() + "Z",
            collected_by=collected_by,
            content=content,
            metadata=metadata or {},
        )
        self._evidence[evidence.id] = evidence
        return evidence

    def get_evidence(self, control_id: str) -> list[Evidence]:
        """Get all evidence for a control."""
        return [e for e in self._evidence.values() if e.control_id == control_id]

    def verify_evidence(self, evidence_id: str, verified_by: str) -> bool:
        """Mark evidence as verified."""
        if evidence_id in self._evidence:
            self._evidence[evidence_id].verified = True
            self._evidence[evidence_id].verified_at = datetime.utcnow().isoformat() + "Z"
            self._evidence[evidence_id].verified_by = verified_by
            return True
        return False

    def assess_control(
        self,
        control_id: str,
        status: ControlStatus,
        evidence_ids: Optional[list[str]] = None,
        notes: str = "",
        gaps: Optional[list[str]] = None,
        remediation: Optional[list[str]] = None,
        assessed_by: str = "ComplianceMap",
    ) -> ControlAssessment:
        """
        Assess a control.
        
        Args:
            control_id: Control ID
            status: Implementation status
            evidence_ids: Supporting evidence IDs
            notes: Assessment notes
            gaps: Identified gaps
            remediation: Remediation actions
            assessed_by: Assessor
            
        Returns:
            ControlAssessment
        """
        assessment = ControlAssessment(
            control_id=control_id,
            status=status,
            evidence_ids=evidence_ids or [],
            notes=notes,
            assessed_by=assessed_by,
            gaps=gaps or [],
            remediation=remediation or [],
        )
        self._assessments[control_id] = assessment
        return assessment

    def get_assessment(self, control_id: str) -> Optional[ControlAssessment]:
        """Get control assessment."""
        return self._assessments.get(control_id)

    def generate_report(
        self,
        standard: ComplianceStandard,
        scope: str = "Full",
        generated_by: str = "ComplianceMap",
    ) -> ComplianceReport:
        """
        Generate compliance report for a standard.
        
        Args:
            standard: Compliance standard
            scope: Assessment scope
            generated_by: Report generator
            
        Returns:
            ComplianceReport
        """
        controls = self.map_controls(standard)
        assessments = []
        evidence_list = []
        
        implemented = 0
        partial = 0
        not_implemented = 0
        not_applicable = 0
        
        for control in controls:
            assessment = self._assessments.get(control.id)
            if assessment:
                assessments.append(assessment)
                evidence_list.extend([self._evidence[eid] for eid in assessment.evidence_ids if eid in self._evidence])
                
                if assessment.status == ControlStatus.IMPLEMENTED:
                    implemented += 1
                elif assessment.status == ControlStatus.PARTIALLY_IMPLEMENTED:
                    partial += 1
                elif assessment.status == ControlStatus.NOT_IMPLEMENTED:
                    not_implemented += 1
                elif assessment.status == ControlStatus.NOT_APPLICABLE:
                    not_applicable += 1
            else:
                # Not assessed = not implemented
                not_implemented += 1
                assessments.append(ControlAssessment(
                    control_id=control.id,
                    status=ControlStatus.NOT_IMPLEMENTED,
                    notes="Not assessed",
                ))
        
        total = len(controls)
        # Score: implemented=100, partial=50, not_applicable=100 (excluded from denominator)
        scored_controls = total - not_applicable
        if scored_controls > 0:
            score = ((implemented * 100) + (partial * 50)) / scored_controls
        else:
            score = 100.0
        
        return ComplianceReport(
            report_id=f"rpt-{uuid.uuid4().hex[:8]}",
            standard=standard,
            generated_at=datetime.utcnow().isoformat() + "Z",
            generated_by=generated_by,
            scope=scope,
            controls_total=total,
            controls_implemented=implemented,
            controls_partial=partial,
            controls_not_implemented=not_implemented,
            controls_not_applicable=not_applicable,
            overall_score=round(score, 1),
            assessments=assessments,
            evidence=evidence_list,
            metadata={"organization": self.organization},
        )

    def export_report(self, report: ComplianceReport, path: Path, format: str = "json") -> None:
        """Export report to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "json":
            path.write_text(json.dumps(asdict(report), indent=2, default=str))
        elif format == "markdown":
            path.write_text(self._report_to_markdown(report))
        else:
            raise ValueError(f"Unknown format: {format}")

    def _report_to_markdown(self, report: ComplianceReport) -> str:
        """Convert report to markdown."""
        lines = [
            f"# Compliance Report: {report.standard.value.upper()}",
            f"",
            f"**Report ID:** {report.report_id}",
            f"**Generated:** {report.generated_at}",
            f"**Generated by:** {report.generated_by}",
            f"**Scope:** {report.scope}",
            f"**Organization:** {report.metadata.get('organization', 'Unknown')}",
            f"",
            f"## Summary",
            f"",
            f"| Metric | Count |",
            f"|--------|-------|",
            f"| Total Controls | {report.controls_total} |",
            f"| Implemented | {report.controls_implemented} |",
            f"| Partially Implemented | {report.controls_partial} |",
            f"| Not Implemented | {report.controls_not_implemented} |",
            f"| Not Applicable | {report.controls_not_applicable} |",
            f"| **Overall Score** | **{report.overall_score}%** |",
            f"",
            f"## Control Assessments",
            f"",
        ]
        
        for assessment in report.assessments:
            control = self.get_control(report.standard, assessment.control_id)
            title = control.title if control else assessment.control_id
            lines.extend([
                f"### {assessment.control_id}: {title}",
                f"",
                f"**Status:** {assessment.status.value}",
                f"**Assessed:** {assessment.assessed_at} by {assessment.assessed_by}",
                f"**Notes:** {assessment.notes or 'None'}",
                f"",
            ])
            
            if assessment.gaps:
                lines.append("**Gaps:**")
                for gap in assessment.gaps:
                    lines.append(f"- {gap}")
                lines.append("")
            
            if assessment.remediation:
                lines.append("**Remediation:**")
                for rem in assessment.remediation:
                    lines.append(f"- {rem}")
                lines.append("")
            
            if assessment.evidence_ids:
                lines.append("**Evidence:**")
                for eid in assessment.evidence_ids:
                    ev = self._evidence.get(eid)
                    if ev:
                        lines.append(f"- {ev.title} ({ev.evidence_type.value}) - {ev.source}")
                lines.append("")
        
        return "\n".join(lines)

    def get_gap_analysis(self, standard: ComplianceStandard) -> dict[str, Any]:
        """Get gap analysis for a standard."""
        controls = self.map_controls(standard)
        gaps = {}
        
        for control in controls:
            assessment = self._assessments.get(control.id)
            if assessment and assessment.status != ControlStatus.IMPLEMENTED:
                gaps[control.id] = {
                    "title": control.title,
                    "current_status": assessment.status.value if assessment else "not_assessed",
                    "gaps": assessment.gaps if assessment else ["Not assessed"],
                    "remediation": assessment.remediation if assessment else [],
                    "requirements": control.requirements,
                }
        
        return {
            "standard": standard.value,
            "total_controls": len(controls),
            "gaps_found": len(gaps),
            "gaps": gaps,
        }


def create_compliance_map(organization: str = "AI-Swarm") -> ComplianceMap:
    """Create a new ComplianceMap instance."""
    return ComplianceMap(organization)


def quick_assess(
    standard: ComplianceStandard,
    evidence_dir: Optional[Path] = None,
) -> ComplianceReport:
    """
    Quick compliance assessment using available evidence.
    
    Args:
        standard: Compliance standard
        evidence_dir: Directory with evidence files
        
    Returns:
        ComplianceReport
    """
    cmap = ComplianceMap()
    
    if evidence_dir and evidence_dir.exists():
        # Auto-collect evidence from files
        for file_path in evidence_dir.rglob("*"):
            if file_path.is_file():
                # Simple heuristic: match filename to control IDs
                for control in cmap.map_controls(standard):
                    if control.id.lower() in file_path.name.lower():
                        cmap.collect_evidence(
                            control_id=control.id,
                            evidence_type=EvidenceType.DOCUMENT,
                            title=file_path.name,
                            description=f"Evidence from {file_path}",
                            source=str(file_path),
                            content=file_path.read_text()[:1000] if file_path.suffix in ('.md', '.txt', '.json') else None,
                        )
    
    # Auto-assess based on evidence presence
    for control in cmap.map_controls(standard):
        evidence = cmap.get_evidence(control.id)
        if evidence:
            cmap.assess_control(control.id, ControlStatus.IMPLEMENTED, 
                               evidence_ids=[e.id for e in evidence],
                               notes=f"Found {len(evidence)} evidence items")
        else:
            cmap.assess_control(control.id, ControlStatus.NOT_IMPLEMENTED,
                               notes="No evidence found")
    
    return cmap.generate_report(standard)