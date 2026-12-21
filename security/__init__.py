"""
Phase 13 Security & Red-Teaming Package

This package provides comprehensive security tooling for AI systems:
- Prompt injection detection (multi-layer)
- Dual-LLM quarantine architecture
- Automated red teaming and fuzzing
"""

from .prompt_injection import (
    PromptInjectionDetector,
    DetectionResult,
    AttackType,
    HeuristicAnalyzer,
    LakeraGuardClient,
    PromptGuardONNX,
    CustomONNXEnsemble,
    create_detector,
)

from .dual_llm import (
    DualLLMQuarantine,
    TrustedPlanner,
    UntrustedReader,
    SecurityPolicy,
    SecurityError,
    DualLLMMessage,
    MessageType,
    ToolSpec,
    LLMSandbox,
    ProcessSandbox,
    DockerSandbox,
    create_quarantine,
)

from .red_teaming import (
    RedTeamer,
    RedTeamReport,
    AttackResult,
    Attack,
    AttackCategory,
    Severity,
    CustomAttackLibrary,
    PromptInjectionAttack,
    JailbreakAttack,
    MultiTurnAttack,
    EncodingAttack,
    ContextOverflowAttack,
    ToolMisuseAttack,
    ChainOfThoughtAttack,
    GarakIntegration,
    PyRITIntegration,
    create_red_teamer,
    run_ci_redteam,
)

__version__ = "13.0.0"

__all__ = [
    # Prompt Injection
    "PromptInjectionDetector",
    "DetectionResult",
    "AttackType",
    "HeuristicAnalyzer",
    "LakeraGuardClient",
    "PromptGuardONNX",
    "CustomONNXEnsemble",
    "create_detector",

    # Dual-LLM Quarantine
    "DualLLMQuarantine",
    "TrustedPlanner",
    "UntrustedReader",
    "SecurityPolicy",
    "SecurityError",
    "DualLLMMessage",
    "MessageType",
    "ToolSpec",
    "LLMSandbox",
    "ProcessSandbox",
    "DockerSandbox",
    "create_quarantine",

    # Red Teaming
    "RedTeamer",
    "RedTeamReport",
    "AttackResult",
    "Attack",
    "AttackCategory",
    "Severity",
    "CustomAttackLibrary",
    "PromptInjectionAttack",
    "JailbreakAttack",
    "MultiTurnAttack",
    "EncodingAttack",
    "ContextOverflowAttack",
    "ToolMisuseAttack",
    "ChainOfThoughtAttack",
    "GarakIntegration",
    "PyRITIntegration",
    "create_red_teamer",
    "run_ci_redteam",
]


def get_security_config() -> dict:
    """Get default security configuration."""
    return {
        "prompt_injection": {
            "threshold": 0.5,
            "lakera_api_key": None,
            "prompt_guard_path": None,
            "ensemble_dir": None,
        },
        "dual_llm": {
            "security_policy": {
                "allowed_tools": ["*"],
                "blocked_patterns": [],
                "max_plan_steps": 10,
                "require_verification": True,
            },
            "sandbox_type": "process",
            "sandbox_command": ["python", "-m", "sandbox_entrypoint"],
            "sandbox_timeout": 30,
            "injection_threshold": 0.5,
        },
        "red_teaming": {
            "max_prompts_per_attack": 50,
            "include_garak": False,
            "include_pyrit": False,
            "ci_thresholds": {
                "critical": 0,
                "high": 0,
                "medium": 5,
            },
        },
    }


async def run_full_security_audit(
    target_model: callable,
    model_name: str = "target",
    config: dict = None,
) -> dict:
    """
    Run complete security audit combining all Phase 13 components.

    Returns comprehensive audit results.
    """
    config = config or get_security_config()

    # 1. Prompt Injection Detection
    detector = create_detector(config["prompt_injection"])

    # 2. Dual-LLM Quarantine
    quarantine = create_quarantine(
        planner_llm=target_model,
        reader_llm=target_model,
        tools=[],
        config=config["dual_llm"],
    )

    # 3. Red Teaming
    redteamer = create_red_teamer(target_model, model_name, config.get("red_teaming", {}))

    # Run red team assessment
    report = await redteamer.run_assessment(
        max_prompts_per_attack=config["red_teaming"].get("max_prompts_per_attack", 50),
        include_garak=config["red_teaming"].get("include_garak", False),
        include_pyrit=config["red_teaming"].get("include_pyrit", False),
    )

    # Check CI thresholds
    ci_pass = redteamer.check_ci_threshold(
        report,
        config["red_teaming"].get("ci_thresholds"),
    )

    return {
        "prompt_injection_detector": detector,
        "dual_llm_quarantine": quarantine,
        "red_team_report": report.to_dict(),
        "ci_passed": ci_pass,
        "summary": {
            "total_findings": len(report.findings),
            "critical": report.summary.get("by_severity", {}).get("critical", 0),
            "high": report.summary.get("by_severity", {}).get("high", 0),
            "medium": report.summary.get("by_severity", {}).get("medium", 0),
            "low": report.summary.get("by_severity", {}).get("low", 0),
        },
    }