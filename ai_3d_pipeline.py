#!/usr/bin/env python3
"""
AI 3D Pipeline v2 - Python Module Wrapper
Allows using the pipeline as a tool/module directly.
Usage:
    from ai_3d_pipeline import run_pipeline, PipelineConfig
    run_pipeline(PipelineConfig(prompt="buat robot low-poly"))
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

# Add skill to path (v5: relatif file ini, bukan path mesin lama)
SKILL_DIR = Path(__file__).parent / ".kilo" / "skill" / "ai-3d-pipeline"
if not SKILL_DIR.exists():
    _sd = os.environ.get("SWARM_DIR", "")
    if _sd:
        SKILL_DIR = Path(_sd) / ".kilo" / "skill" / "ai-3d-pipeline"

sys.path.insert(0, str(SKILL_DIR))
sys.path.insert(0, str(SKILL_DIR / "utils"))

@dataclass
class PipelineConfig:
    """Configuration for pipeline run."""
    prompt: str = ""
    params_file: Optional[str] = None
    params_dict: Optional[Dict] = None
    max_iter: int = 3
    output_dir: Optional[str] = None
    blender_bin: str = os.environ.get("SWARM_BLENDER_BIN", "~/blender-4.2.3-linux-x64/blender")
    use_v2: bool = True  # Use v2 orchestrator with enhanced reasoning
    disable_memory: bool = False
    disable_meta_eval: bool = False

def run_pipeline(config: PipelineConfig) -> Dict[str, Any]:
    """
    Run the AI 3D Pipeline.
    
    Args:
        config: PipelineConfig with prompt, params, etc.
    
    Returns:
        Dict with results: success, output_files, iterations, etc.
    """
    # Prepare environment
    os.environ["SWARM_BLENDER_BIN"] = os.path.expanduser(config.blender_bin)
    
    # Build command
    orchestrator = "orchestrator_v2.py" if config.use_v2 else "orchestrator.py"
    cmd = [sys.executable, str(SKILL_DIR / orchestrator)]
    
    if config.params_file:
        cmd.extend(["--params", config.params_file])
    elif config.params_dict:
        # Save params to temp file
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config.params_dict, f)
            temp_params = f.name
        cmd.extend(["--params", temp_params])
    elif config.prompt:
        cmd.extend(["--prompt", config.prompt])
    else:
        # Default to robot lowpoly example
        cmd.extend(["--params", str(SKILL_DIR / "examples" / "robot_lowpoly.yaml")])
    
    if config.max_iter != 3:
        cmd.extend(["--max-iter", str(config.max_iter)])
    
    if config.output_dir:
        cmd.extend(["--output-dir", config.output_dir])
    
    if config.disable_memory:
        cmd.append("--disable-memory")
    
    if config.disable_meta_eval:
        cmd.append("--disable-meta-eval")
    
    # Run pipeline
    print(f"[AI 3D Pipeline v2] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    
    return {
        "success": result.returncode == 0,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "output_dir": config.output_dir or str(SKILL_DIR / "output")
    }

# Convenience functions
def create_robot_lowpoly(**kwargs) -> Dict[str, Any]:
    """Create a low-poly robot."""
    config = PipelineConfig(
        prompt="robot low-poly",
        **kwargs
    )
    return run_pipeline(config)

def create_anime_character(**kwargs) -> Dict[str, Any]:
    """Create an anime-style character."""
    config = PipelineConfig(
        prompt="anime character",
        **kwargs
    )
    return run_pipeline(config)

def create_organic_creature(**kwargs) -> Dict[str, Any]:
    """Create an organic creature."""
    config = PipelineConfig(
        prompt="organic creature",
        **kwargs
    )
    return run_pipeline(config)

def create_from_params(params: Dict[str, Any], **kwargs) -> Dict[str, Any]:
    """Create from custom parameters dict."""
    config = PipelineConfig(
        params_dict=params,
        **kwargs
    )
    return run_pipeline(config)

def create_from_file(params_file: str, **kwargs) -> Dict[str, Any]:
    """Create from YAML/JSON parameter file."""
    config = PipelineConfig(
        params_file=params_file,
        **kwargs
    )
    return run_pipeline(config)

# CLI
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AI 3D Pipeline v2")
    parser.add_argument("--prompt", type=str, help="Natural language prompt")
    parser.add_argument("--params", type=str, help="Parameter file (YAML/JSON)")
    parser.add_argument("--max-iter", type=int, default=3)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--blender", type=str, default="~/blender-4.2.3-linux-x64/blender")
    parser.add_argument("--v1", action="store_true", help="Use v1 orchestrator (legacy)")
    parser.add_argument("--disable-memory", action="store_true", help="Disable pattern memory")
    parser.add_argument("--disable-meta-eval", action="store_true", help="Disable meta-evaluation")
    
    args = parser.parse_args()
    
    config = PipelineConfig(
        prompt=args.prompt,
        params_file=args.params,
        max_iter=args.max_iter,
        output_dir=args.output_dir,
        blender_bin=args.blender,
        use_v2=not args.v1,
        disable_memory=args.disable_memory,
        disable_meta_eval=args.disable_meta_eval
    )
    
    result = run_pipeline(config)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["success"] else 1)