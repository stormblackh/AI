#!/usr/bin/env python3
"""
Skill Generator - Cookiecutter-style scaffolding for skills.

Usage:
    python generate_skill.py basic my-skill "My skill description"
    python generate_skill.py mcp_server my-mcp "MCP server skill"
    python generate_skill.py agentic my-agent "Agentic skill"
    python generate_skill.py cli my-cli "CLI skill"
    python generate_skill.py --list
    python generate_skill.py --help
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime


try:
    from jinja2 import Environment, FileSystemLoader, select_autoescape
except ImportError:
    print("Jinja2 not installed. Run: pip install jinja2", file=sys.stderr)
    sys.exit(1)


# ============================================================================
# Configuration
# ============================================================================

TEMPLATE_DIR = Path(__file__).parent / ".kilo" / "skill_templates"
SKILL_DIR = Path(__file__).parent / ".kilo" / "skill"

# Valid template names
TEMPLATES = {
    "basic": "Basic skill (minimal)",
    "mcp_server": "MCP Server skill",
    "agentic": "Agentic skill with reasoning loop",
    "cli": "Command-line skill"
}


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class SkillContext:
    """Template rendering context"""
    skill_name: str
    class_name: str
    description: str
    author: str
    license: str
    homepage: str
    keywords: List[str]
    version: str = "0.1.0"
    year: int = field(default_factory=lambda: datetime.now().year)
    extra: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "class_name": self.class_name,
            "description": self.description,
            "author": self.author,
            "license": self.license,
            "homepage": self.homepage,
            "keywords": self.keywords,
            "version": self.version,
            "year": self.year,
            **self.extra
        }


# ============================================================================
# Helpers
# ============================================================================

def to_class_name(name: str) -> str:
    """Convert kebab-case to PascalCase"""
    return ''.join(word.capitalize() for word in name.replace('-', '_').split('_'))


def to_snake_case(name: str) -> str:
    """Convert to snake_case"""
    return name.replace('-', '_').lower()


def validate_skill_name(name: str) -> bool:
    """Validate skill name (kebab-case, alphanumeric + hyphens)"""
    return bool(re.match(r'^[a-z0-9]+(-[a-z0-9]+)*$', name))


def get_template_path(template_name: str) -> Path:
    """Get template directory path"""
    path = TEMPLATE_DIR / template_name
    if not path.exists():
        raise ValueError(f"Template not found: {template_name}")
    return path


def list_templates() -> Dict[str, str]:
    """List available templates"""
    result = {}
    for name, desc in TEMPLATES.items():
        path = TEMPLATE_DIR / name
        if path.exists():
            result[name] = desc
        else:
            result[name] = f"{desc} (NOT INSTALLED)"
    return result


# ============================================================================
# Generator
# ============================================================================

class SkillGenerator:
    """Generates skill from template"""
    
    def __init__(self, template_dir: Path = TEMPLATE_DIR, skill_dir: Path = SKILL_DIR):
        self.template_dir = template_dir
        self.skill_dir = skill_dir
        self.env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            autoescape=select_autoescape(['html', 'xml']),
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True
        )
        # Add custom filters
        self.env.filters['tojson'] = json.dumps
    
    def generate(
        self,
        template_name: str,
        context: SkillContext,
        target_dir: Optional[Path] = None,
        force: bool = False,
        dry_run: bool = False
    ) -> List[Path]:
        """
        Generate skill from template.
        
        Args:
            template_name: Template to use
            context: Rendering context
            target_dir: Target directory (default: .kilo/skill/{skill_name})
            force: Overwrite existing files
            dry_run: Don't write files, just return what would be created
            
        Returns:
            List of created file paths
        """
        template_path = get_template_path(template_name)
        target = target_dir or (self.skill_dir / context.skill_name)
        
        if target.exists() and not force:
            raise FileExistsError(f"Target directory exists: {target}. Use --force to overwrite.")
        
        created_files = []
        
        # Walk template directory
        for template_file in template_path.rglob('*'):
            if template_file.is_file():
                # Get relative path
                rel_path = template_file.relative_to(template_path)
                
                # Process filename (remove .j2 extension)
                dest_name = str(rel_path).replace('.j2', '')
                dest_path = target / dest_name
                
                # Read and render template
                content = template_file.read_text(encoding='utf-8')
                rendered = self._render(content, context.to_dict())
                
                if dry_run:
                    created_files.append(dest_path)
                    print(f"Would create: {dest_path}")
                else:
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    dest_path.write_text(rendered, encoding='utf-8')
                    created_files.append(dest_path)
                    print(f"Created: {dest_path}")
        
        return created_files
    
    def _render(self, template_str: str, context: Dict[str, Any]) -> str:
        """Render template string with context"""
        template = self.env.from_string(template_str)
        return template.render(**context)


# ============================================================================
# CLI
# ============================================================================

def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a new skill from template",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available templates:
{chr(10).join(f'  {name:12} - {desc}' for name, desc in TEMPLATES.items())}

Examples:
  %(prog)s basic my-skill "A basic skill"
  %(prog)s mcp_server my-mcp "MCP server" --author "Me" --license MIT
  %(prog)s agentic my-agent "Agent" --keywords "ai,reasoning"
  %(prog)s cli my-tool "CLI tool" --force
        """
    )
    
    parser.add_argument('template', nargs='?', choices=list(TEMPLATES.keys()), help='Template to use')
    parser.add_argument('name', nargs='?', help='Skill name (kebab-case)')
    parser.add_argument('description', nargs='?', help='Skill description')
    
    parser.add_argument('--list', action='store_true', help='List available templates')
    parser.add_argument('--author', default='', help='Author name')
    parser.add_argument('--license', default='MIT', help='License (default: MIT)')
    parser.add_argument('--homepage', default='', help='Homepage URL')
    parser.add_argument('--keywords', default='', help='Comma-separated keywords')
    parser.add_argument('--version', default='0.1.0', help='Version (default: 0.1.0)')
    parser.add_argument('--target', type=Path, help='Target directory (default: .kilo/skill/<name>)')
    parser.add_argument('--force', action='store_true', help='Overwrite existing')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be created')
    parser.add_argument('--template-dir', type=Path, default=TEMPLATE_DIR, help='Template directory')
    parser.add_argument('--skill-dir', type=Path, default=SKILL_DIR, help='Skill directory')
    
    return parser


def main() -> int:
    parser = create_parser()
    args = parser.parse_args()
    
    if args.list:
        print("Available templates:")
        for name, desc in list_templates().items():
            status = "✓" if (TEMPLATE_DIR / name).exists() else "✗"
            print(f"  {status} {name:12} - {desc}")
        return 0
    
    if not args.template or not args.name or not args.description:
        parser.print_help()
        return 1
    
    # Validate skill name
    if not validate_skill_name(args.name):
        print(f"Error: Invalid skill name '{args.name}'. Use kebab-case (e.g., my-skill).", file=sys.stderr)
        return 1
    
    # Parse keywords
    keywords = [k.strip() for k in args.keywords.split(',') if k.strip()] if args.keywords else []
    
    # Create context
    context = SkillContext(
        skill_name=args.name,
        class_name=to_class_name(args.name),
        description=args.description,
        author=args.author,
        license=args.license,
        homepage=args.homepage,
        keywords=keywords,
        version=args.version
    )
    
    # Create generator
    generator = SkillGenerator(
        template_dir=args.template_dir,
        skill_dir=args.skill_dir
    )
    
    try:
        created = generator.generate(
            template_name=args.template,
            context=context,
            target_dir=args.target,
            force=args.force,
            dry_run=args.dry_run
        )
        
        if args.dry_run:
            print(f"\nDry run complete. {len(created)} files would be created.")
        else:
            print(f"\nSkill '{args.name}' generated successfully!")
            print(f"Location: {args.target or (SKILL_DIR / args.name)}")
            print(f"\nNext steps:")
            print(f"  1. cd {args.target or (SKILL_DIR / args.name)}")
            print(f"  2. Review and edit manifest.yaml")
            print(f"  3. Implement your skill logic")
            print(f"  4. Test: python -m {args.name}")
        
        return 0
        
    except FileExistsError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.dry_run:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())