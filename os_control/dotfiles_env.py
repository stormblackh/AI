"""
P16-T12: Dotfiles & Environment Management

Provides dotfiles and environment management:
- Git bare repository for dotfiles
- Environment variables (python-dotenv)
- Systemd user service management
- Symlink management
- Profile/shell configuration

Dependencies: python-dotenv, systemd-python (optional)
"""

import os
import sys
import platform
import subprocess
import shutil
import logging
import json
import stat
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime
from contextlib import contextmanager

logger = logging.getLogger("dotfiles_env")

# Optional imports
try:
    from dotenv import load_dotenv, dotenv_values, set_key, unset_key
    HAS_DOTENV = True
except ImportError:
    HAS_DOTENV = False
    logger.warning("python-dotenv not available")

try:
    import systemd.daemon as sd_daemon
    import systemd.journal as sd_journal
    HAS_SYSTEMD = True
except ImportError:
    HAS_SYSTEMD = False
    logger.debug("systemd-python not available")


@dataclass
class DotfileEntry:
    """Dotfile entry."""
    source: Path
    target: Path
    is_link: bool = False
    is_directory: bool = False
    backup: Optional[Path] = None


@dataclass
class EnvVar:
    """Environment variable."""
    key: str
    value: str
    export: bool = True
    comment: Optional[str] = None


class DotfilesManager:
    """
    Dotfiles manager using git bare repository.

    Features:
    - Bare git repo for dotfiles
    - Symlink management
    - Backup/restore
    - Cross-machine sync
    - Selective installation
    """

    def __init__(
        self,
        dotfiles_dir: Optional[Union[str, Path]] = None,
        work_tree: Optional[Union[str, Path]] = None,
        bare_repo_name: str = ".dotfiles",
    ):
        """
        Initialize dotfiles manager.

        Args:
            dotfiles_dir: Directory for bare repo (default: ~/bare_repo_name)
            work_tree: Working tree (default: $HOME)
            bare_repo_name: Bare repository directory name
        """
        if dotfiles_dir is None:
            dotfiles_dir = Path.home() / bare_repo_name
        self.dotfiles_dir = Path(dotfiles_dir)
        self.work_tree = Path(work_tree) if work_tree else Path.home()
        self.bare_repo_name = bare_repo_name

        self._git_dir = self.dotfiles_dir
        self._entries: List[DotfileEntry] = []

    def init_repo(self, remote_url: Optional[str] = None) -> bool:
        """Initialize bare git repository."""
        if self._git_dir.exists():
            logger.warning(f"Dotfiles repo already exists: {self._git_dir}")
            return False

        try:
            # Create bare repo
            self._git_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "init", "--bare", str(self._git_dir)],
                check=True,
                capture_output=True,
            )

            # Configure
            self._git_config("status.showUntrackedFiles", "no")
            self._git_config("core.worktree", str(self.work_tree))

            # Add remote if provided
            if remote_url:
                self._git_remote("add", "origin", remote_url)

            logger.info(f"Initialized dotfiles repo: {self._git_dir}")
            return True

        except subprocess.CalledProcessError as e:
            logger.error(f"Init repo error: {e.stderr.decode()}")
            return False

    def _git_cmd(self, *args) -> subprocess.CompletedProcess:
        """Run git command with dotfiles repo."""
        return subprocess.run(
            ["git", "--git-dir", str(self._git_dir), "--work-tree", str(self.work_tree), *args],
            capture_output=True,
            text=True,
        )

    def _git_config(self, key: str, value: str) -> bool:
        """Set git config."""
        result = self._git_cmd("config", key, value)
        return result.returncode == 0

    def _git_remote(self, *args) -> bool:
        """Manage git remote."""
        result = self._git_cmd("remote", *args)
        return result.returncode == 0

    def add(self, *paths: Union[str, Path]) -> bool:
        """Add files to dotfiles repo."""
        rel_paths = []
        for p in paths:
            path = Path(p).expanduser()
            if not path.exists():
                logger.warning(f"Path does not exist: {path}")
                continue

            # Make path relative to work tree
            try:
                rel = path.relative_to(self.work_tree)
                rel_paths.append(str(rel))
            except ValueError:
                logger.warning(f"Path not in work tree: {path}")
                continue

        if not rel_paths:
            return False

        result = self._git_cmd("add", *rel_paths)
        return result.returncode == 0

    def commit(self, message: str) -> bool:
        """Commit changes."""
        result = self._git_cmd("commit", "-m", message)
        return result.returncode == 0

    def push(self, remote: str = "origin", branch: str = "main") -> bool:
        """Push to remote."""
        result = self._git_cmd("push", remote, branch)
        return result.returncode == 0

    def pull(self, remote: str = "origin", branch: str = "main") -> bool:
        """Pull from remote."""
        result = self._git_cmd("pull", remote, branch)
        return result.returncode == 0

    def status(self) -> Dict[str, List[str]]:
        """Get repo status."""
        result = self._git_cmd("status", "--porcelain")
        if result.returncode != 0:
            return {}

        status = {
            "staged": [],
            "unstaged": [],
            "untracked": [],
        }

        for line in result.stdout.strip().split('\n'):
            if not line:
                continue
            code = line[:2]
            path = line[3:]
            if code[0] != ' ':
                status["staged"].append(path)
            if code[1] != ' ':
                if code[1] == '?':
                    status["untracked"].append(path)
                else:
                    status["unstaged"].append(path)

        return status

    def diff(self, path: Optional[str] = None) -> str:
        """Show diff."""
        args = ["diff"]
        if path:
            args.append(path)
        result = self._git_cmd(*args)
        return result.stdout

    def log(self, n: int = 10) -> List[Dict]:
        """Get commit log."""
        result = self._git_cmd("log", f"-{n}", "--pretty=format:%H|%an|%ad|%s", "--date=short")
        if result.returncode != 0:
            return []

        commits = []
        for line in result.stdout.strip().split('\n'):
            if not line:
                continue
            parts = line.split('|', 3)
            if len(parts) == 4:
                commits.append({
                    "hash": parts[0],
                    "author": parts[1],
                    "date": parts[2],
                    "message": parts[3],
                })
        return commits

    # === Symlink Management ===

    def link_file(self, source: Union[str, Path], target: Optional[Union[str, Path]] = None,
                  force: bool = False, backup: bool = True) -> bool:
        """
        Create symlink from dotfiles repo to target location.

        Args:
            source: Source path (relative to repo root or absolute)
            target: Target path (default: same relative path in $HOME)
            force: Overwrite existing
            backup: Backup existing file
        """
        source = Path(source)
        if not source.is_absolute():
            source = self._git_dir / source

        if target is None:
            # Use same relative path in work tree
            try:
                rel = source.relative_to(self._git_dir)
                target = self.work_tree / rel
            except ValueError:
                target = self.work_tree / source.name

        target = Path(target).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)

        # Handle existing target
        if target.exists() or target.is_symlink():
            if not force:
                logger.warning(f"Target exists: {target}")
                return False

            if backup:
                backup_path = target.with_suffix(target.suffix + ".bak")
                if target.is_symlink():
                    target.unlink()
                else:
                    shutil.move(str(target), str(backup_path))
                    logger.info(f"Backed up: {target} -> {backup_path}")

        try:
            target.symlink_to(source)
            logger.info(f"Linked: {target} -> {source}")
            return True
        except Exception as e:
            logger.error(f"Link error: {e}")
            return False

    def link_all(self, pattern: str = "**/*", force: bool = False) -> int:
        """Link all files matching pattern."""
        count = 0
        for source in self._git_dir.glob(pattern):
            if source.is_file():
                try:
                    rel = source.relative_to(self._git_dir)
                    target = self.work_tree / rel
                    if self.link_file(source, target, force):
                        count += 1
                except Exception:
                    pass
        return count

    def unlink(self, target: Union[str, Path], restore_backup: bool = True) -> bool:
        """Remove symlink and optionally restore backup."""
        target = Path(target).expanduser()

        if not target.is_symlink():
            logger.warning(f"Not a symlink: {target}")
            return False

        # Find backup
        backup_path = target.with_suffix(target.suffix + ".bak")

        target.unlink()

        if restore_backup and backup_path.exists():
            shutil.move(str(backup_path), str(target))
            logger.info(f"Restored backup: {backup_path} -> {target}")

        return True

    def list_links(self) -> List[DotfileEntry]:
        """List all managed symlinks."""
        entries = []
        for item in self.work_tree.rglob("*"):
            if item.is_symlink():
                try:
                    target = item.resolve()
                    if target.is_relative_to(self._git_dir):
                        rel = target.relative_to(self._git_dir)
                        entries.append(DotfileEntry(
                            source=target,
                            target=item,
                            is_link=True,
                        ))
                except Exception:
                    pass
        return entries

    def check_links(self) -> Dict[str, List[Path]]:
        """Check link status."""
        result = {
            "valid": [],
            "broken": [],
            "missing": [],
            "conflicts": [],
        }

        for entry in self.list_links():
            if not entry.target.exists():
                result["broken"].append(entry.target)
            elif not entry.source.exists():
                result["missing"].append(entry.source)
            else:
                result["valid"].append(entry.target)

        return result

    # === Backup/Restore ===

    def backup_dotfiles(self, backup_dir: Union[str, Path]) -> bool:
        """Backup all dotfiles to directory."""
        backup_dir = Path(backup_dir).expanduser()
        backup_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Archive repo
            archive = backup_dir / f"dotfiles_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tar.gz"
            subprocess.run(
                ["tar", "czf", str(archive), "-C", str(self._git_dir.parent), self.bare_repo_name],
                check=True,
            )
            logger.info(f"Backup created: {archive}")
            return True
        except Exception as e:
            logger.error(f"Backup error: {e}")
            return False

    def restore_dotfiles(self, backup_file: Union[str, Path]) -> bool:
        """Restore dotfiles from backup."""
        backup_file = Path(backup_file).expanduser()
        if not backup_file.exists():
            return False

        try:
            # Remove existing
            if self._git_dir.exists():
                shutil.rmtree(self._git_dir)

            # Extract
            subprocess.run(
                ["tar", "xzf", str(backup_file), "-C", str(self._git_dir.parent)],
                check=True,
            )
            logger.info(f"Restored from: {backup_file}")
            return True
        except Exception as e:
            logger.error(f"Restore error: {e}")
            return False


class EnvManager:
    """
    Environment variable manager using python-dotenv.

    Features:
    - Load .env files
    - Get/set/unset variables
    - Export to shell
    - Multiple environments
    """

    def __init__(self, env_file: Optional[Union[str, Path]] = None):
        """
        Initialize env manager.

        Args:
            env_file: Path to .env file (default: .env in current dir)
        """
        if env_file is None:
            env_file = Path.cwd() / ".env"
        self.env_file = Path(env_file)
        self._values: Dict[str, str] = {}
        self._load()

    def _load(self):
        """Load .env file."""
        if HAS_DOTENV and self.env_file.exists():
            self._values = dotenv_values(str(self.env_file))
        else:
            self._values = {}

    def reload(self):
        """Reload from file."""
        self._load()

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Get environment variable."""
        return self._values.get(key, default)

    def set(self, key: str, value: str, export: bool = True) -> bool:
        """Set environment variable."""
        if not HAS_DOTENV:
            logger.warning("python-dotenv not available")
            return False

        try:
            set_key(str(self.env_file), key, value, export=export)
            self._values[key] = value
            return True
        except Exception as e:
            logger.error(f"Set env error: {e}")
            return False

    def unset(self, key: str) -> bool:
        """Unset environment variable."""
        if not HAS_DOTENV:
            return False

        try:
            unset_key(str(self.env_file), key)
            self._values.pop(key, None)
            return True
        except Exception as e:
            logger.error(f"Unset env error: {e}")
            return False

    def load(self, override: bool = False) -> bool:
        """Load .env into os.environ."""
        if not HAS_DOTENV:
            return False

        try:
            load_dotenv(str(self.env_file), override=override)
            return True
        except Exception as e:
            logger.error(f"Load env error: {e}")
            return False

    def list_all(self) -> Dict[str, str]:
        """List all variables."""
        return dict(self._values)

    def to_shell(self, shell: str = "bash") -> str:
        """Export as shell commands."""
        lines = []
        for key, value in self._values.items():
            escaped = value.replace('"', '\\"')
            if shell in ("bash", "sh", "zsh"):
                lines.append(f'export {key}="{escaped}"')
            elif shell == "fish":
                lines.append(f'set -x {key} "{escaped}"')
            elif shell == "powershell":
                lines.append(f'$env:{key} = "{escaped}"')
        return '\n'.join(lines)

    def from_shell(self, shell_output: str) -> int:
        """Parse shell export output."""
        count = 0
        for line in shell_output.strip().split('\n'):
            line = line.strip()
            if line.startswith('export '):
                line = line[7:]
                if '=' in line:
                    key, value = line.split('=', 1)
                    value = value.strip('"\'')
                    self.set(key, value)
                    count += 1
        return count


class SystemdServiceManager:
    """Systemd user service manager."""

    def __init__(self, user: bool = True):
        self.user = user
        self._systemctl = ["systemctl"]
        if user:
            self._systemctl.append("--user")

    def _run(self, *args) -> subprocess.CompletedProcess:
        return subprocess.run(self._systemctl + list(args), capture_output=True, text=True)

    def install_service(
        self,
        name: str,
        command: Union[str, List[str]],
        description: str = "",
        working_dir: Optional[Union[str, Path]] = None,
        environment: Optional[Dict[str, str]] = None,
        restart: str = "on-failure",
        restart_sec: int = 5,
        after: Optional[List[str]] = None,
        wants: Optional[List[str]] = None,
    ) -> Path:
        """Install systemd user service."""
        if isinstance(command, list):
            cmd_str = " ".join(command)
        else:
            cmd_str = command

        content = f"""[Unit]
Description={description or name}
After={' '.join(after) if after else 'network.target'}

[Service]
Type=simple
ExecStart={cmd_str}
WorkingDirectory={working_dir or Path.home()}
Restart={restart}
RestartSec={restart_sec}
StandardOutput=journal
StandardError=journal
"""

        if environment:
            for k, v in environment.items():
                content += f"Environment={k}={v}\n"

        content += """
[Install]
WantedBy=default.target
"""

        service_dir = Path.home() / ".config" / "systemd" / "user"
        service_dir.mkdir(parents=True, exist_ok=True)
        service_file = service_dir / f"{name}.service"

        service_file.write_text(content)

        # Reload daemon
        self._run("daemon-reload")

        logger.info(f"Installed service: {service_file}")
        return service_file

    def remove_service(self, name: str) -> bool:
        """Remove service."""
        service_file = Path.home() / ".config" / "systemd" / "user" / f"{name}.service"
        if service_file.exists():
            service_file.unlink()
            self._run("daemon-reload")
            return True
        return False

    def enable(self, name: str, now: bool = False) -> bool:
        """Enable service."""
        args = ["enable"]
        if now:
            args.append("--now")
        args.append(name)
        result = self._run(*args)
        return result.returncode == 0

    def disable(self, name: str, now: bool = False) -> bool:
        """Disable service."""
        args = ["disable"]
        if now:
            args.append("--now")
        args.append(name)
        result = self._run(*args)
        return result.returncode == 0

    def start(self, name: str) -> bool:
        """Start service."""
        result = self._run("start", name)
        return result.returncode == 0

    def stop(self, name: str) -> bool:
        """Stop service."""
        result = self._run("stop", name)
        return result.returncode == 0

    def restart(self, name: str) -> bool:
        """Restart service."""
        result = self._run("restart", name)
        return result.returncode == 0

    def status(self, name: str) -> Dict[str, Any]:
        """Get service status."""
        result = self._run("status", name, "--no-pager", "-l")
        return {
            "name": name,
            "active": result.returncode == 0,
            "output": result.stdout,
            "error": result.stderr,
        }

    def logs(self, name: str, lines: int = 50, follow: bool = False) -> str:
        """Get service logs."""
        args = ["-u", name, "-n", str(lines), "--no-pager"]
        if follow:
            args.append("-f")
        result = subprocess.run(["journalctl"] + args, capture_output=True, text=True)
        return result.stdout

    def list_services(self, pattern: str = "*") -> List[str]:
        """List user services."""
        result = self._run("list-units", "--type=service", "--all", "--no-legend")
        services = []
        for line in result.stdout.strip().split('\n'):
            if line:
                parts = line.split()
                if parts:
                    services.append(parts[0])
        return [s for s in services if s.endswith('.service')]


class ShellConfigManager:
    """Shell configuration manager."""

    SHELL_RC_FILES = {
        "bash": [".bashrc", ".bash_profile", ".profile"],
        "zsh": [".zshrc", ".zprofile"],
        "fish": [".config/fish/config.fish"],
    }

    def __init__(self, shell: Optional[str] = None):
        self.shell = shell or os.environ.get("SHELL", "").split("/")[-1] or "bash"
        self.rc_files = [Path.home() / f for f in self.SHELL_RC_FILES.get(self.shell, [".bashrc"])]

    def get_rc_file(self, index: int = 0) -> Path:
        """Get RC file path."""
        return self.rc_files[index] if index < len(self.rc_files) else self.rc_files[0]

    def add_line(self, line: str, rc_file: Optional[Path] = None,
                 marker: Optional[str] = None) -> bool:
        """Add line to shell RC file."""
        rc_file = rc_file or self.get_rc_file()

        # Check if already exists
        if rc_file.exists():
            content = rc_file.read_text()
            if line in content:
                return True

        # Add marker comment if provided
        if marker:
            line = f"# {marker}\n{line}"

        try:
            with open(rc_file, "a") as f:
                f.write(f"\n{line}\n")
            return True
        except Exception as e:
            logger.error(f"Add line error: {e}")
            return False

    def add_block(self, block: str, rc_file: Optional[Path] = None,
                  start_marker: str = "# BEGIN DOTFILES", end_marker: str = "# END DOTFILES") -> bool:
        """Add managed block to RC file."""
        rc_file = rc_file or self.get_rc_file()

        content = rc_file.read_text() if rc_file.exists() else ""

        # Remove existing block
        import re
        pattern = f"{re.escape(start_marker)}.*?{re.escape(end_marker)}"
        content = re.sub(pattern, "", content, flags=re.DOTALL)

        # Add new block
        new_content = f"{content}\n{start_marker}\n{block}\n{end_marker}\n"

        try:
            rc_file.write_text(new_content)
            return True
        except Exception as e:
            logger.error(f"Add block error: {e}")
            return False

    def remove_block(self, start_marker: str = "# BEGIN DOTFILES",
                     end_marker: str = "# END DOTFILES", rc_file: Optional[Path] = None) -> bool:
        """Remove managed block from RC file."""
        rc_file = rc_file or self.get_rc_file()
        if not rc_file.exists():
            return True

        content = rc_file.read_text()
        import re
        pattern = f"{re.escape(start_marker)}.*?{re.escape(end_marker)}"
        new_content = re.sub(pattern, "", content, flags=re.DOTALL)

        try:
            rc_file.write_text(new_content)
            return True
        except Exception as e:
            logger.error(f"Remove block error: {e}")
            return False

    def source_file(self, filepath: Union[str, Path], rc_file: Optional[Path] = None) -> bool:
        """Add source command to RC file."""
        filepath = Path(filepath).expanduser()
        return self.add_line(f'source "{filepath}"', rc_file, "Dotfiles source")


# Convenience functions
def init_dotfiles(
    remote_url: Optional[str] = None,
    dotfiles_dir: Optional[Union[str, Path]] = None,
) -> DotfilesManager:
    """Initialize dotfiles manager."""
    manager = DotfilesManager(dotfiles_dir)
    manager.init_repo(remote_url)
    return manager


def load_env(env_file: Optional[Union[str, Path]] = None) -> EnvManager:
    """Load environment variables."""
    manager = EnvManager(env_file)
    manager.load()
    return manager


def get_service_manager(user: bool = True) -> SystemdServiceManager:
    """Get systemd service manager."""
    return SystemdServiceManager(user)


def get_shell_config(shell: Optional[str] = None) -> ShellConfigManager:
    """Get shell config manager."""
    return ShellConfigManager(shell)


def install_user_service(
    name: str,
    command: Union[str, List[str]],
    **kwargs
) -> Path:
    """Quick install user service."""
    manager = SystemdServiceManager()
    return manager.install_service(name, command, **kwargs)