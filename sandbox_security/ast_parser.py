"""
P24-T6: Command AST Parser

Parses shell commands using shlex, detects metacharacter injection
($(), ``, |, ;, &&, ||), and provides sanitization.
"""

import shlex
import re
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class NodeType(Enum):
    """AST node types"""
    COMMAND = "command"
    PIPE = "pipe"
    SEQUENCE = "sequence"
    AND = "and"
    OR = "or"
    SUBSHELL = "subshell"
    BACKTICK = "backtick"
    VARIABLE = "variable"
    REDIRECT_IN = "redirect_in"
    REDIRECT_OUT = "redirect_out"
    REDIRECT_APPEND = "redirect_append"
    HEREDOC = "heredoc"
    ARGUMENT = "argument"


@dataclass
class ASTNode:
    """Abstract Syntax Tree node"""
    type: NodeType
    value: str = ""
    children: List['ASTNode'] = field(default_factory=list)
    position: int = 0
    raw: str = ""
    
    def __str__(self) -> str:
        if self.children:
            child_strs = ", ".join(str(c) for c in self.children)
            return f"{self.type.value}({self.value})[{child_strs}]"
        return f"{self.type.value}({self.value})"
    
    def to_dict(self) -> dict:
        return {
            "type": self.type.value,
            "value": self.value,
            "children": [c.to_dict() for c in self.children],
            "position": self.position,
            "raw": self.raw
        }


@dataclass
class ParseResult:
    """Result of command parsing"""
    ast: ASTNode
    is_safe: bool
    violations: List[str] = field(default_factory=list)
    sanitized: str = ""
    original: str = ""
    
    def to_dict(self) -> dict:
        return {
            "ast": self.ast.to_dict(),
            "is_safe": self.is_safe,
            "violations": self.violations,
            "sanitized": self.sanitized,
            "original": self.original
        }


class CommandASTParser:
    """
    Shell command AST parser with injection detection.
    
    Detects dangerous metacharacters:
    - $() - command substitution
    - `` - backtick command substitution
    - | - pipe
    - ; - command separator
    - && - AND operator
    - || - OR operator
    - >, >>, < - redirection
    - << - heredoc
    - $(...) - arithmetic expansion
    - ${...} - parameter expansion
    """
    
    # Dangerous patterns that indicate injection
    DANGEROUS_PATTERNS = [
        (r'\$\([^)]*\)', 'command_substitution'),      # $(...)
        (r'`[^`]*`', 'backtick_substitution'),        # `...`
        (r'\$\{[^}]*\}', 'parameter_expansion'),       # ${...}
        (r'\$\(\([^)]*\)\)', 'arithmetic_expansion'),  # $((...))
        (r'\|\s*[^|]', 'pipe'),                        # |
        (r';\s*[^;]', 'command_separator'),            # ;
        (r'&&\s*[^&]', 'and_operator'),                # &&
        (r'\|\|\s*[^|]', 'or_operator'),               # ||
        (r'>\s*[^>]', 'redirect_out'),                 # >
        (r'>>\s*[^>]', 'redirect_append'),             # >>
        (r'<\s*[^<]', 'redirect_in'),                  # <
        (r'<<\s*[^<]', 'heredoc'),                     # <<
    ]
    
    # Allowed safe commands (whitelist approach)
    SAFE_COMMANDS = {
        'ls', 'cat', 'head', 'tail', 'grep', 'find', 'stat',
        'pwd', 'echo', 'printf', 'date', 'whoami', 'id',
        'ps', 'top', 'htop', 'df', 'du', 'free', 'uptime',
        'which', 'whereis', 'type', 'command', 'alias',
        'history', 'env', 'printenv', 'set', 'export',
        'cd', 'pushd', 'popd', 'dirs',
        'mkdir', 'touch', 'cp', 'mv', 'rm', 'rmdir',
        'ln', 'readlink', 'realpath', 'basename', 'dirname',
        'chmod', 'chown', 'chgrp', 'umask',
        'tar', 'gzip', 'gunzip', 'zip', 'unzip',
        'ssh', 'scp', 'rsync', 'curl', 'wget',
        'git', 'npm', 'pip', 'python', 'node',
        'make', 'cmake', 'cargo', 'go', 'rustc',
        'docker', 'kubectl', 'helm', 'terraform',
    }
    
    def __init__(
        self,
        allowed_commands: Optional[Set[str]] = None,
        blocked_patterns: Optional[List[Tuple[str, str]]] = None,
        strict_mode: bool = True
    ):
        """
        Initialize the parser.
        
        Args:
            allowed_commands: Set of allowed command names (whitelist)
            blocked_patterns: Additional (regex, name) patterns to block
            strict_mode: If True, any unknown command is suspicious
        """
        self.allowed_commands = allowed_commands or self.SAFE_COMMANDS.copy()
        self.blocked_patterns = blocked_patterns or self.DANGEROUS_PATTERNS.copy()
        self.strict_mode = strict_mode
    
    def parse(self, command: str) -> ParseResult:
        """
        Parse a shell command into an AST.
        
        Args:
            command: Shell command string
            
        Returns:
            ParseResult with AST, safety check, and violations
        """
        original = command.strip()
        if not original:
            return ParseResult(
                ast=ASTNode(NodeType.COMMAND, value=""),
                is_safe=True,
                original=original
            )
        
        # First, check for dangerous patterns
        violations = self._detect_violations(original)
        
        # Build AST
        ast = self._build_ast(original)
        
        # Check if safe
        is_safe = len(violations) == 0 and self._validate_ast(ast)
        
        # Generate sanitized version
        sanitized = self._sanitize(original) if not is_safe else original
        
        result = ParseResult(
            ast=ast,
            is_safe=is_safe,
            violations=violations,
            sanitized=sanitized,
            original=original
        )
        
        if not is_safe:
            logger.warning(f"Unsafe command detected: {original}")
            logger.warning(f"Violations: {violations}")
        
        return result
    
    def _detect_violations(self, command: str) -> List[str]:
        """Detect dangerous patterns in command"""
        violations = []
        
        for pattern, name in self.blocked_patterns:
            matches = re.finditer(pattern, command)
            for match in matches:
                # Check if it's inside quotes (which might be OK)
                if not self._is_inside_quotes(command, match.start()):
                    violations.append(f"{name}: {match.group()}")
        
        return violations
    
    def _is_inside_quotes(self, text: str, position: int) -> bool:
        """Check if position is inside quotes"""
        in_single = False
        in_double = False
        escaped = False
        
        for i, char in enumerate(text):
            if i >= position:
                break
            
            if escaped:
                escaped = False
                continue
                
            if char == '\\':
                escaped = True
                continue
                
            if char == "'" and not in_double:
                in_single = not in_single
            elif char == '"' and not in_single:
                in_double = not in_double
        
        return in_single or in_double
    
    def _build_ast(self, command: str) -> ASTNode:
        """Build AST from command string"""
        # Use shlex to split respecting quotes
        try:
            tokens = shlex.split(command, posix=True)
        except ValueError as e:
            # Unmatched quotes - treat as single command
            logger.warning(f"Shlex parse error: {e}, treating as single command")
            return ASTNode(NodeType.COMMAND, value=command, raw=command)
        
        if not tokens:
            return ASTNode(NodeType.COMMAND, value="", raw=command)
        
        # Parse tokens into AST
        return self._parse_tokens(tokens, command)
    
    def _parse_tokens(self, tokens: List[str], original: str) -> ASTNode:
        """Parse tokens into AST nodes"""
        # Find operators
        operators = {
            '|': NodeType.PIPE,
            ';': NodeType.SEQUENCE,
            '&&': NodeType.AND,
            '||': NodeType.OR,
        }
        
        # Check for subshell/backtick at token level
        root = ASTNode(NodeType.COMMAND, raw=original)
        current_args = []
        
        i = 0
        while i < len(tokens):
            token = tokens[i]
            
            if token in operators:
                # Create operator node
                if current_args:
                    arg_node = ASTNode(NodeType.ARGUMENT, value=" ".join(current_args))
                    root.children.append(arg_node)
                    current_args = []
                
                op_node = ASTNode(operators[token], value=token)
                # Get next token as right-hand side
                i += 1
                if i < len(tokens):
                    rhs = self._parse_tokens(tokens[i:], original)
                    op_node.children.append(rhs)
                root.children.append(op_node)
            elif token.startswith('$(') and token.endswith(')'):
                # Command substitution
                sub_node = ASTNode(NodeType.SUBSHELL, value=token[2:-1])
                root.children.append(sub_node)
            elif token.startswith('`') and token.endswith('`'):
                # Backtick substitution
                sub_node = ASTNode(NodeType.BACKTICK, value=token[1:-1])
                root.children.append(sub_node)
            elif token.startswith('${') and token.endswith('}'):
                # Parameter expansion
                var_node = ASTNode(NodeType.VARIABLE, value=token[2:-1])
                root.children.append(var_node)
            elif token.startswith('$'):
                # Variable reference
                var_node = ASTNode(NodeType.VARIABLE, value=token[1:])
                root.children.append(var_node)
            elif token in ('>', '>>', '<', '<<'):
                # Redirection - next token is target
                redirect_type = {
                    '>': NodeType.REDIRECT_OUT,
                    '>>': NodeType.REDIRECT_APPEND,
                    '<': NodeType.REDIRECT_IN,
                    '<<': NodeType.HEREDOC
                }[token]
                i += 1
                if i < len(tokens):
                    redirect_node = ASTNode(redirect_type, value=tokens[i])
                    root.children.append(redirect_node)
            else:
                current_args.append(token)
            
            i += 1
        
        if current_args:
            arg_node = ASTNode(NodeType.ARGUMENT, value=" ".join(current_args))
            root.children.append(arg_node)
        
        return root
    
    def _validate_ast(self, node: ASTNode) -> bool:
        """Validate AST for safety"""
        # Check for dangerous node types
        dangerous_types = {
            NodeType.SUBSHELL,
            NodeType.BACKTICK,
            NodeType.PIPE,
            NodeType.SEQUENCE,
            NodeType.AND,
            NodeType.OR,
        }
        
        if node.type in dangerous_types:
            return False
        
        # Recursively check children
        for child in node.children:
            if not self._validate_ast(child):
                return False
        
        # Check command is in allowlist
        if node.type == NodeType.COMMAND:
            # Find first argument as command
            for child in node.children:
                if child.type == NodeType.ARGUMENT:
                    parts = child.value.strip().split()
                    if parts:
                        cmd = parts[0]
                        # Extract basename (e.g., /usr/bin/ls -> ls)
                        cmd_base = cmd.split('/')[-1]
                        if self.strict_mode and cmd_base not in self.allowed_commands:
                            logger.warning(f"Command not in allowlist: {cmd_base}")
                            return False
                    break
        
        return True
    
    def _sanitize(self, command: str) -> str:
        """
        Sanitize command by removing dangerous patterns.
        
        Note: This is a best-effort sanitization. In production,
        prefer rejecting unsafe commands rather than sanitizing.
        """
        sanitized = command
        
        # Remove command substitution
        sanitized = re.sub(r'\$\([^)]*\)', '', sanitized)
        sanitized = re.sub(r'`[^`]*`', '', sanitized)
        
        # Remove parameter expansion
        sanitized = re.sub(r'\$\{[^}]*\}', '', sanitized)
        sanitized = re.sub(r'\$\(\([^)]*\)\)', '', sanitized)
        
        # Replace operators with safe alternatives or remove
        sanitized = re.sub(r'\|\s*', ' ', sanitized)  # pipe -> space
        sanitized = re.sub(r';\s*', ' ', sanitized)   # semicolon -> space
        sanitized = re.sub(r'&&\s*', ' ', sanitized)  # && -> space
        sanitized = re.sub(r'\|\|\s*', ' ', sanitized) # || -> space
        
        # Remove redirections
        sanitized = re.sub(r'>\s*\S+', '', sanitized)
        sanitized = re.sub(r'>>\s*\S+', '', sanitized)
        sanitized = re.sub(r'<\s*\S+', '', sanitized)
        sanitized = re.sub(r'<<\s*\S+', '', sanitized)
        
        # Clean up extra whitespace
        sanitized = ' '.join(sanitized.split())
        
        return sanitized.strip()
    
    def is_safe(self, command: str) -> bool:
        """Quick safety check"""
        return self.parse(command).is_safe
    
    def sanitize(self, command: str) -> str:
        """Get sanitized version of command"""
        return self.parse(command).sanitized
    
    def add_allowed_command(self, command: str) -> None:
        """Add command to allowlist"""
        self.allowed_commands.add(command)
    
    def remove_allowed_command(self, command: str) -> None:
        """Remove command from allowlist"""
        self.allowed_commands.discard(command)
    
    def add_blocked_pattern(self, pattern: str, name: str) -> None:
        """Add custom blocked pattern"""
        self.blocked_patterns.append((pattern, name))
    
    def get_ast_json(self, command: str) -> dict:
        """Get AST as JSON-serializable dict"""
        return self.parse(command).to_dict()


# Convenience functions
def parse_command(command: str) -> ParseResult:
    """Parse command with default parser"""
    parser = CommandASTParser()
    return parser.parse(command)


def is_command_safe(command: str) -> bool:
    """Quick safety check with default parser"""
    parser = CommandASTParser()
    return parser.is_safe(command)


def sanitize_command(command: str) -> str:
    """Sanitize command with default parser"""
    parser = CommandASTParser()
    return parser.sanitize(command)