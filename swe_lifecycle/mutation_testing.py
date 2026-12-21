"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle),
Teknik 8.11: Mutation Testing Quality Verification

Mutasi AST untuk mengukur mutu test:
- operator swap (+↔-, *↔/, and↔or, <↔<=, ==↔!=),
- constant tweak (off-by-one, 0↔1),
- statement deletion (dengan pengaman: docstring/return/pass tak dihapus),
- boolean literal flip (True↔False),
- apply via ast.unparse ke salinan sementara, jalankan perintah test per mutant,
- hitung survived/killed + mutation score + laporan mutant yang selamat.
"""

from __future__ import annotations

import ast
import copy
import subprocess
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

__all__ = ["Mutation", "generate_mutants", "run_mutation_testing", "mutation_report"]


# ------------------------- operator mutators -------------------------

_BINOP_SWAP = {
    ast.Add: ast.Sub, ast.Sub: ast.Add,
    ast.Mult: ast.Div, ast.Div: ast.Mult,
    ast.Mod: ast.Mult,
}
_CMP_SWAP = {
    ast.Lt: ast.LtE, ast.LtE: ast.Lt,
    ast.Gt: ast.GtE, ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
    ast.Is: ast.IsNot, ast.IsNot: ast.Is,
}


class _MutationCounter:
    """Penunjuk situs mutasi ke-N; transformer memutasi tepat satu situs
    (situs ke-index), situs berikutnya diabaikan agar satu mutant = satu mutasi."""

    def __init__(self, index: int) -> None:
        self.remaining = index
        self.used = False

    def hit(self) -> bool:
        """True bila ini situs yang harus dimutasi (sekali saja)."""
        if self.used:
            return False
        if self.remaining == 0:
            self.used = True
            return True
        self.remaining -= 1
        return False


class _OperatorSwapper(ast.NodeTransformer):
    """Tukar operator biner / comparison / boolean operator pada situs ke-index."""

    def __init__(self, counter: _MutationCounter) -> None:
        self.counter = counter
        self.mutation_desc: Optional[str] = None

    def _hit(self) -> bool:
        """True bila ini situs yang harus dimutasi."""
        return self.counter.hit()

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        target = _BINOP_SWAP.get(type(node.op))
        if target is not None and self._hit():
            old = type(node.op).__name__
            node.op = target()
            self.mutation_desc = f"op {old}->{target.__name__}"
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) == 1:
            target = _CMP_SWAP.get(type(node.ops[0]))
            if target is not None and self._hit():
                old = type(node.ops[0]).__name__
                node.ops = [target()]
                self.mutation_desc = f"cmp {old}->{target.__name__}"
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        target = ast.Or if isinstance(node.op, ast.And) else ast.And
        if self._hit():
            old = type(node.op).__name__
            node.op = target()
            self.mutation_desc = f"boolop {old}->{target.__name__}"
        return node


class _ConstantTweaker(ast.NodeTransformer):
    """Ubah konstanta numerik: off-by-one (+1/-1) atau tukar 0↔1."""

    def __init__(self, counter: _MutationCounter) -> None:
        self.counter = counter
        self.mutation_desc: Optional[str] = None

    def _hit(self) -> bool:
        return self.counter.hit()

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            return node
        if self._hit():
            if node.value == 0:
                node.value = 1
            elif node.value == 1:
                node.value = 0
            else:
                node.value = node.value + (1 if node.value % 2 == 0 else -1)
            self.mutation_desc = f"const -> {node.value}"
        return node


class _BooleanFlipper(ast.NodeTransformer):
    """Balik literal boolean True↔False."""

    def __init__(self, counter: _MutationCounter) -> None:
        self.counter = counter
        self.mutation_desc: Optional[str] = None

    def _hit(self) -> bool:
        return self.counter.hit()

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool) and self._hit():
            node.value = not node.value
            self.mutation_desc = f"bool -> {node.value}"
        return node


class _StatementDeleter(ast.NodeTransformer):
    """Hapus satu statement dengan pengaman: docstring, return, pass, raise, dan
    statement terakhir fungsi tidak dihapus agar modul tetap valid."""

    def __init__(self, counter: _MutationCounter) -> None:
        self.counter = counter
        self.mutation_desc: Optional[str] = None

    def _hit(self) -> bool:
        return self.counter.hit()

    def _process_body(self, body: List[ast.stmt]) -> List[ast.stmt]:
        new_body: List[ast.stmt] = []
        for stmt in body:
            # pengaman: jangan hapus docstring / return / pass / raise / import
            guard = (
                isinstance(stmt, (ast.Return, ast.Pass, ast.Raise, ast.Import,
                                  ast.ImportFrom))
                or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
            )
            if not guard and self._hit():
                self.mutation_desc = f"del stmt {type(stmt).__name__} (line {stmt.lineno})"
                continue  # hapus statement ini
            new_body.append(stmt)
        return new_body or [ast.Pass()]  # jangan biarkan body kosong

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._process_body(node.body)
        return node

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        node.body = self._process_body(node.body)
        return node


_MUTATOR_CLASSES = [
    ("operator_swap", _OperatorSwapper),
    ("constant_tweak", _ConstantTweaker),
    ("statement_deletion", _StatementDeleter),
    ("boolean_flip", _BooleanFlipper),
]


@dataclass
class Mutation:
    """Satu mutant: kode hasil mutasi + metadata."""
    kind: str
    description: str
    source: str
    index: int


def generate_mutants(source: str) -> List[Mutation]:
    """Buat semua mutant dari source code (satu situs per mutant)."""
    tree = ast.parse(source)
    mutants: List[Mutation] = []
    for kind, cls in _MUTATOR_CLASSES:
        count = _count_sites(copy.deepcopy(tree), cls)
        for i in range(count):
            counter = _MutationCounter(i)
            transformer = cls(counter)
            mutated = transformer.visit(copy.deepcopy(tree))
            if transformer.mutation_desc is None:
                continue  # situs ke-i ternyata tersembunyi (pengaman aktif)
            ast.fix_missing_locations(mutated)
            try:
                code = ast.unparse(mutated)
            except Exception:
                continue
            mutants.append(Mutation(kind=kind, description=transformer.mutation_desc,
                                    source=code, index=len(mutants)))
    return mutants


def _count_sites(tree: ast.Module, cls: type) -> int:
    """Hitung jumlah situs potensial dengan pass pertama (counter sangat besar)."""
    counter = _MutationCounter(10**9)
    transformer = cls(counter)
    transformer.visit(tree)
    # situs valid = jumlah dekremen selama pass penghitungan
    return 10**9 - counter.remaining


@dataclass
class MutationTestResult:
    """Ringkasan sesi mutation testing."""
    total: int = 0
    killed: int = 0
    survived: int = 0
    survived_mutants: List[Mutation] = field(default_factory=list)

    @property
    def score(self) -> float:
        """Mutation score = killed / total (0 jika tak ada mutant)."""
        return self.killed / self.total if self.total else 0.0


def run_mutation_testing(
    module_source: str,
    module_name: str,
    test_cmd: Union[str, Sequence[str]],
    workdir: Optional[Path] = None,
    timeout: float = 30.0,
    test_callable: Optional[Callable[[], bool]] = None,
) -> MutationTestResult:
    """
    Jalankan mutation testing: tulis mutant ke salinan sementara, jalankan test.

    Args:
        module_source: source code modul yang dimutasi.
        module_name: nama file modul (mis. "calc.py").
        test_cmd: perintah test; exit 0 berarti test LULUS (mutant selamat).
        workdir: direktori kerja (dibuat bila None); test_cmd dijalankan di sana.
        test_callable: alternatif tanpa subprocess; return True = lulus.
    """
    mutants = generate_mutants(module_source)
    result = MutationTestResult(total=len(mutants))
    import tempfile
    owned: Optional["tempfile.TemporaryDirectory"] = None
    if workdir is None:
        owned = tempfile.TemporaryDirectory(prefix="mutmut-")
        tmp = Path(owned.name)
    else:
        tmp = Path(workdir)
    tmp.mkdir(parents=True, exist_ok=True)
    argv = [test_cmd] if isinstance(test_cmd, str) else list(test_cmd)

    try:
        for mutant in mutants:
            (tmp / module_name).write_text(mutant.source, encoding="utf-8")
            passed: bool
            if test_callable is not None:
                passed = bool(test_callable())
            else:
                proc = subprocess.run(argv, cwd=tmp, capture_output=True,
                                      text=True, timeout=timeout)
                passed = proc.returncode == 0
            if passed:
                result.survived += 1
                result.survived_mutants.append(mutant)
            else:
                result.killed += 1
    finally:
        if owned is not None:
            owned.cleanup()
    return result


def mutation_report(result: MutationTestResult, module_name: str = "module") -> str:
    """Laporan mutant selamat + skor mutasi."""
    lines = [
        f"=== Mutation Testing: {module_name} ===",
        f"total mutant : {result.total}",
        f"killed       : {result.killed}",
        f"survived     : {result.survived}",
        f"mutation score: {result.score:.1%}",
    ]
    if result.survived_mutants:
        lines.append("\nMutant yang selamat (test lemah di area ini):")
        for m in result.survived_mutants[:10]:
            lines.append(f"  - [{m.kind}] {m.description}")
    return "\n".join(lines)
