"""
Rencana Upgrade — Aspek 2 (Reasoning & Planning),
Teknik 2.5: Monte Carlo Tree Search Planning

MCTS generik:
- Node dengan state, selection UCB1, expansion, rollout policy pluggable
  (default: heuristik random),
- backpropagation, budget berdasarkan iterasi/waktu,
- interface problem generik (legal_actions/apply/is_terminal/reward),
- demo: puzzle n-langkah (sliding puzzle 3x3 dari posisi teracak ringan,
  dicek keterselesaianannya via paritas inversi) + puzzle angka,
  deterministik dengan seed.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

__all__ = ["MCTSProblem", "MCTSNode", "MCTS", "SlidingPuzzle", "NumberPath"]


class MCTSProblem:
    """Interface problem untuk MCTS (subclass wajib mengimplementasikan)."""

    def initial_state(self) -> Any:
        """State awal."""
        raise NotImplementedError

    def legal_actions(self, state: Any) -> List[Any]:
        """Aksi legal pada state."""
        raise NotImplementedError

    def apply(self, state: Any, action: Any) -> Any:
        """State baru hasil aksi (state dianggap immutable)."""
        raise NotImplementedError

    def is_terminal(self, state: Any) -> bool:
        """True bila state terminal."""
        raise NotImplementedError

    def reward(self, state: Any) -> float:
        """Reward terminal (1 menang, 0 kalah; boleh parsial)."""
        raise NotImplementedError

    def heuristic(self, state: Any) -> Optional[Any]:
        """Heuristik memilih aksi saat rollout (None = random)."""
        return None


@dataclass
class MCTSNode:
    """Node pohon pencarian."""
    state: Any
    parent: Optional["MCTSNode"] = None
    action_from_parent: Any = None
    children: List["MCTSNode"] = field(default_factory=list)
    untried: List[Any] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0

    def ucb1(self, explore: float = 1.41) -> float:
        """Skor UCB1 node (inf bila belum pernah dikunjungi)."""
        if self.visits == 0:
            return float("inf")
        return (self.value / self.visits
                + explore * math.sqrt(math.log(self.parent.visits + 1) / self.visits))


class MCTS:
    """
    Monte Carlo Tree Search generik.

    Usage:
        mcts = MCTS(problem, seed=42)
        best_actions, stats = mcts.search(max_iterations=2000)
    """

    def __init__(self, problem: MCTSProblem, seed: int = 0,
                 explore: float = 1.41) -> None:
        self.problem = problem
        self.rng = random.Random(seed)
        self.explore = explore
        self.root: Optional[MCTSNode] = None
        self.best_terminal: Optional[MCTSNode] = None  # node terminal reward ≥ 1

    # ---------------- tahapan ----------------
    def _select(self, node: MCTSNode) -> MCTSNode:
        """Turun ke leaf dengan UCB1 terbaik."""
        while node.children and not node.untried:
            node = max(node.children, key=lambda c: c.ucb1(self.explore))
        return node

    def _expand(self, node: MCTSNode) -> MCTSNode:
        """Ekspansi satu aksi yang belum dicoba."""
        if node.untried:
            action = node.untried.pop(self.rng.randrange(len(node.untried)))
            child = MCTSNode(state=self.problem.apply(node.state, action),
                             parent=node, action_from_parent=action,
                             untried=self.problem.legal_actions(
                                 self.problem.apply(node.state, action)))
            node.children.append(child)
            return child
        return node

    def _rollout(self, state: Any, max_depth: int = 60) -> float:
        """Simulasi sampai terminal (atau batas kedalaman) dengan policy pluggable."""
        cur = state
        for _ in range(max_depth):
            if self.problem.is_terminal(cur):
                return self.problem.reward(cur)
            actions = self.problem.legal_actions(cur)
            if not actions:
                return 0.0
            hint = self.problem.heuristic(cur)
            # heuristik dipakai 70% waktu untuk konvergensi lebih cepat
            action = hint if (hint in actions and self.rng.random() < 0.7) \
                else self.rng.choice(actions)
            cur = self.problem.apply(cur, action)
        # kedalaman habis: reward parsial (mendekati solusi lebih baik)
        return self.problem.reward(cur) * 0.5 if not self.problem.is_terminal(cur) \
            else self.problem.reward(cur)

    def _backprop(self, node: MCTSNode, reward: float) -> None:
        """Propagasi reward ke atas sampai root."""
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent

    # ---------------- pencarian ----------------
    def search(self, max_iterations: int = 2000,
               time_budget: float = 10.0) -> Tuple[List[Any], Dict[str, Any]]:
        """
        Cari urutan aksi menuju terminal reward maksimal.
        Return (aksi terbaik per langkah dari root, statistik).
        """
        start = time.time()
        root_state = self.problem.initial_state()
        self.root = MCTSNode(state=root_state, untried=self.problem.legal_actions(root_state))
        iterations = 0

        while iterations < max_iterations and (time.time() - start) < time_budget:
            iterations += 1
            leaf = self._select(self.root)
            # terminal langsung: backprop reward terminal
            if self.problem.is_terminal(leaf.state):
                reward = self.problem.reward(leaf.state)
                self._backprop(leaf, reward)
                if reward >= 1.0 and leaf is not self.root \
                        and (self.best_terminal is None
                             or self._depth(leaf) < self._depth(self.best_terminal)):
                    self.best_terminal = leaf  # solusi terpendek sejauh ini
                continue
            child = self._expand(leaf)
            if self.problem.is_terminal(child.state) \
                    and self.problem.reward(child.state) >= 1.0 \
                    and (self.best_terminal is None
                         or self._depth(child) < self._depth(self.best_terminal)):
                self.best_terminal = child
            reward = self._rollout(child.state)
            self._backprop(child, reward)

        # rekonstruksi jalur: dari terminal terbaik ke root (pasti valid)
        actions: List[Any] = []
        solved = False
        node = self.best_terminal
        if node is not None:
            solved = True
            while node.parent is not None:
                actions.append(node.action_from_parent)
                node = node.parent
            actions.reverse()
        else:
            # belum ketemu solusi: ikuti anak dengan kunjungan terbanyak (best effort)
            node = self.root
            while node.children:
                best = max(node.children, key=lambda c: (c.visits, c.value))
                actions.append(best.action_from_parent)
                node = best
                if len(actions) > 100:  # pengaman
                    break
        stats = {"iterations": iterations, "nodes": self._count(self.root),
                 "solved": solved, "path_len": len(actions)}
        return actions, stats

    @staticmethod
    def _depth(node: MCTSNode) -> int:
        """Kedalaman node dari root."""
        d = 0
        while node.parent is not None:
            d += 1
            node = node.parent
        return d

    @staticmethod
    def _count(node: MCTSNode) -> int:
        """Hitung total node dalam pohon."""
        return 1 + sum(MCTS._count(c) for c in node.children)


# ---------------- demo problem 1: sliding puzzle 3x3 ----------------

class SlidingPuzzle(MCTSProblem):
    """Sliding puzzle 3x3; state = tuple 9 nilai (0 = kosong)."""

    GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)
    _NEIGHBORS = {0: (1, 3), 1: (0, 2, 4), 2: (1, 5),
                  3: (0, 4, 6), 4: (1, 3, 5, 7), 5: (2, 4, 8),
                  6: (3, 7), 7: (4, 6, 8), 8: (5, 7)}

    def __init__(self, scramble_moves: int = 6, seed: int = 1) -> None:
        self._initial = self._scramble(scramble_moves, seed)

    @staticmethod
    def solvable(state: Sequence[int]) -> bool:
        """Keterselesaian 3x3: jumlah inversi harus genap."""
        tiles = [t for t in state if t != 0]
        inv = sum(1 for i in range(len(tiles))
                  for j in range(i + 1, len(tiles)) if tiles[i] > tiles[j])
        return inv % 2 == 0

    def _scramble(self, moves: int, seed: int) -> Tuple[int, ...]:
        """Acak dari GOAL dengan langkah random (dijamin solvable)."""
        rng = random.Random(seed)
        state = list(self.GOAL)
        for _ in range(moves):
            blank = state.index(0)
            choices = self._NEIGHBORS[blank]
            pick = rng.choice(choices)
            state[blank], state[pick] = state[pick], state[blank]
        return tuple(state)

    def initial_state(self) -> Tuple[int, ...]:
        return self._initial

    def legal_actions(self, state: Any) -> List[int]:
        """Aksi = index tile yang bisa digeser ke kotak kosong."""
        blank = state.index(0)
        return list(self._NEIGHBORS[blank])

    def apply(self, state: Any, action: int) -> Tuple[int, ...]:
        lst = list(state)
        blank = lst.index(0)
        lst[blank], lst[action] = lst[action], lst[blank]
        return tuple(lst)

    def is_terminal(self, state: Any) -> bool:
        return tuple(state) == self.GOAL

    def reward(self, state: Any) -> float:
        return 1.0 if tuple(state) == self.GOAL else 0.0

    def manhattan(self, state: Any) -> int:
        """Total jarak Manhattan tile dari posisi goal (untuk heuristik)."""
        dist = 0
        for idx, tile in enumerate(state):
            if tile == 0:
                continue
            goal_idx = self.GOAL.index(tile)
            dist += abs(idx % 3 - goal_idx % 3) + abs(idx // 3 - goal_idx // 3)
        return dist

    def heuristic(self, state: Any) -> Optional[int]:
        """Pilih aksi yang paling menurunkan jarak Manhattan."""
        best_action, best_score = None, None
        for a in self.legal_actions(state):
            score = self.manhattan(self.apply(state, a))
            if best_score is None or score < best_score:
                best_action, best_score = a, score
        return best_action


# ---------------- demo problem 2: number path ----------------

class NumberPath(MCTSProblem):
    """Puzzle angka: mulai dari `start`, aksi +k/-k (k ∈ steps),
    capai tepat `target` dalam ≤ max_moves langkah (tanpa negatif)."""

    def __init__(self, start: int = 0, target: int = 10,
                 steps: Tuple[int, ...] = (1, 2, 3, 4),
                 max_moves: int = 8) -> None:
        self.start = start
        self.target = target
        self.steps = steps
        self.max_moves = max_moves
        self._state0 = (start, 0)

    def initial_state(self) -> Tuple[int, int]:
        return self._state0

    def legal_actions(self, state: Any) -> List[Tuple[str, int]]:
        value, moves = state
        acts: List[Tuple[str, int]] = []
        if moves >= self.max_moves:
            return acts
        for k in self.steps:
            if value + k <= self.target:
                acts.append(("+", k))
            if value - k >= 0:
                acts.append(("-", k))
        return acts

    def apply(self, state: Any, action: Any) -> Tuple[int, int]:
        op, k = action
        value, moves = state
        new_val = value + k if op == "+" else value - k
        return (new_val, moves + 1)

    def is_terminal(self, state: Any) -> bool:
        value, moves = state
        return value == self.target or moves >= self.max_moves

    def reward(self, state: Any) -> float:
        value, _ = state
        # reward penuh saat tepat sampai target; parsial = kedekatan
        return 1.0 if value == self.target else max(0.0, 1 - abs(value - self.target) / self.target)

    def heuristic(self, state: Any) -> Optional[Tuple[str, int]]:
        """Selalu mendekat: +k terbesar yang tidak overshoot."""
        value, moves = state
        if moves >= self.max_moves:
            return None
        for k in sorted(self.steps, reverse=True):
            if value + k <= self.target:
                return ("+", k)
        return None
