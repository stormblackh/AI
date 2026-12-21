"""
Rencana Upgrade — Aspek 1 (Orkestrasi Multi-Agent),
Teknik 1.12: Auction-Based Dynamic Task Bidding

Lelang tugas dinamis antar agent:
- task diumumkan dengan skill wajib + budget,
- agent mengajukan bid (skor kecocokan skill, kuota RPM tersedia,
  beban EWMA, biaya),
- fungsi scoring gabungan, pemenang ditetapkan,
- re-auction saat timeout/kegagalan pemenang (pemenang gagal di-blacklist
  untuk ronde itu),
- history log lelang; seluruhnya murni (simulation-friendly).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["TaskSpec", "Bid", "AuctionResult", "TaskAuction", "AuctionHistory"]


@dataclass
class TaskSpec:
    """Tugas yang dilelang."""
    task_id: str
    title: str
    required_skills: List[str]
    budget: float                       # biaya maksimum yang disetujui
    max_latency_s: float = 60.0         # SLA lelang


@dataclass
class Bid:
    """Penawaran satu agent."""
    agent_id: str
    skills: List[str]
    skill_match: float                  # 0..1 kecocokan skill terhadap task
    rpm_available: int                  # kuota request/menit tersisa
    ewma_load: float                    # beban rata-rata EWMA 0..1
    cost: float                         # harga yang diajukan
    eta_s: float = 30.0                 # estimasi selesai

    def __post_init__(self) -> None:
        if self.cost <= 0:
            raise ValueError(f"bid {self.agent_id}: cost harus > 0")


def score_bid(bid: Bid, task: TaskSpec,
              w_skill: float = 0.4, w_quota: float = 0.2,
              w_load: float = 0.2, w_cost: float = 0.2) -> float:
    """
    Skor bid 0..1 (makin tinggi makin baik):
    - skill_match langsung,
    - kuota dinormalisasi (rpm/60, capped 1),
    - beban mengurangi skor,
    - biaya relatif terhadap budget (≤ budget wajib, di bawah budget = untung).
    """
    if bid.cost > task.budget:
        return -1.0  # over budget = tidak valid
    quota_score = min(1.0, bid.rpm_available / 60.0)
    load_penalty = 1.0 - min(1.0, max(0.0, bid.ewma_load))
    cost_score = 1.0 - (bid.cost / task.budget)  # makin murah makin tinggi
    return (w_skill * bid.skill_match + w_quota * quota_score
            + w_load * load_penalty + w_cost * cost_score)


@dataclass
class AuctionResult:
    """Hasil satu ronde lelang."""
    task_id: str
    winner: Optional[str] = None
    winning_score: float = -1.0
    winning_cost: float = 0.0
    bids: List[Tuple[str, float]] = field(default_factory=list)  # (agent, skor)
    status: str = "open"               # open | awarded | re-auction | failed
    round_no: int = 1


class AuctionHistory:
    """Log seluruh lelang (append-only, in-memory)."""

    def __init__(self) -> None:
        self.entries: List[Dict] = []

    def log(self, result: AuctionResult, note: str = "") -> None:
        """Catat satu hasil ronde lelang."""
        self.entries.append({
            "ts": time.time(),
            "task_id": result.task_id,
            "round": result.round_no,
            "winner": result.winner,
            "score": round(result.winning_score, 4),
            "cost": result.winning_cost,
            "status": result.status,
            "n_bids": len(result.bids),
            "note": note,
        })

    def winners(self) -> Dict[str, int]:
        """Distribusi kemenangan per agent."""
        out: Dict[str, int] = {}
        for e in self.entries:
            if e["winner"]:
                out[e["winner"]] = out.get(e["winner"], 0) + 1
        return out

    def summary(self) -> str:
        """Ringkasan teks history."""
        if not self.entries:
            return "belum ada lelang"
        total = len({e["task_id"] for e in self.entries})
        return (f"{len(self.entries)} ronde lelang untuk {total} task; "
                f"pemenang: {self.winners() or '-'}")


class TaskAuction:
    """
    Mesin lelang satu task multi-ronde.

    Usage:
        auction = TaskAuction(task, history)
        result = auction.run_round(bids)
        # pemenang gagal →
        result2 = auction.run_round(bids_lagi)   # pemenang lama di-blacklist
    """

    def __init__(self, task: TaskSpec, history: Optional[AuctionHistory] = None,
                 max_rounds: int = 3,
                 weights: Optional[Dict[str, float]] = None) -> None:
        self.task = task
        self.history = history or AuctionHistory()
        self.max_rounds = max_rounds
        self.weights = weights or {}
        self.round_no = 0
        self.blacklist: List[str] = []       # pemenang yang gagal
        self.last_result: Optional[AuctionResult] = None

    def run_round(self, bids: Sequence[Bid]) -> AuctionResult:
        """Jalankan satu ronde lelang dan tetapkan pemenang."""
        self.round_no += 1
        result = AuctionResult(task_id=self.task.task_id, round_no=self.round_no)
        for bid in bids:
            if bid.agent_id in self.blacklist:
                continue  # agent gagal sebelumnya tidak boleh menang ronde ini
            s = score_bid(bid, self.task, **self.weights)
            result.bids.append((bid.agent_id, round(s, 4)))
            if s > result.winning_score and s >= 0:
                result.winning_score = s
                result.winner = bid.agent_id
                result.winning_cost = bid.cost
        result.status = "awarded" if result.winner else (
            "re-auction" if self.round_no < self.max_rounds else "failed")
        self.last_result = result
        self.history.log(result, note=f"blacklist={self.blacklist}")
        return result

    def report_failure(self, agent_id: Optional[str] = None) -> None:
        """Tandai pemenang gagal → blacklist untuk ronde berikutnya."""
        agent = agent_id or (self.last_result.winner if self.last_result else None)
        if agent and agent not in self.blacklist:
            self.blacklist.append(agent)

    def expired(self, elapsed_s: float) -> bool:
        """True bila lelang melewati SLA (pemicu re-auction timeout)."""
        return elapsed_s > self.task.max_latency_s


def simulate_auction(task: TaskSpec, agents: Sequence[Dict],
                     rounds: int = 3) -> List[AuctionResult]:
    """
    Helper simulasi: setiap agent digambarkan dict
    {agent_id, skills, rpm_available, ewma_load, cost, fail_prob?}.
    Pemenang ronde n "gagal" (fail_prob) → re-auction.
    """
    import random

    rng = random.Random(len(agents))
    history = AuctionHistory()
    auction = TaskAuction(task, history, max_rounds=rounds)
    results: List[AuctionResult] = []
    for _ in range(rounds):
        bids = [Bid(agent_id=a["agent_id"],
                    skills=a.get("skills", []),
                    skill_match=a.get("skill_match", 0.5),
                    rpm_available=a.get("rpm_available", 30),
                    ewma_load=a.get("ewma_load", 0.3),
                    cost=a.get("cost", task.budget * 0.5))
                for a in agents]
        result = auction.run_round(bids)
        results.append(result)
        if result.status == "awarded":
            winner = next(a for a in agents if a["agent_id"] == result.winner)
            if rng.random() < winner.get("fail_prob", 0.0):
                auction.report_failure()  # gagal → ronde berikutnya
                continue
            break
    return results
