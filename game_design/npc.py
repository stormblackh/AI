"""
NPC Otonom: Behavior Tree Bermemori & Graf Dialog Bercabang Dinamis.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation), Teknik 16.3: Memory-Driven Autonomous NPC Behavior Trees — node
Sequence/Selector/Parallel/Decorator/Leaf dengan semantik tick(), blackboard,
memori episodik + rutinitas harian + relasi ke pemain, seleksi aksi
utility-driven. Teknik 16.6: Dynamic Narrative & Branching Dialogue Graph —
node dialog bersyarat + efek, edge pilihan, store variabel, tracer
playthrough, ekspor JSON gaya Ink/Yarn.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

# --- Teknik 16.3 — Behavior Tree ---
class Status(Enum):
    """Status node behavior tree: SUCCESS / FAILURE / RUNNING."""
    SUCCESS = "success"
    FAILURE = "failure"
    RUNNING = "running"

class Blackboard:
    """Papan data bersama tree; menyimpan clock untuk decorator Cooldown."""

    def __init__(self, data: Optional[Dict[str, Any]] = None) -> None:
        self.data: Dict[str, Any] = dict(data or {})
        self.clock: float = 0.0

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value

    def has(self, key: str) -> bool:
        return key in self.data

    def advance(self, dt: float) -> None:
        self.clock += dt  # majukan jam tree (dipanggil tiap frame)

class BTNode:
    """Node dasar: tick(blackboard) -> Status; reset() menghapus state internal."""

    def tick(self, bb: Blackboard) -> Status:
        raise NotImplementedError

    def reset(self) -> None:
        return None

class Leaf(BTNode):
    """Leaf aksi (mengembalikan Status) — callable dibungkus agar serial-friendly."""
    def __init__(self, fn: Callable[[Blackboard], Status], name: str = "leaf") -> None:
        self.fn, self.name = fn, name

    def tick(self, bb: Blackboard) -> Status:
        return self.fn(bb)

class Condition(BTNode):
    """Leaf kondisi: SUCCESS bila predicate true."""
    def __init__(self, fn: Callable[[Blackboard], bool], name: str = "cond") -> None:
        self.fn, self.name = fn, name

    def tick(self, bb: Blackboard) -> Status:
        return Status.SUCCESS if self.fn(bb) else Status.FAILURE

class Sequence(BTNode):
    """AND: gagal bila ada anak FAILURE; RUNNING menghentikan evaluasi saat itu."""
    def __init__(self, children: List[BTNode], name: str = "sequence") -> None:
        self.children, self.name = children, name

    def tick(self, bb: Blackboard) -> Status:
        for c in self.children:
            s = c.tick(bb)
            if s is not Status.SUCCESS:
                return s
        return Status.SUCCESS

    def reset(self) -> None:
        [c.reset() for c in self.children]

class Selector(BTNode):
    """OR: berhasil bila ada anak SUCCESS (fallback)."""
    def __init__(self, children: List[BTNode], name: str = "selector") -> None:
        self.children, self.name = children, name

    def tick(self, bb: Blackboard) -> Status:
        for c in self.children:
            s = c.tick(bb)
            if s is not Status.FAILURE:
                return s
        return Status.FAILURE

    def reset(self) -> None:
        [c.reset() for c in self.children]

class Parallel(BTNode):
    """Tick SEMUA anak; threshold keberhasilan/kegagalan menentukan hasil."""
    def __init__(self, children: List[BTNode], success_threshold: int = 1,
                 failure_threshold: int = 1, name: str = "parallel") -> None:
        self.children, self.name = children, name
        self.success_threshold = success_threshold
        self.failure_threshold = failure_threshold

    def tick(self, bb: Blackboard) -> Status:
        n_ok = n_fail = 0
        for c in self.children:
            s = c.tick(bb)
            if s is Status.SUCCESS:
                n_ok += 1
            elif s is Status.FAILURE:
                n_fail += 1
        if n_fail >= self.failure_threshold:
            return Status.FAILURE
        if n_ok >= self.success_threshold:
            return Status.SUCCESS
        return Status.RUNNING

    def reset(self) -> None:
        [c.reset() for c in self.children]

class Decorator(BTNode):
    """Node ber satu anak; subclass mengubah hasil tick anak."""
    def __init__(self, child: BTNode, name: str = "decorator") -> None:
        self.child, self.name = child, name

    def tick(self, bb: Blackboard) -> Status:
        raise NotImplementedError

    def reset(self) -> None:
        self.child.reset()

class Inverter(Decorator):
    """Membalik SUCCESS <-> FAILURE; RUNNING diteruskan."""
    def tick(self, bb: Blackboard) -> Status:
        s = self.child.tick(bb)
        if s is Status.SUCCESS:
            return Status.FAILURE
        if s is Status.FAILURE:
            return Status.SUCCESS
        return Status.RUNNING

class Succeeder(Decorator):
    """Selalu SUCCESS (menelan kegagalan anak), kecuali anak RUNNING."""
    def tick(self, bb: Blackboard) -> Status:
        s = self.child.tick(bb)
        return Status.SUCCESS if s is not Status.RUNNING else Status.RUNNING

class Repeater(Decorator):
    """Ulangi anak n kali (lintas tick); gagal cepat bila anak FAILURE."""
    def __init__(self, child: BTNode, times: int = 2, name: str = "repeater") -> None:
        super().__init__(child, name)
        self.times = max(1, times)
        self._done = 0

    def tick(self, bb: Blackboard) -> Status:
        s = self.child.tick(bb)
        if s is Status.FAILURE:
            self._done = 0
            return Status.FAILURE
        if s is Status.SUCCESS:
            self._done += 1
            if self._done >= self.times:
                self._done = 0
                return Status.SUCCESS
        return Status.RUNNING

    def reset(self) -> None:
        self._done = 0
        self.child.reset()

class Cooldown(Decorator):
    """Blokir anak (FAILURE) selama durasi cooldown berjalan (pakai bb.clock)."""
    def __init__(self, child: BTNode, seconds: float = 1.0, name: str = "cooldown") -> None:
        super().__init__(child, name)
        self.seconds = seconds
        self._last: Optional[float] = None

    def tick(self, bb: Blackboard) -> Status:
        now = bb.clock
        if self._last is None or (now - self._last) >= self.seconds:
            self._last = now
            return self.child.tick(bb)
        return Status.FAILURE

    def reset(self) -> None:
        self._last = None
        self.child.reset()

class BehaviorTree:
    """Pembungkus root node: tick + reset massal."""
    def __init__(self, root: BTNode) -> None:
        self.root = root

    def tick(self, bb: Blackboard) -> Status:
        return self.root.tick(bb)

    def reset(self) -> None:
        self.root.reset()

# --- Teknik 16.3 — Memori NPC: episodik, rutinitas harian, relasi ke pemain ---
@dataclass
class MemoryEvent:
    """Satu kenangan episodik dengan kepentingan (penting = mudah diingat)."""
    t: float
    kind: str
    content: str
    importance: float  # 0..1

class NPCMemory:
    """Memori jangka panjang NPC: event + jadwal harian + afinitas pemain."""

    DEFAULT_ROUTINE: Dict[int, str] = {6: "sarapan", 8: "bekerja", 12: "makan_siang",
                                       14: "bekerja", 18: "istirahat", 21: "tidur"}
    INTERACT_DELTA: Dict[str, float] = {"gift": 10.0, "greet": 2.0, "trade": 5.0,
                                        "insult": -15.0, "attack": -40.0, "quest_help": 12.0}

    def __init__(self, routine: Optional[Dict[int, str]] = None,
                 halflife_hours: float = 48.0) -> None:
        self.events: List[MemoryEvent] = []
        self.routine: Dict[int, str] = {**self.DEFAULT_ROUTINE, **(routine or {})}
        self.halflife = halflife_hours
        self.player_affinity: float = 0.0  # -100 (musuh) .. +100 (sahabat)

    def record(self, t: float, kind: str, content: str, importance: float = 0.5) -> MemoryEvent:
        ev = MemoryEvent(t=t, kind=kind, content=content,
                         importance=max(0.0, min(1.0, importance)))
        self.events.append(ev)
        return ev

    def recall(self, n: int = 5, now: Optional[float] = None,
               min_importance: float = 0.0) -> List[MemoryEvent]:
        """Ingat n event terkuat: skor = importance * 2^(-umur/halflife)."""
        if not self.events:
            return []
        t_now = now if now is not None else self.events[-1].t
        scored = [(e.importance * (2.0 ** (-max(0.0, t_now - e.t) / self.halflife)), e)
                  for e in self.events if e.importance >= min_importance]
        scored.sort(key=lambda pair: (-pair[0], pair[1].t))
        return [e for _, e in scored[:n]]

    def activity_at(self, hour: int) -> str:
        return self.routine.get(hour % 24, "idle")  # rutin jam 0-23

    def interact(self, kind: str, t: Optional[float] = None) -> float:
        """Interaksi dengan pemain menggeser afinitas + terekam di memori."""
        delta = self.INTERACT_DELTA.get(kind, 0.0)
        self.player_affinity = max(-100.0, min(100.0, self.player_affinity + delta))
        t_now = t if t is not None else (self.events[-1].t + 1.0 if self.events else 0.0)
        self.record(t_now, "interaksi_pemain", kind, importance=min(1.0, abs(delta) / 40.0))
        return self.player_affinity

    def relationship_label(self) -> str:
        """Label relasi dari skor afinitas."""
        a = self.player_affinity
        if a <= -40:
            return "musuh"
        if a <= -10:
            return "dingin"
        if a < 10:
            return "netral"
        return "ramah" if a < 40 else "sahabat"

# --- Teknik 16.3 — Seleksi aksi utility-driven ---
@dataclass
class UtilityAction:
    """Kandidat aksi dengan fungsi skor utility(blackboard) -> float."""
    name: str
    score: Callable[[Blackboard], float]

def select_utility_action(actions: List[UtilityAction], bb: Blackboard
                          ) -> Tuple[UtilityAction, List[Tuple[str, float]]]:
    """Pilih aksi skor tertinggi; kembalikan juga tabel skor untuk debugging."""
    scores = [(a.name, float(a.score(bb))) for a in actions]
    best = max(actions, key=lambda a: float(a.score(bb)))
    return best, scores

def make_villager_actions() -> List[UtilityAction]:
    """Contoh set aksi NPC desa (untuk demo/testing)."""
    return [UtilityAction("serang", lambda bb: 0.9 if bb.get("player_menyerang") else 0.05),
            UtilityAction("kabur", lambda bb: 0.2 + 0.7 * (1.0 - min(1.0, bb.get("hp", 100) / 100.0))),
            UtilityAction("bekerja", lambda bb: 0.6 if bb.get("sedang_bekerja") else 0.2),
            UtilityAction("obrol", lambda bb: min(1.0, bb.get("affinity", 0) / 100.0))]

# --- Teknik 16.6 — Graf dialog bercabang dinamis ---
_OPS: Dict[str, Any] = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b,
                         "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
                         ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}

@dataclass
class DialogueCondition:
    """Syarat pilihan: variabel dibandingkan nilai (serializable, murni data)."""
    var: str
    op: str  # == != < <= > >=
    value: Any = 0

    def check(self, store: Dict[str, Any]) -> bool:
        return bool(_OPS[self.op](store.get(self.var, 0), self.value))

@dataclass
class DialogueEffect:
    """Efek pilihan terhadap store variabel: set (tulis) atau add (tambah)."""
    var: str
    op: str  # "set" | "add"
    value: Any = 0

    def apply(self, store: Dict[str, Any]) -> None:
        if self.op == "add":
            store[self.var] = store.get(self.var, 0) + self.value
        else:
            store[self.var] = self.value

@dataclass
class DialogueChoice:
    """Edge graf: teks pilihan + tujuan + syarat + efek."""
    text: str
    next_id: Optional[str] = None
    condition: Optional[DialogueCondition] = None
    effects: List[DialogueEffect] = field(default_factory=list)

@dataclass
class DialogueNode:
    """Node graf: pembicara + teks + daftar pilihan (kosong = akhir percakapan)."""
    id: str
    speaker: str
    text: str
    choices: List[DialogueChoice] = field(default_factory=list)

class DialogueGraph:
    """Graf dialog dengan store variabel, tracer playthrough, ekspor JSON."""

    def __init__(self, variables: Optional[Dict[str, Any]] = None) -> None:
        self.nodes: Dict[str, DialogueNode] = {}
        self.store: Dict[str, Any] = dict(variables or {})

    def add_node(self, node: DialogueNode) -> None:
        self.nodes[node.id] = node

    def available_choices(self, node_id: str) -> List[DialogueChoice]:
        """Pilihan node yang syaratnya lolos terhadap store saat ini."""
        return [c for c in self.nodes[node_id].choices
                if c.condition is None or c.condition.check(self.store)]

    def play(self, start_id: str, chooser: Optional[Callable[
            [DialogueNode, List[DialogueChoice]], DialogueChoice]] = None,
            max_steps: int = 32) -> Dict[str, Any]:
        """Jalankan satu playthrough; tracer merekam node, pilihan, dan efek."""
        trace: List[Dict[str, Any]] = []
        current: Optional[str] = start_id
        steps = 0
        while current is not None and current in self.nodes and steps < max_steps:
            node = self.nodes[current]
            steps += 1
            entry: Dict[str, Any] = {"node": node.id, "speaker": node.speaker,
                                     "text": node.text, "choice": None, "effects": []}
            trace.append(entry)
            choices = self.available_choices(node.id)
            if not choices:
                current = None
                break
            pick = chooser(node, choices) if chooser else choices[0]
            entry["choice"] = pick.text
            for eff in pick.effects:
                eff.apply(self.store)
                entry["effects"].append(asdict(eff))
            current = pick.next_id
        return {"trace": trace, "variables": dict(self.store),
                "steps": steps, "ended": current is None}

    def export_json(self) -> str:
        """Ekspor graf (gaya Ink/Yarn-ish: node + pilihan + variabel) ke JSON."""
        return json.dumps({
            "format": "game_design.dialogue/1 (ink-yarn-ish)",
            "variables": self.store,
            "nodes": [{"id": n.id, "speaker": n.speaker, "text": n.text,
                       "choices": [{"text": c.text, "next": c.next_id,
                                    "condition": asdict(c.condition) if c.condition else None,
                                    "effects": [asdict(e) for e in c.effects]}
                                   for c in n.choices]}
                      for n in self.nodes.values()],
        }, ensure_ascii=False, indent=1)

def make_example_dialogue() -> DialogueGraph:
    """Graf contoh: tetua desa memberi quest; hadiah tergantung afinitas."""
    g = DialogueGraph({"affinity": 10, "quest_done": 0})
    g.add_node(DialogueNode("start", "Tetua", "Selamat datang, petualang!", [
        DialogueChoice("Ada tugas untukku?", "quest"),
        DialogueChoice("Pergi saja", None)]))
    g.add_node(DialogueNode("quest", "Tetua", "Bunuh 5 goblin di hutan timur.", [
        DialogueChoice("Akan kuselesaikan.", "gate",
                       effects=[DialogueEffect("quest_done", "add", 1)])]))
    g.add_node(DialogueNode("gate", "Tetua", "Kau telah kembali. Ambillah ini.", [
        DialogueChoice("Terima hadiah", "reward", condition=DialogueCondition("affinity", ">=", 5),
                       effects=[DialogueEffect("affinity", "add", 5)]),
        DialogueChoice("Mungkin nanti", None)]))
    g.add_node(DialogueNode("reward", "Tetua", "Semoga pedang ini berguna!", []))
    return g
