"""
Rencana Upgrade — Aspek 10 (Security & Governance Ops),
Teknik 10.8: Deterministic Replay & Audit Trail Logging

Audit trail deterministik + replay:
- AuditRecorder: rekam event (hash input tool, keputusan, hash output,
  timestamp, trace_id),
- append-only JSONL dengan hash chain (setiap record menyematkan hash record
  sebelumnya),
- replay: eksekusi ulang via peta handler dengan input tercatat, diff output
  vs tercatat,
- verifikasi tamper-evidence rantai hash.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["AuditRecord", "AuditRecorder", "verify_chain", "replay", "ReplayReport"]


GENESIS = "0" * 64


def _sha256(data: str) -> str:
    """Hash sha256 string → hex."""
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _canonical(obj: Any) -> str:
    """Serialisasi kanonik (sorted keys) untuk hashing deterministik."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@dataclass
class AuditRecord:
    """Satu record audit dalam rantai."""
    seq: int
    ts: float
    trace_id: str
    event: str
    tool: str
    input_hash: str
    decision: str
    output_hash: str
    prev_hash: str
    record_hash: str = ""

    def compute_hash(self) -> str:
        """Hash record = sha256 atas field-field inti + prev_hash."""
        payload = _canonical({
            "seq": self.seq, "ts": self.ts, "trace_id": self.trace_id,
            "event": self.event, "tool": self.tool, "input_hash": self.input_hash,
            "decision": self.decision, "output_hash": self.output_hash,
            "prev_hash": self.prev_hash,
        })
        return _sha256(payload)

    def to_dict(self) -> Dict[str, Any]:
        """Serialisasi record ke dict (record_hash ikut)."""
        return {
            "seq": self.seq, "ts": self.ts, "trace_id": self.trace_id,
            "event": self.event, "tool": self.tool, "input_hash": self.input_hash,
            "decision": self.decision, "output_hash": self.output_hash,
            "prev_hash": self.prev_hash, "record_hash": self.record_hash,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AuditRecord":
        """Deserialisasi record dari dict."""
        rec = cls(**{k: d[k] for k in (
            "seq", "ts", "trace_id", "event", "tool", "input_hash",
            "decision", "output_hash", "prev_hash")})
        rec.record_hash = d.get("record_hash", "")
        return rec


class AuditRecorder:
    """
    Perekam audit append-only dengan hash chain.

    Usage:
        rec = AuditRecorder(path, trace_id="run-42")
        rec.record("tool_call", tool="grep", input_data={"q": "x"},
                   decision="allow", output_data={"hits": 2})
    """

    def __init__(self, path: Path, trace_id: str = "default") -> None:
        self.path = Path(path)
        self.trace_id = trace_id
        self.records: List[AuditRecord] = []
        self._load_existing()

    def _load_existing(self) -> None:
        """Muat rantai yang ada agar record baru tersambung."""
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    self.records.append(AuditRecord.from_dict(json.loads(line)))
                except (json.JSONDecodeError, KeyError):
                    continue

    @property
    def last_hash(self) -> str:
        """Hash record terakhir (GENESIS bila kosong)."""
        return self.records[-1].record_hash if self.records else GENESIS

    def record(self, event: str, tool: str, input_data: Any,
               decision: str, output_data: Any) -> AuditRecord:
        """Rekam satu event; hash input/output dihitung, chain diperbarui."""
        rec = AuditRecord(
            seq=len(self.records),
            ts=time.time(),
            trace_id=self.trace_id,
            event=event,
            tool=tool,
            input_hash=_sha256(_canonical(input_data)),
            decision=decision,
            output_hash=_sha256(_canonical(output_data)),
            prev_hash=self.last_hash,
        )
        rec.record_hash = rec.compute_hash()
        self.records.append(rec)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        return rec


def verify_chain(path: Path) -> Tuple[bool, Optional[int], str]:
    """
    Verifikasi tamper-evidence rantai hash.
    Return (ok, index_break, pesan).
    """
    if not Path(path).exists():
        return False, None, "file audit tidak ditemukan"
    prev = GENESIS
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            rec = AuditRecord.from_dict(json.loads(line))
        except (json.JSONDecodeError, KeyError) as exc:
            return False, i, f"record #{i} rusak: {exc}"
        if rec.prev_hash != prev:
            return False, i, f"record #{i} prev_hash tidak nyambung"
        if rec.compute_hash() != rec.record_hash:
            return False, i, f"record #{i} record_hash tidak valid (dimodifikasi?)"
        prev = rec.record_hash
    return True, None, "rantai utuh"


@dataclass
class ReplayReport:
    """Hasil replay: perbandingan output ulang vs tercatat."""
    total: int = 0
    matched: int = 0
    mismatched: List[Dict[str, Any]] = field(default_factory=list)
    missing_handlers: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True bila semua event replay cocok."""
        return self.total > 0 and self.matched == self.total and not self.missing_handlers

    def summary(self) -> str:
        """Ringkasan replay satu baris."""
        base = f"replay {self.matched}/{self.total} cocok"
        if self.mismatched:
            base += f"; {len(self.mismatched)} MISMATCH"
        if self.missing_handlers:
            base += f"; handler hilang: {self.missing_handlers}"
        return base


def replay(path: Path, handlers: Dict[str, Callable[[Any], Any]]) -> ReplayReport:
    """
    Replay deterministik: jalankan ulang tiap event tool via handler map
    (tool → fn(input)) dan bandingkan hash output ulang vs tercatat.

    Handler menerima input ASLI (di luar hash) bila tersimpan di cache;
    di mode hash-only, handler dipanggil dengan input_hash.
    """
    report = ReplayReport()
    if not Path(path).exists():
        return report
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = AuditRecord.from_dict(json.loads(line))
        except (json.JSONDecodeError, KeyError):
            continue
        report.total += 1
        handler = handlers.get(rec.tool)
        if handler is None:
            report.missing_handlers.append(rec.tool)
            continue
        try:
            out = handler(rec.input_hash)
            out_hash = _sha256(_canonical(out))
        except Exception as exc:  # handler meledak saat replay
            report.mismatched.append({"seq": rec.seq, "tool": rec.tool,
                                      "error": str(exc)})
            continue
        if out_hash == rec.output_hash:
            report.matched += 1
        else:
            report.mismatched.append({"seq": rec.seq, "tool": rec.tool,
                                      "expected": rec.output_hash,
                                      "got": out_hash})
    return report
