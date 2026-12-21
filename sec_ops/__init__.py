"""
Rencana Upgrade — Aspek 10 (Security & Governance Ops) — paket sec_ops.
Modul-modul gap Aspek 10 (keamanan & tata kelola).

Modul:
- egress_allowlist : Teknik 10.9  — Network Egress Allowlisting
- secret_injection : Teknik 10.15 — Zero-Trust Ephemeral Secret Injection
- integrity_guard  : Teknik 10.12 — Cryptographic File-Integrity & Tamper Detection
- failure_taxonomy : Teknik 10.6  — Failure-Mode Taxonomy & Self-Patching Rules
- audit_trail      : Teknik 10.8  — Deterministic Replay & Audit Trail Logging
- offline_fallback : Teknik 10.10 — Graceful Degradation & Offline Local Fallback

SMOKE berjalan tanpa dependensi pihak-ketiga (stdlib saja, tempfile ok).
"""

from __future__ import annotations

import json
import socket
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

from . import audit_trail, egress_allowlist, failure_taxonomy, integrity_guard
from . import offline_fallback, secret_injection

__all__ = ["SMOKE", "egress_allowlist", "secret_injection", "integrity_guard",
           "failure_taxonomy", "audit_trail", "offline_fallback"]


# ------------------------- smoke tests -------------------------

def _smoke_egress() -> Tuple[bool, str]:
    """Uji kebijakan egress + guard socket + audit JSONL."""
    policy = egress_allowlist.EgressPolicy(
        allowlist=["api.example.com", "*.internal.corp"],
        denylist=["*.evil.com"])
    allow = policy.enforce("https://api.example.com/v1")
    deny1 = policy.enforce("https://tracker.evil.com/x")      # denylist
    deny2 = policy.enforce("https://unknown.example.org/x")   # default deny
    deny3 = policy.enforce("https://10.1.2.3/x")              # ip literal
    deny4 = policy.enforce("https://xn--80ak6aa92e.com/x")    # punycode
    deny5 = policy.enforce("https://api.example.com:8443/x")  # port
    for name, d in [("allow", allow), ("denylist", deny1), ("default", deny2),
                    ("ip", deny3), ("punycode", deny4), ("port", deny5)]:
        expected = name == "allow"
        if d.allowed is not expected:
            return False, f"{name}: keputusan salah ({d})"
    with tempfile.TemporaryDirectory() as td:
        audit = Path(td) / "egress.jsonl"
        guard = egress_allowlist.EgressGuard(policy, audit_log=audit).install()
        try:
            try:
                socket.create_connection(("tracker.evil.com", 443), timeout=0.1)
                return False, "guard tidak memblokir host denied"
            except ConnectionRefusedError as exc:
                if "EgressGuard" not in str(exc):
                    return False, f"exception guard salah: {exc}"
            # host yang diizinkan boleh lolos ke koneksi asli (akan gagal DNS
            # di sandbox, tapi bukan karena guard) — cukup pastikan tidak
            # ConnectionRefusedError dari guard
            try:
                socket.create_connection(("api.example.com", 443), timeout=0.2)
            except ConnectionRefusedError as exc:
                if "EgressGuard" in str(exc):
                    return False, "host allowlist diblokir guard"
            except OSError:
                pass  # DNS/socket error alami — guard tidak menghalangi
        finally:
            guard.restore()
        entries = [json.loads(l) for l in audit.read_text().splitlines()]
        if not entries or entries[0]["event"] != "egress_denied":
            return False, f"audit log salah: {entries}"
    return True, "allow/deny/ip/punycode/port + guard + audit ok"


def _smoke_secret() -> Tuple[bool, str]:
    """Uji vault, masking, canary, runner env-wipe."""
    with tempfile.TemporaryDirectory() as td:
        envf = Path(td) / ".env"
        envf.write_text("# kredensial\nAPI_TOKEN=sk-supersecret12345678\nDB_PASS=hunter2\n",
                        encoding="utf-8")
        vault = secret_injection.SecretVault.from_env_file(envf)
        if "API_TOKEN=***" in json.dumps(vault.redacted()):
            return False, "redacted masih bocor"
        if vault.canary_value not in vault.secrets.values():
            return False, "canary tidak terpasang"
        runner = secret_injection.SubprocessSecretRunner(vault, timeout=15.0)
        # proses mencetak secret → output harus ter-mask + canary terdeteksi
        res = runner.run([sys.executable, "-c",
                          "import os; print(os.environ['API_TOKEN']); "
                          "print(os.environ.get('__CANARY_TOKEN__','none'))"])
        if "sk-supersecret12345678" in res.stdout_masked:
            return False, "secret bocor di stdout"
        if "hunter2" in res.stdout_masked or res.stdout_masked.count("***REDACTED***") < 2:
            return False, f"masking gagal: {res.stdout_masked!r}"
        if not res.canary_leak:
            return False, "canary leak tidak terdeteksi"
        if not res.env_wiped:
            return False, "env tidak ter-scrub"
        # masking pola generik
        masked = secret_injection.mask_secrets("token: bearer abcdef123456789xyz")
        if "abcdef123456789xyz" in masked:
            return False, "pola bearer tidak ter-mask"
    return True, "mask+canary+wipe ok"


def _smoke_integrity() -> Tuple[bool, str]:
    """Uji manifest, verify, critical policy, hmac, format repo."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "app.py").write_text("print('v1')\n", encoding="utf-8")
        (root / "rules.py").write_text("RULE = 1\n", encoding="utf-8")
        (root / "sub").mkdir()
        (root / "sub" / "data.txt").write_text("data\n", encoding="utf-8")
        manifest = root / "MANIFEST.sha256"
        n = integrity_guard.write_manifest(root, manifest)
        if n != 3:
            return False, f"entri manifest salah: {n}"
        line = manifest.read_text().splitlines()[0]
        if "  " not in line or len(line.split("  ")[0]) != 64:
            return False, f"format baris manifest salah: {line!r}"
        # 1) tanpa perubahan → OK
        rep = integrity_guard.verify_manifest(root, manifest)
        if not rep.ok:
            return False, f"false positive: {rep.summary()}"
        # 2) ubah rules.py (critical) + hapus data + tambah file
        (root / "rules.py").write_text("RULE = 2\n", encoding="utf-8")
        (root / "sub" / "data.txt").unlink()
        (root / "new.txt").write_text("x\n", encoding="utf-8")
        rep2 = integrity_guard.verify_manifest(root, manifest,
                                               critical_globs=["rules.py", "*.policy"])
        if "rules.py" not in rep2.changed or rep2.missing != ["sub/data.txt"] \
                or rep2.added != ["new.txt"] or "rules.py" not in rep2.critical_violations:
            return False, f"deteksi salah: {rep2.summary()}"
        # 3) hmac sign/verify
        key = b"kunci-kuat"
        sig = integrity_guard.sign_manifest(manifest, key)
        if not integrity_guard.verify_signature(manifest, key, sig):
            return False, "hmac verify gagal"
        manifest.write_text(manifest.read_text() + "tamper\n", encoding="utf-8")
        if integrity_guard.verify_signature(manifest, key, sig):
            return False, "hmac tidak mendeteksi tamper"
    return True, "manifest+verify+critical+hmac ok"


def _smoke_taxonomy() -> Tuple[bool, str]:
    """Uji classifier, tracker berulang, rule patch, lesson JSONL."""
    cases = [
        ("HTTPSConnectionPool: Max retries exceeded with url", "network"),
        ("HTTPError 429 Too Many Requests", "rate-limit"),
        ("401 Unauthorized: invalid api key", "auth"),
        ("PermissionError: [Errno 13] Permission denied", "auth"),
        ("Traceback (most recent call last): ValueError: invalid input", "logic"),
        ("subprocess: command not found: foo", "tool-misuse"),
    ]
    for text, expected in cases:
        cat = failure_taxonomy.classify_failure(text)
        if cat.category != expected:
            return False, f"{text[:30]!r} → {cat.category} (harus {expected})"
    cat = failure_taxonomy.classify_failure(cases[0][0])
    if not (0.0 < cat.confidence <= 1.0):
        return False, f"confidence tidak valid: {cat.confidence}"
    tracker = failure_taxonomy.FailurePatternTracker(repeat_threshold=3)
    for _ in range(3):
        tracker.record("ConnectionError: network unreachable")
    recurring = tracker.recurring()
    if "network" not in recurring:
        return False, f"pola berulang tak terdeteksi: {recurring}"
    patch, diff = failure_taxonomy.propose_rule_patch("network", 3, cat.confidence)
    if "backoff" not in patch or not diff.startswith("---"):
        return False, "rule patch tidak valid"
    with tempfile.TemporaryDirectory() as td:
        store = failure_taxonomy.LessonStore(Path(td) / "agent_lessons.jsonl")
        entry = store.add("Cegah network error", "Gunakan backoff+jitter",
                          tags=["network"], rule_worthy=True)
        # kompatibel format agent_lessons.jsonl repo
        for key in ("id", "ts", "created", "kind", "title", "content", "tags",
                    "rule_worthy"):
            if key not in entry:
                return False, f"field lesson hilang: {key}"
        if not entry["id"].startswith("les-") or entry["kind"] != "lesson":
            return False, f"format id/kind salah: {entry['id']}"
        if len(store.load()) != 1 or store.recent(1)[0]["title"] != "Cegah network error":
            return False, "lesson store load gagal"
        # taksonomi save/load roundtrip
        p = Path(td) / "tax.json"
        failure_taxonomy.save_taxonomy(failure_taxonomy.TAXONOMY_TREE, p)
        if failure_taxonomy.load_taxonomy(p)["name"] != "failure":
            return False, "taksonomi roundtrip gagal"
    return True, "klasifikasi+patch+lesson ok"


def _smoke_audit() -> Tuple[bool, str]:
    """Uji hash chain, tamper detection, replay."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "audit.jsonl"
        rec = audit_trail.AuditRecorder(path, trace_id="run-1")
        rec.record("tool_call", "grep", {"q": "pattern"}, "allow", {"hits": 2})
        rec.record("tool_call", "edit", {"file": "a.py"}, "allow", {"lines": 5})
        rec.record("decision", "planner", {"step": 3}, "revise", {"new_step": 4})
        ok, idx, msg = audit_trail.verify_chain(path)
        if not ok:
            return False, f"chain seharusnya utuh: {msg}"
        # replay dengan handler deterministik: output = input_hash dibalik?
        # gunakan handler yang menghasilkan output tercatat: hitung ulang dari
        # input asli via cache sederhana
        inputs = [{"q": "pattern"}, {"file": "a.py"}, {"step": 3}]
        outputs = [{"hits": 2}, {"lines": 5}, {"new_step": 4}]
        tool_out = {"grep": outputs[0], "edit": outputs[1], "planner": outputs[2]}
        # catat default arg t=tool agar closure tidak tertukar (late binding)
        handlers = {t: (lambda inp, t=t: tool_out[t]) for t in tool_out}
        rep = audit_trail.replay(path, handlers)
        if not rep.ok or rep.matched != 3:
            return False, f"replay gagal: {rep.summary()}"
        # handler salah → mismatch
        bad_handlers = {t: (lambda inp: {"salah": True}) for t in tool_out}
        rep2 = audit_trail.replay(path, bad_handlers)
        if rep2.matched != 0 or len(rep2.mismatched) != 3:
            return False, f"mismatch tak terdeteksi: {rep2.summary()}"
        # tamper baris kedua
        lines = path.read_text().splitlines()
        d = json.loads(lines[1])
        d["decision"] = "deny"
        lines[1] = json.dumps(d)
        path.write_text("\n".join(lines) + "\n")
        ok3, idx3, _ = audit_trail.verify_chain(path)
        if ok3 or idx3 != 1:
            return False, f"tamper tak terdeteksi: ok={ok3} idx={idx3}"
    return True, "chain+replay+tamper ok"


def _smoke_fallback() -> Tuple[bool, str]:
    """Uji circuit breaker, health, rantai fallback offline, mode report."""
    tracker = offline_fallback.HealthTracker(alpha=0.5)
    tracker.record("cloud", False)
    tracker.record("cloud", False)
    if tracker.score("cloud") > 0.5:
        return False, "skor health tidak menurun"
    br = offline_fallback.CircuitBreaker(failure_threshold=2, cooldown=0.05)
    br.record("p", False)
    if br.state("p") is not offline_fallback.CircuitState.CLOSED:
        return False, "breaker harus masih closed setelah 1 gagal"
    br.record("p", False)
    if br.state("p") is not offline_fallback.CircuitState.OPEN:
        return False, "breaker tidak open setelah threshold"
    if not br.allow("p"):
        pass  # memang harus diblok
    else:
        return False, "allow harus False saat OPEN"
    import time as _t
    _t.sleep(0.06)
    if br.state("p") is not offline_fallback.CircuitState.HALF_OPEN:
        return False, "breaker tidak half-open setelah cooldown"
    br.record("p", True)
    if br.state("p") is not offline_fallback.CircuitState.CLOSED:
        return False, "breaker tidak closed setelah sukses"

    # ollama probe offline-safe (tanpa server lokal → None)
    if offline_fallback.probe_ollama(timeout=0.2) is not None:
        return True, "ollama aktif — probe ok"

    # rantai: cloud gagal → ollama gagal → canned
    result = offline_fallback.run_with_fallback(task_type="chat")
    if result.provider != "canned" or result.mode != "offline":
        return False, f"fallback salah: {result.provider}/{result.mode}"
    if "MODE OFFLINE" not in result.output:
        return False, f"template kaleng salah: {result.output!r}"
    # rantai dengan cloud yang berhasil
    chain = offline_fallback.FallbackChain(
        [("cloud", lambda: "jawaban cloud")], task_type="chat")
    res2 = chain.run()
    if res2.output != "jawaban cloud" or res2.mode != "cloud":
        return False, "provider sehat tidak dipakai"
    report = offline_fallback.mode_report(chain)
    if report["mode"] != "ONLINE" or "degradation" not in report:
        return False, f"mode report salah: {report}"
    # provider gagal semua → breaker open (threshold default 3) → OFFLINE
    chain2 = offline_fallback.FallbackChain(
        [("cloud", lambda: (_ for _ in ()).throw(ConnectionError("down")))],
        task_type="summarize")
    for _ in range(4):
        chain2.run()
    if offline_fallback.mode_report(chain2)["mode"] != "OFFLINE":
        return False, f"mode OFFLINE tidak terdeteksi: {offline_fallback.mode_report(chain2)}"
    return True, "breaker+chain+mode ok"


# ------------------------- SMOKE -------------------------

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test seluruh modul; kembalikan list (nama, ok, detail)."""
    return [
        ("egress_allowlist", *_smoke_egress()),
        ("secret_injection", *_smoke_secret()),
        ("integrity_guard", *_smoke_integrity()),
        ("failure_taxonomy", *_smoke_taxonomy()),
        ("audit_trail", *_smoke_audit()),
        ("offline_fallback", *_smoke_fallback()),
    ]


if __name__ == "__main__":
    results = SMOKE()
    passed = 0
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        passed += 1 if ok else 0
        print(f"{status} {name} {detail}")
    print(f"SMOKE: {passed}/{len(results)} PASS")
    sys.exit(0 if passed == len(results) else 1)
