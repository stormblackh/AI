"""
Auditor Kontradiksi, Brankas Enkripsi, Briefing Harian, Pengawas FS.

Rencana Upgrade — Aspek 13 (Personal Knowledge Twin & Cross-App Ecosystem
Sync),
Teknik 13.8: Cross-Document Contradiction & Gap Auditor
Teknik 13.9: Zero-Knowledge Local Encryption Vault
Teknik 13.10: Context-Aware Daily Briefing & Triage Compiler
Teknik 13.13: Incremental File-System Watcher Indexing

- 13.8 ``extract_claims``/``detect_contradictions``/``gap_report``:
  kalimat ber-angka/tanggal, normalisasi satuan (KB/MB/GB, ribu/juta/
  miliar, %), kontradiksi entitas-sama nilai-beda, laporan celah topik.
- 13.9 ``EncryptionVault``: dokumen terenkripsi sqlite. Utama Fernet
  (lazy); fallback eksplisit ``insecure-fallback``: XOR keystream
  SHA-256 + HMAC-SHA256, kunci PBKDF2 (teruji tanpa dependensi).
- 13.10 ``compile_briefing``: kalender + tenggat + email + tugas →
  briefing Markdown terprioritas + matriks Eisenhower.
- 13.13 ``FSWatcherIndex``: polling watcher mtime/size/sha256 di sqlite
  + callback re-ingesti. Murni stdlib.
"""
from __future__ import annotations

import hashlib, hmac as _hmac, json, os, re, sqlite3, warnings
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["extract_claims", "normalize_quantity", "detect_contradictions",
           "gap_report", "EncryptionVault", "compile_briefing", "eisenhower",
           "FSWatcherIndex"]

# ------------------------------------------------ Teknik 13.8: auditor

_NUM_RE = re.compile(r"(?P<num>\d+(?:[.,]\d+)?)\s*(?P<unit>%(?:persen|"
                     r"prosentasi)?|ribu|juta|miliar|triliun|[kmg]?b|kali?)\b",
                     re.IGNORECASE)
_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"
                      r"|\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")
_SENT = re.compile(r"(?<=[.!?])\s+")
_UNIT_SCALE = {"": 1.0, "k": 1e3, "m": 1e6, "g": 1e9, "kb": 1e3, "mb": 1e6,
               "gb": 1e9, "ribu": 1e3, "juta": 1e6, "miliar": 1e9,
               "triliun": 1e12, "kali": 1.0}
_ENTITY_RE = re.compile(r"([A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+)?)"
                        r"\s+(?:memiliki|sebesar|adalah|mencapai|sekitar|"
                        r"sebanyak)")

def normalize_quantity(nilai: str, satuan: str) -> Tuple[float, float]:
    """Normalisasi pasangan angka+satuan → (nilai_float, skala_unit)."""
    angka = float(nilai.replace(",", "."))
    sat = (satuan or "").strip().lower()
    if sat in ("%", "persen", "prosentasi"):
        return angka, 0.01  # persen → pecahan
    return angka, _UNIT_SCALE.get(sat.replace(" ", ""), 1.0)

def extract_claims(text: str) -> List[Dict[str, Any]]:
    """Ekstraksi klaim (angka+satuan / tanggal) → dict berisi sentence,
    entity, value, unit_scale, normalized, is_date."""
    klaim = []
    for kalimat in [s.strip() for s in _SENT.split(text) if s.strip()]:
        m_ent = _ENTITY_RE.search(kalimat)
        entitas = m_ent.group(1) if m_ent else ""
        m_num, m_date = _NUM_RE.search(kalimat), _DATE_RE.search(kalimat)
        if m_num:
            angka, skala = normalize_quantity(m_num.group("num"),
                                              m_num.group("unit"))
            klaim.append({"sentence": kalimat, "entity": entitas,
                          "value": angka, "unit_scale": skala,
                          "normalized": angka * skala, "is_date": False})
        elif m_date:
            g = m_date.groups()
            y, mo, d = (g[0], g[1], g[2]) if g[0] else (g[5], g[3], g[4])
            iso = "%s-%02d-%02d" % (y, int(mo), int(d))
            klaim.append({"sentence": kalimat, "entity": entitas,
                          "value": iso, "unit_scale": 1.0, "normalized": iso,
                          "is_date": True})
    return klaim

def detect_contradictions(docs: Dict[str, str],
                          tolerance: float = 0.0) -> List[Dict[str, Any]]:
    """Deteksi kontradiksi: entitas sama → nilai ternormalisasi berbeda.

    :param docs: peta ``doc_id → teks`` hasil ingesti.
    :param tolerance: selisih relatif maksimum yang masih dianggap sama.
    """
    per_entitas: Dict[Tuple[str, bool], List[Dict]] = {}
    for doc_id, teks in docs.items():
        for k in extract_claims(teks):
            if not k["entity"]:
                continue
            k["doc"] = doc_id
            per_entitas.setdefault((k["entity"], k["is_date"]), []).append(k)
    hasil = []
    for (entitas, is_date), grup in per_entitas.items():
        if is_date:  # entitas dengan dua tanggal berbeda → konflik
            if len({g["value"] for g in grup}) > 1:
                hasil.append({"entity": entitas, "kind": "tanggal",
                              "a": grup[0]["sentence"], "b": grup[1]["sentence"],
                              "docs": sorted({g["doc"] for g in grup})})
            continue
        for i in range(len(grup)):
            for j in range(i + 1, len(grup)):
                a, b = grup[i], grup[j]
                if a["normalized"] == 0 or b["normalized"] == 0:
                    continue
                rel = abs(a["normalized"] - b["normalized"]) / max(
                    abs(a["normalized"]), abs(b["normalized"]))
                if rel > max(tolerance, 1e-9):
                    hasil.append({"entity": entitas, "kind": "nilai",
                                  "a": a["sentence"], "b": b["sentence"],
                                  "values": [a["normalized"], b["normalized"]],
                                  "docs": sorted({a["doc"], b["doc"]})})
    return hasil

def gap_report(topik_wajib: List[str], docs: Dict[str, str]) -> Dict[str, Any]:
    """Laporan celah: topik wajib yang tidak tercakup koleksi dokumen."""
    kata = set(re.findall(r"[a-z0-9]+", " ".join(docs.values()).lower()))
    tertutup, celah = [], []
    for t in topik_wajib:
        token = {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 3}
        (tertutup.append(t) if token and token.issubset(kata)
         else celah.append({"topic": t, "missing_terms": sorted(token - kata)}))
    return {"covered": tertutup, "gaps": celah, "coverage": round(
        len(tertutup) / max(1, len(topik_wajib)), 3)}


# ------------------------------------------------ Teknik 13.9: brankas

def _derive_key(passphrase: str, salt: bytes, iterasi: int = 100_000) -> bytes:
    """Turunkan kunci 32-byte dari passphrase (PBKDF2-HMAC-SHA256)."""
    return hashlib.pbkdf2_hmac("sha256", passphrase.encode(), salt, iterasi)

def _xor_keystream(data: bytes, key: bytes, nonce: bytes) -> bytes:
    """Enkripsi XOR dengan keystream SHA-256(key‖nonce‖counter) berantai."""
    out = bytearray()
    counter = 0
    while len(out) < len(data):
        out.extend(hashlib.sha256(key + nonce + counter.to_bytes(8, "big")).digest())
        counter += 1
    return bytes(a ^ b for a, b in zip(data, out))

class EncryptionVault:
    """Brankas dokumen terenkripsi lokal (sqlite) zero-knowledge.

    Mode utama ``fernet`` (``cryptography``, lazy). Fallback
    ``insecure-fallback``: XOR-keystream + HMAC-SHA256 — teruji namun
    TIDAK sekuat AES; selalu memancarkan ``DeprecationWarning``."""

    def __init__(self, db_path: Path | str, passphrase: str,
                 mode: str = "auto") -> None:
        if mode not in ("auto", "fernet", "insecure-fallback"):
            raise ValueError("mode harus auto/fernet/insecure-fallback")
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.salt = b"knowledge-twin-v1"  # garam tetap per-brankas
        self.key = _derive_key(passphrase, self.salt)
        self._fernet = None
        if mode in ("auto", "fernet"):
            try:
                import base64
                from cryptography.fernet import Fernet  # lazy pihak-ketiga
                key32 = hashlib.sha256(b"fernet:" + self.key).digest()
                self._fernet = Fernet(base64.urlsafe_b64encode(key32))
            except ImportError:
                if mode == "fernet":
                    raise RuntimeError("pip install cryptography "
                                       "(mode 'fernet' diminta eksplisit)")
        if self._fernet is None:
            self.mode = "insecure-fallback"
            warnings.warn("EncryptionVault berjalan mode insecure-fallback "
                          "(XOR+HMAC) — untuk keamanan penuh: pip install "
                          "cryptography", DeprecationWarning, stacklevel=2)
        else:
            self.mode = "fernet"
        self.con = sqlite3.connect(str(self.path))
        self.con.execute("CREATE TABLE IF NOT EXISTS vault_docs ("
                         "doc_id TEXT PRIMARY KEY, nonce BLOB, blob BLOB, "
                         "tag BLOB, updated_at TEXT)")
        self.con.commit()

    def _encrypt(self, data: bytes) -> Tuple[bytes, bytes, bytes]:
        """Enkripsi → (nonce, ciphertext, tag integritas)."""
        nonce = os.urandom(16)
        if self._fernet is not None:
            return nonce, self._fernet.encrypt(data), b"fernet"
        ct = _xor_keystream(data, self.key, nonce)
        return nonce, ct, _hmac.new(self.key, nonce + ct,
                                    hashlib.sha256).digest()

    def _decrypt(self, nonce: bytes, blob: bytes, tag: bytes) -> bytes:
        """Dekripsi + verifikasi HMAC; ``ValueError`` bila integritas gagal."""
        if tag == b"fernet":
            return self._fernet.decrypt(blob)
        if not _hmac.compare_digest(_hmac.new(self.key, nonce + blob,
                                              hashlib.sha256).digest(), tag):
            raise ValueError("integritas brankas gagal: dokumen dimanipulasi")
        return _xor_keystream(blob, self.key, nonce)

    def store(self, doc_id: str, content: str,
              meta: Optional[Dict[str, Any]] = None) -> None:
        """Simpan dokumen terenkripsi (menimpa bila doc_id sama)."""
        payload = json.dumps({"content": content, "meta": meta or {}},
                             ensure_ascii=False).encode("utf-8")
        nonce, blob, tag = self._encrypt(payload)
        self.con.execute("INSERT OR REPLACE INTO vault_docs VALUES "
                         "(?,?,?,?,datetime('now'))", (doc_id, nonce, blob, tag))
        self.con.commit()

    def retrieve(self, doc_id: str) -> Dict[str, Any]:
        """Ambil + dekripsi dokumen; error bila tak ada/dimanipulasi."""
        row = self.con.execute("SELECT nonce, blob, tag FROM vault_docs "
                               "WHERE doc_id=?", (doc_id,)).fetchone()
        if row is None:
            raise KeyError("dokumen %r tidak ada di brankas" % doc_id)
        data = json.loads(self._decrypt(*row).decode("utf-8"))
        return {"doc_id": doc_id, "content": data["content"],
                "meta": data.get("meta", {})}

    def delete(self, doc_id: str) -> bool:
        """Hapus dokumen dari brankas."""
        cur = self.con.execute("DELETE FROM vault_docs WHERE doc_id=?",
                               (doc_id,))
        self.con.commit()
        return cur.rowcount > 0

    def list_docs(self) -> List[str]:
        """Daftar doc_id terenkripsi (isi tidak pernah terbaca)."""
        return [r[0] for r in self.con.execute(
            "SELECT doc_id FROM vault_docs ORDER BY doc_id").fetchall()]

    def close(self) -> None:
        """Tutup koneksi brankas."""
        self.con.close()


# ----------------------------------------------- Teknik 13.10: briefing

def eisenhower(tugas: Dict[str, Any], today: Optional[date] = None) -> str:
    """Klasifikasi Eisenhower: penting+mendesak→Q1, penting→Q2,
    mendesak→Q3, sisanya→Q4 (mendesak = tenggat ≤3 hari)."""
    today = today or date.today()
    penting = bool(tugas.get("important", True))
    tenggat = tugas.get("due")  # date | "YYYY-MM-DD" | None
    hari = (date.fromisoformat(tenggat) if isinstance(tenggat, str)
            else tenggat if isinstance(tenggat, date) else None)
    if hari is None:
        return "Q4" if not penting else "Q3"
    mendesak = (hari - today).days <= 3
    return ("Q1" if penting and mendesak else "Q2" if penting else
            "Q3" if mendesak else "Q4")


_QUAD_LABEL = {"Q1": "Q1 — Lakukan Sekarang (penting & mendesak)",
               "Q2": "Q2 — Rencanakan (penting, belum mendesak)",
               "Q3": "Q3 — Delegasikan (mendesak, kurang penting)",
               "Q4": "Q4 — Hapus/Tunda (tidak penting, tidak mendesak)"}

def compile_briefing(kalender: List[Dict[str, str]],
                     tenggat_catatan: List[Dict[str, Any]],
                     email_headers: Optional[List[Dict[str, str]]] = None,
                     tugas: Optional[List[Dict[str, Any]]] = None,
                     today: Optional[date] = None) -> str:
    """Susun briefing harian terprioritas (Markdown + matriks Eisenhower).

    :param kalender: acara ``{"time","title","location"?}``.
    :param tenggat_catatan: ``{"title","due","source"}``.
    :param email_headers: header email ``{"subject","from"}`` (stub sync).
    :param tugas: tugas ``{"title","important"?,"due"?}``.
    """
    today = today or date.today()
    tugas, email_headers = tugas or [], email_headers or []
    baris = ["# Briefing Harian — %s\n" % today.isoformat()]
    baris.append("## Agenda Hari Ini\n")
    baris += (["- **%s** %s%s" % (e.get("time", "?"), e.get("title", "?"),
               " — %s" % e["location"] if e.get("location") else "")
               for e in sorted(kalender, key=lambda e: e.get("time", ""))]
              or ["- Tidak ada acara terjadwal."])
    baris.append("\n## Tenggat Catatan\n")
    baris += (["- %s (jatuh %s) — sumber: %s" % (t.get("title", "?"),
               t.get("due", "?"), t.get("source", "catatan"))
               for t in sorted(tenggat_catatan,
                               key=lambda t: str(t.get("due", "")))]
              or ["- Tidak ada tenggat."])
    baris.append("\n## Perlu Perhatian dari Email\n")
    baris += (["- [%s] %s" % (e.get("from", "?"), e.get("subject", "?"))
               for e in email_headers[:5]]
              or ["- Tidak ada email penting."])
    baris.append("\n## Matriks Prioritas (Eisenhower)\n")
    kuadran: Dict[str, List[str]] = {q: [] for q in ("Q1", "Q2", "Q3", "Q4")}
    for t in tugas:
        kuadran[eisenhower(t, today)].append(t.get("title", "(tugas)"))
    for q in ("Q1", "Q2", "Q3", "Q4"):
        baris.append("### %s\n" % _QUAD_LABEL[q])
        baris += ["- %s" % item for item in kuadran[q]] or ["- (kosong)"]
        baris.append("")
    urutan = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
    teratas = min((q for q in kuadran if kuadran[q]),
                  key=lambda q: urutan[q], default=None)
    if teratas:
        baris.append("**Aksi pertama hari ini (%s):** %s"
                     % (teratas, kuadran[teratas][0]))
    return "\n".join(baris).rstrip() + "\n"


# --------------------------------------------- Teknik 13.13: watcher FS

class FSWatcherIndex:
    """Pengawas berkas polling: indeks mtime/size/sha256 di sqlite.

    ``poll(root, on_change)`` membandingkan pohon berkas dengan indeks,
    mendeteksi tambah/ubah/hapus, lalu memanggil callback ``on_change``
    untuk re-ingesti (mis. memperbarui indeks memori twin). Murni stdlib —
    tanpa inotify/watchdog.
    """

    def __init__(self, db_path: Path | str = ":memory:",
                 suffixes: Optional[Tuple[str, ...]] = None) -> None:
        self.suffixes = suffixes or (".md", ".txt", ".csv", ".json", ".html")
        self.con = sqlite3.connect(str(db_path))
        self.con.executescript("""
        CREATE TABLE IF NOT EXISTS fs_index (
            path TEXT PRIMARY KEY, mtime REAL, size INTEGER,
            sha256 TEXT, words INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL,
            kind TEXT, path TEXT);""")
        self.con.commit()

    def _fingerprint(self, p: Path) -> Tuple[float, int, str]:
        """Sidik jari berkas: (mtime, size, sha256 isi)."""
        stat = p.stat()
        return stat.st_mtime, stat.st_size, hashlib.sha256(
            p.read_bytes()).hexdigest()

    def index_tree(self, root: Path | str) -> int:
        """Bangun ulang indeks penuh; → jumlah berkas terindeks."""
        self.con.execute("DELETE FROM fs_index")
        n = 0
        for p in sorted(Path(root).rglob("*")):
            if p.is_file() and p.suffix.lower() in self.suffixes:
                self.con.execute("INSERT OR REPLACE INTO fs_index VALUES "
                                 "(?,?,?,?,0)", (str(p), *self._fingerprint(p)))
                n += 1
        self.con.commit()
        return n

    def poll(self, root: Path | str,
             on_change: Optional[Callable[[Dict[str, Any]], Any]] = None,
             now: Optional[float] = None) -> List[Dict[str, Any]]:
        """Satu siklus polling; → daftar kejadian + jalankan callback
        (default: hitung ulang jumlah kata → indeks memori twin)."""
        import time as _time
        now = now if now is not None else _time.time()
        terindeks = {r[0]: tuple(r[1:]) for r in self.con.execute(
            "SELECT path, mtime, size, sha256 FROM fs_index")}
        di_disk = {str(p): self._fingerprint(p)
                   for p in sorted(Path(root).rglob("*"))
                   if p.is_file() and p.suffix.lower() in self.suffixes}
        kejadian = ([{"kind": "added", "path": p} for p in di_disk
                     if p not in terindeks]
                    + [{"kind": "modified", "path": p} for p, fp in
                       di_disk.items() if p in terindeks and terindeks[p] != fp]
                    + [{"kind": "removed", "path": p} for p in terindeks
                       if p not in di_disk])
        for ev in kejadian:
            self.con.execute("INSERT INTO events (ts,kind,path) VALUES (?,?,?)",
                             (now, ev["kind"], ev["path"]))
            if ev["kind"] == "removed":
                self.con.execute("DELETE FROM fs_index WHERE path=?",
                                 (ev["path"],))
            else:
                self.con.execute("INSERT OR REPLACE INTO fs_index VALUES "
                                 "(?,?,?,?,0)",
                                 (ev["path"], *di_disk[ev["path"]]))
            (on_change or self._default_reingest)(ev)
        self.con.commit()
        return kejadian

    def _default_reingest(self, event: Dict[str, Any]) -> None:
        """Re-ingesti ringan: perbarui jumlah kata di indeks memori."""
        if event["kind"] == "removed":
            return
        try:
            teks = Path(event["path"]).read_text(encoding="utf-8",
                                                 errors="replace")
        except OSError:
            return
        self.con.execute("UPDATE fs_index SET words=? WHERE path=?",
                         (len(teks.split()), event["path"]))

    def stats(self) -> Dict[str, int]:
        """Ringkasan indeks: jumlah berkas + total kata terindeks."""
        row = self.con.execute("SELECT COUNT(*), COALESCE(SUM(words),0) "
                               "FROM fs_index").fetchone()
        return {"files": row[0], "words": row[1]}

    def close(self) -> None:
        """Tutup koneksi watcher."""
        self.con.close()
