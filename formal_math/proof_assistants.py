"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi
Simbolik & Logika Formal), Teknik 17.1: Lean 4 / Coq Formal Proof
Assistant Integration.

Integrasi pembantu pembuktian formal (Teknik 17.1):
- ``TEMPLAT_TEOREMA``: pustaka templat — induksi dua kasus (zero/succ),
  kongruensi (congr/congruence), aritmetika gaya omega (omega/lia),
  analisis kasus (rcases) — versi Lean 4 + Coq + antrean saran taktik.
- ``susun_berkas_lean``/``susun_berkas_coq``: rakit berkas .lean/.v
  berisi teorema + kerangka taktik siap diverifikasi kernel.
- ``cek_lean``/``cek_coq``: engine asli via subprocess bila biner ada
  (``shutil.which``; Lean: ``lake env lean`` > ``lean``), selain itu
  validator sintaks dry-run murni.
- ``parse_lean_output``/``parse_coq_output``: parser diagnostik +
  "unsolved goals"; ``ulangi_taktik``: iterasi antrean saran taktik.
Murni stdlib saat import; tanpa jaringan; SMOKE lulus tanpa biner
Lean/Coq maupun pihak ketiga (jalur dry-run).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["Teorema", "TemplatTeorema", "TEMPLAT_TEOREMA", "Diagnostik",
           "HasilBukti", "kerangka_lean", "kerangka_coq", "susun_berkas_lean",
           "susun_berkas_coq", "mesin_lean_tersedia", "mesin_coq_tersedia",
           "cek_lean", "cek_coq", "validasi_kering", "parse_lean_output",
           "parse_coq_output", "ulangi_taktik", "SMOKE"]

# ------------------------------------------------------- spesifikasi inti

@dataclass(frozen=True)
class Teorema:
    """Satu teorema: nama, pernyataan, binder hipotesis, antrean taktik."""

    nama: str
    pernyataan: str                     # proposisi tanpa "theorem"/":="
    hipotesis: str = ""                 # binder, mis. "(n : Nat) (h : p n)"
    antrean_taktik: Tuple[str, ...] = ("sorry",)


@dataclass(frozen=True)
class TemplatTeorema:
    """Templat kerangka bukti per bahasa + antrean saran taktiknya."""

    nama: str
    deskripsi: str
    lean: str                           # "{nama}" sebagai placeholder
    coq: str
    antrean_taktik: Tuple[str, ...]


TEMPLAT_TEOREMA: Dict[str, TemplatTeorema] = {
    "induksi": TemplatTeorema(
        "induksi", "Induksi dua kasus: basis zero lalu langkah succ.",
        "theorem {nama} (n : Nat) : n + 0 = n := by\n  induction n with\n"
        "  | zero => simp\n  | succ m ih => simp [ih]\n",
        "Theorem {nama} : forall n : nat, n + 0 = n.\nProof.\n"
        "  induction n as [| m IH].\n  - reflexivity.\n"
        "  - simpl. rewrite IH. reflexivity.\nQed.\n",
        ("induction n with\n| zero => simp\n| succ m ih => simp [ih]",
         "simp [Nat.zero_add]", "omega")),
    "kongruensi": TemplatTeorema(
        "kongruensi", "Kongruensi: fungsi menghormati kesamaan argumen.",
        "theorem {nama} (a b : Int) (h : a = b) (f : Int → Int) : "
        "f a = f b := by\n  congr\n",
        "Theorem {nama} : forall (a b : Z) (h : a = b) (f : Z -> Z), "
        "f a = f b.\nProof.\n  congruence.\nQed.\n",
        ("congr", "rw [h]", "simp [h]")),
    "omega_aritmetika": TemplatTeorema(
        "omega_aritmetika", "Aritmetika linear gaya omega: bound bawah.",
        "theorem {nama} (x y : Int) (hx : x ≥ 5) (hy : y ≥ 3) : "
        "x + y ≥ 8 := by\n  omega\n",
        "Theorem {nama} : forall x y : Z, x >= 5 -> y >= 3 -> "
        "x + y >= 8.\nProof.\n  lia.\nQed.\n",
        ("omega", "linarith", "nlinarith")),
    "kasus_analisis": TemplatTeorema(
        "kasus_analisis", "Analisis kasus paritas: pecah n genap/ganjil.",
        "theorem {nama} (n : Nat) (h : n % 2 = 0) : 2 * (n / 2) = n := by\n"
        "  rcases Nat.even_iff.mpr h with ⟨m, hm⟩\n  omega\n",
        "Theorem {nama} : forall n : nat, n mod 2 = 0 -> 2 * (n / 2) = n.\n"
        "Proof.\n  intros n H. lia.\nQed.\n",
        ("omega", "simp [Nat.div_eq_of_eq_mul]")),
}
"""Pustaka templat teorema (Teknik 17.1): induksi, kongruensi, omega, kasus."""


def kerangka_lean(t: Teorema, taktik: str = "sorry") -> str:
    """Satu deklarasi Lean 4: teorema + bukti ``by <taktik>``."""
    hip = (" " + t.hipotesis) if t.hipotesis else ""
    blok = "\n  ".join(b.strip() for b in taktik.splitlines())
    return f"theorem {t.nama}{hip} : {t.pernyataan} := by\n  {blok}\n"


def kerangka_coq(t: Teorema, taktik: str = "admit") -> str:
    """Satu pernyataan Coq: ``Theorem ... Proof. <taktik> Qed.``"""
    hip = (" " + t.hipotesis) if t.hipotesis else ""
    blok = "\n  ".join(b.strip() for b in taktik.splitlines())
    return f"Theorem {t.nama}{hip} : {t.pernyataan}.\nProof.\n  {blok}\nQed.\n"


def susun_berkas_lean(teorema: Sequence[Teorema],
                      impor: Sequence[str] = ("Mathlib.Tactic",),
                      taktik_peta: Optional[Dict[str, str]] = None) -> str:
    """Rakit berkas .lean lengkap: impor + seluruh teorema berkerangka."""
    peta = taktik_peta or {}
    baris = [f"import {m}" for m in impor] + [""]
    for t in teorema:
        baris += [kerangka_lean(t, peta.get(t.nama, t.antrean_taktik[0])), ""]
    return "\n".join(baris).rstrip() + "\n"


def susun_berkas_coq(teorema: Sequence[Teorema],
                     impor: Sequence[str] = ("Lia",),
                     taktik_peta: Optional[Dict[str, str]] = None) -> str:
    """Rakit berkas .v Coq lengkap: Require Import + teorema berkerangka."""
    peta = taktik_peta or {}
    baris = [f"Require Import {m}." for m in impor] + [""]
    for t in teorema:
        baris += [kerangka_coq(t, peta.get(t.nama, t.antrean_taktik[0])), ""]
    return "\n".join(baris).rstrip() + "\n"


@dataclass(frozen=True)
class Diagnostik:
    """Satu temuan engine/dry-run: posisi, tingkat, pesan."""

    baris: int
    kolom: int
    tingkat: str   # "error" | "warning" | "info"
    pesan: str


@dataclass
class HasilBukti:
    """Hasil satu pemeriksaan berkas bukti."""

    mesin: str                       # "lake"/"lean"/"coqc"/"dry-run"
    lulus: bool                      # tanpa error dan tanpa sorry/admit
    diagnostik: List[Diagnostik] = field(default_factory=list)
    luaran: str = ""                 # keluaran mentah engine (dipangkas)


def _ada_sorry(h: "HasilBukti") -> bool:
    """Apakah bukti memakai ``sorry``/``admit`` (belum lengkap)?"""
    return any("sorry" in d.pesan or "admit" in d.pesan
               for d in h.diagnostik)


_LEAN_DIAG_RE = re.compile(
    r"^(?P<file>.+?):(?P<baris>\d+):(?P<kolom>\d+):\s*"
    r"(?P<tingkat>error|warning|info):\s*(?P<pesan>.*)$")


def parse_lean_output(luaran: str) -> List[Diagnostik]:
    """Parser keluaran Lean 4 ``file:baris:kolom: error: pesan`` plus
    penanda ``unsolved goals`` (dianggap error bila belum tercatat)."""
    hasil = [Diagnostik(int(m.group("baris")), int(m.group("kolom")),
                        m.group("tingkat"), m.group("pesan"))
             for m in (_LEAN_DIAG_RE.match(l) for l in luaran.splitlines())
             if m]
    if "unsolved goals" in luaran and not any(
            "unsolved goals" in d.pesan for d in hasil):
        hasil.append(Diagnostik(0, 0, "error", "unsolved goals"))
    return hasil


_COQ_POS_RE = re.compile(r'File "(?P<file>[^"]+)", line (?P<baris>\d+)')


def parse_coq_output(luaran: str) -> List[Diagnostik]:
    """Parser keluaran coqc: ``File "..", line N`` + baris Error/Warning."""
    hasil: List[Diagnostik] = []
    teks = luaran.splitlines()
    pos, i = 0, 0
    while i < len(teks):
        m = _COQ_POS_RE.search(teks[i])
        if m:  # posisi diikuti baris Error/Warning pada baris berikutnya
            pos = int(m.group("baris"))
            if i + 1 < len(teks):
                m2 = re.match(r"(Error|Warning):\s*(.*)", teks[i + 1])
                if m2:
                    hasil.append(Diagnostik(pos, 0, m2.group(1).lower(),
                                            m2.group(2)))
                    i += 2
                    continue
        elif teks[i].startswith(("Error:", "Syntax error:")):
            hasil.append(Diagnostik(pos, 0, "error",
                                    teks[i].split(":", 1)[1].strip()))
        i += 1
    return hasil


def mesin_lean_tersedia() -> Optional[List[str]]:
    """Perintah engine Lean bila ada: prioritas ``lake env lean`` > ``lean``."""
    if shutil.which("lake"):
        return ["lake", "env", "lean"]
    return ["lean"] if shutil.which("lean") else None


def mesin_coq_tersedia() -> Optional[List[str]]:
    """Perintah engine Coq bila ada (``coqc``)."""
    return ["coqc"] if shutil.which("coqc") else None


# ------------------------------------------------- validator dry-run murni

_DELIM = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
_THEOREM_RE = re.compile(r"^\s*(theorem|lemma|Theorem|Lemma|def)\s+(\w+)",
                         re.MULTILINE)


def validasi_kering(sumber: str, bahasa: str = "lean") -> List[Diagnostik]:
    """Validator sintaks dry-run murni: keseimbangan delimiter ``()[]{}``/
    ``⟨⟩``; teorema punya blok bukti (``:=`` Lean, ``Proof.`` Coq); blok
    ``by`` tak kosong; ``sorry``/``admit`` ditandai warning."""
    diag: List[Diagnostik] = []
    tumpukan: List[Tuple[str, int]] = []
    for no, baris in enumerate(sumber.splitlines(), start=1):
        if "\t" in baris:
            diag.append(Diagnostik(no, 0, "warning",
                                   "tab — Lean/Coq memakai spasi"))
        for kol, ch in enumerate(baris, start=1):
            if ch in _DELIM:
                tumpukan.append((ch, no))
            elif ch in _DELIM.values():
                if not tumpukan or _DELIM[tumpukan[-1][0]] != ch:
                    diag.append(Diagnostik(no, kol, "error",
                                           f"delimiter '{ch}' tanpa pembuka"))
                    tumpukan.clear()
                else:
                    tumpukan.pop()
    if tumpukan:
        diag.append(Diagnostik(tumpukan[-1][1], 0, "error",
                               f"delimiter '{tumpukan[-1][0]}' tak ditutup"))
    for m in _THEOREM_RE.finditer(sumber):
        no, sisa = sumber[:m.start()].count("\n") + 1, sumber[m.start():]
        if bahasa == "lean" and ":=" not in sisa:
            diag.append(Diagnostik(no, 0, "error",
                                   f"teorema '{m.group(2)}' tanpa ':='"))
        elif bahasa == "coq" and "Proof." not in sisa:
            diag.append(Diagnostik(no, 0, "error",
                                   f"teorema '{m.group(2)}' tanpa 'Proof.'"))
    if re.search(r":=\s*by\s*\Z", sumber):
        diag.append(Diagnostik(0, 0, "error", "blok bukti 'by' kosong"))
    if re.search(r"^\s*(sorry|admit)\.?\s*$", sumber, re.MULTILINE):
        diag.append(Diagnostik(0, 0, "warning",
                               "bukti memakai sorry/admit — belum lengkap"))
    return diag


def _luluskan(diag: List[Diagnostik], luaran: str, mesin: str) -> HasilBukti:
    """Rumuskan HasilBukti: lulus = tanpa error dan tanpa sorry/admit."""
    ada_error = any(d.tingkat == "error" for d in diag)
    belum = any("sorry" in d.pesan or "admit" in d.pesan for d in diag)
    return HasilBukti(mesin=mesin, lulus=not (ada_error or belum),
                      diagnostik=diag, luaran=luaran[:400])


def _jalankan(mesin: List[str], sumber: str, suf: str, parse,
              batas_waktu: float) -> HasilBukti:
    """Jalankan engine subprocess pada berkas sementara lalu parse."""
    with tempfile.TemporaryDirectory() as tmp:
        berkas = Path(tmp) / ("uji" + suf)
        berkas.write_text(sumber, encoding="utf-8")
        try:  # engine lokal (subprocess), tanpa jaringan
            proc = subprocess.run(mesin + [str(berkas)], capture_output=True,
                                  text=True, timeout=batas_waktu, cwd=tmp)
            luaran = (proc.stdout or "") + (proc.stderr or "")
            return _luluskan(parse(luaran), luaran, mesin[0])
        except (subprocess.TimeoutExpired, OSError) as exc:
            return _luluskan([Diagnostik(0, 0, "error", f"engine: {exc}")],
                             str(exc), mesin[0])


def cek_lean(sumber: str, batas_waktu: float = 60.0,
             paksa_dry_run: bool = False) -> HasilBukti:
    """Verifikasi berkas Lean 4: subprocess bila biner ada, else dry-run."""
    mesin = None if paksa_dry_run else mesin_lean_tersedia()
    if mesin is None:  # dry-run: validasi sintaks murni tanpa biner
        return _luluskan(validasi_kering(sumber, "lean"), "", "dry-run")
    return _jalankan(mesin, sumber, ".lean", parse_lean_output, batas_waktu)


def cek_coq(sumber: str, batas_waktu: float = 60.0,
            paksa_dry_run: bool = False) -> HasilBukti:
    """Verifikasi berkas Coq: ``coqc`` bila ada, else dry-run."""
    mesin = None if paksa_dry_run else mesin_coq_tersedia()
    if mesin is None:
        return _luluskan(validasi_kering(sumber, "coq"), "", "dry-run")
    return _jalankan(mesin, sumber, ".v", parse_coq_output, batas_waktu)


def ulangi_taktik(t: Teorema, antrean: Optional[Sequence[str]] = None,
                  bahasa: str = "lean",
                  paksa_dry_run: bool = False) -> List[HasilBukti]:
    """Iterasi antrean saran taktik: rakit bukti per taktik lalu periksa;
    berhenti pada taktik pertama yang lulus (pola human-in-the-loop)."""
    hasil: List[HasilBukti] = []
    for taktik in (antrean or t.antrean_taktik):
        kerangka = kerangka_coq if bahasa == "coq" else kerangka_lean
        cek = cek_coq if bahasa == "coq" else cek_lean
        h = cek(kerangka(t, taktik), paksa_dry_run=paksa_dry_run)
        hasil.append(h)
        if h.lulus and not _ada_sorry(h):
            break
    return hasil


# ------------------------------------------------------------------- SMOKE

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (dry-run + generasi teks bukti kecil yang sah)."""
    hasil: List[Tuple[str, bool, str]] = []

    def chk(nama: str, ok: bool, detail: str) -> None:
        hasil.append((nama, bool(ok), detail))

    t_ind = TEMPLAT_TEOREMA["induksi"]
    lean_ind = t_ind.lean.format(nama="nol_kanan")
    coq_ind = t_ind.coq.format(nama="nol_kanan")
    ok1 = ("theorem nol_kanan (n : Nat) : n + 0 = n := by" in lean_ind
           and "induction n with" in lean_ind and "| zero => simp" in lean_ind
           and "| succ m ih => simp [ih]" in lean_ind
           and "Theorem nol_kanan" in coq_ind and "Proof." in coq_ind
           and "Qed." in coq_ind and "induction n as [| m IH]" in coq_ind)
    chk("templat.induksi", ok1, "kerangka Lean 4 + Coq lengkap (zero/succ)")

    ok3 = ("congr" in TEMPLAT_TEOREMA["kongruensi"].lean
           and "congruence" in TEMPLAT_TEOREMA["kongruensi"].coq
           and TEMPLAT_TEOREMA["omega_aritmetika"].antrean_taktik[0]
           == "omega" and "lia" in TEMPLAT_TEOREMA["omega_aritmetika"].coq)
    chk("templat.kongruensi_omega", ok3, "kongruensi & omega/lia hadir")

    teorema = [Teorema("tambah_nol", "n + 0 = n", "(n : Nat)",
                       ("omega", "simp"))]
    berkas = susun_berkas_lean(teorema)
    h = cek_lean(berkas, paksa_dry_run=True)
    ok4 = (h.mesin == "dry-run" and h.lulus and not h.diagnostik
           and "import Mathlib.Tactic" in berkas
           and "theorem tambah_nol (n : Nat) : n + 0 = n := by" in berkas)
    chk("rakit.lean_dry_run", ok4, "berkas .lean sah, mesin=%s" % h.mesin)

    berkas_v = susun_berkas_coq(teorema)
    h_coq = cek_coq(berkas_v, paksa_dry_run=True)
    ok5 = (h_coq.mesin == "dry-run" and h_coq.lulus
           and "Require Import Lia." in berkas_v and "Qed." in berkas_v)
    chk("rakit.coq_dry_run", ok5, "berkas .v sah via dry-run")

    rusak = kerangka_lean(teorema[0], "(simp [Nat.zero_add")
    h_rusak = cek_lean(rusak, paksa_dry_run=True)
    ok6 = (not h_rusak.lulus
           and any("delimiter" in d.pesan for d in h_rusak.diagnostik))
    chk("dry_run.delimiter_error", ok6, "kurung tak seimbang terdeteksi")

    h_sorry = cek_lean(kerangka_lean(teorema[0], "sorry"), paksa_dry_run=True)
    ok7 = _ada_sorry(h_sorry) and not h_sorry.lulus
    chk("dry_run.sorry_warning", ok7, "sorry ditandai belum lengkap")

    luaran = ("uji.lean:3:12: error: unknown identifier 'foo'\n"
              "uji.lean:4:0: error: unsolved goals\n⊢ n + 0 = n\n"
              "uji.lean:5:0: warning: declaration uses 'sorry'")
    diag = parse_lean_output(luaran)
    ok8 = (len(diag) == 3 and diag[0].tingkat == "error"
           and "unknown identifier" in diag[0].pesan
           and sum(1 for d in diag if d.tingkat == "error") == 2)
    chk("parser.lean_diagnostik", ok8, "2 error + 1 warning terparse")

    diag_coq = parse_coq_output(
        'File "./uji.v", line 2, characters 0-15:\n'
        'Error: The reference foo was not found.')
    ok9 = (len(diag_coq) == 1 and diag_coq[0].tingkat == "error"
           and diag_coq[0].baris == 2)
    chk("parser.coq_diagnostik", ok9, "galat coqc baris 2 terparse sekali")

    hasil_taktik = ulangi_taktik(teorema[0], ("(simp", "omega"),
                                 paksa_dry_run=True)
    ok10 = (len(hasil_taktik) == 2 and not hasil_taktik[0].lulus
            and hasil_taktik[1].lulus
            and hasil_taktik[1].mesin == "dry-run")
    chk("ulangi_taktik.antrean", ok10, "taktik rusak dilewati, omega lolos")

    deteksi = cek_lean(berkas)  # deteksi otomatis: biner ada -> subprocess
    ok11 = deteksi.mesin in ("lake", "lean", "dry-run")
    chk("engine.deteksi_otomatis", ok11, "mesin=%s" % deteksi.mesin)
    return hasil


if __name__ == "__main__":  # python3 formal_math/proof_assistants.py
    for nama, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {nama} {detail}")
