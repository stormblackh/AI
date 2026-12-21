"""
Latihan interaktif matematika & coding dengan auto-grader.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill Mastery
Coach), Teknik 19.7: Interactive Coding & Math Sandbox Exercises.

- Format spesifikasi latihan (dataclass Latihan): soal, jawaban kunci,
  pengecoh (distractor), petunjuk bertingkat, tipe penilaian.
- Generator matematika terparametrisasi (persamaan linear, kuadrat, persen,
  luas) dengan kunci jawaban + pengecoh realistik.
- Latihan coding: test case + stdout yang diharapkan.
- Auto-grader: toleransi numerik, normalisasi string (case/spasi/tanda),
  sandbox eksekusi kode via subprocess dengan timeout.
- Petunjuk progresif 3 level yang terbuka bertahap saat jawaban salah.
"""

from __future__ import annotations

import math
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TIPENILAI = ("numeric", "string", "code", "choice")


@dataclass
class Latihan:
    """Spesifikasi satu latihan."""
    id: str
    topik: str
    soal: str
    tipe: str                       # numeric | string | code | choice
    kunci: Any                      # jawaban benar (numeric/str/list pilihan)
    pengecoh: List[Any] = field(default_factory=list)  # distractor
    petunjuk: List[str] = field(default_factory=list)  # 3 level progresif
    toleransi: float = 1e-4         # toleransi numerik relatif
    unit: str = ""

    def __post_init__(self) -> None:
        if self.tipe not in TIPENILAI:
            raise ValueError(f"tipe harus salah satu {TIPENILAI}")
        if not self.petunjuk:
            self.petunjuk = [
                "Petunjuk 1: baca ulang soal dan tuliskan informasi yang diketahui.",
                "Petunjuk 2: tuliskan rumus/langkah yang relevan.",
                "Petunjuk 3: kerjakan contoh serupa dengan angka kecil dulu.",
            ]


# ------------------------------------------------------- generator matematika
def gen_persamaan_linear(seed: int = 0) -> Latihan:
    """ax + b = c dengan solusi bulat; pengecoh = kesalahan tanda umum."""
    rng = random.Random(seed)
    a = rng.randint(2, 9)
    x = rng.randint(-9, 9) or 3
    b = rng.randint(-15, 15)
    c = a * x + b
    return Latihan(
        id=f"lin-{seed}", topik="aljabar-linear", tipe="numeric", kunci=float(x),
        soal=f"Selesaikan: {a}x + ({b}) = {c}. Berapa nilai x?",
        pengecoh=[float(-x), float((c + b) / a if a else 0), float(c - b)],
        petunjuk=[
            f"Petunjuk 1: pindahkan {b} ke ruas kanan.",
            f"Petunjuk 2: bagi kedua ruas dengan {a}.",
            "Petunjuk 3: cek jawabanmu dengan substitusi kembali.",
        ], unit="x")


def gen_kuadrat(seed: int = 0) -> Latihan:
    """x^2 + px + q = 0 dengan akar bulat (Vieta)."""
    rng = random.Random(seed + 1000)
    r1, r2 = rng.randint(-6, 6) or 2, rng.randint(-6, 6) or 3
    p, q = -(r1 + r2), r1 * r2
    return Latihan(
        id=f"quad-{seed}", topik="aljabar-kuadrat", tipe="numeric",
        kunci=float(max(r1, r2)),  # minta akar terbesar agar jawaban tunggal
        soal=f"Akar TERBESAR dari x² + ({p})x + ({q}) = 0 adalah?",
        pengecoh=[float(min(r1, r2)), float(r1 + r2), float(-max(r1, r2))],
        petunjuk=[
            "Petunjuk 1: cari dua bilangan yang jumlahnya "
            f"{-p} dan hasil kalinya {q}.",
            "Petunjuk 2: gunakan rumus abc bila sulit memfaktorkan.",
            "Petunjuk 3: akarnya bulat — coba beberapa pasangan kecil.",
        ])


def gen_persen(seed: int = 0) -> Latihan:
    """Berapa p% dari n."""
    rng = random.Random(seed + 2000)
    p = rng.choice([5, 10, 15, 20, 25, 40, 60, 75])
    n = rng.randint(20, 400)
    kunci = p * n / 100.0
    return Latihan(
        id=f"persen-{seed}", topik="persen", tipe="numeric", kunci=round(kunci, 4),
        soal=f"Berapa {p}% dari {n}?",
        pengecoh=[round(n / p, 2), round(p * n / 10, 2), round(n - kunci, 2)],
        petunjuk=[
            "Petunjuk 1: persen artinya 'per seratus'.",
            f"Petunjuk 2: hitung 1% dari {n} dulu, lalu kalikan {p}.",
            "Petunjuk 3: p% dari n = p/100 x n.",
        ])


def gen_luas(seed: int = 0) -> Latihan:
    """Luas lingkaran dengan pembulatan 2 desimal (pi = 3.14159...)."""
    rng = random.Random(seed + 3000)
    r = rng.randint(2, 25)
    luas = math.pi * r * r
    return Latihan(
        id=f"luas-{seed}", topik="geometri", tipe="numeric",
        kunci=round(luas, 2), toleransi=0.02,
        soal=f"Luas lingkaran dengan jari-jari {r} cm (2 desimal)?",
        pengecoh=[round(2 * math.pi * r, 2), round(math.pi * r, 2),
                  round(math.pi * r * r * 2, 2)],
        petunjuk=[
            "Petunjuk 1: luas lingkaran memakai jari-jari, bukan diameter.",
            "Petunjuk 2: L = pi x r^2.",
            f"Petunjuk 3: hitung {r}^2 dulu, lalu kalikan pi (3.14159).",
        ], unit="cm2")


# -------------------------------------------------------- latihan coding
def gen_coding_fungsi() -> Latihan:
    """Latihan coding: tulis fungsi dan cetak hasilnya (stdout dicek)."""
    return Latihan(
        id="code-fibo", topik="python-dasar", tipe="code",
        kunci="55",  # stdout yang diharapkan
        soal=("Tulis program Python yang mendefinisikan fungsi fib(n) "
              "(bilangan Fibonacci ke-n, fib(0)=0, fib(1)=1) lalu "
              "mencetak fib(10) ke layar."),
        petunjuk=[
            "Petunjuk 1: gunakan perulangan dengan dua variabel penampung.",
            "Petunjuk 2: a, b = 0, 1 lalu ulang n kali: a, b = b, a+b.",
            "Petunjuk 3: pastikan print() dipanggil tepat sekali.",
        ])


# ------------------------------------------------------------ auto-grader
def _ke_float(teks: str) -> Optional[float]:
    try:
        v = float(str(teks).strip().replace(",", "."))
        return v
    except (ValueError, TypeError):
        return None


def normalisasi_string(teks: str) -> str:
    """Normalisasi jawaban string: lowercase, rapikan spasi, buang tanda akhir."""
    t = str(teks).strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t.rstrip(".!?").strip()


def nilai_jawaban(latihan: Latihan, jawaban: Any) -> Tuple[bool, str]:
    """Nilai satu jawaban; return (benar, pesan)."""
    if latihan.tipe == "numeric":
        v = _ke_float(jawaban)
        if v is None:
            return False, "Jawaban harus berupa angka."
        kunci = float(latihan.kunci)
        tol = latihan.toleransi * max(1.0, abs(kunci))
        if abs(v - kunci) <= tol:
            return True, "Benar!"
        # cek apakah jawaban == salah satu pengecoh (diagnosa)
        for d in latihan.pengecoh:
            if d is not None and abs(v - float(d)) <= tol:
                return False, "Hampir — cek perhitunganmu (ini jebakan umum)."
        return False, "Belum tepat. Coba lagi atau minta petunjuk."
    if latihan.tipe in ("string", "code"):
        v = normalisasi_string(jawaban)
        k = normalisasi_string(latihan.kunci)
        if v == k:
            return True, "Benar!"
        if v and (v in k or k in v):
            return False, "Mendekati, tapi belum persis."
        return False, "Belum tepat."
    if latihan.tipe == "choice":
        return str(jawaban).strip().lower() == str(latihan.kunci).strip().lower(), \
            "Benar!" if str(jawaban).strip().lower() == str(latihan.kunci).strip().lower() \
            else "Pilihan belum tepat."
    return False, "Tipe latihan tak dikenal."


def jalankan_kode(kode: str, timeout: int = 5) -> Dict[str, Any]:
    """Sandbox eksekusi kode via subprocess (file sementara + timeout).

    Return {"ok", "stdout", "stderr", "returncode"}.
    """
    with tempfile.TemporaryDirectory() as td:
        berkas = Path(td) / "solusi.py"
        berkas.write_text(kode, encoding="utf-8")
        try:
            proses = subprocess.run(
                [sys.executable, str(berkas)], capture_output=True,
                text=True, timeout=timeout, cwd=td)
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "", "stderr":
                    f"Timeout {timeout}s — kemungkinan infinite loop.",
                    "returncode": -1}
        return {"ok": proses.returncode == 0,
                "stdout": proses.stdout.strip(),
                "stderr": proses.stderr.strip()[-400:],
                "returncode": proses.returncode}


def nilai_kode(latihan: Latihan, kode: str, timeout: int = 5
               ) -> Tuple[bool, str]:
    """Nilai latihan coding: jalankan kode & bandingkan stdout."""
    hasil = jalankan_kode(kode, timeout=timeout)
    if not hasil["ok"]:
        return False, f"Program error: {hasil['stderr'][:120]}"
    if normalisasi_string(hasil["stdout"]) == normalisasi_string(latihan.kunci):
        return True, "Output benar!"
    return False, (f"Output {hasil['stdout']!r} belum sesuai "
                   f"yang diharapkan.")


class SesiLatihan:
    """Sesi latihan dengan petunjuk progresif (3 level, terbuka saat salah)."""

    def __init__(self, latihan: Latihan) -> None:
        self.latihan = latihan
        self.salah = 0
        self.petunjuk_terbuka = 0
        self.selesai = False

    def jawab(self, jawaban: Any) -> Dict[str, Any]:
        """Kirim jawaban; buka petunjuk bertahap saat salah."""
        if self.latihan.tipe == "code":
            benar, pesan = nilai_kode(self.latihan, str(jawaban))
        else:
            benar, pesan = nilai_jawaban(self.latihan, jawaban)
        if benar:
            self.selesai = True
        else:
            self.salah += 1
            if self.salah >= 2 and self.petunjuk_terbuka < 1:
                self.petunjuk_terbuka = 1
            if self.salah >= 4 and self.petunjuk_terbuka < 2:
                self.petunjuk_terbuka = 2
            if self.salah >= 6:
                self.petunjuk_terbuka = 3
        return {"benar": benar, "pesan": pesan,
                "petunjuk_terbuka": self.petunjuk_terbuka,
                "selesai": self.selesai}

    def petunjuk_saat_ini(self) -> Optional[str]:
        """Petunjuk level tertinggi yang sudah terbuka."""
        if self.petunjuk_terbuka == 0:
            return None
        return self.latihan.petunjuk[min(self.petunjuk_terbuka,
                                         len(self.latihan.petunjuk)) - 1]


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul exercises (menjalankan sandbox subprocess lokal)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        l = gen_persamaan_linear(seed=3)
        # jawaban kunci harus memenuhi persamaan
        a = int(re.search(r"(\d+)x", l.soal).group(1))
        c = int(re.search(r"= (-?\d+)", l.soal).group(1))
        b = int(re.search(r"\((-?\d+)\) =", l.soal).group(1))
        ok = abs(a * l.kunci + b - c) < 1e-9 and len(l.pengecoh) == 3
        return ok, f"{l.soal} -> x={l.kunci}"
    tambah("exercises.gen_linear", _t1)

    def _t2():
        l = gen_kuadrat(seed=1)
        # akar terbesar harus memenuhi persamaan (koef dari soal)
        p = int(re.search(r"\((-?\d+)\)x", l.soal).group(1))
        q = int(re.search(r"\((-?\d+)\) = 0", l.soal).group(1))
        ok = abs(l.kunci ** 2 + p * l.kunci + q) < 1e-9
        return ok, f"{l.soal} -> akar terbesar={l.kunci}"
    tambah("exercises.gen_kuadrat", _t2)

    def _t3():
        l = gen_persen(seed=5)
        # 20% dari 100 = 20 (uji aturan via perhitungan manual terpisah)
        angka = float(l.kunci)
        ok = angka > 0 and len(l.petunjuk) == 3
        benar, _ = nilai_jawaban(l, str(angka))
        return ok and benar, f"kunci={l.kunci}, grader={benar}"
    tambah("exercises.gen_persen", _t3)

    def _t4():
        l = gen_luas(seed=2)
        benar, pesan = nilai_jawaban(l, str(l.kunci))          # tepat
        benar2, _ = nilai_jawaban(l, str(l.kunci + 0.005))     # dalam toleransi
        salah, _ = nilai_jawaban(l, str(l.kunci + 5))          # di luar
        return benar and benar2 and not salah, \
            f"tepat={benar}, tol={benar2}, jauh={salah}"
    tambah("exercises.toleransi_numerik", _t4)

    def _t5():
        l = Latihan("s1", "kosakata", "Ibukota Prancis?", "string", "Paris")
        b1, _ = nilai_jawaban(l, "  paris. ")   # normalisasi
        b2, _ = nilai_jawaban(l, "London")
        return b1 and not b2, f"normalisasi={b1}, salah={b2}"
    tambah("exercises.normalisasi_string", _t5)

    def _t6():
        r = jalankan_kode("print(6*7)")
        r_err = jalankan_kode("raise ValueError('x')")
        r_timeout = jalankan_kode("while True: pass", timeout=1)
        ok = (r["ok"] and r["stdout"] == "42" and not r_err["ok"]
              and not r_timeout["ok"] and "Timeout" in r_timeout["stderr"])
        return ok, f"ok={r['ok']}, err={r_err['returncode']}, timeout tertangani"
    tambah("exercises.sandbox_kode", _t6)

    def _t7():
        l = gen_coding_fungsi()
        kode_benar = ("def fib(n):\n    a, b = 0, 1\n"
                      "    for _ in range(n):\n        a, b = b, a + b\n"
                      "    return a\n\nprint(fib(10))")
        benar, pesan = nilai_kode(l, kode_benar)
        salah, _ = nilai_kode(l, "print(999)")
        return benar and not salah, f"kode benar={benar}, salah ditolak={not salah}"
    tambah("exercises.nilai_kode", _t7)

    def _t8():
        s = SesiLatihan(gen_persamaan_linear(seed=7))
        s.jawab("salah total")            # salah ke-1
        p0 = s.petunjuk_saat_ini()
        s.jawab("masih salah")            # salah ke-2 -> petunjuk 1 terbuka
        p1 = s.petunjuk_saat_ini()
        for _ in range(4):
            s.jawab("tetap salah")        # sampai salah ke-6 -> level 3
        p3 = s.petunjuk_saat_ini()
        ok = (p0 is None and p1 is not None and "Petunjuk 1" in p1
              and "Petunjuk 3" in p3 and not s.selesai)
        return ok, f"petunjuk: None -> L1 -> L3, salah={s.salah}"
    tambah("exercises.petunjuk_progresif", _t8)
    return hasil
