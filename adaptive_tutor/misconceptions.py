"""
Diagnosis miskonsepsi & sintesis latihan pengejar titik lemah.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill Mastery
Coach):
- Teknik 19.4: Misconception Diagnosis & Targeted Remediation — bank aturan
  pola-kesalahan -> miskonsepsi, pencocokan pada jawaban salah dengan
  toleransi numerik dan bentuk ekspresi (AST), penunjuk pelajaran remediasi,
  profil miskonsepsi per pebelajar.
- Teknik 19.11: Error-Log & Weak-Spot Drill Synthesizer — agregasi log
  kesalahan -> frekuensi per kategori -> paket latihan tertarget dengan
  generator variasi butir.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

_OPERASI = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def evaluasi_ekspresi(teks: str) -> Optional[float]:
    """Evaluasi ekspresi aritmetika aman (AST putih-list, tanpa eval)."""
    try:
        pohon = ast.parse(teks.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return None

    def jalan(node: ast.AST) -> Optional[float]:
        if isinstance(node, ast.Expression):
            return jalan(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERASI:
            kiri, kanan = jalan(node.left), jalan(node.right)
            if kiri is None or kanan is None:
                return None
            try:
                return float(_OPERASI[type(node.op)](kiri, kanan))
            except (ZeroDivisionError, OverflowError):
                return None
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERASI:
            v = jalan(node.operand)
            return None if v is None else float(_OPERASI[type(node.op)](v))
        return None

    return jalan(pohon)


def bentuk_ekspresi(teks: str) -> str:
    """Bentuk (shape) ekspresi: susunan operator tanpa angka, mis. 'a+b'."""
    try:
        pohon = ast.parse(teks.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return "?"

    def jalan(node: ast.AST) -> str:
        if isinstance(node, ast.Expression):
            return jalan(node.body)
        if isinstance(node, ast.Constant):
            return "n"
        if isinstance(node, ast.BinOp):
            simbol = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
                      ast.Div: "/", ast.Pow: "^", ast.Mod: "%"}.get(type(node.op), "?")
            return f"({jalan(node.left)}{simbol}{jalan(node.right)})"
        if isinstance(node, ast.UnaryOp):
            return f"(-{jalan(node.operand)})"
        return "?"

    return _tanpa_kurung_luar(jalan(pohon))


def _tanpa_kurung_luar(s: str) -> str:
    """Buang kurung pembungkus paling luar bila melingkupi seluruh string."""
    while s.startswith("(") and s.endswith(")"):
        dalam, kedalaman, seimbang = s[1:-1], 0, True
        for ch in dalam:
            if ch == "(":
                kedalaman += 1
            elif ch == ")":
                kedalaman -= 1
                if kedalaman < 0:
                    seimbang = False
                    break
        if seimbang and kedalaman == 0:
            s = dalam
        else:
            break
    return s


# ------------------------------------------------------------- bank aturan
@dataclass
class AturanMiskonsepsi:
    """Aturan: deteksi pola jawaban salah -> miskonsepsi + remediasi."""
    kode: str
    nama: str
    deskripsi: str
    deteksi: Callable[[Dict[str, Any]], bool]  # konteks: soal, benar, jawaban
    pelajaran: str


def _dekat(a: Optional[float], b: Optional[float], tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= tol * max(1.0, abs(b))


BANK_ATURAN: List[AturanMiskonsepsi] = [
    AturanMiskonsepsi(
        "KONKAT", "Penjumlahan dibaca sebagai penggabungan angka",
        "Siswa menjawab 'ab' untuk a+b (mis. 2+3=23) — miskonsepsi notasi.",
        lambda c: (str(c["jawaban"]).replace(" ", "").replace(".", "", 1).isdigit()
                   and _dekat(evaluasi_ekspresi(f"{c['a']}{c['b']}"),
                              evaluasi_ekspresi(str(c["jawaban"])), 1e-9)
                   if c.get("a") is not None and c.get("b") is not None else False),
        "pelajaran: makna penjumlahan sebagai penggabungan himpunan"),
    AturanMiskonsepsi(
        "TANDA_MINUS", "Tanda negatif hilang saat memindah ruas",
        "Jawaban bernilai kebalikan tanda dari jawaban benar (b = -b').",
        lambda c: (_dekat(evaluasi_ekspresi(str(c["jawaban"])),
                          -evaluasi_ekspresi(str(c["benar"])), 1e-9)
                   if evaluasi_ekspresi(str(c["benar"])) not in (None, 0.0) else False),
        "pelajaran: sifat pembatalan dan pindah ruas"),
    AturanMiskonsepsi(
        "BALIK_BAGI", "Membalik pecahan yang salah saat pembagian",
        "a/b dijawab b/a — hasil kali jawaban siswa × jawaban benar = a²... "
        "deteksi: jawaban ≈ 1/jawaban_benar saat soal berbentuk bagi.",
        lambda c: (c.get("bentuk_soal") == "bagi"
                   and _dekat(evaluasi_ekspresi(str(c["jawaban"])),
                              1.0 / evaluasi_ekspresi(str(c["benar"])), 1e-6)
                   if evaluasi_ekspresi(str(c["benar"])) not in (None, 0.0) else False),
        "pelajaran: membagi = mengalikan kebalikan pembagi"),
    AturanMiskonsepsi(
        "PECAHAN_JUMLAH", "Menjumlahkan pembilang & penyebut langsung",
        "a/b + c/d dijawab (a+c)/(b+d) — penjumlahan olah-raga skor.",
        lambda c: (c.get("bentuk_soal") == "tambah_pecahan"
                   and c.get("jawaban_bentuk") in ("(n+n)/(n+n)", "(n+n)/(n+n)".replace("(", "", 2))
                   and _dekat(evaluasi_ekspresi(str(c["jawaban"])),
                              c.get("nilai_salah_dugaan"), 1e-6)
                   if c.get("nilai_salah_dugaan") is not None else False),
        "pelajaran: samakan penyebut sebelum menjumlah"),
    AturanMiskonsepsi(
        "AKAR_KUADRAT", "sqrt(a²+b²) dianggap a+b",
        "Siswa memindahkan akar ke masing-masing suku.",
        lambda c: (c.get("bentuk_soal") == "phytagoras"
                   and _dekat(evaluasi_ekspresi(str(c["jawaban"])),
                              c.get("a", 0) + c.get("b", 0), 1e-6)),
        "pelajaran: akar berlaku untuk seluruh ekspresi"),
    AturanMiskonsepsi(
        "DISTRIBUSI", "a(b+c) dijawab ab+c",
        "Perkalian hanya menempel pada suku pertama.",
        lambda c: (c.get("bentuk_soal") == "distribusi"
                   and _dekat(evaluasi_ekspresi(str(c["jawaban"])),
                              c.get("salah_dugaan"), 1e-6)
                   if c.get("salah_dugaan") is not None else False),
        "pelajaran: sifat distributif penuh"),
]


def diagnosis(soal: str, jawaban_benar: Any, jawaban_siswa: Any,
              konteks: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Diagnosis satu jawaban salah terhadap bank aturan.

    Konteks opsional: a, b (operand), bentuk_soal, nilai_salah_dugaan, dll.
    Return miskonsepsi tercocok pertama, atau None bila tak dikenali.
    """
    jawaban_siswa_str = str(jawaban_siswa).strip()
    jawaban_benar_str = str(jawaban_benar).strip()
    # benar (dengan toleransi numerik) -> bukan kesalahan
    vs, vb = evaluasi_ekspresi(jawaban_siswa_str), evaluasi_ekspresi(jawaban_benar_str)
    if jawaban_siswa_str == jawaban_benar_str or _dekat(vs, vb, 1e-4):
        return None
    konteks = {"soal": soal, "benar": jawaban_benar_str,
               "jawaban": jawaban_siswa_str,
               "bentuk_jawaban": bentuk_ekspresi(jawaban_siswa_str),
               "jawaban_bentuk": bentuk_ekspresi(jawaban_siswa_str),
               **(konteks or {})}
    for aturan in BANK_ATURAN:
        try:
            if aturan.deteksi(konteks):
                return {"kode": aturan.kode, "nama": aturan.nama,
                        "deskripsi": aturan.deskripsi,
                        "pelajaran": aturan.pelajaran}
        except Exception:  # pragma: no cover - aturan defensif
            continue
    return {"kode": "TAK_DIKENAL", "nama": "Pola kesalahan tak terpetakan",
            "deskripsi": f"jawaban {jawaban_siswa_str!r} vs benar {jawaban_benar_str!r}",
            "pelajaran": "ulas konsep dasar bersama tutor"}


# ------------------------------------------------- profil per pebelajar
@dataclass
class ProfilMiskonsepsi:
    """Profil agregat miskonsepsi seorang pebelajar."""
    nama: str
    log: List[Dict[str, Any]] = field(default_factory=list)

    def catat(self, soal: str, jawaban_benar: Any, jawaban_siswa: Any,
              konteks: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Catat satu kesalahan; return diagnosis (None bila jawaban benar)."""
        d = diagnosis(soal, jawaban_benar, jawaban_siswa, konteks)
        if d is not None:
            self.log.append({"soal": soal, "diagnosis": d})
        return d

    def frekuensi(self) -> Dict[str, int]:
        """Frekuensi miskonsepsi per kode kategori."""
        out: Dict[str, int] = {}
        for e in self.log:
            kode = e["diagnosis"]["kode"]
            out[kode] = out.get(kode, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def laporan(self) -> Dict[str, Any]:
        freq = self.frekuensi()
        total = sum(freq.values())
        return {
            "pebelajar": self.nama, "total_kesalahan": total,
            "frekuensi": freq,
            "teratas": (max(freq.items(), key=lambda kv: kv[1])
                        if freq else None),
            "rekomendasi": ([BANK_ATURAN_KODE[k].pelajaran
                             for k in list(freq)[:3] if k in BANK_ATURAN_KODE]
                            if freq else []),
        }


BANK_ATURAN_KODE: Dict[str, AturanMiskonsepsi] = {a.kode: a for a in BANK_ATURAN}


# ------------------------------------- Teknik 19.11: drill synthesizer
@dataclass
class ButirDrill:
    """Satu butir latihan hasil sintesis (variasi dari templat)."""
    soal: str
    jawaban: Any
    target_miskonsepsi: str
    variasi_ke: int = 0


TEMPLAT_VARIASI: Dict[str, List[Callable[[int, int], Tuple[str, float]]]] = {
    # kode miskonsepsi -> daftar generator (a, b) -> (teks soal, jawaban)
    "TANDA_MINUS": [
        lambda a, b: (f"Selesaikan: x + {a} = {b + a}. Berapa x?", float(b)),
        lambda a, b: (f"Selesaikan: x - {a} = {b - a}. Berapa x?", float(b)),
    ],
    "BALIK_BAGI": [
        lambda a, b: (f"Hitung {a * b} / {a} = ?", float(b)),
        lambda a, b: (f"Hitung {a * b} / {b} = ?", float(a)),
    ],
    "DISTRIBUSI": [
        lambda a, b: (f"Hitung {a} * ({b} + 3) = ?", float(a * (b + 3))),
        lambda a, b: (f"Hitung {a} * ({b} + 5) = ?", float(a * (b + 5))),
    ],
    "KONKAT": [
        lambda a, b: (f"Andi punya {a} kelereng, Budi {b}. Jumlah kelereng keduanya?",
                      float(a + b)),
        lambda a, b: (f"{a} + {b} = ?", float(a + b)),
    ],
    "AKAR_KUADRAT": [
        lambda a, b: (f"Segitiga siku-siku dengan sisi {3 * a} dan {4 * a}. "
                      f"Sisi miringnya? (bulatkan 2 desimal)",
                      round((9 * a * a + 16 * a * a) ** 0.5, 2)),
    ],
}


def buat_drill(kode_miskonsepsi: str, jumlah: int = 5,
               mulai: int = 2) -> List[ButirDrill]:
    """Sintesis paket drill untuk satu kategori miskonsepsi (variasi bertingkat)."""
    templat = TEMPLAT_VARIASI.get(kode_miskonsepsi)
    if not templat:
        return []
    butir: List[ButirDrill] = []
    for i in range(jumlah):
        gen = templat[i % len(templat)]
        a = mulai + i
        b = mulai + i + 1
        teks, jawaban = gen(a, b)
        butir.append(ButirDrill(teks, jawaban, kode_miskonsepsi, variasi_ke=i + 1))
    return butir


def paket_drill_profil(profil: ProfilMiskonsepsi, per_kategori: int = 4
                       ) -> Dict[str, List[ButirDrill]]:
    """Paket drill tertarget: kategori terbanyak mendapat butir terbanyak."""
    freq = profil.frekuensi()
    paket: Dict[str, List[ButirDrill]] = {}
    for kode, n in freq.items():
        jumlah = per_kategori if n >= 2 else 2
        paket[kode] = buat_drill(kode, jumlah=jumlah)
    return paket


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul misconceptions (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        return evaluasi_ekspresi("2 + 3 * 4") == 14.0, evaluasi_ekspresi("2+3*4")
    tambah("miscon.evaluasi_ast", _t1)

    def _t2():
        return bentuk_ekspresi("(1+2)/(3+4)") == "(n+n)/(n+n)", \
            bentuk_ekspresi("(1+2)/(3+4)")
    tambah("miscon.bentuk_ekspresi", _t2)

    def _t3():
        # jawaban benar dgn toleransi -> None
        d = diagnosis("2+3", 5, "5.0000001")
        d2 = diagnosis("2+3", 5, "23", konteks={"a": 2, "b": 3})
        return d is None and d2 is not None and d2["kode"] == "KONKAT", \
            f"benar={d}, salah={d2['kode'] if d2 else None}"
    tambah("miscon.konkat", _t3)

    def _t4():
        d = diagnosis("x + 7 = 12", 5, "-5")
        return d is not None and d["kode"] == "TANDA_MINUS", \
            f"{d['kode'] if d else None}: {d['deskripsi'][:40] if d else ''}"
    tambah("miscon.tanda_minus", _t4)

    def _t5():
        d = diagnosis("12 / 4", 3, "0.333333", konteks={"bentuk_soal": "bagi"})
        return d is not None and d["kode"] == "BALIK_BAGI", \
            f"{d['kode'] if d else None}"
    tambah("miscon.balik_bagi", _t5)

    def _t6():
        d = diagnosis("3*(4+2)", 18, "14", konteks={
            "bentuk_soal": "distribusi", "salah_dugaan": 3 * 4 + 2})
        return d is not None and d["kode"] == "DISTRIBUSI", \
            f"{d['kode'] if d else None}"
    tambah("miscon.distribusi", _t5 and _t6)

    def _t7():
        p = ProfilMiskonsepsi("sinta")
        p.catat("x+7=12", 5, "-5")                       # TANDA_MINUS
        p.catat("x-3=1", 4, "-4")                        # TANDA_MINUS
        p.catat("12/4", 3, "0.333333", {"bentuk_soal": "bagi"})  # BALIK_BAGI
        p.catat("2+3", 5, "5")                           # benar -> tak dicatat
        lap = p.laporan()
        ok = (lap["total_kesalahan"] == 3
              and lap["frekuensi"]["TANDA_MINUS"] == 2
              and lap["teratas"][0] == "TANDA_MINUS")
        return ok, f"freq={lap['frekuensi']}, teratas={lap['teratas']}"
    tambah("miscon.profil", _t7)

    def _t8():
        p = ProfilMiskonsepsi("raka")
        p.catat("x+7=12", 5, "-5")
        p.catat("x-3=1", 4, "-4")
        paket = paket_drill_profil(p, per_kategori=4)
        drill = paket.get("TANDA_MINUS", [])
        ok = (len(drill) == 4 and all(d.target_miskonsepsi == "TANDA_MINUS"
                                      for d in drill)
              and drill[0].jawaban != drill[1].jawaban)
        return ok, f"{len(drill)} butir: {drill[0].soal!r} -> {drill[0].jawaban}"
    tambah("miscon.drill_sintesis", _t8)
    return hasil
