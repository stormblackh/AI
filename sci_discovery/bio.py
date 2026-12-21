"""
Bioinformatika: parser sekuens & alignment global Needleman-Wunsch.

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.2: Biopython Sequence Alignment & Genomic Parser.

Bagian murni (tanpa dependensi pihak ketiga):
- Parser & generator FASTA.
- Parser GenBank-lite (header LOCUS/DEFINITION + tabel FEATURES dasar).
- Reverse complement (DNA dengan kode ambiguitas IUPAC).
- Translasi codon ke protein (tabel kode genetik standar NCBI).
- Needleman-Wunsch global alignment dengan gap linear + traceback.
- Indeks k-mer + pencocokan eksak.

Fasad Biopython dimuat secara lazy (opsional): pip install biopython
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

KOMPLEMEN = {
    "A": "T", "T": "A", "G": "C", "C": "G", "U": "A", "N": "N",
    "R": "Y", "Y": "R", "S": "S", "W": "W", "K": "M", "M": "K",
    "B": "V", "V": "B", "D": "H", "H": "D", "-": "-",
}

# Tabel kode genetik standar (NCBI/1) — urutan basa TCAG per posisi.
# String AA standar NCBI table 1 untuk 64 kodon terurut TTT..GGG.
_AA1 = ("FFLLSSSSYY**CC*W"
        "LLLLPPPPHHQQRRRR"
        "IIIMTTTTNNKKSSRR"
        "VVVVAAAADDEEGGGG")
_BASA = "TCAG"
KODON_KE_AA: Dict[str, str] = {}
_idx = 0
for _b1 in _BASA:
    for _b2 in _BASA:
        for _b3 in _BASA:
            KODON_KE_AA[_b1 + _b2 + _b3] = _AA1[_idx]
            _idx += 1
del _idx


# ------------------------------------------------------------------ FASTA
def parse_fasta(teks: str) -> List[Tuple[str, str, str]]:
    """Parse teks FASTA -> daftar (id, deskripsi, sekuens)."""
    hasil: List[Tuple[str, str, str]] = []
    identitas: str = ""
    deskripsi: str = ""
    buf: Optional[List[str]] = None
    for baris in teks.splitlines():
        if baris.startswith(">"):
            if buf is not None:
                hasil.append((identitas or "", deskripsi, "".join(buf)))
            kepala = baris[1:].strip()
            bagian = kepala.split(None, 1)
            identitas = bagian[0] if bagian else ""
            deskripsi = bagian[1] if len(bagian) > 1 else ""
            buf = []
        elif buf is not None:
            buf.append(baris.strip().replace(" ", ""))
    if buf is not None:
        hasil.append((identitas or "", deskripsi, "".join(buf)))
    return hasil


def tulis_fasta(rekaman: Iterable[Tuple[str, str]], lebar: int = 60) -> str:
    """Generator FASTA dari pasangan (id|deskripsi, sekuens)."""
    baris: List[str] = []
    for kepala, seq in rekaman:
        baris.append(f">{kepala}")
        for i in range(0, len(seq), lebar):
            baris.append(seq[i:i + lebar])
    return "\n".join(baris) + "\n"


# ------------------------------------------------------------- GenBank-lite
def parse_genbank(teks: str) -> Dict[str, Any]:
    """Parser GenBank-lite: LOCUS/DEFINITION/ACCESSION + blok FEATURES dasar.

    Fitur dibaca dari baris berawalan spasi-5 + kunci fitur (mis. CDS, gene),
    lokasi setelahnya, lalu qualifier ``/kunci="nilai"`` sampai fitur berikut.
    """
    data: Dict[str, Any] = {"fitur": []}
    baris_list = teks.splitlines()
    for i, baris in enumerate(baris_list):
        if baris.startswith("LOCUS"):
            bag = baris.split()
            data["locus"] = bag[1] if len(bag) > 1 else ""
            data["panjang"] = int(bag[2]) if len(bag) > 2 and bag[2].isdigit() else 0
        elif baris.startswith("DEFINITION"):
            data["definisi"] = baris[12:].strip().rstrip(".")
        elif baris.startswith("ACCESSION"):
            data["aksesi"] = baris[12:].split()[0] if len(baris[12:].split()) else ""
        elif baris.startswith("VERSION"):
            data["versi"] = baris[8:].strip()
        elif baris.startswith("ORIGIN"):
            seq = ""
            for lanjut in baris_list[i + 1:]:
                if lanjut.startswith("//"):
                    break
                seq += "".join(ch for ch in lanjut if ch.isalpha())
            data["sekuens"] = seq.upper()
    # blok FEATURES
    if "FEATURES" in teks:
        dalam = False
        fitur: Optional[Dict[str, Any]] = None
        for baris in baris_list:
            if baris.startswith("FEATURES"):
                dalam = True
                continue
            if not dalam:
                continue
            if baris.startswith("ORIGIN") or baris.startswith("//"):
                break
            if len(baris) > 5 and baris[5] != " " and not baris.startswith("     "):
                continue
            if len(baris) > 21 and baris[5:21].strip() and baris[5] != " ":
                pass
            # kunci fitur: kolom 6-20 terisi, kolom 0-5 spasi
            if len(baris) > 5 and baris[:5] == "     " and baris[5:21].strip():
                if fitur is not None:
                    data["fitur"].append(fitur)
                kunci = baris[5:21].strip()
                lokasi = baris[21:].strip()
                fitur = {"kunci": kunci, "lokasi": lokasi, "qualifier": {}}
            elif fitur is not None and baris.strip().startswith("/"):
                isi = baris.strip()[1:]
                if "=" in isi:
                    k, v = isi.split("=", 1)
                    fitur["qualifier"][k] = v.strip('"')
                else:
                    fitur["qualifier"][isi] = True
        if fitur is not None:
            data["fitur"].append(fitur)
    return data


# --------------------------------------------------------- operasi sekuens
def reverse_complement(seq: str) -> str:
    """Komplemen terbalik sekuens DNA/RNA (huruf kecil dinormalisasi)."""
    s = seq.upper().replace(" ", "")
    return "".join(KOMPLEMEN.get(ch, "N") for ch in reversed(s))


def translasi(seq: str, offset: int = 0, berhenti_di_stop: bool = False) -> str:
    """Translasi DNA -> protein memakai kode genetik standar."""
    s = seq.upper().replace("U", "T")[offset:]
    aa: List[str] = []
    for i in range(0, len(s) - 2, 3):
        kodon = s[i:i + 3]
        residu = KODON_KE_AA.get(kodon, "X")
        if residu == "*" and berhenti_di_stop:
            aa.append(residu)
            break
        aa.append(residu)
    return "".join(aa)


def hitung_gc(seq: str) -> float:
    """Persentase GC dari sekuens nukleotida."""
    s = seq.upper()
    if not s:
        return 0.0
    gc = sum(1 for ch in s if ch in "GC")
    return 100.0 * gc / len(s)


# ------------------------------------------------------- Needleman-Wunsch
def needleman_wunsch(a: str, b: str, skor_cocok: int = 1,
                     skor_bedaa: int = -1, gap: int = -1
                     ) -> Tuple[int, str, str]:
    """Alignment global Needleman-Wunsch dengan penalti gap linear.

    Return (skor, seq_a_teralign, seq_b_teralign). Matriks skor full
    (O(len(a)*len(b))) dengan traceback tunggal deterministik.
    """
    n, m = len(a), len(b)
    skor = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        skor[i][0] = i * gap
    for j in range(1, m + 1):
        skor[0][j] = j * gap
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            diag = skor[i - 1][j - 1] + (skor_cocok if ai == b[j - 1] else skor_bedaa)
            atas = skor[i - 1][j] + gap
            kiri = skor[i][j - 1] + gap
            skor[i][j] = max(diag, atas, kiri)
    # traceback dari (n, m)
    sa: List[str] = []
    sb: List[str] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and skor[i][j] == skor[i - 1][j - 1] + (
                skor_cocok if a[i - 1] == b[j - 1] else skor_bedaa):
            sa.append(a[i - 1]); sb.append(b[j - 1]); i -= 1; j -= 1
        elif i > 0 and skor[i][j] == skor[i - 1][j] + gap:
            sa.append(a[i - 1]); sb.append("-"); i -= 1
        else:
            sa.append("-"); sb.append(b[j - 1]); j -= 1
    return skor[n][m], "".join(reversed(sa)), "".join(reversed(sb))


def identitas_alignment(aln_a: str, aln_b: str) -> float:
    """Persentase kolom identik dari hasil alignment."""
    if not aln_a:
        return 0.0
    sama = sum(1 for x, y in zip(aln_a, aln_b) if x == y and x != "-")
    return 100.0 * sama / len(aln_a)


# ------------------------------------------------------ indeks k-mer
def indeks_kmer(seq: str, k: int) -> Dict[str, List[int]]:
    """Bangun indeks k-mer -> daftar posisi (0-based)."""
    idx: Dict[str, List[int]] = {}
    for i in range(0, len(seq) - k + 1):
        idx.setdefault(seq[i:i + k], []).append(i)
    return idx


def cari_eksak(seq: str, pola: str) -> List[int]:
    """Cari semua kemunculan pola secara eksak memakai indeks k-mer."""
    if not pola:
        return []
    k = min(len(pola), 8)
    idx = indeks_kmer(seq, k)
    kandidat = idx.get(pola[:k], [])
    return [p for p in kandidat if seq[p:p + len(pola)] == pola]


# ------------------------------------------------- fasad Biopython (lazy)
def _biopython() -> Any:
    """Impor Biopython secara lazy. Hint: pip install biopython"""
    try:
        import Bio  # type: ignore
        return Bio
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Biopython tidak terpasang. Pasang dengan: pip install biopython"
        ) from exc


def biopython_align(a: str, b: str) -> Tuple[int, str, str]:
    """Alignment global via Bio.Align.PairwiseAligner (lazy import)."""
    Bio = _biopython()
    from Bio import Align, Seq  # type: ignore
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score, aligner.mismatch_score = 1, -1
    aligner.open_gap_score = aligner.extend_gap_score = -1
    aln = aligner.align(Seq.Seq(a), Seq.Seq(b))[0]
    bag = str(aln).split("\n")
    return aln.score, bag[0], bag[2]


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul bio (murni, tanpa jaringan / pihak ketiga)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        rek = parse_fasta(">seq1 contoh gen\nATGCGT\nATTA\n>seq2\nGGCC")
        return (len(rek) == 2 and rek[0][2] == "ATGCGTATTA"
                and rek[1][0] == "seq2"), rek[0][2]
    tambah("bio.fasta", _t1)

    def _t2():
        rc = reverse_complement("ATGC")
        return rc == "GCAT", rc
    tambah("bio.reverse_complement", _t2)

    def _t3():
        # ATG AAA TTT TAA -> M K F *
        prot = translasi("ATGAAATTTTAA")
        return prot == "MKF*", prot
    tambah("bio.translasi", _t3)

    def _t4():
        # Contoh terverifikasi manual: align ACGTC vs AGTC -> skor 3
        skor, sa, sb = needleman_wunsch("ACGTC", "AGTC")
        return (skor == 3 and len(sa) == len(sb) == 5
                and identitas_alignment(sa, sb) == 80.0), f"skor={skor} [{sa}/{sb}]"
    tambah("bio.needleman_wunsch", _t4)

    def _t5():
        pos = cari_eksak("GATATATGCATATACTT", "ATAT")
        return pos == [1, 3, 9], pos
    tambah("bio.cari_eksak", _t5)

    def _t6():
        gb = parse_genbank(
            "LOCUS       SCU49845     5028 bp    DNA             PLN\n"
            "DEFINITION  Saccharomyces cerevisiae TCP1-beta gene.\n"
            "FEATURES             Location/Qualifiers\n"
            "     source          1..5028\n"
            "                     /organism=\"Saccharomyces cerevisiae\"\n"
            "     gene            complement(1..100)\n"
            "                     /gene=\"TCP1-beta\"\n"
            "ORIGIN      \n"
            "        1 atgaaattta aaccCGGGTT aa\n"
            "//")
        ok = (gb["locus"] == "SCU49845" and gb["panjang"] == 5028
              and len(gb["fitur"]) == 2
              and gb["fitur"][1]["qualifier"].get("gene") == "TCP1-beta"
              and gb["sekuens"].startswith("ATGAAATT"))
        return ok, f"{len(gb['fitur'])} fitur, sekuens={gb['sekuens'][:12]}"
    tambah("bio.genbank_lite", _t6)

    def _t7():
        out = tulis_fasta([("id1 desc", "ATGC")])
        return out.startswith(">id1 desc\n") and "ATGC" in out, out.splitlines()[0]
    tambah("bio.tulis_fasta", _t7)

    def _t8():
        return hitung_gc("GGAT") == 50.0 and hitung_gc("GGCCAT") > 66.0, hitung_gc("GGCCAT")
    tambah("bio.gc", _t8)
    return hasil
