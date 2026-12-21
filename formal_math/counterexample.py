"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal).
Teknik 17.5: Counterexample Search & Falsification; Teknik 17.15: Cryptographic &
Number-Theoretic Verification.

Pencarian contoh penyangkal (falsifikasi) konjektur + verifikasi teori bilangan, semua murni:
- find_counterexample: grid (ekshaustif kecil) + acak seeded; minimize_counterexample: turuni
  koordinat selama falsifikasi tetap berlaku; test_conjecture: harness laporan lengkap.
- Miller-Rabin deterministik dengan basis {2,3,5,7,11,13,17,19,23,29,31,37} (sah untuk
  n < 3.317.044.064.679.887.385.961.981 ≈ 3,3e24), modpow kuadrat-berulang, extgcd/modinv,
  CRT, uji Fermat (dan kegagalannya pada bilangan Carmichael), kriteria Euler (simbol Legendre),
  demo puzzle hash SHA-256 (proof-of-work mini).
"""

from __future__ import annotations

import hashlib
import random
import time
from itertools import product
from math import gcd
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["modpow", "extgcd", "modinv", "crt", "is_probable_prime", "fermat_check",
           "euler_criterion", "hash_puzzle", "find_counterexample", "minimize_counterexample",
           "test_conjecture"]

# Basis deterministik Miller-Rabin: sah untuk semua n < 3.317.044.064.679.887.385.961.981
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_MR_LIMIT = 3317044064679887385961981


# ==================== Teknik 17.15: Verifikasi kripto & teori bilangan ====================

def modpow(b: int, e: int, m: int) -> int:
    """Eksponensiasi modular kuadrat-berulang (murni, tanpa pow bawaan)."""
    if m == 1:
        return 0
    r, b = 1, b % m
    while e > 0:
        if e & 1:
            r = r * b % m
        b = b * b % m
        e >>= 1
    return r


def extgcd(a: int, b: int) -> Tuple[int, int, int]:
    """Euclidean diperluas: return (g, x, y) dengan a*x + b*y == g."""
    if b == 0:
        return a, 1, 0
    g, x, y = extgcd(b, a % b)
    return g, y, x - (a // b) * y


def modinv(a: int, m: int) -> int:
    """Invers modular; raise bila tidak ada (gcd(a,m) != 1)."""
    g, x, _ = extgcd(a % m, m)
    if g != 1:
        raise ValueError(f"invers modular tidak ada: gcd({a},{m})={g}")
    return x % m


def crt(remainders: Sequence[int], moduli: Sequence[int]) -> Tuple[int, int]:
    """Teorema Sisa Cina: x ≡ r_i (mod m_i). Return (x, lcm) dengan 0 <= x < lcm."""
    r, m = 0, 1
    for ri, mi in zip(remainders, moduli):
        g, p, _ = extgcd(m, mi)
        if (ri - r) % g:
            raise ValueError("sisa tidak kompatibel (tidak ada solusi)")
        lcm = m // g * mi
        r = (r + m * (((ri - r) // g) * p % (mi // g))) % lcm
        m = lcm
    return r, m


def is_probable_prime(n: int) -> bool:
    """Uji Miller-Rabin deterministik untuk n < 3,3e24 (basis tetap di atas)."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n % p == 0:
            return n == p
    if n >= _MR_LIMIT:  # pragma: no cover - di luar jaminan deterministik
        raise ValueError(f"n={n} melampaui batas deterministik basis Miller-Rabin")
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        x = modpow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False  # saksi komposit ditemukan
    return True


def fermat_check(a: int, n: int) -> bool:
    """Uji Fermat: a^(n-1) ≡ 1 (mod n). LEMAH: lolos untuk bilangan Carmichael (mis. 561)."""
    if gcd(a, n) != 1:
        return False
    return modpow(a, n - 1, n) == 1


def euler_criterion(a: int, p: int) -> int:
    """Kriteria Euler / simbol Legendre (a/p): 1 QR, -1 non-QR, 0 jika p | a (p prima ganjil)."""
    ls = modpow(a % p, (p - 1) // 2, p)
    return 1 if ls == 1 else (-1 if ls == p - 1 else 0)


def hash_puzzle(data: str, prefix: str = "00", max_nonce: int = 20000) -> Optional[Tuple[int, str]]:
    """Demo proof-of-work mini: cari nonce dgn SHA-256(data:nonce) berawalan `prefix`."""
    for nonce in range(max_nonce):
        digest = hashlib.sha256(f"{data}:{nonce}".encode()).hexdigest()
        if digest.startswith(prefix):
            return nonce, digest
    return None


# ==================== Teknik 17.5: Pencarian contoh penyangkal ====================

def find_counterexample(pred: Callable[..., bool], ranges: Sequence[Tuple[int, int]],
                        samples: int = 2000, seed: int = 42,
                        grid_cap: int = 50000) -> Dict[str, Any]:
    """Cari argumen int di dalam `ranges` (inklusif) yang membuat `pred` False.
    Mode grid ekshaustif bila ruang <= grid_cap; selain itu sampling acak seeded.
    Return {'found', 'args', 'mode', 'tried'}."""
    rngs = [tuple(r) for r in ranges]
    total = 1
    for lo, hi in rngs:
        total *= max(0, hi - lo + 1)
    if 0 < total <= grid_cap:
        tried = 0
        for combo in product(*(range(lo, hi + 1) for lo, hi in rngs)):
            tried += 1
            if not pred(*combo):
                return {"found": True, "args": list(combo), "mode": "grid", "tried": tried}
        return {"found": False, "args": None, "mode": "grid", "tried": tried}
    rng = random.Random(seed)
    for i in range(samples):
        combo = tuple(rng.randint(lo, hi) for lo, hi in rngs)
        if not pred(*combo):
            return {"found": True, "args": list(combo), "mode": "random", "tried": i + 1}
    return {"found": False, "args": None, "mode": "random", "tried": samples}


def minimize_counterexample(pred: Callable[..., bool], args: Sequence[int],
                            ranges: Sequence[Tuple[int, int]]) -> List[int]:
    """Minimalkan contoh penyangkal: turuni tiap koordinat selama falsifikasi bertahan."""
    cur = list(args)

    def still_falsified(vals: List[int]) -> bool:
        return not pred(*vals)

    improved = True
    while improved:
        improved = False
        for d in range(len(cur)):
            lo = ranges[d][0]
            while cur[d] > lo:
                cand = cur[:]
                cand[d] -= 1
                if still_falsified(cand):
                    cur = cand
                    improved = True
                else:
                    break
    return cur


def test_conjecture(name: str, pred: Callable[..., bool], ranges: Sequence[Tuple[int, int]],
                    samples: int = 2000, seed: int = 42) -> Dict[str, Any]:
    """Harness pengujian konjektur: cari penyangkal, minimalkan, susun laporan."""
    t0 = time.perf_counter()
    hit = find_counterexample(pred, ranges, samples=samples, seed=seed)
    report: Dict[str, Any] = {"name": name, "elapsed_s": round(time.perf_counter() - t0, 6)}
    if hit["found"]:
        mini = minimize_counterexample(pred, hit["args"], ranges)
        report.update({"falsified": True, "counterexample": hit["args"], "minimized": mini,
                       "mode": hit["mode"], "tried": hit["tried"],
                       "detail": f"KONJEKTUR SALAH: contoh penyangkal {hit['args']} "
                                 f"(diminimalkan -> {mini}) via {hit['mode']} setelah {hit['tried']} percobaan"})
    else:
        report.update({"falsified": False, "counterexample": None, "mode": hit["mode"],
                       "tried": hit["tried"],
                       "detail": f"tidak ditemukan penyangkal ({hit['mode']}, {hit['tried']} percobaan)"})
    return report


# ==================== SMOKE ====================

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni, tanpa dependensi)."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    # Euler: n^2+n+41 prima untuk n=0..39, gagal di n=40 (1681 = 41^2)
    rep = test_conjecture("euler-poly", lambda n: is_probable_prime(n * n + n + 41), [(0, 60)])
    ok = rep["falsified"] and rep["counterexample"] == [40] and rep["minimized"] == [40]
    chk("falsif.euler", ok and 40 * 40 + 40 + 41 == 41 ** 2, rep["detail"])
    # 2^n > n^2 untuk semua n >= 1? gagal di n=2 (4 > 4 salah)
    rep2 = test_conjecture("power-vs-square", lambda n: 2 ** n > n * n, [(1, 12)])
    chk("falsif.power", rep2["falsified"] and rep2["counterexample"] == [2], rep2["detail"])
    # Konjektur benar: n^3 > n^2 untuk n >= 2
    rep3 = test_conjecture("cube-gt-square", lambda n: n ** 3 > n ** 2, [(2, 30)])
    chk("falsif.holds", not rep3["falsified"] and rep3["tried"] == 29, rep3["detail"])
    # Minimisasi multi-dimensi: x*y >= x + y untuk semua x,y >= 2? penyangkal (2,2)
    rep4 = test_conjecture("xy-vs-sum", lambda x, y: x * y >= x + y, [(1, 9), (1, 9)])
    ok4 = rep4["falsified"] and rep4["minimized"] == [1, 1]  # 1*1 < 1+1
    chk("falsif.min2d", ok4, rep4["detail"])
    # CRT: x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7) -> x = 23 (mod 105)
    x, m = crt([2, 3, 2], [3, 5, 7])
    chk("nt.crt", (x, m) == (23, 105) and x % 3 == 2 and x % 5 == 3 and x % 7 == 2,
        f"x={x} mod={m}")
    g, u, v = extgcd(240, 46)
    chk("nt.extgcd", g == 2 and 240 * u + 46 * v == 2, f"g={g} u={u} v={v}")
    # Miller-Rabin deterministik: prima besar & komposit licik (Carmichael/pseudoprima)
    primes = [2, 97, 2147483647, 10 ** 18 + 9]
    comps = [1, 561, 2047, 3317044064679887385961979]
    okp = all(is_probable_prime(p) for p in primes) and not any(is_probable_prime(c) for c in comps)
    chk("nt.miller_rabin", okp, f"prima={primes} komposit={comps} (basis deterministik <3,3e24)")
    # Fermat lemah: 561 (Carmichael) lolos Fermat basis 2 tetapi komposit menurut Miller-Rabin
    chk("nt.fermat_vs_mr", fermat_check(2, 561) and not is_probable_prime(561),
        f"fermat(2,561)={fermat_check(2, 561)} miller_rabin(561)={is_probable_prime(561)}")
    chk("nt.euler_criterion", euler_criterion(2, 7) == 1 and euler_criterion(3, 7) == -1,
        f"legendre(2/7)={euler_criterion(2, 7)} legendre(3/7)={euler_criterion(3, 7)}")
    puzzle = hash_puzzle("kilo-swarm", prefix="00", max_nonce=20000)
    okh = puzzle is not None and puzzle[1].startswith("00") and \
        hashlib.sha256(f"kilo-swarm:{puzzle[0]}".encode()).hexdigest() == puzzle[1]
    chk("nt.hash_puzzle", okh, f"nonce={puzzle[0] if puzzle else None} digest={puzzle[1] if puzzle else None}")
    return res


if __name__ == "__main__":  # python3 formal_math/counterexample.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
