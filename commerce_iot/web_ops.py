"""
Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API Integration & Physical IoT Bridge),
Teknik 15.7: Stealth Anti-Bot Browser Session Persistence,
Teknik 15.8: Structured Web-Table & Price-Tracker Scraper, dan
Teknik 15.15: Rate-Polite Distributed Crawler with Sitemap.

- StealthProfileManager: jar cookies/localStorage di disk, rotasi User-Agent,
  pacing antar-request (interval minimum + jitter); titik integrasi playwright (lazy).
- Ekstraktor tabel HTML via html.parser (murni), normalisasi harga (mata uang +
  desimal lokal), snapshot store sqlite, diff harga -> payload notifikasi.
- Crawler santun: parser robots.txt murni, sitemap.xml rekursif via urllib dengan
  jeda per-host + jitter, frontier persist, dedup hash konten.
Tidak ada jaringan saat import.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple

UA_ROTASI = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0",
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1",
]


# ============ Teknik 15.7: profil sesi stealth + persistence ================

class StealthProfileManager:
    """Manajer profil sesi: jar cookies/localStorage persist + UA + pacing."""

    def __init__(self, dir_profil: str) -> None:
        self.dir = dir_profil
        os.makedirs(dir_profil, exist_ok=True)
        self.cookies: Dict[str, Dict[str, str]] = {}
        self.local_storage: Dict[str, Dict[str, str]] = {}
        self._idx_ua = random.randrange(len(UA_ROTASI))
        self.min_interval = 1.5  # detik antar-request (anti rate-limit)
        self.jitter = 0.5
        self._terakhir = 0.0
        self._muat()

    def _muat(self) -> None:
        for nama, attr in (("cookies.json", "cookies"), ("localstorage.json", "local_storage")):
            p = os.path.join(self.dir, nama)
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    setattr(self, attr, json.load(f))

    def simpan(self) -> None:
        for nama, data in (("cookies.json", self.cookies),
                           ("localstorage.json", self.local_storage)):
            with open(os.path.join(self.dir, nama), "w", encoding="utf-8") as f:
                f.write(json.dumps(data, ensure_ascii=False))

    def next_ua(self) -> str:
        """Rotasi User-Agent (round-robin agar tidak mudah difingerprint)."""
        self._idx_ua = (self._idx_ua + 1) % len(UA_ROTASI)
        return UA_ROTASI[self._idx_ua]

    def wait_pacing(self) -> float:
        """Durasi jeda wajar SEBELUM request berikutnya (model utang waktu).

        Bila pemanggil tidak benar-benar tidur selama jeda, jeda berikutnya
        menumpuk (hutang pacing) sehingga tetap santun terhadap host.
        """
        now = time.time()
        jeda = max(0.0, self.min_interval - (now - self._terakhir)) \
            + random.uniform(0, self.jitter)
        self._terakhir = now + jeda  # jam virtual request berikutnya
        return round(jeda, 3)

    def set_cookie(self, domain: str, nama: str, nilai: str) -> None:
        self.cookies.setdefault(domain, {})[nama] = nilai

    def set_ls(self, origin: str, kunci: str, nilai: str) -> None:
        self.local_storage.setdefault(origin, {})[kunci] = nilai

    def header_jejak(self, url: str) -> Dict[str, str]:
        """Header permintaan lengkap dengan cookies domain + UA terrotasi."""
        host = urllib.parse.urlparse(url).hostname or ""
        j = self.cookies.get(host, {})
        return {"User-Agent": self.next_ua(),
                "Cookie": "; ".join(f"{k}={v}" for k, v in j.items()),
                "Accept-Language": "id-ID,id;q=0.9,en;q=0.8"}

    def attach_playwright(self, page: Any) -> Dict[str, Any]:
        """Titik integrasi playwright (lazy): injeksi storageState ke page.context."""
        try:
            state = {"cookies": [
                {"name": k, "value": v, "domain": d, "path": "/"}
                for d, ck in self.cookies.items() for k, v in ck.items()],
                "origins": [
                    {"origin": o, "localStorage": [{"name": k, "value": v}
                                                   for k, v in ls.items()]}
                    for o, ls in self.local_storage.items()]}
            page.context.add_cookies(state["cookies"])  # type: ignore[attr-defined]
            return {"ok": True, "cookies": len(state["cookies"])}
        except Exception as exc:
            return {"error": f"playwright tidak aktif: {exc}",
                    "hint": "pip install playwright && playwright install"}


# ========= Teknik 15.8: ekstraktor tabel + pelacak harga + snapshot ==========

class _TabelParser(HTMLParser):
    """Parser HTML murni: kumpulkan baris <tr> dan sel <td>/<th> per tabel."""

    def __init__(self) -> None:
        super().__init__()
        self.tabel: List[List[List[str]]] = []
        self._baris: Optional[List[str]] = None
        self._sel: Optional[List[str]] = None

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "tr":
            self._baris = []
        elif tag in ("td", "th") and self._baris is not None:
            self._sel = []

    def handle_data(self, data: str) -> None:
        if self._sel is not None:
            self._sel.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._sel is not None:
            assert self._baris is not None
            self._baris.append(" ".join("".join(self._sel).split()))
            self._sel = None
        elif tag == "tr" and self._baris is not None:
            if self._baris:
                if not self.tabel:
                    self.tabel.append([])  # baris liar tanpa <table>
                self.tabel[-1].append(self._baris)
            self._baris = None
        elif tag == "table":
            self.tabel.append([])  # mulai tabel baru


def extract_tables(html: str) -> List[List[List[str]]]:
    """Ekstrak semua tabel HTML -> [tabel][baris][sel]."""
    p = _TabelParser()
    p.feed(html)
    return [t for t in p.tabel if t]


_SIMBOL_UANG = {"rp": "IDR", "us$": "USD", "$": "USD", "usd": "USD",
                "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP", "¥": "JPY"}


def normalize_price(teks: str) -> Optional[Tuple[str, int]]:
    """Normalisasi string harga -> (kode mata uang, nilai dalam sen).

    Menangani format Indonesia ('Rp 1.234.567,89') dan barat ('$1,299.99').
    """
    if not teks:
        return None
    t = teks.replace("\xa0", " ").strip()
    mata_uang, uang = "", ""
    for kunci, kode in _SIMBOL_UANG.items():
        if kunci.lower() in t.lower():
            mata_uang, uang = kode, kunci
            break
    if not mata_uang:
        return None
    # buang simbol uang, ambil bagian angka
    angka = t.lower().replace(uang.lower() if uang else "", "", 1) if uang else t
    digit = re.sub(r"[^\d.,]", "", angka)
    if not digit:
        return None
    if "," in digit and "." in digit:
        # pemisah desimal = tanda yang muncul paling akhir
        desimal = "," if digit.rfind(",") > digit.rfind(".") else "."
    elif "," in digit:
        ekor = digit.rsplit(",", 1)[-1]
        desimal = "," if len(ekor) <= 2 and digit.count(",") == 1 else ""
    else:
        ekor = digit.rsplit(".", 1)[-1] if "." in digit else ""
        # '1.234' (3 digit ekor) gaya Indonesia = ribuan; '1.23' = desimal
        desimal = "." if ekor and len(ekor) <= 2 and digit.count(".") == 1 else ""
    if desimal:
        bulat, _, pecahan = digit.rpartition(desimal)
        bulat = bulat.replace(",", "").replace(".", "")
        sen = int(bulat or "0") * 100 + int((pecahan + "00")[:2])
    else:
        bulat = digit.replace(",", "").replace(".", "")
        sen = int(bulat) * 100
    return mata_uang, sen


class PriceTracker:
    """Snapshot harga di sqlite + diff dua snapshot terakhir."""

    def __init__(self, path_db: str) -> None:
        self.db = sqlite3.connect(path_db)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS snapshot "
            "(url TEXT, ts REAL, currency TEXT, cents INTEGER, payload TEXT)")
        self.db.commit()

    def track(self, url: str, teks_harga: str, payload: str = "") -> Dict[str, Any]:
        """Simpan snapshot harga baru."""
        hasil = normalize_price(teks_harga)
        if hasil is None:
            return {"error": f"harga tidak terparsing: {teks_harga!r}",
                    "hint": "sertakan simbol mata uang"}
        mata_uang, sen = hasil
        self.db.execute("INSERT INTO snapshot VALUES (?,?,?,?,?)",
                        (url, time.time(), mata_uang, sen, payload))
        self.db.commit()
        return {"ok": True, "currency": mata_uang, "cents": sen}

    def dua_terakhir(self, url: str) -> List[Tuple[float, str, int]]:
        """Dua snapshot terbaru: [terbaru, terlama]."""
        cur = self.db.execute(
            "SELECT ts, currency, cents FROM snapshot WHERE url=? "
            "ORDER BY ts DESC LIMIT 2", (url,))
        return [(r[0], r[1], r[2]) for r in cur.fetchall()]

    def diff(self, url: str) -> Optional[Dict[str, Any]]:
        """Diff dua snapshot terakhir -> payload notifikasi (absolut & persen)."""
        dua = self.dua_terakhir(url)
        if len(dua) < 2:
            return None
        (_, m_baru, c_baru), (_, m_lama, c_lama) = dua[0], dua[1]
        delta = c_baru - c_lama
        pct = round(delta / c_lama * 100, 2) if c_lama else 0.0
        return {"url": url, "currency": m_baru, "dari_cents": c_lama,
                "ke_cents": c_baru, "abs_cents": delta, "pct": pct,
                "arah": "naik" if delta > 0 else ("turun" if delta < 0 else "tetap")}


# ======= Teknik 15.15: crawler santun: robots + sitemap + frontier ===========

class RobotsTxt:
    """Parser robots.txt murni (User-agent, Disallow, Allow, Crawl-delay, Sitemap)."""

    def __init__(self, teks: str, agent: str = "*") -> None:
        self.agent = agent.lower()
        self.disallow: List[str] = []
        self.allow: List[str] = []
        self.crawl_delay: Optional[float] = None
        self.sitemaps: List[str] = []
        cocok, agent_aktif = False, ""
        for baris in teks.splitlines():
            baris = baris.split("#", 1)[0].strip()
            if not baris or ":" not in baris:
                continue
            kunci, _, nilai = baris.partition(":")
            kunci, nilai = kunci.strip().lower(), nilai.strip()
            if kunci == "user-agent":
                agent_aktif = nilai.lower()
                cocok = nilai.lower() == self.agent or (nilai == "*" and not cocok)
            elif kunci == "sitemap":
                self.sitemaps.append(nilai)
            elif cocok or agent_aktif == "*":
                if kunci == "disallow" and nilai:
                    self.disallow.append(nilai)
                elif kunci == "allow" and nilai:
                    self.allow.append(nilai)
                elif kunci == "crawl-delay":
                    try:
                        self.crawl_delay = float(nilai)
                    except ValueError:
                        pass

    def can_fetch(self, path: str) -> bool:
        """Bolehkah path ini di-crawl? Allow yang cocok menimpa Disallow."""
        for pola in self.disallow:
            if path.startswith(pola):
                # Allow dengan pola sekaku/sespisifik Disallow menimpa larangan
                if any(path.startswith(a) and len(a) >= len(pola)
                       for a in self.allow):
                    return True
                return False
        return True


def parse_sitemap_xml(teks: str) -> Dict[str, List[str]]:
    """Parse sitemap.xml / sitemapindex -> {'urls': [...], 'sitemaps': [...]}."""
    urls = re.findall(r"<loc>\s*([^<]+?)\s*</loc>", teks)
    indeks = "sitemapindex" in teks[:2000].lower()
    return {"urls": [] if indeks else urls, "sitemaps": urls if indeks else []}


class PoliteCrawler:
    """Frontier persist + jeda per-host + dedup hash konten; fetch via urllib."""

    def __init__(self, path_db: str, delay_dasar: float = 2.0) -> None:
        self.db = sqlite3.connect(path_db)
        self.delay_dasar = delay_dasar
        self._host_terakhir: Dict[str, float] = {}
        self.db.execute("CREATE TABLE IF NOT EXISTS frontier "
                        "(url TEXT PRIMARY KEY, ts REAL, status TEXT DEFAULT 'pending')")
        self.db.execute("CREATE TABLE IF NOT EXISTS hash_terlihat "
                        "(h TEXT PRIMARY KEY)")
        self.db.commit()

    def push(self, url: str) -> bool:
        """Tambah URL ke frontier (idempoten)."""
        try:
            self.db.execute("INSERT INTO frontier VALUES (?,?, 'pending')",
                            (url, time.time()))
            self.db.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def pop(self) -> Optional[str]:
        """Ambil URL pending tertua."""
        row = self.db.execute(
            "SELECT url FROM frontier WHERE status='pending' "
            "ORDER BY ts LIMIT 1").fetchone()
        return row[0] if row else None

    def jeda_untuk(self, url: str, robots: Optional[RobotsTxt] = None) -> float:
        """Jeda santun untuk host (max(dasar, crawl-delay) + jitter)."""
        host = urllib.parse.urlparse(url).hostname or ""
        dasar = self.delay_dasar
        if robots and robots.crawl_delay:
            dasar = max(dasar, robots.crawl_delay)
        sejak = time.time() - self._host_terakhir.get(host, 0.0)
        jeda = max(0.0, dasar - sejak) + random.uniform(0, 0.3)
        self._host_terakhir[host] = time.time() + jeda
        return round(jeda, 3)

    def fetch(self, url: str, timeout: float = 8.0) -> Dict[str, Any]:
        """Ambil URL via urllib (nyata) -> teks + hash; dedup hash konten."""
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA_ROTASI[0]})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                teks = resp.read(1 << 21).decode("utf-8", "replace")
        except Exception as exc:
            return {"error": f"fetch gagal: {exc}", "hint": "periksa URL/konektivitas"}
        h = hashlib.sha256(teks.encode("utf-8", "replace")).hexdigest()
        ada = self.db.execute("SELECT 1 FROM hash_terlihat WHERE h=?", (h,)).fetchone()
        self.db.execute("UPDATE frontier SET status=? WHERE url=?",
                        ("dup" if ada else "done", url))
        if not ada:
            self.db.execute("INSERT OR IGNORE INTO hash_terlihat VALUES (?)", (h,))
        self.db.commit()
        return {"ok": True, "bytes": len(teks), "hash": h, "dup": bool(ada), "teks": teks}

    def crawl_sitemap(self, url_sitemap: str, kedalaman: int = 3) -> Dict[str, Any]:
        """Ambil sitemap rekursif; semua URL halaman masuk frontier."""
        dikumpul: List[str] = []
        antrian, terlihat = [url_sitemap], {url_sitemap}
        while antrian and kedalaman > 0:
            sm = antrian.pop(0)
            hasil = self.fetch(sm)
            if "error" in hasil:
                continue
            data = parse_sitemap_xml(hasil["teks"])
            for u in data["urls"]:
                dikumpul.append(u)
                self.push(u)
            for sub in data["sitemaps"]:
                if sub not in terlihat:
                    terlihat.add(sub)
                    antrian.append(sub)
            kedalaman -= 1
        return {"ok": True, "url_dikumpul": len(dikumpul), "sitemap": len(terlihat)}


# ---------------------------------------------------------------------------
# SMOKE — tanpa jaringan: semua logika murni + sqlite temporer
# ---------------------------------------------------------------------------

_HTML = """<html><body><table>
<tr><th>Produk</th><th>Harga</th></tr>
<tr><td>Kopi Gayo 250g</td><td>Rp 89.500</td></tr>
<tr><td>Gula Aren 500g</td><td>Rp 32.000</td></tr>
</table></body></html>"""


def _t_profil(tmp: str) -> str:
    pm = StealthProfileManager(os.path.join(tmp, "profil"))
    pm.set_cookie("toko.example", "sesi", "abc")
    pm.set_ls("https://toko.example", "keranjang", "3")
    pm.simpan()
    pm2 = StealthProfileManager(os.path.join(tmp, "profil"))
    assert pm2.cookies["toko.example"]["sesi"] == "abc"
    assert pm2.local_storage["https://toko.example"]["keranjang"] == "3"
    ua = {pm.next_ua() for _ in range(len(UA_ROTASI))}
    assert len(ua) == len(UA_ROTASI), "rotasi UA menyentuh semua varian"
    hdr = pm.header_jejak("https://toko.example/x")
    assert "sesi=abc" in hdr["Cookie"] and hdr["User-Agent"] in UA_ROTASI
    # pacing: jeda pertama wajar, pemanggil tidur -> tidak menumpuk,
    # pemanggil boros (tanpa tidur) -> jeda berikutnya membesar (model utang)
    pm.min_interval, pm.jitter = 0.2, 0.05
    jeda1 = pm.wait_pacing()
    assert 0.0 <= jeda1 <= 0.3, jeda1
    time.sleep(jeda1)
    jeda2 = pm.wait_pacing()
    assert 0.0 <= jeda2 <= 0.3, "setelah tidur, jeda kembali kecil"
    jeda3 = pm.wait_pacing()  # tanpa tidur -> utang menumpuk
    assert jeda3 >= jeda2 - 0.06, "pacing tanpa tidur harus menumpuk"
    lampir = pm.attach_playwright(None)  # playwright tidak ada -> anggun
    assert "error" in lampir or "ok" in lampir
    return f"jar persist, {len(ua)} UA, pacing<=2s, playwright degrade anggun"


def _t_tabel_harga(tmp: str) -> str:
    tabel = extract_tables(_HTML)
    assert len(tabel) == 1 and len(tabel[0]) == 3, tabel
    assert tabel[0][1] == ["Kopi Gayo 250g", "Rp 89.500"], tabel[0][1]
    # normalisasi berbagai format
    assert normalize_price("Rp 89.500") == ("IDR", 8950000)
    assert normalize_price("Rp 1.234.567,89") == ("IDR", 123456789)
    assert normalize_price("$1,299.99") == ("USD", 129999)
    assert normalize_price("€12,50") == ("EUR", 1250)
    assert normalize_price("gratis") is None
    tr = PriceTracker(os.path.join(tmp, "harga.db"))
    assert tr.track("u1", "Rp 100.000")["cents"] == 10000000
    assert tr.track("u1", "Rp 110.000")["cents"] == 11000000
    d = tr.diff("u1")
    assert d["abs_cents"] == 1000000 and d["pct"] == 10.0 and d["arah"] == "naik", d
    assert tr.diff("u2") is None, "URL tanpa dua snapshot -> None"
    return "tabel 3x2 terekstrak; IDR/USD/EUR normal; diff +10% terdeteksi"


def _t_crawler(tmp: str) -> str:
    robots = RobotsTxt(
        "User-agent: *\nDisallow: /admin\nAllow: /admin/pub\n"
        "Crawl-delay: 5\nSitemap: https://s.example/sitemap.xml\n", agent="*")
    assert robots.can_fetch("/produk") and not robots.can_fetch("/admin/panel")
    assert robots.can_fetch("/admin/pub/x"), "Allow lebih spesifik menang"
    assert robots.crawl_delay == 5.0 and "sitemap.xml" in robots.sitemaps[0]
    sm = parse_sitemap_xml(
        '<?xml version="1.0"?><urlset><url><loc>https://s.example/a</loc></url>'
        "<url><loc>https://s.example/b</loc></url></urlset>")
    assert sm["urls"] == ["https://s.example/a", "https://s.example/b"]
    idx = parse_sitemap_xml(
        '<sitemapindex><sitemap><loc>https://s.example/sm2.xml</loc></sitemap></sitemapindex>')
    assert idx["sitemaps"] and not idx["urls"]
    crawler = PoliteCrawler(os.path.join(tmp, "frontier.db"), delay_dasar=0.0)
    assert crawler.push("https://s.example/a") and not crawler.push(
        "https://s.example/a"), "frontier idempoten"
    assert crawler.pop() == "https://s.example/a"
    jeda = crawler.jeda_untuk("https://s.example/b", robots)
    assert 0 <= jeda <= 5.5, "jeda menghormati crawl-delay robots"
    gagal = crawler.fetch("http://127.0.0.1:1/none")  # tanpa server -> anggun
    assert "error" in gagal, gagal
    return "robots Allow>Disallow, sitemap+index, frontier dedup, jeda santun, fetch degrade"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (tanpa jaringan nyata)."""
    import tempfile
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama, fn) -> None:
        try:
            with tempfile.TemporaryDirectory() as td:
                hasil.append((nama, True, fn(td)))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("profil", _t_profil)
    _cek("tabel_harga", _t_tabel_harga)
    _cek("crawler", _t_crawler)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
