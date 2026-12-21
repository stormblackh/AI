"""
Sinkronisasi Dua Arah CalDAV / IMAP / Brankas Lokal.

Rencana Upgrade — Aspek 13 (Personal Knowledge Twin & Cross-App Ecosystem
Sync), Teknik 13.5: Bi-Directional CalDAV / IMAP / Local Vault Sync

Fasilitas:
- ICS murni Python: ``parse_ics`` (unfolding + VEVENT/VTODO) dan
  ``write_ics`` (penulisan dengan folding 75 karakter) — tanpa dependensi.
- ``merge_by_uid``: merge dua arah lokal↔remote berbasis UID; versi dengan
  DTSTAMP terbaru menang, hasil berupa daftar aksi to_push/to_pull/merged.
- ``CalDAVClient``: klien CalDAV minimal via ``urllib.request`` + Basic
  Auth — koneksi hanya saat metode dipanggil (tidak saat import).
- ``IMAPSync``: pembungkus ``imaplib`` (stdlib, diimpor malas di dalam
  metode) untuk menarik header email terbaru.
- ``VaultSync``: sinkronisasi dua arah tautan/backlink pada brankas
  Markdown (Obsidian/Logseq): indeks ``[[wikilink]]``, hitung backlink
  terbalik, dan regenerasi seksi "Backlinks" di tiap catatan.

Murni stdlib saat import; tanpa jaringan saat import.
"""
from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib import request as _urlreq
from urllib.error import URLError

__all__ = [
    "parse_ics", "write_ics", "merge_by_uid", "CalDAVClient", "IMAPSync",
    "VaultSync",
]

# --------------------------------------------------------- parser/penulis ICS

_DATE_RE = re.compile(r"^(\d{8})(?:T(\d{6})(Z)?)?$")


def _parse_dt(nilai: str) -> Optional[str]:
    """Normalisasi nilai DATE/DATE-TIME ics → 'YYYY-MM-DD[ HH:MM:SS]'."""
    m = _DATE_RE.match(nilai.strip())
    if not m:
        return None
    tgl = "%s-%s-%s" % (m.group(1)[:4], m.group(1)[4:6], m.group(1)[6:])
    if m.group(2):
        jam = m.group(2)
        return "%s %s:%s:%s%s" % (tgl, jam[:2], jam[2:4], jam[4:6],
                                  "Z" if m.group(3) else "")
    return tgl


def _format_dt(nilai: str) -> str:
    """Kembalikan bentuk 'YYYYMMDD[THHMMSS[Z]]' dari nilai ternormalisasi."""
    nilai = nilai.strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:\s+(\d{2}):(\d{2}):(\d{2})(Z)?)?$",
                 nilai)
    if not m:
        return nilai.replace("-", "").replace(":", "").replace(" ", "T")
    out = m.group(1) + m.group(2) + m.group(3)
    if m.group(4):
        out += "T" + m.group(4) + m.group(5) + m.group(6)
        if m.group(7):
            out += "Z"
    return out


def _unfold(baris_ics: str) -> List[str]:
    """Bentangkan kelanjutan baris (spasi/tab di awal) sesuai RFC 5545."""
    hasil: List[str] = []
    for line in baris_ics.replace("\r\n", "\n").split("\n"):
        if line[:1] in (" ", "\t") and hasil:
            hasil[-1] += line[1:]
        elif line.strip():
            hasil.append(line.rstrip())
    return hasil


def parse_ics(teks_ics: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse teks ICS → (daftar VEVENT, daftar VTODO) sebagai dict."""
    events: List[Dict[str, Any]] = []
    todos: List[Dict[str, Any]] = []
    komponen: Optional[List[str]] = None
    for line in _unfold(teks_ics):
        if line in ("BEGIN:VEVENT", "BEGIN:VTODO"):
            komponen = []
            continue
        if line in ("END:VEVENT", "END:VTODO"):
            if komponen is not None:
                item = _parse_props(komponen)
                (events if line == "END:VEVENT" else todos).append(item)
                komponen = None
            continue
        if komponen is not None:
            komponen.append(line)
    return events, todos


def _parse_props(props: List[str]) -> Dict[str, Any]:
    """Ubah baris properti 'KEY;PARAM=val:VALUE' menjadi dict ringkas."""
    item: Dict[str, Any] = {}
    for line in props:
        if ":" not in line:
            continue
        kunci_raw, nilai = line.split(":", 1)
        kunci = kunci_raw.split(";", 1)[0].upper()
        if kunci in ("DTSTART", "DTEND", "DUE", "DTSTAMP", "EXDATE"):
            nilai = _parse_dt(nilai) or nilai
        item[kunci.lower()] = nilai.strip()
    return item


def write_ics(events: List[Dict[str, Any]],
              todos: Optional[List[Dict[str, Any]]] = None,
              kalender: str = "Knowledge Twin") -> str:
    """Serialisasi daftar event/todo kembali menjadi teks ICS (dgn folding)."""
    def fold(line: str) -> str:
        # RFC 5545: baris maksimal 75 oktet; lanjutan diawali satu spasi
        out = []
        while len(line.encode("utf-8")) > 73:
            potong = len(line)
            while len(line[:potong].encode("utf-8")) > 73:
                potong -= 1
            out.append(line[:potong])
            line = " " + line[potong:]
        out.append(line)
        return "\r\n".join(out)

    def tulis(item: Dict[str, Any], tipe: str) -> List[str]:
        baris = ["BEGIN:" + tipe]
        for kunci in ("uid", "dtstamp", "dtstart", "dtend", "due",
                      "summary", "description", "status"):
            if kunci in item and item[kunci] not in (None, ""):
                nama = kunci.upper() if kunci != "uid" else "UID"
                val = item[kunci]
                if kunci in ("dtstart", "dtend", "due", "dtstamp"):
                    val = _format_dt(str(val))
                baris.append("%s:%s" % (nama, val))
        baris.append("END:" + tipe)
        return baris

    semua = ["BEGIN:VCALENDAR", "VERSION:2.0",
             "PRODID:-//kilo-swarm//knowledge_twin//ID",
             "CALSCALE:GREGORIAN", "X-WR-CALNAME:%s" % kalender]
    for ev in events:
        semua += tulis(ev, "VEVENT")
    for td in (todos or []):
        semua += tulis(td, "VTODO")
    semua.append("END:VCALENDAR")
    return "\r\n".join(fold(b) for b in semua) + "\r\n"


# ------------------------------------------------------- merge dua arah UID

def merge_by_uid(local: List[Dict[str, Any]],
                 remote: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge dua arah berbasis UID; DTSTAMP terbaru menang.

    :return: dict berisi ``merged`` (kondisi akhir), ``to_push`` (hanya ada
        di lokal / lokal lebih baru), ``to_pull`` (hanya di remote / remote
        lebih baru), dan ``conflict`` (kunci UID dengan dtstamp sama namun
        isi beda — diambil versi remote, dicatat untuk audit).
    """
    peta_lokal = {e["uid"]: e for e in local if "uid" in e}
    peta_remote = {e["uid"]: e for e in remote if "uid" in e}
    merged: Dict[str, Dict[str, Any]] = {}
    to_push: List[Dict[str, Any]] = []
    to_pull: List[Dict[str, Any]] = []
    conflict: List[str] = []
    for uid in dict.fromkeys(list(peta_lokal) + list(peta_remote)):
        lo, re_ = peta_lokal.get(uid), peta_remote.get(uid)
        if lo and re_:
            ts_lo = str(lo.get("dtstamp", ""))
            ts_re = str(re_.get("dtstamp", ""))
            if ts_lo == ts_re and lo != re_:
                conflict.append(uid)
            pemenang = lo if (ts_lo, 0) >= (ts_re, 1) else re_
            sisi = "lokal" if pemenang is lo else "remote"
            (to_push if sisi == "lokal" else to_pull).append(pemenang)
            merged[uid] = pemenang
        elif lo:
            merged[uid] = lo
            to_push.append(lo)
        else:
            assert re_ is not None
            merged[uid] = re_
            to_pull.append(re_)
    return {"merged": list(merged.values()), "to_push": to_push,
            "to_pull": to_pull, "conflict": conflict}


# ------------------------------------------------------------- klien CalDAV

class CalDAVClient:
    """Klien CalDAV minimal (GET/PUT/REPORT) via urllib + Basic Auth.

    Tidak ada koneksi saat konstruksi; seluruh permintaan jaringan hanya
    terjadi ketika metode ``fetch``/``push`` dipanggil.
    """

    def __init__(self, base_url: str, username: str, password: str) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url CalDAV harus http(s)")
        self.base_url = base_url.rstrip("/")
        self.auth = base64.b64encode(
            ("%s:%s" % (username, password)).encode()).decode()

    def _request(self, metode: str, path: str, data: Optional[bytes] = None,
                 depth: str = "1") -> bytes:
        """Satu permintaan HTTP dengan header CalDAV standar."""
        req = _urlreq.Request(self.base_url + path, data=data, method=metode)
        req.add_header("Authorization", "Basic " + self.auth)
        req.add_header("Depth", depth)
        req.add_header("Content-Type", "text/calendar; charset=utf-8")
        try:
            with _urlreq.urlopen(req, timeout=30) as resp:
                return resp.read()
        except URLError as e:
            raise RuntimeError("CalDAV tidak terjangkau (%s): %s — periksa "
                               "URL/kredensial/jaringan" % (self.base_url, e))

    def fetch_events(self, path: str = "/") -> Tuple[List[Dict], List[Dict]]:
        """GET koleksi kalender lalu parse ICS → (events, todos)."""
        return parse_ics(self._request("GET", path).decode("utf-8", "replace"))

    def push_event(self, event: Dict[str, Any], path: str) -> None:
        """PUT satu VEVENT (dict) ke jalur sumber daya CalDAV."""
        ics = write_ics([event])
        self._request("PUT", path, data=ics.encode("utf-8"))

    def sync(self, local_events: List[Dict], path: str = "/"
             ) -> Dict[str, Any]:
        """Sinkronisasi dua arah penuh: fetch → merge → push."""
        remote_events, _ = self.fetch_events(path)
        hasil = merge_by_uid(local_events, remote_events)
        for ev in hasil["to_push"]:
            uid = ev.get("uid", "")
            self.push_event(ev, "%s/%s.ics" % (path.rstrip("/"), uid))
        return hasil


# ------------------------------------------------------------- pembungkus IMAP

class IMAPSync:
    """Pembungkus imaplib (lazy) untuk menarik header email terbaru.

    ``imaplib`` adalah stdlib, namun diimpor di dalam metode agar tidak ada
    inisialisasi soket/SSL apa pun saat import modul (sesuai konvensi paket).
    """

    def __init__(self, host: str, port: int = 993, use_ssl: bool = True) -> None:
        self.host, self.port, self.use_ssl = host, port, use_ssl
        self._conn: Any = None

    def connect(self, username: str, password: str) -> None:
        """Buka koneksi + login (dipanggil eksplisit, bukan saat import)."""
        import imaplib  # stdlib — diimpor malas agar import modul ringan
        kelas = imaplib.IMAP4_SSL if self.use_ssl else imaplib.IMAP4
        self._conn = kelas(self.host, self.port)
        status, _ = self._conn.login(username, password)
        if status != "OK":
            raise RuntimeError("login IMAP gagal: %s" % status)

    def fetch_headers(self, mailbox: str = "INBOX", limit: int = 20
                      ) -> List[Dict[str, str]]:
        """Ambil header (subject/from/date) N email terbaru."""
        if self._conn is None:
            raise RuntimeError("panggil connect() sebelum fetch_headers()")
        status, _ = self._conn.select(mailbox, readonly=True)
        if status != "OK":
            raise RuntimeError("mailbox tidak bisa dibuka: %s" % mailbox)
        status, data = self._conn.search(None, "ALL")
        if status != "OK":
            return []
        id_list = data[0].split()[-limit:]
        hasil = []
        for num in reversed(id_list):  # terbaru duluan
            _, msg_data = self._conn.fetch(num, "(BODY.PEEK[HEADER])")
            if not msg_data or not msg_data[0]:
                continue
            header = msg_data[0][1].decode("utf-8", "replace")
            hasil.append({
                "subject": _cari_header(header, "Subject"),
                "from": _cari_header(header, "From"),
                "date": _cari_header(header, "Date"),
            })
        return hasil

    def close(self) -> None:
        """Tutup koneksi IMAP dengan sopan."""
        if self._conn is not None:
            try:
                self._conn.logout()
            finally:
                self._conn = None


def _cari_header(header: str, nama: str) -> str:
    """Cari nilai satu header MIME dari teks header mentah."""
    m = re.search(r"^%s:\s*(.+)$" % nama, header, re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else ""


# ------------------------------------------------ brankas Obsidian/Logseq

_WIKI_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")


class VaultSync:
    """Sinkronisasi tautan/backlink dua arah untuk brankas Markdown.

    Arah 1 — catatan → tautan: indeks ``[[wikilink]]`` keluar per catatan.
    Arah 2 — tautan → catatan: regenerasi seksi ``## Backlinks`` pada tiap
    catatan berisi daftar catatan yang menautkannya (pembaruan dua arah,
    idempoten: seksi lama diganti, bukan diduplikasi).
    """

    def __init__(self, vault_dir: Path | str) -> None:
        self.vault = Path(vault_dir).resolve()
        if not self.vault.is_dir():
            raise FileNotFoundError("direktori brankas tidak ada: %s" % self.vault)

    def scan(self) -> Dict[str, List[str]]:
        """Indeks tautan keluar: judul catatan → daftar judul tertaut."""
        indeks: Dict[str, List[str]] = {}
        for p in sorted(self.vault.rglob("*.md")):
            judul = p.stem
            teks = p.read_text(encoding="utf-8", errors="replace")
            indeks[judul] = sorted({m.strip() for m in
                                    _WIKI_RE.findall(teks)})
        return indeks

    def backlinks(self) -> Dict[str, List[str]]:
        """Hitung backlink terbalik dari indeks tautan keluar."""
        balik: Dict[str, set] = {}
        for sumber, target_list in self.scan().items():
            for target in target_list:
                balik.setdefault(target, set()).add(sumber)
        return {t: sorted(s) for t, s in balik.items()}

    def sync_backlinks(self) -> List[str]:
        """Regenerasi seksi Backlinks di seluruh catatan; → daftar diubah.

        Idempoten: seksi ``## Backlinks`` lama dihapus lalu ditulis ulang
        sesuai kondisi indeks saat ini.
        """
        balik = self.backlinks()
        berubah: List[str] = []
        for p in sorted(self.vault.rglob("*.md")):
            lama = p.read_text(encoding="utf-8", errors="replace")
            bersih = re.sub(r"\n+## Backlinks\n(?:.|\n)*$", "", lama).rstrip()
            penaut = balik.get(p.stem, [])
            if penaut:
                seksi = "\n\n## Backlinks\n" + "\n".join(
                    "- [[%s]]" % s for s in penaut) + "\n"
                baru = bersih + seksi
            else:
                baru = bersih + "\n"
            if baru != lama:
                p.write_text(baru, encoding="utf-8")
                berubah.append(str(p))
        return berubah

    def update_note_links(self, note_title: str,
                          new_links: List[str]) -> List[str]:
        """Perbarui tautan satu catatan lalu sinkronkan backlink semua pihak.

        Tautan baru ditambahkan pada seksi "Terkait" (dibuat bila belum ada);
        proses dua arah dijalankan ulang setelahnya.
        """
        p = self.vault / (note_title + ".md")
        if not p.exists():
            raise FileNotFoundError("catatan tidak ada: %s" % p)
        teks = p.read_text(encoding="utf-8")
        bersih = re.sub(r"\n+## Terkait\n(?:.|\n)*$", "", teks).rstrip()
        semua = sorted(set(new_links))
        teks_baru = bersih + "\n\n## Terkait\n" + "\n".join(
            "- [[%s]]" % t for t in semua) + "\n"
        p.write_text(teks_baru, encoding="utf-8")
        return self.sync_backlinks()
