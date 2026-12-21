"""
Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API Integration & Physical IoT Bridge),
Teknik 15.11: GraphQL Introspection Query Builder,
Teknik 15.12: Local Network Device Discovery, dan
Teknik 15.13: Invoice/Receipt OCR Accounting Parser.

- GraphQL: kueri introspeksi (kirim via urllib), peta tipe/field, generator
  stub builder bertipe, penjaga kedalaman (depth guard).
- Penemuan perangkat jaringan lokal: pembangun paket kueri mDNS (multicast DNS,
  best-effort via socket) + parser nama terkompresi, SSDP M-SEARCH via UDP
  broadcast, wrapper nmap (lazy) untuk pemindaian dalam; inventori gabungan.
- Parser akuntansi faktur/struk berbasis aturan (regex): total/VAT/tanggal/
  vendor/purchase-order + baris tabel; ekspor ledger CSV/SQLite; titik integrasi
  OCR (tesseract, lazy).
Tidak ada aktivitas jaringan saat import.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import socket
import sqlite3
import struct
import subprocess
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# ========================= Teknik 15.11: GraphQL =============================

INTROSPEKSI_QUERY = """
query IntrospectionQuery {
  __schema {
    types { name kind fields { name type { name kind ofType { name kind } } } }
  }
}
""".strip()


class GQLDepthError(ValueError):
    """Kedalaman kueri melebihi batas penjaga (guard)."""


def _format_arg(nilai: Any) -> str:
    """Format argumen GraphQL dari nilai Python."""
    if isinstance(nilai, bool):
        return "true" if nilai else "false"
    if nilai is None:
        return "null"
    if isinstance(nilai, (int, float)):
        return str(nilai)
    if isinstance(nilai, str):
        return f'"{nilai}"'
    if isinstance(nilai, (list, tuple)):
        return "[" + ", ".join(_format_arg(v) for v in nilai) + "]"
    return "{" + ", ".join(f"{k}: {_format_arg(v)}" for k, v in nilai.items()) + "}"


def build_query(selection: List[str], args: Optional[Dict[str, Any]] = None,
                nama: str = "q", kedalaman_maks: int = 5) -> str:
    """Bangun string kueri GraphQL dari jalur bertitik; tolak kedalaman berlebih.

    Contoh selection: ["user.posts.title", "user(id: 1).name"].
    """
    pohon: Dict[str, Any] = {}
    for jalur in selection:
        bagian = re.split(r"\.(?![^\(]*\))", jalur)  # titik di luar kurung argumen
        if len(bagian) > kedalaman_maks:
            raise GQLDepthError(
                f"kedalaman {len(bagian)} > {kedalaman_maks} pada '{jalur}'")
        node = pohon
        for b in bagian:
            m = re.match(r"^([\w]+)(\((.*)\))?$", b.strip())
            if not m:
                raise ValueError(f"segmen tidak valid: {b!r}")
            kunci = m.group(1)
            node = node.setdefault(kunci, {"_args": m.group(3) or "", "_sub": {}})
            node = node["_sub"]

    def render(node: Dict[str, Any], indent: int = 1) -> str:
        baris = []
        pad = "  " * indent
        for kunci, isi in node.items():
            arg = f"({isi['_args']})" if isi["_args"] else ""
            if isi["_sub"]:
                baris.append(f"{pad}{kunci}{arg} {{")
                baris.append(render(isi["_sub"], indent + 1))
                baris.append(f"{pad}}}")
            else:
                baris.append(f"{pad}{kunci}{arg}")
        return "\n".join(baris)

    arg_str = ""
    if args:
        arg_str = "(" + ", ".join(f"{k}: {_format_arg(v)}" for k, v in args.items()) + ")"
    return f"query {nama}{arg_str} {{\n{render(pohon)}\n}}"


def parse_introspection(data: Dict[str, Any]) -> Dict[str, List[str]]:
    """Peta hasil introspeksi -> {nama_tipe: [field, ...]} (tipe OBJECT saja)."""
    tipe = (data.get("data", {}).get("__schema", {}) or {}).get("types", [])
    peta: Dict[str, List[str]] = {}
    for t in tipe:
        if t.get("kind") != "OBJECT" or not t.get("name") or t["name"].startswith("__"):
            continue
        peta[t["name"]] = [f["name"] for f in (t.get("fields") or [])
                           if f.get("name")]
    return peta


def generate_builder_stubs(peta_tipe: Dict[str, List[str]],
                           maks_field: int = 40) -> List[str]:
    """Generator stub builder bertipe: satu fungsi kecil per tipe GraphQL."""
    stub: List[str] = []
    for nama, fields in sorted(peta_tipe.items()):
        params = ", ".join(f"{f}: bool = True" for f in fields[:maks_field])
        isi = " + ' '.join(" + ", ".join(f"'{f},' if {f} else ''"
                                          for f in fields[:maks_field]) + ")"
        stub.append(f"def build_{nama.lower()}({params}) -> str:\n"
                    f"    \"\"\"Builder kueri tipe {nama}.\"\"\"\n"
                    f"    return '{nama} {{' {isi} + '}}'")
    return stub


def kirim_introspeksi(url: str, headers: Optional[Dict[str, str]] = None,
                      timeout: float = 8.0) -> Dict[str, Any]:
    """Kirim kueri introspeksi via urllib; return respons atau error/hint."""
    import json
    try:
        req = urllib.request.Request(
            url, data=json.dumps({"query": INTROSPEKSI_QUERY}).encode(),
            headers={"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {"ok": True, "data": resp.read(1 << 20).decode()}
    except Exception as exc:
        return {"error": f"introspeksi gagal: {exc}",
                "hint": "periksa endpoint GraphQL / header auth"}


# ==================== Teknik 15.12: penemuan perangkat lokal =================

def encode_dns_name(nama: str) -> bytes:
    """Enkode nama domain menjadi format label DNS."""
    out = bytearray()
    for label in nama.rstrip(".").split("."):
        if not 0 < len(label) < 64:
            raise ValueError(f"label DNS tidak valid: {label!r}")
        out.append(len(label))
        out += label.encode("utf-8")
    out.append(0)
    return bytes(out)


def decode_dns_name(data: bytes, offset: int) -> Tuple[str, int]:
    """Dekode nama DNS (dukung kompresi pointer 0xC0)."""
    label, lompat = [], 0
    while True:
        if offset >= len(data):
            raise ValueError("nama DNS terpotong")
        b = data[offset]
        if b == 0:
            offset += 1
            break
        if b & 0xC0 == 0xC0:  # pointer kompresi
            if lompat > 8:
                raise ValueError("kompresi DNS bersiklus")
            ptr = struct.unpack(">H", data[offset:offset + 2])[0] & 0x3FFF
            offset += 2
            sub, _ = decode_dns_name(data, ptr)
            label.append(sub)
            lompat += 1
            break
        label.append(data[offset + 1:offset + 1 + b].decode("utf-8", "replace"))
        offset += 1 + b
    return ".".join(x for x in label if x), offset


def build_mdns_query(layanan: str = "_http._tcp.local") -> bytes:
    """Paket kueri mDNS (PTR) untuk sebuah layanan."""
    qname = encode_dns_name(layanan)
    header = struct.pack(">HHHHHH", 0, 0, 1, 0, 0, 0)  # id, flag, QD=1
    return header + qname + struct.pack(">HH", 12, 1)  # QTYPE PTR, QCLASS IN


def parse_mdns_response(data: bytes) -> List[Dict[str, Any]]:
    """Urai respons mDNS: jawaban PTR(12)/TXT(16)/A(1)/SRV(33) minimal."""
    if len(data) < 12:
        return []
    _, _, qd, an, _, _ = struct.unpack(">HHHHHH", data[:12])
    ofs = 12
    for _ in range(qd):  # lewati bagian pertanyaan
        _, ofs = decode_dns_name(data, ofs)
        ofs += 4
    jawaban: List[Dict[str, Any]] = []
    for _ in range(an):
        nama, ofs = decode_dns_name(data, ofs)
        tipe, kelas, ttl, rdlen = struct.unpack(">HHIH", data[ofs:ofs + 10])
        ofs += 10
        rdata = data[ofs:ofs + rdlen]
        entri: Dict[str, Any] = {"nama": nama, "tipe": tipe}
        if tipe == 12 and rdlen:  # PTR
            entri["target"], _ = decode_dns_name(data, ofs)
        elif tipe == 1 and rdlen == 4:  # A
            entri["ip"] = ".".join(str(b) for b in rdata)
        elif tipe == 16:  # TXT
            entri["txt"] = {}
            pos = 0
            while pos < len(rdata):
                pjg = rdata[pos]
                potong = rdata[pos + 1:pos + 1 + pjg].decode("utf-8", "replace")
                if "=" in potong:
                    k, _, v = potong.partition("=")
                    entri["txt"][k] = v
                pos += 1 + pjg
        elif tipe == 33 and rdlen >= 6:  # SRV
            pri, berat, port = struct.unpack(">HHH", rdata[:6])
            host, _ = decode_dns_name(data, ofs + 6)
            entri.update(port=port, host=host, prioritas=pri, berat=berat)
        jawaban.append(entri)
        ofs += rdlen
    return jawaban


def kirim_mdns(layanan: str = "_http._tcp.local", timeout: float = 2.0
               ) -> Dict[str, Any]:
    """Kirim kueri mDNS multicast (best-effort) -> daftar jawaban / error."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(timeout)
            s.sendto(build_mdns_query(layanan), ("224.0.0.251", 5353))
            data, _ = s.recvfrom(4096)
            return {"ok": True, "jawaban": parse_mdns_response(data)}
    except Exception as exc:
        return {"error": f"mDNS gagal: {exc}", "hint": "multicast mungkin diblokir"}


def build_msearch(st: str = "ssdp:all", mx: int = 2) -> str:
    """Pesan SSDP M-SEARCH untuk penemuan UPnP."""
    return (f"M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\n"
            f'MAN: "ssdp:discover"\r\nMX: {mx}\r\nST: {st}\r\n\r\n')


def parse_ssdp_response(teks: str) -> Dict[str, str]:
    """Urai respons SSDP (baris header HTTP) -> dict lowercase."""
    hasil: Dict[str, str] = {}
    for baris in teks.splitlines():
        if ":" in baris:
            kunci, _, nilai = baris.partition(":")
            hasil[kunci.strip().lower()] = nilai.strip()
    return hasil


def kirim_ssdp(timeout: float = 2.0) -> Dict[str, Any]:
    """Kirim M-SEARCH via UDP broadcast (best-effort)."""
    perangkat: List[Dict[str, str]] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(timeout)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            s.sendto(build_msearch().encode(), ("239.255.255.250", 1900))
            while True:
                data, addr = s.recvfrom(4096)
                info = parse_ssdp_response(data.decode("utf-8", "replace"))
                info["dari"] = f"{addr[0]}:{addr[1]}"
                perangkat.append(info)
    except socket.timeout:
        pass
    except Exception as exc:
        return {"error": f"SSDP gagal: {exc}", "hint": "UDP broadcast diblokir?"}
    return {"ok": True, "perangkat": perangkat}


def nmap_deep_scan(target: str, port: str = "1-1024",
                   timeout: int = 60) -> Dict[str, Any]:
    """Pemindaian dalam via nmap (lazy; graceful bila absen)."""
    biner = shutil.which("nmap")
    if not biner:
        return {"error": "nmap tidak ditemukan di PATH",
                "hint": "apt install nmap (atau pakai mDNS/SSDP ringan)"}
    try:
        proc = subprocess.run([biner, "-sV", "-p", port, target],
                              capture_output=True, text=True, timeout=timeout)
        host, port_terbuka = "", []
        for baris in proc.stdout.splitlines():
            m = re.match(r"Nmap scan report for (.+)", baris)
            if m:
                host = m.group(1)
            m = re.match(r"(\d+/tcp)\s+open\s+(\S+)", baris)
            if m:
                port_terbuka.append({"port": m.group(1), "layanan": m.group(2)})
        return {"ok": True, "host": host, "terbuka": port_terbuka}
    except Exception as exc:
        return {"error": f"nmap gagal: {exc}", "hint": "periksa izin root/target"}


class DeviceInventory:
    """Inventori perangkat gabungan (mDNS + SSDP + nmap), kunci ip/mac/nama."""

    def __init__(self) -> None:
        self.perangkat: Dict[str, Dict[str, Any]] = {}

    def _kunci(self, dev: Dict[str, Any]) -> str:
        return str(dev.get("ip") or dev.get("mac") or dev.get("nama")
                   or dev.get("host") or f"anon-{len(self.perangkat)}")

    def tambah(self, dev: Dict[str, Any], sumber: str = "") -> Dict[str, Any]:
        """Tambah/gabungkan perangkat; field baru dimerge, last_seen diperbarui."""
        kunci = self._kunci(dev)
        ada = self.perangkat.setdefault(kunci, {"sumber": set()})
        for k, v in dev.items():
            if v not in (None, "", []):
                ada[k] = v  # data baru menimpa data kosong/lopek
        if sumber:
            ada["sumber"].add(sumber)
        ada["last_seen"] = ada.get("last_seen", 0) + 1
        return {"ok": True, "kunci": kunci, "total": len(self.perangkat)}

    def gabung_mdns(self, jawaban: List[Dict[str, Any]]) -> int:
        n = 0
        for j in jawaban:
            if "ip" in j or "host" in j:
                self.tambah({"ip": j.get("ip"), "nama": j.get("host") or j.get("nama"),
                             "port": j.get("port")}, sumber="mdns")
                n += 1
        return n

    def snapshot(self) -> List[Dict[str, Any]]:
        """Salinan inventori (set sumber -> list agar JSON-able)."""
        return [{**d, "sumber": sorted(d.get("sumber", set()))}
                for d in self.perangkat.values()]


# ==================== Teknik 15.13: parser faktur OCR =======================

_POLA_TOTAL = re.compile(
    r"(?:grand\s*total|total\s*(?:keseluruhan|bayar|tagihan)|jumlah\s*total)"
    r"\s*[:\s]*\s*(?:rp\.?\s*)?([\d][\d.,]*)", re.I)
_POLA_TOTAL_BIASA = re.compile(
    r"(?<!sub\s)total\s*[:\s]*\s*(?:rp\.?\s*)?([\d][\d.,]*)", re.I)
_POLA_SUBTOTAL = re.compile(r"sub\s*-?\s*total\s*[:\s]*\s*(?:rp\.?\s*)?([\d.,]+)", re.I)
_POLA_VAT = re.compile(r"(?:vat|ppn|pajak|tax)\s*(?:\([^)]*\))?\s*(?:1[0-2]%)?"
                       r"\s*[:\s]*\s*(?:rp\.?\s*)?([\d][\d.,]*)", re.I)
_POLA_TANGGAL = re.compile(
    r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b|\b(\d{4})-(\d{2})-(\d{2})\b")
_POLA_PO = re.compile(r"(?:no\.?\s*)?(?:po|purchase\s*order)\s*[:#]?\s*([A-Z0-9][A-Z0-9\-/]+)", re.I)
_POLA_VENDOR = re.compile(r"^(?:from|dari|vendor|penjual|issued by)\s*:\s*(.+)$",
                          re.I | re.M)
_POLA_BARIS = re.compile(
    r"^\s*(\d+)\s+(.+?)\s+([\d.,]+)\s+([\d.,]+)\s*$", re.M)  # qty nama harga total


def parse_invoice(teks: str) -> Dict[str, Any]:
    """Parser faktur berbasis aturan: total, subtotal, VAT, tanggal, PO, baris."""
    def ke_angka(s: str) -> float:
        """Ubah string angka lokal (1.234,50 / 1,234.50) menjadi float."""
        s = s.strip()
        if "," in s and "." in s:
            des = "," if s.rfind(",") > s.rfind(".") else "."
        elif "," in s:
            des = "," if len(s.rsplit(",", 1)[-1]) <= 2 else ""
        elif "." in s:
            des = "." if len(s.rsplit(".", 1)[-1]) <= 2 else ""
        else:
            des = ""
        if des:
            bulat, _, pecahan = s.rpartition(des)
            bulat = bulat.replace(",", "").replace(".", "")
            return float(bulat or "0") + (float("0." + pecahan) if pecahan else 0.0)
        return float(s.replace(",", "").replace(".", ""))

    m = _POLA_TOTAL.search(teks)
    if not m:  # tanpa grand total -> ambil 'total' biasa terakhir (bukan subtotal)
        for kandidat in _POLA_TOTAL_BIASA.finditer(teks):
            m = kandidat
    m_sub = _POLA_SUBTOTAL.search(teks)
    m_vat = _POLA_VAT.search(teks)
    m_po = _POLA_PO.search(teks)
    m_vendor = _POLA_VENDOR.search(teks)
    m_tgl = _POLA_TANGGAL.search(teks)
    tanggal = ""
    if m_tgl:
        if m_tgl.group(1):  # dd/mm/yyyy (gaya Indonesia)
            t, b, th = m_tgl.group(1), m_tgl.group(2), m_tgl.group(3)
            th = th if len(th) == 4 else "20" + th
            tanggal = f"{th}-{int(b):02d}-{int(t):02d}"
        else:
            tanggal = f"{m_tgl.group(4)}-{m_tgl.group(5)}-{m_tgl.group(6)}"
    baris = [{"qty": int(m.group(1)), "deskripsi": m.group(2).strip(),
              "harga_satuan": ke_angka(m.group(3)), "total": ke_angka(m.group(4))}
             for m in _POLA_BARIS.finditer(teks)]
    return {
        "total": ke_angka(m.group(1)) if m else None,
        "subtotal": ke_angka(m_sub.group(1)) if m_sub else None,
        "vat": ke_angka(m_vat.group(1)) if m_vat else None,
        "tanggal": tanggal,
        "po_number": m_po.group(1) if m_po else "",
        "vendor": m_vendor.group(1).strip() if m_vendor else "",
        "baris": baris,
    }


def export_ledger_csv(faktur: Dict[str, Any], path: str) -> Dict[str, Any]:
    """Ekspor baris faktur ke CSV ledger akuntansi."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tanggal", "vendor", "po_number", "deskripsi", "qty",
                    "harga_satuan", "total", "vat", "total_invoice"])
        for b in faktur.get("baris", []):
            w.writerow([faktur.get("tanggal", ""), faktur.get("vendor", ""),
                        faktur.get("po_number", ""), b["deskripsi"], b["qty"],
                        b["harga_satuan"], b["total"], faktur.get("vat"),
                        faktur.get("total")])
    return {"ok": True, "path": path, "baris": len(faktur.get("baris", []))}


def export_ledger_sqlite(faktur: Dict[str, Any], path: str) -> Dict[str, Any]:
    """Ekspor baris faktur ke SQLite ledger."""
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS ledger (tanggal TEXT, vendor TEXT, "
               "po TEXT, deskripsi TEXT, qty INT, harga REAL, total REAL)")
    for b in faktur.get("baris", []):
        db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?)",
                   (faktur.get("tanggal", ""), faktur.get("vendor", ""),
                    faktur.get("po_number", ""), b["deskripsi"], b["qty"],
                    b["harga_satuan"], b["total"]))
    db.commit()
    jumlah = db.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]
    db.close()
    return {"ok": True, "path": path, "baris": jumlah}


def ocr_gambar(path: str, bahasa: str = "ind+eng") -> Dict[str, Any]:
    """Titik integrasi OCR: pytesseract lazy (graceful bila absen)."""
    try:
        import pytesseract  # lazy
        from PIL import Image  # lazy
    except ImportError:
        return {"error": "pytesseract/Pillow tidak tersedia",
                "hint": "pip install pytesseract pillow && apt install tesseract-ocr"}
    try:
        teks = pytesseract.image_to_string(Image.open(path), lang=bahasa)
        return {"ok": True, "teks": teks}
    except Exception as exc:
        return {"error": f"OCR gagal: {exc}", "hint": "periksa berkas & tesseract"}


# ---------------------------------------------------------------------------
# SMOKE — lulus tanpa dependensi pihak ketiga, tanpa jaringan nyata
# ---------------------------------------------------------------------------

_INTRO = {"data": {"__schema": {"types": [
    {"name": "Query", "kind": "OBJECT",
     "fields": [{"name": "user", "type": {"name": "User", "kind": "OBJECT"}},
                {"name": "produk", "type": {"name": "Produk", "kind": "OBJECT"}}]},
    {"name": "User", "kind": "OBJECT",
     "fields": [{"name": "id", "type": {"name": "ID", "kind": "SCALAR"}},
                {"name": "nama", "type": {"name": "String", "kind": "SCALAR"}},
                {"name": "posts", "type": {"name": None, "kind": "LIST",
                                           "ofType": {"name": "Post", "kind": "OBJECT"}}}]},
    {"name": "__Skipped", "kind": "OBJECT", "fields": [{"name": "x", "type": {}}]},
]}}}

_FAKTUR = """
Toko Kopi Nusantara
From: PT Kopi Nusantara Jaya
No. PO: PO-2026-0042
Tanggal: 15/03/2026

Qty Deskripsi                Harga       Total
2   Kopi Gayo 250g           89.500      179.000
1   Gula Aren 500g           32.000      32.000

Sub Total: 211.000
PPN (pajak): 23.210
Grand Total: Rp 234.210
"""


def _t_graphql() -> str:
    q = build_query(["user(id: 1).posts.title", "produk.nama"],
                    kedalaman_maks=5, nama="AmbilData")
    assert "user(id: 1)" in q and "posts {" in q and "title" in q, q
    assert "produk {" in q and "query AmbilData" in q
    try:
        build_query(["a.b.c.d.e.f.g"], kedalaman_maks=5)
        raise AssertionError("depth guard tidak bekerja")
    except GQLDepthError:
        pass
    peta = parse_introspection(_INTRO)
    assert set(peta) == {"Query", "User"}, peta  # tipe __internal dilewati
    assert "posts" in peta["User"]
    stub = generate_builder_stubs(peta)
    assert any(s.startswith("def build_user(") for s in stub), stub[0][:40]
    gagal = kirim_introspeksi("http://127.0.0.1:1/gql")  # tanpa server -> anggun
    assert "error" in gagal and "hint" in gagal
    return f"kueri bertingkat ok, guard>5, {len(peta)} tipe, stub terbangkit"


def _t_mdns_ssdp() -> str:
    q = build_mdns_query("_http._tcp.local")
    assert q[:12] == struct.pack(">HHHHHH", 0, 0, 1, 0, 0, 0)
    assert encode_dns_name("_http._tcp.local") in q
    nama, ofs = decode_dns_name(encode_dns_name("esp32.local") + b"\x00", 0)
    assert nama == "esp32.local" and ofs == 13  # 1+5 + 1+5 + terminator
    # paket respons sintetis: header + 1 jawaban A
    rname = encode_dns_name("esp32.local")
    rr = rname + struct.pack(">HHIH", 1, 1, 120, 4) + bytes([192, 168, 1, 42])
    respons = struct.pack(">HHHHHH", 0, 0x8400, 0, 1, 0, 0) + rr
    parsed = parse_mdns_response(respons)
    assert parsed and parsed[0]["ip"] == "192.168.1.42", parsed
    ms = build_msearch("upnp:rootdevice", mx=3)
    assert ms.startswith("M-SEARCH * HTTP/1.1") and "upnp:rootdevice" in ms
    info = parse_ssdp_response("HTTP/1.1 200 OK\r\nST: upnp:rootdevice\r\nUSN: uuid:x\r\n")
    assert info["st"] == "upnp:rootdevice" and info["usn"] == "uuid:x"
    if shutil.which("nmap") is None:
        tanpa_nmap = nmap_deep_scan("127.0.0.1")
        assert "error" in tanpa_nmap and "nmap" in tanpa_nmap["hint"], tanpa_nmap
        catat_nmap = "nmap absen -> degrade anggun"
    else:  # jangan jalankan pemindaian nyata di SMOKE (lambat)
        catat_nmap = "nmap terpasang, scan nyata dilewati demi kecepatan"
    return f"kueri mDNS, respons A terurai, M-SEARCH + SSDP, {catat_nmap}"


def _t_inventori() -> str:
    inv = DeviceInventory()
    inv.tambah({"ip": "192.168.1.42", "nama": "esp32"}, sumber="mdns")
    inv.tambah({"ip": "192.168.1.42", "port": 80}, sumber="ssdp")  # merge
    inv.tambah({"ip": "192.168.1.10", "nama": "printer"}, sumber="ssdp")
    snap = inv.snapshot()
    assert len(snap) == 2
    digabung = [d for d in snap if d["ip"] == "192.168.1.42"][0]
    assert digabung["port"] == 80 and set(digabung["sumber"]) == {"mdns", "ssdp"}
    assert inv.gabung_mdns([{"nama": "esp32", "host": "esp32.local", "port": 80,
                             "ip": "192.168.1.42"}]) == 1
    return "inventori merge lintas sumber (mdns+ssdp) per ip"


def _t_faktur(tmp: str) -> str:
    f = parse_invoice(_FAKTUR)
    assert f["total"] == 234210.0, f["total"]
    assert f["subtotal"] == 211000.0
    assert f["vat"] == 23210.0
    assert f["tanggal"] == "2026-03-15"
    assert f["po_number"] == "PO-2026-0042"
    assert f["vendor"] == "PT Kopi Nusantara Jaya"
    assert len(f["baris"]) == 2 and f["baris"][0]["qty"] == 2
    assert f["baris"][0]["total"] == 179000.0
    csvr = export_ledger_csv(f, os.path.join(tmp, "ledger.csv"))
    assert csvr["ok"] and csvr["baris"] == 2
    dbr = export_ledger_sqlite(f, os.path.join(tmp, "ledger.db"))
    assert dbr["ok"] and dbr["baris"] == 2
    ocr = ocr_gambar("/tidak/ada.png")
    assert "error" in ocr and "tesseract" in ocr["hint"], ocr
    return (f"total={f['total']}, vat={f['vat']}, 2 baris, ledger CSV+SQLite, "
            "OCR degrade anggun")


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

    _cek("graphql", lambda td: _t_graphql())
    _cek("mdns_ssdp", lambda td: _t_mdns_ssdp())
    _cek("inventori", lambda td: _t_inventori())
    _cek("faktur", _t_faktur)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
