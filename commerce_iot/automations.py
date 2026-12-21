"""
Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API Integration & Physical IoT Bridge),
Teknik 15.6: Webhook & Cron-Scheduled Event Automations, dan
Teknik 15.14: Multi-Channel Notification Escalation Router.

- Mesin aturan: pemicu (webhook path / ekspresi cron 5-kolom murni / event fs)
  -> kondisi -> rantai aksi; aturan dipersist di JSONL.
- Penjadwal threading (tick detik) dengan penanda terakhir-dipicu per aturan.
- Pengiriman aksi dengan retry + backoff eksponensial + jitter.
- Router notifikasi multi-kanal (desktop, telegram, webhook, email SMTP lazy)
  dengan tangga eskalasi, pelacakan ack, jam senyap, dan kebijakan retry.
Tidak ada jaringan saat import; pengirim dapat diinjeksi untuk pengujian.
"""
from __future__ import annotations

import json
import os
import random
import secrets
import threading
import time
import urllib.request
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

# ============================ cron 5-kolom murni ============================

_NAMA_BULAN = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "mei": 5, "jun": 6,
               "jul": 7, "agu": 8, "aug": 8, "sep": 9, "okt": 10, "oct": 10,
               "nov": 11, "des": 12, "dec": 12}


def _parse_field(field: str, bawah: int, atas: int) -> List[int]:
    """Urai satu kolom cron: '*', '*/n', 'a-b', 'a-b/n', 'a,b,c' -> daftar nilai."""
    nilai: set = set()
    for bagian in field.split(","):
        bagian = bagian.strip().lower()
        if not bagian:
            continue
        if bagian in _NAMA_BULAN:  # nama bulan Indonesia/Inggris
            bagian = str(_NAMA_BULAN[bagian])
        langkah = 1
        if "/" in bagian:
            bagian, _, langkah_str = bagian.partition("/")
            langkah = int(langkah_str)
            if langkah < 1:
                raise ValueError(f"langkah cron tidak valid: {field}")
        if bagian == "*":
            awal, akhir = bawah, atas
        elif "-" in bagian:
            awal_s, _, akhir_s = bagian.partition("-")
            awal, akhir = int(awal_s), int(akhir_s)
        else:
            awal = int(bagian)
            akhir = atas if "/" in field else awal  # '5/15' = 5..atas tiap 15
        if awal < bawah or akhir > atas or awal > akhir:
            raise ValueError(f"rentang cron di luar batas: {field}")
        nilai.update(range(awal, akhir + 1, langkah))
    return sorted(nilai)


class CronExpr:
    """Matcher ekspresi cron 5-kolom (menit jam tanggal bulan hari) murni."""

    def __init__(self, expr: str) -> None:
        kolom = expr.split()
        if len(kolom) != 5:
            raise ValueError(f"cron butuh 5 kolom: {expr!r}")
        self.menit = _parse_field(kolom[0], 0, 59)
        self.jam = _parse_field(kolom[1], 0, 23)
        self.tgl = _parse_field(kolom[2], 1, 31)
        self.bulan = _parse_field(kolom[3], 1, 12)
        self.hari = _parse_field(kolom[4], 0, 6)  # 0 = Minggu
        self._semua_tgl = kolom[2] == "*"
        self._semua_hari = kolom[4] == "*"

    def match(self, dt: datetime) -> bool:
        """Cocokkan datetime; tanggal vs hari memakai semantik OR ala vixie-cron."""
        if not (dt.minute in self.menit and dt.hour in self.jam
                and dt.month in self.bulan):
            return False
        hari_cron = (dt.weekday() + 1) % 7  # Senin(py 0) -> 1; Minggu -> 0
        cocok_tgl, cocok_hari = dt.day in self.tgl, hari_cron in self.hari
        if self._semua_tgl and self._semua_hari:
            return True
        if self._semua_tgl:
            return cocok_hari
        if self._semua_hari:
            return cocok_tgl
        return cocok_tgl or cocok_hari  # keduanya dibatasi -> OR


def _kondisi_cocok(kondisi: Optional[List[Dict[str, Any]]], event: Dict[str, Any]) -> bool:
    """Kondisi: daftar {'field','op','value'}; op eq/ne/gt/lt/in/contains."""
    if not kondisi:
        return True
    for k in kondisi:
        nilai = event.get(k.get("field", ""))
        op, harapan = k.get("op", "eq"), k.get("value")
        if op == "eq" and not nilai == harapan:
            return False
        if op == "ne" and not nilai != harapan:
            return False
        if op == "gt" and not (nilai is not None and nilai > harapan):
            return False
        if op == "lt" and not (nilai is not None and nilai < harapan):
            return False
        if op == "in" and nilai not in (harapan or []):
            return False
        if op == "contains" and harapan not in str(nilai):
            return False
    return True


def _kirim_webhook(url: str, payload: Dict[str, Any], timeout: float = 5.0) -> Dict[str, Any]:
    """Pengiriman webhook nyata via urllib (dipakai bila tak ada pengirim injeksi)."""
    try:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {"ok": resp.status < 300, "status": resp.status}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def deliver_dengan_retry(fn: Callable[[], Dict[str, Any]], percobaan: int = 3,
                         delay_awal: float = 0.05) -> Dict[str, Any]:
    """Eksekusi aksi dengan retry + backoff eksponensial + jitter."""
    terakhir: Dict[str, Any] = {"ok": False, "error": "tidak dieksekusi"}
    for i in range(percobaan):
        terakhir = fn()
        if terakhir.get("ok"):
            return terakhir
        if i < percobaan - 1:
            time.sleep(delay_awal * (2 ** i) + random.uniform(0, delay_awal))
    return terakhir


# =============================== mesin aturan ================================

class RuleEngine:
    """Mesin aturan persist-JSONL: pemicu webhook / cron / fs -> kondisi -> aksi."""

    def __init__(self, path: str, pengirim: Optional[Callable[[str, Dict[str, Any]],
                                                             Dict[str, Any]]] = None) -> None:
        self.path = path
        self.rules: Dict[str, Dict[str, Any]] = {}
        self._pengirim = pengirim  # (jenis_aksi, aksi) -> hasil; default nyata
        self._terakhir_cron: Dict[str, str] = {}
        self._mtime: Dict[str, float] = {}
        self._berhenti = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.journal: List[Dict[str, Any]] = []
        if os.path.exists(path):
            self._muat()

    def _muat(self) -> None:
        with open(self.path, encoding="utf-8") as f:
            for baris in f:
                if baris.strip():
                    aturan = json.loads(baris)
                    self.rules[aturan["id"]] = aturan

    def simpan(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            for a in self.rules.values():
                f.write(json.dumps(a, ensure_ascii=False) + "\n")

    def tambah_aturan(self, aturan: Dict[str, Any]) -> Dict[str, Any]:
        """Aturan: {id, trigger{jenis,...}, kondisi[], aksi[{jenis,...}]'}."""
        if not aturan.get("id") or "trigger" not in aturan:
            return {"error": "aturan butuh 'id' dan 'trigger'",
                    "hint": "contoh: {'id':'r1','trigger':{'jenis':'cron','cron':'...'}}"}
        self.rules[aturan["id"]] = aturan
        self.simpan()
        return {"ok": True, "id": aturan["id"], "total": len(self.rules)}

    def _jalankan(self, aturan: Dict[str, Any], event: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Jalankan rantai aksi dengan retry; catat ke journal."""
        hasil: List[Dict[str, Any]] = []
        for aksi in aturan.get("aksi", []):
            if self._pengirim is not None:
                keluar = self._pengirim(aksi.get("jenis", "log"), aksi)
            elif aksi.get("jenis") == "webhook":
                keluar = deliver_dengan_retry(
                    lambda u=aksi.get("url", ""): _kirim_webhook(u, {"event": event}))
            elif aksi.get("jenis") == "notify":
                keluar = {"ok": True, "kanal": aksi.get("kanal", "desktop"),
                          "pesan": aksi.get("pesan", "")}
            else:  # aksi log
                keluar = {"ok": True, "log": aksi.get("pesan", "")}
            hasil.append({"aksi": aksi.get("jenis"), "ok": bool(keluar.get("ok"))})
            self.journal.append({"ts": round(time.time(), 3), "rule": aturan["id"],
                                 "aksi": aksi, "ok": bool(keluar.get("ok"))})
        return hasil

    def handle_webhook(self, path: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Cocokkan path webhook -> jalankan aturan dengan kondisi terpenuhi."""
        hasil = []
        for a in self.rules.values():
            trig = a["trigger"]
            if trig.get("jenis") == "webhook" and trig.get("path") == path \
                    and _kondisi_cocok(a.get("kondisi"), payload):
                hasil.append({"rule": a["id"], "eksekusi": self._jalankan(a, payload)})
        return hasil

    def cek_cron(self, dt: Optional[datetime] = None) -> List[str]:
        """Periksa aturan cron pada dt (idempoten per menit per aturan)."""
        dt = dt or datetime.now()
        kunci = dt.strftime("%Y%m%d%H%M")
        terpicu: List[str] = []
        for rid, a in self.rules.items():
            if a["trigger"].get("jenis") != "cron":
                continue
            if self._terakhir_cron.get(rid) == kunci:
                continue
            try:
                if CronExpr(a["trigger"]["cron"]).match(dt):
                    self._terakhir_cron[rid] = kunci
                    self._jalankan(a, {"waktu": dt.isoformat(), "sumber": "cron"})
                    terpicu.append(rid)
            except ValueError:
                continue  # ekspresi cron rusak: lewati tanpa membunuh scheduler
        return terpicu

    def cek_fs(self, path_diamati: str) -> List[str]:
        """Pemicu event berkas: deteksi perubahan mtime via polling murni."""
        terpicu: List[str] = []
        try:
            mtime = os.path.getmtime(path_diamati)
        except OSError:
            mtime = -1.0
        sebelum = self._mtime.get(path_diamati)
        self._mtime[path_diamati] = mtime
        if sebelum is not None and sebelum != mtime:
            for rid, a in self.rules.items():
                trig = a["trigger"]
                if trig.get("jenis") == "fs" and trig.get("path") == path_diamati:
                    self._jalankan(a, {"path": path_diamati, "sumber": "fs"})
                    terpicu.append(rid)
        return terpicu

    def start(self, interval: float = 1.0) -> Dict[str, Any]:
        """Jalankan loop penjadwal di thread daemon."""
        if self._thread and self._thread.is_alive():
            return {"ok": True, "catatan": "sudah berjalan"}
        self._berhenti.clear()

        def loop() -> None:
            while not self._berhenti.wait(interval):
                try:
                    self.cek_cron()
                except Exception:
                    pass  # satu tick gagal tidak boleh mematikan penjadwal

        self._thread = threading.Thread(target=loop, daemon=True, name="kilo-automasi")
        self._thread.start()
        return {"ok": True, "interval": interval}

    def stop(self) -> Dict[str, Any]:
        self._berhenti.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        return {"ok": True}


# ==================== router notifikasi multi-kanal (15.14) ==================

class NotificationRouter:
    """Router notifikasi: tangga eskalasi, ack, jam senyap, retry per kanal."""

    def __init__(self, pengirim: Optional[Callable[[str, Dict[str, Any]],
                                                   Dict[str, Any]]] = None) -> None:
        self.pengirim = pengirim  # (kanal, isi) -> hasil; None = implementasi nyata
        self.ladder: List[str] = ["desktop", "telegram", "webhook", "email"]
        self.quiet_hours = (22, 7)  # jam mulai & akhir senyap
        self.max_retry = 3
        self.retry_delay = 0.02
        self._acks: Dict[str, str] = {}  # token ack -> id notifikasi
        self.riwayat: List[Dict[str, Any]] = []

    def _kirim_kanal(self, kanal: str, isi: Dict[str, Any]) -> Dict[str, Any]:
        """Kirim ke satu kanal: injeksi pengirim, atau implementasi nyata."""
        if self.pengirim is not None:
            return self.pengirim(kanal, isi)
        if kanal == "desktop":
            # placeholder: notifikasi desktop native membutuhkan backend GUI
            return {"ok": True, "kanal": "desktop", "simulasi": True}
        if kanal == "telegram":
            token, chat = isi.get("bot_token", ""), isi.get("chat_id", "")
            if not token or not chat:
                return {"ok": False, "error": "bot_token/chat_id kosong",
                        "hint": "isi kredensial telegram"}
            return _kirim_webhook(f"https://api.telegram.org/bot{token}/sendMessage",
                                  {"chat_id": chat, "text": isi.get("pesan", "")})
        if kanal == "webhook":
            if not isi.get("url"):
                return {"ok": False, "error": "url webhook kosong"}
            return _kirim_webhook(isi["url"], {"pesan": isi.get("pesan", "")})
        if kanal == "email":
            if not (isi.get("smtp_host") and isi.get("penerima")):
                return {"ok": False, "error": "konfigurasi SMTP tidak lengkap",
                        "hint": "isi smtp_host/penerima"}
            import smtplib  # lazy (stdlib) — hanya saat kirim email nyata
            from email.message import EmailMessage
            msg = EmailMessage()
            msg["Subject"], msg["From"], msg["To"] = (
                isi.get("subjek", "notifikasi"), isi.get("pengirim", "bot@localhost"),
                isi["penerima"])
            msg.set_content(isi.get("pesan", ""))
            try:
                with smtplib.SMTP(isi["smtp_host"], isi.get("smtp_port", 587),
                                  timeout=10) as srv:
                    if isi.get("smtp_user"):
                        srv.starttls()
                        srv.login(isi["smtp_user"], isi.get("smtp_pass", ""))
                    srv.send_message(msg)
                return {"ok": True, "kanal": "email"}
            except Exception as exc:
                return {"ok": False, "error": f"SMTP gagal: {exc}"}
        return {"ok": False, "error": f"kanal tidak dikenal: {kanal}"}

    def dalam_jam_senyap(self, jam: Optional[int] = None) -> bool:
        """True bila jam masuk rentang senyap (dukung rentang lintas tengah malam)."""
        jam = datetime.now().hour if jam is None else jam
        mulai, akhir = self.quiet_hours
        if mulai > akhir:  # mis. 22->7 melewati tengah malam
            return jam >= mulai or jam < akhir
        return mulai <= jam < akhir

    def notify(self, id_notif: str, pesan: str,
               ekstra: Optional[Dict[str, Dict[str, Any]]] = None,
               paksa: bool = False) -> Dict[str, Any]:
        """Kirim + eskalasi kanal berikut sampai sukses; token ack dikembalikan."""
        ekstra = ekstra or {}
        token_ack = secrets.token_urlsafe(8)
        self._acks[token_ack] = id_notif
        senyap = self.dalam_jam_senyap() and not paksa
        jalur = ["desktop"] if senyap else list(self.ladder)
        catatan: List[Dict[str, Any]] = []
        for kanal in jalur:
            isi: Dict[str, Any] = {"pesan": pesan}
            if isinstance(ekstra.get(kanal), dict):
                isi.update(ekstra[kanal])
            hasil = deliver_dengan_retry(
                lambda k=kanal, d=isi: self._kirim_kanal(k, d),
                percobaan=self.max_retry, delay_awal=self.retry_delay)
            catatan.append({"kanal": kanal, "ok": bool(hasil.get("ok")),
                            "error": hasil.get("error")})
            if hasil.get("ok"):
                self.riwayat.append({"id": id_notif, "kanal": kanal,
                                     "status": "terkirim", "jam_senyap": senyap})
                return {"ok": True, "kanal": kanal, "token_ack": token_ack,
                        "eskalasi": catatan, "jam_senyap": senyap}
        self.riwayat.append({"id": id_notif, "kanal": None, "status": "gagal"})
        return {"ok": False, "kanal": None, "token_ack": token_ack,
                "eskalasi": catatan, "jam_senyap": senyap}

    def ack(self, token: str) -> Dict[str, Any]:
        """Tandai diterima manusia -> eskalasi berhenti untuk id terkait."""
        idn = self._acks.pop(token, None)
        if idn is None:
            return {"error": "token ack tidak dikenal", "hint": "token sekali pakai"}
        self.riwayat.append({"id": idn, "status": "ack"})
        return {"ok": True, "id": idn}


# ---------------------------------------------------------------------------
# SMOKE — tanpa jaringan: pengirim diinjeksi
# ---------------------------------------------------------------------------

def _t_cron() -> str:
    e = CronExpr("*/15 * * * *")
    assert e.match(datetime(2026, 1, 1, 10, 0))
    assert not e.match(datetime(2026, 1, 1, 10, 1))
    assert CronExpr("30 8 * * 1").match(datetime(2026, 1, 5, 8, 30))  # Senin
    assert not CronExpr("30 8 * * 1").match(datetime(2026, 1, 6, 8, 30))  # Selasa
    assert CronExpr("0 0 1 jan *").match(datetime(2026, 1, 1, 0, 0))
    assert CronExpr("*/10 9-17 * * *").match(datetime(2026, 3, 3, 9, 40))
    assert not CronExpr("*/10 9-17 * * *").match(datetime(2026, 3, 3, 18, 40))
    for jelek in ("* * * *", "61 * * * *", "a * * * *"):
        try:
            CronExpr(jelek)
            raise AssertionError(f"cron ilegal diterima: {jelek}")
        except ValueError:
            pass
    return "matcher */15, rentang jam, hari, bulan, penolakan ekspresi ilegal"


def _t_rule_engine(tmp: str) -> str:
    path = os.path.join(tmp, "rules.jsonl")
    panggilan: List[Tuple[str, str]] = []

    def pengirim(jenis: str, aksi: Dict[str, Any]) -> Dict[str, Any]:
        panggilan.append((jenis, str(aksi.get("pesan", aksi.get("url", "")))))
        return {"ok": True}

    mesin = RuleEngine(path, pengirim=pengirim)
    mesin.tambah_aturan({"id": "r-web", "trigger": {"jenis": "webhook", "path": "/gh/push"},
                         "kondisi": [{"field": "status", "op": "eq", "value": "failed"}],
                         "aksi": [{"jenis": "notify", "kanal": "desktop", "pesan": "CI gagal"}]})
    mesin.tambah_aturan({"id": "r-cron", "trigger": {"jenis": "cron", "cron": "*/5 * * * *"},
                         "aksi": [{"jenis": "log", "pesan": "tik cron"}]})
    # berkas yang diawasi dibuat sebelum aturan fs diregistrasi
    berkas = os.path.join(tmp, "awasi.txt")
    with open(berkas, "w") as f:
        f.write("v1")
    mesin.tambah_aturan({"id": "r-fs", "trigger": {"jenis": "fs", "path": berkas},
                         "aksi": [{"jenis": "log", "pesan": "fs berubah"}]})
    # webhook: kondisi gagal -> aksi jalan; kondisi sukses -> tidak
    h1 = mesin.handle_webhook("/gh/push", {"status": "failed"})
    assert len(h1) == 1 and h1[0]["eksekusi"][0]["ok"]
    assert mesin.handle_webhook("/gh/push", {"status": "success"}) == []
    assert mesin.handle_webhook("/lain", {"status": "failed"}) == []
    # cron terpicu sekali per menit (idempoten)
    dt = datetime(2026, 1, 1, 9, 5)
    assert mesin.cek_cron(dt) == ["r-cron"]
    assert mesin.cek_cron(dt) == []  # menit sama tidak dobel
    # fs event
    assert mesin.cek_fs(berkas) == []  # baseline pertama
    # paksa mtime berbeda (hindari granularitas filesystem antar-tes)
    os.utime(berkas, (time.time() + 2, time.time() + 2))
    assert mesin.cek_fs(berkas) == ["r-fs"]
    # persistensi: mesin baru memuat ulang aturan
    mesin2 = RuleEngine(path)
    assert set(mesin2.rules) == {"r-web", "r-cron", "r-fs"}
    return f"webhook+kondisi, cron idempoten, fs polling, persist {len(mesin2.rules)} aturan"


def _t_retry_backoff() -> str:
    hitung = {"n": 0}

    def gagal_dulu() -> Dict[str, Any]:
        hitung["n"] += 1
        return {"ok": hitung["n"] >= 3}  # sukses pada percobaan ke-3

    hasil = deliver_dengan_retry(gagal_dulu, percobaan=4, delay_awal=0.01)
    assert hasil.get("ok") and hitung["n"] == 3
    gagal_total = deliver_dengan_retry(lambda: {"ok": False, "error": "x"},
                                       percobaan=2, delay_awal=0.01)
    assert not gagal_total.get("ok") and gagal_total.get("error") == "x"
    return "retry ke-3 sukses, kegagalan total dilaporkan utuh"


def _t_router() -> str:
    percoba: List[str] = []

    def pengirim(kanal: str, isi: Dict[str, Any]) -> Dict[str, Any]:
        percoba.append(kanal)
        return {"ok": kanal == "webhook"}  # desktop+telegram gagal, webhook sukses

    r = NotificationRouter(pengirim=pengirim)
    jam_ini = datetime.now().hour
    # jam senyap ditata agar PASTI di luar jam sekarang (uji deterministik)
    r.quiet_hours = ((jam_ini + 1) % 24, (jam_ini + 2) % 24)
    r.max_retry = 1  # satu percobaan per kanal agar eskalasi mudah dibaca
    assert not r.dalam_jam_senyap(), "penataan jam senyap deterministik gagal"
    hasil = r.notify("N-1", "server down", ekstra={"webhook": {"url": "http://x"}})
    assert hasil["ok"] and hasil["kanal"] == "webhook", hasil
    assert percoba == ["desktop", "telegram", "webhook"], percoba  # tangga eskalasi
    # jam senyap: hanya desktop, tanpa eskalasi berisik
    r.quiet_hours = ((jam_ini - 1) % 24, (jam_ini + 1) % 24)
    assert r.dalam_jam_senyap(), "penataan jam senyap aktif gagal"
    percoba.clear()
    senyap = r.notify("N-2", "ringan", paksa=False)
    assert senyap["jam_senyap"] and percoba == ["desktop"], (senyap, percoba)
    lalu_paksa = r.notify("N-2b", "penting", paksa=True)  # paksa menembus senyap
    assert not lalu_paksa["jam_senyap"]
    ack = r.ack(hasil["token_ack"])
    assert ack["ok"] and r.ack(hasil["token_ack"])["error"], "ack sekali pakai"
    # semua kanal gagal -> laporan gagal (jam senyap dinonaktifkan agar pasti 4 kanal)
    r2 = NotificationRouter(pengirim=lambda k, i: {"ok": False, "error": "mati"})
    r2.quiet_hours = ((jam_ini + 1) % 24, (jam_ini + 2) % 24)
    r2.max_retry = 1
    gagal = r2.notify("N-3", "tes")
    assert not gagal["ok"] and len(gagal["eskalasi"]) == 4
    return "eskalasi 3 kanal, jam senyap, ack sekali pakai, laporan gagal total"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (tanpa jaringan — pengirim diinjeksi)."""
    import tempfile
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama, fn) -> None:
        try:
            with tempfile.TemporaryDirectory() as td:
                hasil.append((nama, True, fn(td)))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("cron", lambda td: _t_cron())
    _cek("rule_engine", _t_rule_engine)
    _cek("retry_backoff", lambda td: _t_retry_backoff())
    _cek("router", lambda td: _t_router())
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
