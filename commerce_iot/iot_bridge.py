"""
Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API Integration & Physical IoT Bridge),
Teknik 15.4: MQTT & Home Assistant Hardware Bridge, dan
Teknik 15.5: Serial/USB/GPIO Embedded Interface.

- Kodek MQTT 3.1.1 murni Python: bangun/urai paket CONNECT, CONNACK, PUBLISH,
  PUBACK, SUBSCRIBE, SUBACK, PINGREQ/PINGRESP (QoS 0/1, keepalive).
- MQTTMiniClient: klien di atas socket dengan timeout; registri topik (+/#).
- Home Assistant: payload konfigurasi discovery + topik state/command.
- Antarmuka embedded: pyserial lazy (wrapper), protokol framing murni —
  baris NMEA-ish (checksum XOR) dan bingkai biner COBS + CRC16-CCITT,
  parser pembacaan sensor gaya ESP32/Arduino.
Tidak ada koneksi jaringan saat import.
"""
from __future__ import annotations

import socket
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

# ============================ kodek MQTT 3.1.1 ==============================

CT_CONNECT, CT_CONNACK = 1, 2
CT_PUBLISH, CT_PUBACK, CT_SUBSCRIBE, CT_SUBACK = 3, 4, 8, 9
CT_PINGREQ, CT_PINGRESP = 12, 13
_NAMA_TIPE = {1: "CONNECT", 2: "CONNACK", 3: "PUBLISH", 4: "PUBACK", 8: "SUBSCRIBE",
              9: "SUBACK", 12: "PINGREQ", 13: "PINGRESP"}


def encode_remaining_length(n: int) -> bytes:
    """Enkode panjang sisa paket MQTT (basis 128, kontinuasi bit 7)."""
    out = bytearray()
    while True:
        d = n % 128
        n //= 128
        if n > 0:
            d |= 0x80
        out.append(d)
        if n == 0:
            return bytes(out)


def decode_remaining_length(data: bytes, offset: int = 0) -> Tuple[int, int]:
    """Dekode panjang sisa; return (panjang, offset_akhir)."""
    pengali, nilai = 1, 0
    for _ in range(4):
        b = data[offset]
        offset += 1
        nilai += (b & 0x7F) * pengali
        if not b & 0x80:
            return nilai, offset
        pengali *= 128
    raise ValueError("remaining length melebihi 4 byte")


def _str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack(">H", len(raw)) + raw


def build_connect(client_id: str, keepalive: int = 60, clean: bool = True) -> bytes:
    """Paket CONNECT: nama protokol 'MQTT', level 4, clean-session."""
    flags = 0x02 if clean else 0x00
    vh = _str("MQTT") + bytes([4, flags]) + struct.pack(">H", keepalive)
    payload = _str(client_id)
    body = vh + payload
    return bytes([0x10]) + encode_remaining_length(len(body)) + body


def build_publish(topic: str, payload: bytes, qos: int = 0, pid: int = 1,
                  retain: bool = False) -> bytes:
    """Paket PUBLISH (QoS 0/1)."""
    if qos not in (0, 1):
        raise ValueError("MQTTMiniClient hanya QoS 0/1")
    body = _str(topic)
    if qos == 1:
        body += struct.pack(">H", pid)
    body += payload
    header = 0x30 | (qos << 1) | (0x01 if retain else 0)
    return bytes([header]) + encode_remaining_length(len(body)) + body


def build_subscribe(pid: int, filters: List[Tuple[str, int]]) -> bytes:
    """Paket SUBSCRIBE: daftar (topik, qos)."""
    body = struct.pack(">H", pid)
    for topik, qos in filters:
        body += _str(topik) + bytes([qos])
    return bytes([0x82]) + encode_remaining_length(len(body)) + body


def build_puback(pid: int) -> bytes:
    return bytes([0x40, 0x02]) + struct.pack(">H", pid)


def build_pingreq() -> bytes:
    return bytes([0xC0, 0x00])


def parse_packet(data: bytes) -> Dict[str, Any]:
    """Urai satu paket MQTT -> {type, flags, ...field spesifik}."""
    if not data:
        raise ValueError("paket kosong")
    tipe = data[0] >> 4
    flags = data[0] & 0x0F
    panjang, ofs = decode_remaining_length(data, 1)
    hasil: Dict[str, Any] = {"type": tipe, "nama": _NAMA_TIPE.get(tipe, "?"), "flags": flags}
    if tipe == CT_CONNACK:
        hasil.update(session_present=data[ofs], return_code=data[ofs + 1],
                     accepted=data[ofs + 1] == 0)
    elif tipe == CT_PUBLISH:
        qos = (flags >> 1) & 0x03
        tlen = struct.unpack(">H", data[ofs:ofs + 2])[0]
        ofs2 = ofs + 2
        hasil["topic"] = data[ofs2:ofs2 + tlen].decode("utf-8", "replace")
        ofs2 += tlen
        if qos >= 1:
            hasil["pid"] = struct.unpack(">H", data[ofs2:ofs2 + 2])[0]
            ofs2 += 2
        hasil["qos"] = qos
        hasil["payload"] = data[ofs2:ofs + panjang]  # sisa body paket
    elif tipe == CT_PUBACK:
        hasil["pid"] = struct.unpack(">H", data[ofs:ofs + 2])[0]
    elif tipe == CT_SUBSCRIBE:
        # pid + daftar (filter topik, qos)
        hasil["pid"] = struct.unpack(">H", data[ofs:ofs + 2])[0]
        ofs2, akhir = ofs + 2, ofs + panjang
        daftar: List[Any] = []
        while ofs2 < akhir:
            tlen = struct.unpack(">H", data[ofs2:ofs2 + 2])[0]
            ofs2 += 2
            topik = data[ofs2:ofs2 + tlen].decode("utf-8", "replace")
            ofs2 += tlen
            daftar.append((topik, data[ofs2]))
            ofs2 += 1
        hasil["filters"] = daftar
    elif tipe == CT_SUBACK:
        hasil["pid"] = struct.unpack(">H", data[ofs:ofs + 2])[0]
        hasil["return_codes"] = list(data[ofs + 2:ofs + panjang])
    elif tipe in (CT_PINGREQ, CT_PINGRESP):
        pass
    return hasil


def match_topic(filter_topik: str, topik: str) -> bool:
    """Cocokkan filter langganan MQTT (+ satu level, # sisa level)."""
    ft, tt = filter_topik.split("/"), topik.split("/")
    for i, bagian in enumerate(ft):
        if bagian == "#":
            return i == len(ft) - 1  # '#' harus level terakhir
        if i >= len(tt):
            return False
        if bagian != "+" and bagian != tt[i]:
            return False
    return len(ft) == len(tt)


class TopicRegistry:
    """Registri langganan topik dengan callback; publish lokal mendispatch."""

    def __init__(self) -> None:
        self._subs: List[Tuple[str, Callable[[str, bytes], None]]] = []

    def subscribe(self, filter_topik: str, cb: Callable[[str, bytes], None]) -> None:
        self._subs.append((filter_topik, cb))

    def dispatch(self, topik: str, payload: bytes) -> int:
        """Panggil semua callback yang filternya cocok; return jumlah terpanggil."""
        n = 0
        for filt, cb in self._subs:
            if match_topic(filt, topik):
                cb(topik, payload)
                n += 1
        return n


class MQTTMiniClient:
    """Klien MQTT minimal di atas socket (QoS 0/1, keepalive ping)."""

    def __init__(self, client_id: str, sock: Optional[socket.socket] = None,
                 keepalive: int = 60) -> None:
        self.client_id = client_id
        self.keepalive = keepalive
        self.sock = sock
        self.registry = TopicRegistry()
        self._pid = 0

    def _next_pid(self) -> int:
        self._pid = (self._pid % 65535) + 1
        return self._pid

    def _recv_exact(self, n: int) -> bytes:
        """Terima tepat n byte dari socket."""
        buf = b""
        while len(buf) < n:
            potong = self.sock.recv(n - len(buf))
            if not potong:
                raise OSError("koneksi ditutup peer")
            buf += potong
        return buf

    def connect(self, host: str = "127.0.0.1", port: int = 1883,
                timeout: float = 3.0) -> Dict[str, Any]:
        """Sambungkan + kirim CONNECT + baca CONNACK."""
        if self.sock is None:
            try:
                self.sock = socket.create_connection((host, port), timeout=timeout)
            except OSError as exc:
                return {"error": f"tidak bisa menyambung: {exc}",
                        "hint": "periksa broker MQTT (mis. mosquitto)"}
        self.sock.settimeout(timeout)
        self.sock.sendall(build_connect(self.client_id, self.keepalive))
        try:
            head = self._recv_exact(4)  # CONNACK: 0x20 0x02 rc1 rc2
        except (socket.timeout, OSError) as exc:
            return {"error": f"CONNACK tidak datang: {exc}", "hint": "broker menjawab?"}
        if head[0] >> 4 != CT_CONNACK:
            return {"error": "jawaban bukan CONNACK", "hint": "protokol broker?"}
        rc = head[3]
        return {"ok": rc == 0, "return_code": rc,
                "nama": _NAMA_TIPE[CT_CONNACK]}

    def publish(self, topic: str, payload: bytes, qos: int = 0,
                timeout: float = 3.0) -> Dict[str, Any]:
        """Kirim PUBLISH; QoS 1 menunggu PUBACK."""
        if self.sock is None:
            return {"error": "belum connect()", "hint": "panggil connect() dulu"}
        pid = self._next_pid() if qos == 1 else 0
        self.sock.sendall(build_publish(topic, payload, qos, pid or 1))
        if qos == 1:
            try:
                ack = self._recv_exact(4)
                if ack[0] >> 4 != CT_PUBACK:
                    return {"error": "bukan PUBACK", "hint": "cek QoS broker"}
                return {"ok": True, "pid": struct.unpack(">H", ack[2:4])[0]}
            except (socket.timeout, OSError) as exc:
                return {"error": f"PUBACK timeout: {exc}", "hint": "ulangi publish"}
        return {"ok": True, "qos": 0}

    def subscribe(self, filters: List[Tuple[str, int]], timeout: float = 3.0
                  ) -> Dict[str, Any]:
        """Kirim SUBSCRIBE + baca SUBACK; daftarkan callback via registry."""
        if self.sock is None:
            return {"error": "belum connect()"}
        pid = self._next_pid()
        self.sock.sendall(build_subscribe(pid, filters))
        try:
            head = self._recv_exact(2)
            panjang, _ = decode_remaining_length(head, 1)
            body = self._recv_exact(panjang)  # body SUBACK lengkap
            hasil = parse_packet(head + body)
            return {"ok": hasil.get("pid") == pid,
                    "return_codes": hasil.get("return_codes", [])}
        except (socket.timeout, OSError) as exc:
            return {"error": f"SUBACK timeout: {exc}", "hint": "ulangi subscribe"}

    def ping(self) -> Dict[str, Any]:
        """PINGREQ untuk keepalive."""
        if self.sock is None:
            return {"error": "belum connect()"}
        self.sock.sendall(build_pingreq())
        try:
            resp = self.sock.recv(2)
            return {"ok": resp[:1] == b"\xd0"}
        except (socket.timeout, OSError) as exc:
            return {"error": f"ping gagal: {exc}"}


# -------------------------- Home Assistant discovery ------------------------

def ha_discovery_config(component: str, node_id: str, object_id: str, nama: str,
                        unit: str = "", device_class: str = "",
                        device_name: str = "") -> Dict[str, Any]:
    """Payload discovery Home Assistant (MQTT) + topik terkait."""
    state_topic = f"{node_id}/{object_id}/state"
    command_topic = f"{node_id}/{object_id}/cmd"
    cfg: Dict[str, Any] = {
        "name": nama,
        "unique_id": f"{node_id}_{object_id}",
        "state_topic": state_topic,
        "command_topic": command_topic,
        "value_template": "{{ value_json.v }}",
        "device": {"identifiers": [node_id],
                   "name": device_name or node_id,
                   "manufacturer": "kilo-swarm"},
    }
    if unit:
        cfg["unit_of_measurement"] = unit
    if device_class:
        cfg["device_class"] = device_class
    return {
        "config_topic": f"homeassistant/{component}/{node_id}/{object_id}/config",
        "state_topic": state_topic,
        "command_topic": command_topic,
        "payload": cfg,
    }


# ====================== Teknik 15.5: serial / framing =======================

def crc16_ccitt(data: bytes, nilai_awal: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021). Vektor: '123456789' -> 0x29B1."""
    crc = nilai_awal
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)
            crc &= 0xFFFF
    return crc


def cobs_encode(data: bytes) -> bytes:
    """COBS murni: hilangkan 0x00 dari blok (kode panjang tiap blok <=254)."""
    out = bytearray()
    idx, n = 0, len(data)
    while idx < n:
        nxt = data.find(b"\x00", idx, idx + 254)
        if nxt == -1:
            akhir = min(idx + 254, n)
            out.append(akhir - idx + 1)
            out += data[idx:akhir]
            idx = akhir
        else:
            out.append(nxt - idx + 1)
            out += data[idx:nxt]
            idx = nxt + 1
    return bytes(out)


def cobs_decode(block: bytes) -> bytes:
    """Dekode blok COBS (tanpa delimiter); sisipkan kembali 0x00 implisit."""
    out = bytearray()
    idx, n = 0, len(block)
    while idx < n:
        kode = block[idx]
        idx += 1
        if kode == 0:
            raise ValueError("kode COBS 0 ilegal")
        out += block[idx:idx + kode - 1]
        idx += kode - 1
        if idx < n:
            out.append(0)
    return bytes(out)


def frame_encode(payload: bytes) -> bytes:
    """Bingkai biner: 0x00 + COBS(payload + CRC16) + 0x00."""
    berCRC = payload + struct.pack(">H", crc16_ccitt(payload))
    return b"\x00" + cobs_encode(berCRC) + b"\x00"


def frame_parse(stream: bytes) -> List[bytes]:
    """Urai stream bingkai -> daftar payload (CRC diverifikasi)."""
    hasil: List[bytes] = []
    for seg in stream.split(b"\x00"):
        if not seg:
            continue
        blok = cobs_decode(seg)
        payload, crc = blok[:-2], struct.unpack(">H", blok[-2:])[0]
        if crc16_ccitt(payload) != crc:
            raise ValueError("CRC bingkai tidak cocok")
        hasil.append(payload)
    return hasil


def nmea_checksum(bagian: str) -> str:
    """Checksum XOR dua-hex untuk kalimat NMEA-ish (tanpa '$' dan '*')."""
    c = 0
    for ch in bagian:
        c ^= ord(ch)
    return f"{c:02X}"


def parse_nmea(kalimat: str) -> Dict[str, Any]:
    """Urai '$TALKER,f1,f2*CS' -> {type, fields, checksum_ok}."""
    kalimat = kalimat.strip()
    if not (kalimat.startswith("$") and "*" in kalimat):
        raise ValueError("bukan kalimat NMEA-ish")
    badan, cs = kalimat[1:].split("*", 1)
    bagian = badan.split(",")
    return {"type": bagian[0], "fields": bagian[1:],
            "checksum_ok": nmea_checksum(badan) == cs.upper()}


def parse_sensor_line(baris: str) -> Dict[str, float]:
    """Parser pembacaan sensor: 'T:23.4,H:55.0' atau NMEA '$ENV,T,23.4,H,55.0*CS'."""
    baris = baris.strip()
    if baris.startswith("$"):
        p = parse_nmea(baris)
        if not p["checksum_ok"]:
            raise ValueError("checksum NMEA salah")
        f = p["fields"]
        if len(f) % 2:
            raise ValueError("pasangan key/nilai NMEA ganjil")
        return {f[i]: float(f[i + 1]) for i in range(0, len(f), 2)}
    out: Dict[str, float] = {}
    for pasangan in baris.split(","):
        kunci, _, nilai = pasangan.partition(":")
        out[kunci.strip()] = float(nilai)
    return out


class SerialPort:
    """Wrapper pyserial (lazy import) + jalur simulasi murni untuk pengujian."""

    def __init__(self) -> None:
        self._ser: Any = None
        self._buffer_sim = bytearray()  # jalur simulasi

    def open(self, port: str, baud: int = 115200) -> Dict[str, Any]:
        try:
            import serial  # lazy
        except ImportError:
            return {"error": f"pyserial tidak tersedia untuk {port}@{baud}",
                    "hint": "pip install pyserial"}
        try:
            self._ser = serial.Serial(port, baud, timeout=1.0)
            return {"ok": True, "port": port, "baud": baud}
        except Exception as exc:
            return {"error": f"gagal buka {port}: {exc}", "hint": "periksa perangkat USB"}

    def write_frame(self, payload: bytes) -> int:
        """Kirim bingkai COBS+CRC (atau masuk buffer simulasi)."""
        bingkai = frame_encode(payload)
        if self._ser is not None:
            return self._ser.write(bingkai)
        self._buffer_sim += bingkai
        return len(bingkai)

    def read_frames(self) -> List[bytes]:
        """Baca bingkai dari buffer simulasi (perangkat nyata: read serial)."""
        if not self._buffer_sim:
            return []
        semua, self._buffer_sim = bytes(self._buffer_sim), bytearray()
        return frame_parse(semua)


# ---------------------------------------------------------------------------
# SMOKE — tanpa jaringan: kodek diuji via socketpair + broker mini palsu
# ---------------------------------------------------------------------------

def _t_kodek_mqtt() -> str:
    c = build_connect("kilo-1", keepalive=30)
    assert c[0] == 0x10 and b"MQTT" in c
    p = parse_packet(c)
    assert p["nama"] == "CONNECT", p
    pub = build_publish("rumah/suhu", b"23.5", qos=1, pid=42)
    p2 = parse_packet(pub)
    assert p2["topic"] == "rumah/suhu" and p2["pid"] == 42 and p2["qos"] == 1
    assert p2["payload"] == b"23.5", p2
    sub = build_subscribe(7, [("rumah/#", 0), ("kamar/+/lampu", 1)])
    p3 = parse_packet(sub)
    assert p3["nama"] == "SUBSCRIBE" and p3["pid"] == 7
    # panjang besar (multi-byte)
    besar = encode_remaining_length(321)
    assert decode_remaining_length(besar + b"\x00", 0) == (321, len(besar))
    return "CONNECT/PUBLISH/SUBSCRIBE/remaining-length build+urai konsisten"


def _t_topik() -> str:
    assert match_topic("rumah/#", "rumah/suhu/luar")
    assert not match_topic("rumah/#", "dapur/suhu")
    assert match_topic("kamar/+/lampu", "kamar/utama/lampu")
    assert not match_topic("kamar/+/lampu", "kamar/utama/lampu/ceiling")
    reg = TopicRegistry()
    terima: List[Tuple[str, bytes]] = []
    reg.subscribe("rumah/+", lambda t, p: terima.append((t, p)))
    reg.subscribe("#", lambda t, p: terima.append((t, p)))
    n = reg.dispatch("rumah/suhu", b"24")
    assert n == 2 and len(terima) == 2
    return "wildcard +/# dan dispatch registry bekerja"


def _t_klien_socketpair() -> str:
    a, b = socket.socketpair()
    terkirim: List[bytes] = []

    def broker_mini() -> None:
        """Broker palsu: balas CONNACK/PUBACK/SUBACK/PINGRESP secara dinamis."""
        try:
            data = b.recv(256); terkirim.append(data)  # CONNECT
            b.sendall(b"\x20\x02\x00\x00")  # CONNACK diterima
            data = b.recv(256); terkirim.append(data)  # PUBLISH qos1
            b.sendall(build_puback(parse_packet(data)["pid"]))
            data = b.recv(256); terkirim.append(data)  # SUBSCRIBE
            pid = parse_packet(data)["pid"]
            b.sendall(b"\x90\x03" + struct.pack(">H", pid) + b"\x00")  # SUBACK
            data = b.recv(256); terkirim.append(data)  # PINGREQ
            b.sendall(b"\xd0\x00")  # PINGRESP
        except (OSError, ValueError):
            pass

    th = threading.Thread(target=broker_mini, daemon=True)
    th.start()
    klien = MQTTMiniClient("kilo-tes", sock=a)
    con = klien.connect()
    assert con.get("ok"), con
    pub = klien.publish("rumah/suhu", b"23.5", qos=1)
    assert pub.get("ok") and pub.get("pid") == 1, pub
    sub = klien.subscribe([("rumah/#", 0)])
    assert sub.get("ok") and sub["return_codes"] == [0], sub
    assert klien.ping().get("ok")
    th.join(timeout=2)
    a.close()
    b.close()
    assert parse_packet(terkirim[0])["nama"] == "CONNECT"
    return "klien penuh via socketpair + broker mini palsu"


def _t_ha_discovery() -> str:
    d = ha_discovery_config("sensor", "esp32a", "suhu", "Suhu Ruang",
                            unit="°C", device_class="temperature")
    assert d["config_topic"] == "homeassistant/sensor/esp32a/suhu/config"
    assert d["payload"]["state_topic"].endswith("/state")
    assert d["payload"]["device"]["identifiers"] == ["esp32a"]
    return f"topik discovery: {d['config_topic']}"


def _t_framing() -> str:
    # CRC16 vektor uji standar
    assert crc16_ccitt(b"123456789") == 0x29B1
    asli = b"\x00hello\x00world\x00"
    bingkai = frame_encode(asli)
    assert b"\x00" not in cobs_encode(asli + struct.pack(">H", 0))
    hasil = frame_parse(bingkai + frame_encode(b"kedua"))
    assert hasil == [asli, b"kedua"], hasil
    rusak = bytearray(bingkai)
    rusak[3] ^= 0xFF  # korupsi satu byte
    try:
        frame_parse(bytes(rusak))
        raise AssertionError("CRC seharusnya menolak bingkai rusak")
    except ValueError:
        pass
    return "COBS+CRC16 roundtrip dgn byte 0x00, deteksi korupsi bekerja"


def _t_sensor() -> str:
    nilai = parse_sensor_line("T:23.4,H:55.0,P:1013")
    assert nilai == {"T": 23.4, "H": 55.0, "P": 1013.0}
    kal = f"$ENV,T,23.4,H,55.0*{nmea_checksum('ENV,T,23.4,H,55.0')}"
    assert parse_sensor_line(kal) == {"T": 23.4, "H": 55.0}
    try:
        parse_sensor_line("$ENV,T,1.0*FF")
        raise AssertionError("checksum salah harus ditolak")
    except ValueError:
        pass
    sp = SerialPort()
    buka = sp.open("/dev/ttyUSB0")  # pyserial biasanya absen di lingkungan uji
    if "error" in buka:
        assert "pyserial" in buka["hint"], buka
    sp.write_frame(b"S=1")
    assert sp.read_frames() == [b"S=1"], "jalur simulasi serial bekerja"
    return f"sensor+NMEA ok; serial: {'simulasi murni' if 'error' in buka else 'nyata'}"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (tanpa jaringan nyata — socketpair saja)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("kodek_mqtt", _t_kodek_mqtt)
    _cek("topik", _t_topik)
    _cek("klien_socketpair", _t_klien_socketpair)
    _cek("ha_discovery", _t_ha_discovery)
    _cek("framing", _t_framing)
    _cek("sensor", _t_sensor)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
