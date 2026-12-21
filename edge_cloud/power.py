"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.10: Thermal & Battery-Aware Compute Throttling.

- Pembacaan /sys/class/power_supply (status/kapasitas baterai) dan
  /sys/class/thermal/thermal_zone* (suhu); bila sysfs tidak ada -> simulasi
  (nilai dapat diinjeksi untuk pengujian).
- Kebijakan: baterai -> batasi ukuran model lokal & paralelisme; suhu tinggi ->
  buang pekerjaan latar; semua keputusan eksplisit dan dapat diaudit.
- ThermalGovernor: mesin status NORMAL -> WARM -> HOT -> CRITICAL dengan
  histeresis agar status tidak berkedip di ambang batas.
Murni Python.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["PowerState", "PowerPolicy", "ThermalGovernor", "baca_power", "SMOKE"]


@dataclass
class PowerState:
    """Snapshot sumber daya: baterai + suhu (semua opsional)."""
    on_battery: bool = False
    battery_pct: Optional[float] = None
    suhu_c: Optional[float] = None
    sumber: str = "simulasi"


def _baca_uevent(teks: str) -> Dict[str, str]:
    """Urai isi berkas uevent power_supply (KEY=value per baris)."""
    hasil: Dict[str, str] = {}
    for baris in teks.splitlines():
        if "=" in baris:
            kunci, _, nilai = baris.partition("=")
            hasil[kunci.strip()] = nilai.strip()
    return hasil


def baca_power(override: Optional[Dict[str, str]] = None) -> PowerState:
    """Baca status daya dari sysfs; fallback simulasi bila tidak tersedia.

    override: {"POWER_SUPPLY_STATUS": "Discharging", "POWER_SUPPLY_CAPACITY": "57",
               "temp_c": "61"} untuk pengujian/injeksi.
    """
    if override is not None:
        return _baca_dari_dict(override)
    # --- baterai ---
    on_battery, kapasitas, sumber = False, None, "simulasi"
    basis = "/sys/class/power_supply"
    try:
        for nama in sorted(os.listdir(basis)):
            path_uevent = os.path.join(basis, nama, "uevent")
            if not os.path.exists(path_uevent):
                continue
            with open(path_uevent, encoding="ascii") as f:
                data = _baca_uevent(f.read())
            status = data.get("POWER_SUPPLY_STATUS", "")
            if data.get("POWER_SUPPLY_TYPE") in ("Battery",) or \
                    "POWER_SUPPLY_CAPACITY" in data:
                if status == "Discharging":
                    on_battery = True
                try:
                    kapasitas = float(data["POWER_SUPPLY_CAPACITY"])
                except (KeyError, ValueError):
                    pass
                sumber = nama
                break
    except OSError:
        pass
    # --- suhu (thermal_zone) ---
    suhu = None
    dasar_termal = "/sys/class/thermal"
    try:
        for nama in sorted(os.listdir(dasar_termal)):
            if not nama.startswith("thermal_zone"):
                continue
            path = os.path.join(dasar_termal, nama, "temp")
            if os.path.exists(path):
                with open(path, encoding="ascii") as f:
                    suhu = int(f.read().strip()) / 1000.0  # milidegree -> C
                break
    except (OSError, ValueError):
        pass
    if suhu is None and kapasitas is None and not on_battery:
        # tidak ada sysfs -> simulasi stabil (AC, suhu aman)
        return PowerState(on_battery=False, battery_pct=None, suhu_c=None,
                          sumber="simulasi")
    return PowerState(on_battery=on_battery, battery_pct=kapasitas,
                      suhu_c=suhu, sumber=sumber)


def _baca_dari_dict(override: Dict[str, str]) -> PowerState:
    """Bentuk PowerState dari dict injeksi (untuk pengujian)."""
    status = override.get("POWER_SUPPLY_STATUS", "")
    kap = override.get("POWER_SUPPLY_CAPACITY")
    try:
        kap_f = float(kap) if kap is not None else None
    except ValueError:
        kap_f = None
    try:
        suhu = float(override["temp_c"]) if "temp_c" in override else None
    except ValueError:
        suhu = None
    return PowerState(on_battery=status == "Discharging",
                      battery_pct=kap_f, suhu_c=suhu, sumber="override")


class PowerPolicy:
    """Kebijakan pembatasan komputasi berdasarkan daya & suhu."""

    def __init__(self, model_maks_ac_gb: float = 8.0,
                 model_maks_baterai_gb: float = 3.0,
                 paralel_maks_ac: int = 4, paralel_maks_baterai: int = 2,
                 batas_baterai_pct: float = 20.0) -> None:
        self.model_maks_ac_gb = model_maks_ac_gb
        self.model_maks_baterai_gb = model_maks_baterai_gb
        self.paralel_maks_ac = paralel_maks_ac
        self.paralel_maks_baterai = paralel_maks_baterai
        self.batas_baterai_pct = batas_baterai_pct

    def putuskan(self, st: PowerState, governor_status: str = "NORMAL"
                 ) -> Dict[str, Any]:
        """Keputusan throttling: ukuran model maks, paralelisme, buang latar."""
        putusan: Dict[str, Any] = {
            "on_battery": st.on_battery,
            "governor": governor_status,
            "alasan": [],
        }
        # --- aturan baterai ---
        if st.on_battery:
            putusan["model_maks_gb"] = self.model_maks_baterai_gb
            putusan["paralel_maks"] = self.paralel_maks_baterai
            putusan["alasan"].append("baterai: kecilkan model & paralelisme")
            if st.battery_pct is not None and st.battery_pct < self.batas_baterai_pct:
                putusan["model_maks_gb"] = min(putusan["model_maks_gb"], 1.5)
                putusan["paralel_maks"] = 1
                putusan["alasan"].append(
                    f"baterai kritis {st.battery_pct:.0f}%: model mini saja")
        else:
            putusan["model_maks_gb"] = self.model_maks_ac_gb
            putusan["paralel_maks"] = self.paralel_maks_ac
        # --- aturan termal (dari governor) ---
        if governor_status == "WARM":
            putusan["paralel_maks"] = max(1, putusan["paralel_maks"] - 1)
            putusan["alasan"].append("WARM: kurangi satu paralelisme")
        elif governor_status == "HOT":
            putusan["buang_pekerjaan_latar"] = True
            putusan["paralel_maks"] = 1
            putusan["alasan"].append("HOT: buang pekerjaan latar")
        elif governor_status == "CRITICAL":
            putusan["buang_pekerjaan_latar"] = True
            putusan["tahan_inferensi_lokal"] = True
            putusan["paralel_maks"] = 0
            putusan["model_maks_gb"] = 0.0
            putusan["alasan"].append("CRITICAL: tahan semua inferensi lokal")
        else:
            putusan["buang_pekerjaan_latar"] = False
            putusan["tahan_inferensi_lokal"] = False
        putusan["suhu_c"] = st.suhu_c
        putusan["baterai_pct"] = st.battery_pct
        return putusan


class ThermalGovernor:
    """Mesin status termal dengan histeresis (anti-kedip di ambang)."""

    class Status(Enum):
        NORMAL = "NORMAL"
        WARM = "WARM"
        HOT = "HOT"
        CRITICAL = "CRITICAL"

    # ambang naik (°C) dan margin histeresis turun
    AMANG_NAIK = {"WARM": 60.0, "HOT": 72.0, "CRITICAL": 85.0}
    HISTERESIS = 4.0

    def __init__(self) -> None:
        self.status = self.Status.NORMAL
        self.riwayat: List[Tuple[float, str]] = []

    def perbarui(self, suhu_c: Optional[float]) -> "ThermalGovernor.Status":
        """Perbarui status berdasarkan suhu; None -> tetap (tidak ada sensor)."""
        if suhu_c is None:
            return self.status
        if self.status == self.Status.NORMAL:
            if suhu_c >= self.AMANG_NAIK["CRITICAL"]:
                self.status = self.Status.CRITICAL
            elif suhu_c >= self.AMANG_NAIK["HOT"]:
                self.status = self.Status.HOT
            elif suhu_c >= self.AMANG_NAIK["WARM"]:
                self.status = self.Status.WARM
        else:  # sudah di atas normal: naik cepat, turun satu tingkat + histeresis
            urutan = [self.Status.NORMAL, self.Status.WARM,
                      self.Status.HOT, self.Status.CRITICAL]
            idx = urutan.index(self.status)
            if suhu_c >= self.AMANG_NAIK["CRITICAL"]:
                kandidat = self.Status.CRITICAL
            elif suhu_c >= self.AMANG_NAIK["HOT"]:
                kandidat = self.Status.HOT
            elif suhu_c >= self.AMANG_NAIK["WARM"]:
                kandidat = self.Status.WARM
            else:
                kandidat = self.Status.NORMAL
            if urutan.index(kandidat) >= idx:
                self.status = kandidat  # tetap / naik
            else:
                # turun SATU tingkat bila suhu turun melewati histeresis
                ambang = self.AMANG_NAIK[urutan[idx].value]
                if suhu_c < ambang - self.HISTERESIS:
                    self.status = urutan[idx - 1]
        self.riwayat.append((round(time.time(), 3), self.status.value))
        return self.status

    def aksi(self) -> str:
        """Aksi yang disarankan untuk status sekarang."""
        return {
            self.Status.NORMAL: "komputasi penuh",
            self.Status.WARM: "kurangi paralelisme",
            self.Status.HOT: "buang pekerjaan latar",
            self.Status.CRITICAL: "tahan inferensi lokal",
        }[self.status]


# ---------------------------------------------------------------------------
# SMOKE — semua jalur diuji dengan injeksi (sysfs nyata bila ada)
# ---------------------------------------------------------------------------

def _t_uevent() -> str:
    teks = ("POWER_SUPPLY_NAME=BAT0\nPOWER_SUPPLY_TYPE=Battery\n"
            "POWER_SUPPLY_STATUS=Discharging\nPOWER_SUPPLY_CAPACITY=57\n")
    d = _baca_uevent(teks)
    assert d["POWER_SUPPLY_STATUS"] == "Discharging"
    assert d["POWER_SUPPLY_CAPACITY"] == "57"
    st = _baca_dari_dict({"POWER_SUPPLY_STATUS": "Discharging",
                          "POWER_SUPPLY_CAPACITY": "57", "temp_c": "61.5"})
    assert st.on_battery and st.battery_pct == 57.0 and st.suhu_c == 61.5
    return "parser uevent + injeksi override bekerja"


def _t_kebijakan() -> str:
    pol = PowerPolicy()
    ac = pol.putuskan(PowerState(False, 100.0, 45.0), "NORMAL")
    assert ac["model_maks_gb"] == 8.0 and ac["paralel_maks"] == 4
    assert not ac["buang_pekerjaan_latar"]
    bat = pol.putuskan(PowerState(True, 55.0, 45.0), "NORMAL")
    assert bat["model_maks_gb"] == 3.0 and bat["paralel_maks"] == 2, bat
    kritis = pol.putuskan(PowerState(True, 15.0, 45.0), "NORMAL")
    assert kritis["model_maks_gb"] == 1.5 and kritis["paralel_maks"] == 1
    assert any("kritis" in a for a in kritis["alasan"])
    panas = pol.putuskan(PowerState(False, 100.0, 75.0), "HOT")
    assert panas["buang_pekerjaan_latar"] and panas["paralel_maks"] == 1
    mati = pol.putuskan(PowerState(False, 100.0, 90.0), "CRITICAL")
    assert mati["tahan_inferensi_lokal"] and mati["paralel_maks"] == 0
    return ("AC=8GB/4par, baterai=3GB/2par, kritis=1.5GB/1par, "
            "HOT buang latar, CRITICAL tahan semua")


def _t_governor() -> str:
    g = ThermalGovernor()
    assert g.perbarui(50.0) == ThermalGovernor.Status.NORMAL
    assert g.perbarui(61.0) == ThermalGovernor.Status.WARM
    # histeresis: 57 (di bawah 60 tapi < margin 4) tetap WARM
    assert g.perbarui(57.0) == ThermalGovernor.Status.WARM, "histeresis menahan"
    assert g.perbarui(55.9) == ThermalGovernor.Status.NORMAL, "turun setelah margin"
    assert g.perbarui(73.0) == ThermalGovernor.Status.HOT
    assert g.perbarui(86.0) == ThermalGovernor.Status.CRITICAL
    assert g.perbarui(80.0) == ThermalGovernor.Status.HOT, "turun CRITICAL->HOT"
    assert g.perbarui(None) == ThermalGovernor.Status.HOT, "sensor hilang: tetap"
    assert g.aksi() == "buang pekerjaan latar"
    assert len(g.riwayat) >= 7
    return "naik NORMAL->WARM->HOT->CRITICAL + histeresis 4 C anti-kedip"


def _t_sysfs_atau_simulasi() -> str:
    st = baca_power()  # mesin nyata: sysfs atau simulasi
    assert isinstance(st, PowerState)
    assert st.sumber, "sumber wajib terisi (sysfs/simulasi)"
    pol = PowerPolicy()
    putusan = pol.putuskan(st, "NORMAL")
    assert "model_maks_gb" in putusan and "paralel_maks" in putusan
    return f"deteksi nyata: sumber={st.sumber}, baterai={st.battery_pct}, " \
           f"suhu={st.suhu_c}"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (injeksi + sysfs bila tersedia)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("uevent", _t_uevent)
    _cek("kebijakan", _t_kebijakan)
    _cek("governor", _t_governor)
    _cek("sysfs_atau_simulasi", _t_sysfs_atau_simulasi)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
