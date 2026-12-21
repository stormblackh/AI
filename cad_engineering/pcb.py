"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.4: PCB Schematic & Netlist Synthesis.

Sintesis skematik & netlist PCB dari tabel pin (headless, teks murni):
- pustaka komponen (R/C/L/D/Q/U/SW) dengan footprint + daftar pin
- pembangun graf netlist dari penetapan pin (deteksi konflik pin)
- writer KiCad .net (S-expression) + .kicad_sch-lite
- ERC: pin menggantung, jaring power tershort, kapasitor decoupling hilang
- generator sumber python SKiDL.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from . import gate_open, require_cad

# Jaring bertenaga (untuk ERC & klasifikasi DRC di verification.py)
POWER_NETS: Set[str] = {"VCC", "+5V", "+3V3", "3V3", "+12V", "GND", "VDD", "VSS", "VBAT"}

# Pustaka komponen bawaan: daftar pin + footprint standar.
COMPONENT_LIB: Dict[str, Dict[str, object]] = {
    "R":  {"pins": ["1", "2"], "footprint": "R_0603", "passive": True},
    "C":  {"pins": ["1", "2"], "footprint": "C_0603", "passive": True},
    "L":  {"pins": ["1", "2"], "footprint": "L_0805", "passive": True},
    "D":  {"pins": ["A", "K"], "footprint": "SOD-123", "passive": True},
    "Q":  {"pins": ["B", "C", "E"], "footprint": "SOT-23", "passive": False},
    "U":  {"pins": ["VCC", "GND", "IN", "OUT"], "footprint": "SOIC-8", "passive": False},
    "SW": {"pins": ["1", "2"], "footprint": "SW_SPDT", "passive": True},
}


def _parse_r(nilai: str) -> Optional[float]:
    """Parse nilai resistor ('10k', '4R7', '0.5') → ohm; None bila gagal."""
    t = nilai.strip().lower().replace("r", ".")
    m = re.fullmatch(r"([0-9.]+)(k|m|g)?", t)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    suf = m.group(2)
    if suf == "k":
        v *= 1e3
    elif suf == "m":
        v *= 1e6
    elif suf == "g":
        v *= 1e9
    return v


class Netlist:
    """Netlist: komponen + jaring (node = (refdes, pin))."""

    def __init__(self, judul: str = "netlist") -> None:
        self.judul = judul
        self.components: Dict[str, Dict[str, str]] = {}
        self.nets: Dict[str, List[Tuple[str, str]]] = {}
        self._pin_owner: Dict[Tuple[str, str], str] = {}

    @require_cad
    def add(self, refdes: str, simbol: str, nilai: str = "",
            footprint: Optional[str] = None) -> "Netlist":
        """Tambah komponen dari pustaka (ValueError bila simbol/refdes tak valid)."""
        if simbol not in COMPONENT_LIB:
            raise ValueError(f"simbol {simbol!r} tidak ada di pustaka")
        if refdes in self.components:
            raise ValueError(f"refdes duplikat: {refdes}")
        fp = footprint or str(COMPONENT_LIB[simbol]["footprint"])
        self.components[refdes] = {"symbol": simbol, "value": nilai, "footprint": fp}
        return self

    @require_cad
    def connect(self, net: str, refdes: str, pin: str) -> "Netlist":
        """Hubungkan pin komponen ke jaring (deteksi konflik pin terpakai)."""
        if refdes not in self.components:
            raise ValueError(f"komponen {refdes!r} belum ditambahkan")
        simbol = self.components[refdes]["symbol"]
        pin_valid: List[str] = list(COMPONENT_LIB[simbol]["pins"])  # type: ignore[arg-type]
        if pin not in pin_valid:
            raise ValueError(f"pin {pin!r} tidak ada pada {simbol} ({refdes})")
        if (refdes, pin) in self._pin_owner:
            raise ValueError(f"pin {refdes}.{pin} sudah terpakai di "
                             f"{self._pin_owner[(refdes, pin)]!r}")
        self._pin_owner[(refdes, pin)] = net
        self.nets.setdefault(net, []).append((refdes, pin))
        return self

    def pins_of(self, refdes: str) -> List[Tuple[str, Optional[str]]]:
        """Daftar (pin, net) sebuah komponen; net None = menggantung."""
        simbol = self.components[refdes]["symbol"]
        return [(p, self._pin_owner.get((refdes, p)))
                for p in COMPONENT_LIB[simbol]["pins"]]  # type: ignore[index]

    def graph(self) -> Dict[str, List[Tuple[str, str]]]:
        """Graf netlist: nama jaring → daftar node."""
        return {n: list(nodes) for n, nodes in self.nets.items()}


@require_cad
def from_pin_table(baris: Sequence[Tuple[str, str, str, Sequence[Tuple[str, str]]]],
                   judul: str = "netlist") -> Netlist:
    """Buat Netlist dari tabel pin: (refdes, simbol, nilai, [(net, pin), ...])."""
    nl = Netlist(judul)
    for refdes, simbol, nilai, koneksi in baris:
        nl.add(refdes, simbol, nilai)
    for refdes, simbol, nilai, koneksi in baris:
        for net, pin in koneksi:
            nl.connect(net, refdes, pin)
    return nl


@require_cad
def erc(nl: Netlist) -> List[Dict[str, str]]:
    """Electrical Rules Check: floating pin, short power, decoupling hilang."""
    temuan: List[Dict[str, str]] = []
    # 1) pin menggantung
    for refdes in sorted(nl.components):
        for pin, net in nl.pins_of(refdes):
            if net is None:
                temuan.append({"code": "FLOATING_PIN", "severity": "error",
                               "refdes": refdes, "pin": pin, "net": "-",
                               "pesan": f"pin {refdes}.{pin} tidak terhubung"})
    # 2) jaring power tershort / terikat langsung lewat R/L/D
    #    (C antar jaring power = decoupling standar → tidak ditandai)
    for refdes, comp in sorted(nl.components.items()):
        simbol = comp["symbol"]
        if simbol not in ("R", "L", "D"):
            continue
        pin1, pin2 = (p for p, _ in nl.pins_of(refdes)[:2]) if len(nl.pins_of(refdes)) >= 2 else (None, None)  # noqa: E501
        nets = [n for _, n in nl.pins_of(refdes)]
        if len(nets) >= 2 and nets[0] and nets[1] and nets[0] != nets[1] \
                and nets[0] in POWER_NETS and nets[1] in POWER_NETS:
            r_ohm = _parse_r(comp["value"]) if simbol == "R" else None
            if simbol == "R" and r_ohm is not None and r_ohm < 1.0:
                temuan.append({"code": "SHORTED_POWER", "severity": "error",
                               "refdes": refdes, "pin": f"{pin1}-{pin2}", "net": f"{nets[0]}/{nets[1]}",  # type: ignore[arg-type]
                               "pesan": f"{refdes} ({comp['value']}) mengshort {nets[0]}-{nets[1]}"})
            else:
                temuan.append({"code": "POWER_TIE", "severity": "warning",
                               "refdes": refdes, "pin": f"{pin1}-{pin2}", "net": f"{nets[0]}/{nets[1]}",
                               "pesan": f"{refdes} {simbol} menghubungkan dua jaring power"})
    # 3) kapasitor decoupling hilang pada U dengan pin power
    for refdes, comp in sorted(nl.components.items()):
        if comp["symbol"] != "U":
            continue
        nets = dict((pin, net) for pin, net in nl.pins_of(refdes))
        vcc = nets.get("VCC")
        gnd = nets.get("GND")
        if not vcc or not gnd or vcc == gnd:
            continue
        ada = False
        for r, c in nl.components.items():
            if c["symbol"] != "C":
                continue
            nets_c = [n for _, n in nl.pins_of(r)]
            if len(nets_c) >= 2 and nets_c[0] and nets_c[1] \
                    and {nets_c[0], nets_c[1]} == {vcc, gnd}:
                ada = True
                break
        if not ada:
            temuan.append({"code": "MISSING_DECOUPLING", "severity": "warning",
                           "refdes": refdes, "pin": "VCC/GND", "net": f"{vcc}/{gnd}",
                           "pesan": f"tidak ada C decoupling di {vcc}-{gnd} untuk {refdes}"})
    # 4) jaring kurang dari 2 node
    for net, nodes in sorted(nl.nets.items()):
        if len(nodes) < 2:
            temuan.append({"code": "UNCONNECTED_NET", "severity": "warning",
                           "refdes": "-", "pin": "-", "net": net,
                           "pesan": f"jaring {net} hanya {len(nodes)} node"})
    return temuan


@require_cad
def to_kicad_net(nl: Netlist) -> str:
    """Writer KiCad .net (S-expression gaya export E)."""
    baris = [f'(export (version "E")', f'  (comment "{nl.judul}")', "  (components"]
    for refdes, c in sorted(nl.components.items()):
        baris.append(f'    (comp (ref "{refdes}") (value "{c["value"]}") '
                      f'(footprint "{c["footprint"]}")')
        baris.append('      (sheetpath (names "/") (tstamps "/")))')
    baris.append("  )")
    baris.append("  (nets")
    for i, (net, nodes) in enumerate(sorted(nl.nets.items()), start=1):
        baris.append(f'    (net (code "{i}") (name "{net}")')
        for refdes, pin in nodes:
            baris.append(f'      (node (ref "{refdes}") (pin "{pin}") (pinfunction "passive"))')
        baris.append("    )")
    baris.append("  )")
    baris.append(")")
    return "\n".join(baris) + "\n"


@require_cad
def to_kicad_sch_lite(nl: Netlist) -> str:
    """Writer .kicad_sch-lite (header + simbol + jaring, cukup untuk diff/arsip)."""
    baris = ["(kicad_sch (version 20230121) (generator cad_engineering)",
             f'  (title "{nl.judul}")']
    y = 50
    for refdes, c in sorted(nl.components.items()):
        baris.append(f'  (symbol (lib_id "Device:{c["symbol"]}") (at 50 {y} 0)')
        baris.append(f'    (property "Reference" "{refdes}" (at 55 {y} 0))')
        baris.append(f'    (property "Value" "{c["value"]}" (at 55 {y + 6} 0))')
        baris.append(f'    (property "Footprint" "{c["footprint"]}" (at 55 {y + 12} 0))')
        baris.append("  )")
        y += 30
    for net, nodes in sorted(nl.nets.items()):
        baris.append(f'  (net "{net}"')
        for refdes, pin in nodes:
            baris.append(f'    (node (ref "{refdes}") (pin "{pin}"))')
        baris.append("  )")
    baris.append(")")
    return "\n".join(baris) + "\n"


@require_cad
def to_skidl(nl: Netlist) -> str:
    """Generator sumber python SKiDL yang setara dengan netlist."""
    baris = ["from skidl import *", f"# SKiDL — dihasilkan cad_engineering.pcb ({nl.judul})"]
    for refdes, c in sorted(nl.components.items()):
        baris.append(f'{refdes.lower()} = Part("Device", "{c["symbol"]}", ref="{refdes}", '
                      f'value="{c["value"]}", footprint="{c["footprint"]}")')
    variabel: Dict[str, str] = {}
    for net, nodes in sorted(nl.nets.items()):
        var = "net_" + re.sub(r"[^0-9a-z_]", "_", net.lower())
        variabel[net] = var
        baris.append(f'{var} = Net("{net}")')
    for net, nodes in sorted(nl.nets.items()):
        var = variabel[net]
        for refdes, pin in nodes:
            baris.append(f'{var} += {refdes.lower()}["{pin}"]')
    baris.append("generate_netlist()")
    return "\n".join(baris) + "\n"


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        # netlist "baik": pembagi tegangan + decoupling + tanpa pin menggantung
        baik = Netlist("pembagi")
        baik.add("R1", "R", "10k").add("R2", "R", "10k").add("C1", "C", "100n")
        baik.add("U1", "U", "LM358")
        baik.connect("VCC", "R1", "1").connect("N1", "R1", "2")
        baik.connect("N1", "R2", "1").connect("GND", "R2", "2")
        baik.connect("VCC", "C1", "1").connect("GND", "C1", "2")
        baik.connect("VCC", "U1", "VCC").connect("GND", "U1", "GND")
        baik.connect("N1", "U1", "IN").connect("OUT", "U1", "OUT")
        t = erc(baik)
        bersih = [x for x in t if x["severity"] == "error"]
        ok = not bersih and not [x for x in t if x["code"] == "MISSING_DECOUPLING"]
        hasil.append(("pcb.erc_bersih", ok, f"{len(t)} temuan, error=0"))

        # netlist "buruk": pin OUT menggantung, tanpa C, R 0.5R VCC-GND
        buruk = Netlist("buruk")
        buruk.add("R1", "R", "10k").add("R9", "R", "0.5").add("U1", "U", "LM358")
        buruk.connect("VCC", "R1", "1").connect("N1", "R1", "2")
        buruk.connect("VCC", "R9", "1").connect("GND", "R9", "2")
        buruk.connect("VCC", "U1", "VCC").connect("GND", "U1", "GND")
        buruk.connect("N1", "U1", "IN")  # OUT sengaja dibiarkan
        t2 = erc(buruk)
        kode = {x["code"] for x in t2}
        ok = ({"FLOATING_PIN", "SHORTED_POWER", "MISSING_DECOUPLING"} <= kode)
        hasil.append(("pcb.erc_buruk", ok, f"kode={sorted(kode)}"))

        # tabel pin → netlist + graph
        nl2 = from_pin_table([
            ("R1", "R", "4k7", [("VCC", "1"), ("N1", "2")]),
            ("Q1", "Q", "2N3904", [("N1", "B"), ("OUT", "C"), ("GND", "E")]),
        ])
        g = nl2.graph()
        ok = set(g) == {"VCC", "N1", "OUT", "GND"} and len(g["N1"]) == 2
        hasil.append(("pcb.pin_table", ok, f"jaring={sorted(g)}"))

        try:
            nl2.connect("X", "Q1", "ZZZ")
            ok = False
        except ValueError:
            ok = True
        try:
            nl2.connect("Y", "R1", "1")
            ok = ok and False
        except ValueError:
            pass
        hasil.append(("pcb.validasi_pin", ok, "pin tak dikenal & pin dobel → ValueError"))

        net_txt = to_kicad_net(baik)
        ok = ('(comp (ref "R1")' in net_txt and '(net (code "1")' in net_txt
              and '(node (ref "U1") (pin "VCC")' in net_txt and net_txt.endswith(")\n"))
        hasil.append(("pcb.kicad_net", ok, f"panjang={len(net_txt)} B"))

        sch = to_kicad_sch_lite(baik)
        skdl = to_skidl(baik)
        ok = ("(kicad_sch" in sch and '(lib_id "Device:R")' in sch
              and "from skidl import *" in skdl and 'Net("VCC")' in skdl
              and 'u1["VCC"]' in skdl)
        hasil.append(("pcb.sch_skidl", ok, "kicad_sch-lite + SKiDL berisi entitas"))
    return hasil
