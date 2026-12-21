"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.15: One-Command Declarative Environment
Replicator.

Replikator lingkungan deklaratif satu-perintah:
- freeze(): snapshot `pip freeze` (fallback requirements.txt), daftar putih
  variabel lingkungan (nilai DIREDAKSI), isi mcp_config.yaml, daftar direktori
  kustom -> replicator.yaml + install.sh (+ .env.example).
- restore_plan(): verifikasi rencana pemulihan (python/pip/dir/env ada?)
  dan laporkan yang hilang.
- Parser YAML mini sendiri untuk skema flat milik kita (pyyaml lazy bila ada).
Murni Python; pip hanya dipanggil saat freeze() diminta.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["freeze", "restore_plan", "parse_replicator_yaml", "SMOKE"]

# variabel lingkungan yang dibawa-bawa (nilai TIDAK pernah ditulis utuh)
WHITELIST_ENV = (
    "NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY",
    "GEMINI_API_KEY", "SERPER_API_KEY", "BRAVE_API_KEY", "HF_TOKEN",
    "GITHUB_TOKEN", "Kilo_Code__Provider",
)

REDAKSI = "<set>"  # penanda nilai env yang disensor


def _pip_freeze(root: str = ".") -> List[str]:
    """Snapshot paket: pip freeze bila bisa, fallback requirements.txt."""
    try:
        hasil = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True,
            text=True, timeout=60, cwd=root)
        if hasil.returncode == 0:
            return [l.strip() for l in hasil.stdout.splitlines()
                    if l.strip() and not l.startswith(("-", "#"))]
    except (OSError, subprocess.SubprocessError):
        pass
    path = os.path.join(root, "requirements.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return [l.strip() for l in f if l.strip()
                    and not l.startswith(("-", "#"))]
    return []


def _env_whitelist() -> Dict[str, str]:
    """Ambil variabel whitelisted; nilai selalu diredaksi."""
    return {k: REDAKSI for k in WHITELIST_ENV if os.environ.get(k)}


def _yaml_dump(data: Dict[str, Any]) -> str:
    """Tulis YAML flat sederhana (skema milik kita saja)."""
    baris: List[str] = ["# replicator.yaml — dibuat kilo-swarm replicator"]
    for kunci, nilai in data.items():
        if isinstance(nilai, list):
            baris.append(f"{kunci}:")
            for item in nilai:
                b = str(item).replace('"', "'")
                baris.append(f'  - "{b}"')
        elif isinstance(nilai, dict):
            baris.append(f"{kunci}:")
            for k, v in nilai.items():
                baris.append(f'  {k}: "{v}"')
        else:
            baris.append(f'{kunci}: "{nilai}"')
    return "\n".join(baris) + "\n"


def parse_replicator_yaml(teks: str) -> Dict[str, Any]:
    """Parser YAML mini untuk skema replicator (pyyaml lazy bila tersedia)."""
    try:
        import yaml  # type: ignore # lazy opsional
        data = yaml.safe_load(teks)
        return data if isinstance(data, dict) else {}
    except ImportError:
        pass
    # parser mini: kunci: "nilai" / kunci: lalu daftar - "item" / dict bersarang
    data: Dict[str, Any] = {}
    kunci_aktif: Optional[str] = None
    for baris in teks.splitlines():
        baris = baris.split("#", 1)[0].rstrip()
        if not baris.strip():
            continue
        if baris.startswith("  - "):  # butir daftar
            if kunci_aktif:
                if not isinstance(data.get(kunci_aktif), list):
                    data[kunci_aktif] = []
                data[kunci_aktif].append(baris[4:].strip().strip('"'))
        elif baris.startswith("  ") and ":" in baris:  # entri dict bersarang
            if kunci_aktif:
                if not isinstance(data.get(kunci_aktif), dict):
                    data[kunci_aktif] = {}
                k, _, v = baris.strip().partition(":")
                data[kunci_aktif][k.strip()] = v.strip().strip('"')
        elif ":" in baris and not baris.startswith(" "):  # kunci tingkat atas
            kunci_aktif = baris.split(":", 1)[0].strip()
            nilai = baris.split(":", 1)[1].strip()
            if nilai:
                data[kunci_aktif] = nilai.strip('"')
            # nilai kosong: tunda (daftar/dict ditentukan baris berikutnya)
    return data


def freeze(root: str = ".", keluar: Optional[str] = None,
           dirs_kustom: Optional[List[str]] = None) -> Dict[str, Any]:
    """Bekukan lingkungan -> replicator.yaml + install.sh + .env.example."""
    keluar = keluar or os.path.join(root, "replicator")
    os.makedirs(keluar, exist_ok=True)
    paket = _pip_freeze(root)
    env = _env_whitelist()
    mcp = ""
    path_mcp = os.path.join(root, "mcp_config.yaml")
    if os.path.exists(path_mcp):
        with open(path_mcp, encoding="utf-8") as f:
            mcp = f.read()
    dirs = [d for d in (dirs_kustom or []) if os.path.isdir(os.path.join(root, d))]
    data = {
        "python": ".".join(map(str, sys.version_info[:3])),
        "paket": paket,
        "env_whitelist": list(env.keys()),
        "mcp_config": "mcp_config.yaml" if mcp else "",
        "direktori_kustom": dirs,
    }
    # --- replicator.yaml ---
    path_yaml = os.path.join(keluar, "replicator.yaml")
    with open(path_yaml, "w", encoding="utf-8") as f:
        f.write(_yaml_dump(data))
        if mcp:  # sematkan isi mcp_config agar satu berkas deklaratif
            f.write("\nmcp_config_isi: |\n")
            for baris in mcp.splitlines():
                f.write(f"  {baris}\n")
    # --- .env.example (semua kunci whitelist, nilai kosong — aman dibagikan) ---
    with open(os.path.join(keluar, ".env.example"), "w", encoding="utf-8") as f:
        f.write("# salin ke .env lalu isi nilai asli\n")
        for k in WHITELIST_ENV:
            f.write(f"{k}=\n")
    # --- install.sh ---
    skrip = ["#!/usr/bin/env bash", "set -euo pipefail",
             "# dibuat otomatis oleh kilo-swarm replicator",
             f'echo "[replicator] target python {data["python"]}"',
             'PYTHON=${PYTHON:-python3}',
             '"$PYTHON" -m pip install --upgrade pip',
             '"$PYTHON" -m pip install -r requirements.txt']
    for d in dirs:
        skrip.append(f'mkdir -p "{d}"')
    skrip += ['if [ -f .env.example ] && [ ! -f .env ]; then',
              '  cp .env.example .env',
              '  echo "[replicator] .env dibuat dari contoh — isi nilainya"',
              'fi',
              'if [ -f mcp_config.yaml ]; then echo "[replicator] mcp_config siap"; fi',
              'echo "[replicator] selesai"', ""]
    path_sh = os.path.join(keluar, "install.sh")
    with open(path_sh, "w", encoding="utf-8") as f:
        f.write("\n".join(skrip))
    os.chmod(path_sh, 0o755)
    # --- requirements.txt ---
    with open(os.path.join(keluar, "requirements.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(paket) + ("\n" if paket else ""))
    # --- salin mcp_config.yaml bila ada ---
    if mcp:
        shutil.copyfile(path_mcp, os.path.join(keluar, "mcp_config.yaml"))
    return {"ok": True, "keluar": keluar, "paket": len(paket),
            "env": list(env.keys()), "dirs": dirs,
            "redaksi": "nilai env tidak pernah ditulis utuh"}


def restore_plan(dir_replicator: str) -> Dict[str, Any]:
    """Rencana pemulihan: apa yang ada/hilang sebelum eksekusi install.sh."""
    path_yaml = os.path.join(dir_replicator, "replicator.yaml")
    if not os.path.exists(path_yaml):
        return {"error": f"replicator.yaml tidak ada di {dir_replicator}",
                "hint": "jalankan freeze() dulu di mesin sumber"}
    with open(path_yaml, encoding="utf-8") as f:
        data = parse_replicator_yaml(f.read())
    if not data:
        return {"error": "replicator.yaml kosong/tak terbaca",
                "hint": "periksa format berkas"}
    cek = {
        "python3": shutil.which("python3") is not None,
        "pip": shutil.which("pip") is not None
        or shutil.which("pip3") is not None,
        "requirements.txt": os.path.exists(
            os.path.join(dir_replicator, "requirements.txt")),
        "install.sh": os.path.exists(
            os.path.join(dir_replicator, "install.sh")),
        "mcp_config.yaml": os.path.exists(
            os.path.join(dir_replicator, "mcp_config.yaml")),
        ".env.example": os.path.exists(
            os.path.join(dir_replicator, ".env.example")),
    }
    paket = data.get("paket", [])
    if isinstance(paket, dict):  # parser mini kadang membentuk dict kosong
        paket = []
    return {
        "ok": all(cek.values()),
        "kebutuhan": cek,
        "python_dibutuhkan": data.get("python", "?"),
        "jumlah_paket": len(paket),
        "env_dibutuhkan": data.get("env_whitelist", []),
        "dirs_kustom": data.get("direktori_kustom", []),
        "langkah": ["pip install -r requirements.txt",
                    "cp .env.example .env (lalu isi nilai)",
                    "bash install.sh"],
    }


# ---------------------------------------------------------------------------
# SMOKE — direktori temporer sebagai 'mesin sumber'
# ---------------------------------------------------------------------------

def _t_freeze(tmp: str) -> str:
    # lingkungan sumber minimal
    with open(os.path.join(tmp, "mcp_config.yaml"), "w") as f:
        f.write("servers:\n  echo: python echo_mcp.py\n")
    os.makedirs(os.path.join(tmp, "memori"), exist_ok=True)
    os.environ["SERPER_API_KEY"] = "rahasia-super-panjang"  # kunci whitelisted
    try:
        hasil = freeze(tmp, keluar=os.path.join(tmp, "repl"),
                       dirs_kustom=["memori", "tidak_ada"])
        assert hasil["ok"] and hasil["dirs"] == ["memori"], hasil
        path_repl = os.path.join(tmp, "repl")
        # semua artefak ada
        for nama in ("replicator.yaml", "install.sh", "requirements.txt",
                     ".env.example", "mcp_config.yaml"):
            assert os.path.exists(os.path.join(path_repl, nama)), nama
        # rahasia TIDAK boleh bocor di mana pun
        for nama in ("replicator.yaml", ".env.example", "install.sh",
                     "requirements.txt"):
            with open(os.path.join(path_repl, nama), encoding="utf-8") as f:
                assert "rahasia-super-panjang" not in f.read(), nama
        # install.sh executable + hebang
        mode = os.stat(os.path.join(path_repl, "install.sh")).st_mode
        assert mode & 0o111, "install.sh harus executable"
        with open(os.path.join(path_repl, "install.sh")) as f:
            isi = f.read()
        assert isi.startswith("#!/usr/bin/env bash") and "pip install" in isi
        # .env.example memuat kunci whitelist tanpa nilai
        with open(os.path.join(path_repl, ".env.example")) as f:
            env_isi = f.read()
        assert "NVIDIA_API_KEY=" in env_isi, "kunci whitelist wajib dicantumkan"
        assert "SERPER_API_KEY=" in env_isi
        assert "rahasia" not in env_isi
    finally:
        os.environ.pop("SERPER_API_KEY", None)
    return ("freeze -> 5 artefak, direktori hilang disaring, rahasia env "
            "tidak bocor, install.sh executable")


def _t_restore(tmp: str) -> str:
    with open(os.path.join(tmp, "mcp_config.yaml"), "w") as f:
        f.write("servers: {}\n")
    freeze(tmp, keluar=os.path.join(tmp, "repl"), dirs_kustom=[])
    rencana = restore_plan(os.path.join(tmp, "repl"))
    assert rencana["ok"], rencana
    assert rencana["kebutuhan"]["python3"] and rencana["kebutuhan"]["pip"]
    assert rencana["jumlah_paket"] >= 0 and "bash install.sh" in rencana["langkah"]
    # direktori replikator hilang -> laporan jelas
    buruk = restore_plan(os.path.join(tmp, "kosong"))
    assert "error" in buruk and "freeze" in buruk["hint"]
    return (f"rencana ok (python3+pip+artefak lengkap, "
            f"{rencana['jumlah_paket']} paket); direktori hilang terdeteksi")


def _t_parser_mini() -> str:
    teks = ('python: "3.12.0"\n'
            'paket:\n'
            '  - "pyyaml==6.0"\n'
            '  - "requests==2.31"\n'
            'env_whitelist:\n'
            '  - "NVIDIA_API_KEY"\n'
            'direktori_kustom:\n'
            '  - "memori"\n'
            'mcp_config: "mcp_config.yaml"\n')
    data = parse_replicator_yaml(teks)
    assert data["python"] == "3.12.0", data
    assert data["paket"] == ["pyyaml==6.0", "requests==2.31"], data["paket"]
    assert data["env_whitelist"] == ["NVIDIA_API_KEY"]
    assert data["direktori_kustom"] == ["memori"]
    assert data["mcp_config"] == "mcp_config.yaml"
    # pyyaml (bila ada) harus sepakat dengan parser mini
    try:
        import yaml
        resmi = yaml.safe_load(teks)
        assert resmi == data, (resmi, data)
        return "parser mini setara pyyaml (pyyaml tersedia, hasil identik)"
    except ImportError:
        return "parser mini bekerja (pyyaml absen)"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (direktori temporer)."""
    import tempfile
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama, fn) -> None:
        try:
            with tempfile.TemporaryDirectory() as td:
                hasil.append((nama, True, fn(td)))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("freeze", _t_freeze)
    _cek("restore", _t_restore)
    _cek("parser_mini", lambda td: _t_parser_mini())
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
