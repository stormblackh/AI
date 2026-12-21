"""
Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API Integration & Physical IoT Bridge),
Teknik 15.1: OpenAPI/Swagger Auto-Connector Synthesis.

Sintesis konektor otomatis dari spesifikasi OpenAPI 3:
- Parser spesifikasi JSON (stdlib) / YAML (import lazy `pyyaml`)
- Generator definisi tool gaya MCP: name, description, inputSchema (path/query/body)
- SafeHTTPCaller: pemanggil HTTP aman via urllib (timeout, batas ukuran respons,
  injeksi header otentikasi, whitelist host) dengan degradasi anggun (dict error).
Tidak ada aktivitas jaringan saat import.
"""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

_METODE_VALID = ("get", "post", "put", "patch", "delete")


def load_spec(sumber: str) -> Dict[str, Any]:
    """Muat spesifikasi OpenAPI dari string JSON atau YAML (lazy).

    Return: dict spesifikasi, atau {"error", "hint"} bila gagal.
    """
    sumber = sumber.strip()
    try:
        data = json.loads(sumber)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, ValueError):
        pass
    # jalur YAML — pyyaml opsional (lazy import)
    try:
        import yaml  # type: ignore
    except ImportError:
        return {
            "error": "spesifikasi bukan JSON dan modul pyyaml tidak tersedia",
            "hint": "pip install pyyaml",
        }
    try:
        data = yaml.safe_load(sumber)
    except Exception as exc:  # pyyaml error bervariasi
        return {"error": f"gagal parse YAML: {exc}", "hint": "periksa format spesifikasi"}
    if not isinstance(data, dict):
        return {"error": "spesifikasi bukan objek", "hint": "harus OpenAPI 3 mapping"}
    return data


def resolve_ref(spec: Dict[str, Any], ref: str, kedalaman: int = 0) -> Dict[str, Any]:
    """Selesaikan referensi JSON '#/components/schemas/Nama' (anti-siklus)."""
    if kedalaman > 8 or not isinstance(ref, str) or not ref.startswith("#/"):
        return {}
    node: Any = spec
    for bagian in ref[2:].split("/"):
        if not isinstance(node, dict) or bagian not in node:
            return {}
        node = node[bagian]
    return node if isinstance(node, dict) else {}


def _schema_ke_properti(spec: Dict[str, Any], schema: Dict[str, Any],
                        kedalaman: int = 0) -> Dict[str, Any]:
    """Ubah JSON-Schema OpenAPI menjadi peta properti {nama: {type, description}}."""
    if not isinstance(schema, dict):
        return {}
    if "$ref" in schema:
        schema = resolve_ref(spec, schema["$ref"], kedalaman)
    tipe = schema.get("type", "string")
    if tipe == "array":
        item = schema.get("items", {})
        if "$ref" in item and kedalaman < 4:
            item = resolve_ref(spec, item["$ref"], kedalaman)
        return {"type": "array", "items": {"type": item.get("type", "string")},
                "description": schema.get("description", "")}
    properti: Dict[str, Any] = {"type": tipe,
                                "description": schema.get("description", "")}
    if schema.get("enum"):
        properti["enum"] = schema["enum"]
    if schema.get("default") is not None:
        properti["default"] = schema["default"]
    return properti


def spec_to_tools(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Sintesis daftar definisi tool gaya MCP dari spesifikasi OpenAPI 3."""
    if "error" in spec or not isinstance(spec.get("paths"), dict):
        return []
    tools: List[Dict[str, Any]] = []
    for path, item in spec["paths"].items():
        if not isinstance(item, dict):
            continue
        for metode in _METODE_VALID:
            op = item.get(metode)
            if not isinstance(op, dict):
                continue
            properti: Dict[str, Any] = {}
            wajib: List[str] = []
            for param in op.get("parameters", []) or []:
                if not isinstance(param, dict):
                    continue
                nama = param.get("name")
                if not nama:
                    continue
                properti[nama] = _schema_ke_properti(spec, param.get("schema", {}))
                properti[nama]["in"] = param.get("in", "query")
                if param.get("required"):
                    wajib.append(nama)
            # parameter body dari requestBody (application/json)
            body = (op.get("requestBody") or {}).get("content", {}).get("application/json", {})
            bschema = body.get("schema", {})
            if "$ref" in bschema:
                bschema = resolve_ref(spec, bschema["$ref"])
            for nama, pskema in (bschema.get("properties") or {}).items():
                properti[nama] = _schema_ke_properti(spec, pskema)
                properti[nama]["in"] = "body"
            for nama in (bschema.get("required") or []):
                if nama not in wajib:
                    wajib.append(nama)
            nama_tool = op.get("operationId") or f"{metode}_{path}".replace("/", "_").strip("_")
            tools.append({
                "name": nama_tool,
                "description": op.get("summary") or op.get("description")
                or f"{metode.upper()} {path}",
                "inputSchema": {
                    "type": "object",
                    "properties": properti,
                    "required": wajib,
                },
                "endpoint": {"method": metode.upper(), "path": path},
            })
    return tools


def server_dasar(spec: Dict[str, Any]) -> str:
    """Ambil base URL dari server pertama spesifikasi (default '/')."""
    server = (spec.get("servers") or [{}])[0].get("url", "/")
    return str(server)


class SafeHTTPCaller:
    """Pemanggil HTTP aman dengan timeout, batas ukuran, dan titik injeksi auth."""

    def __init__(self, base_url: str = "", timeout: float = 5.0, max_bytes: int = 1 << 20,
                 auth_headers_fn: Optional[Callable[[], Dict[str, str]]] = None,
                 allowed_hosts: Optional[List[str]] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.auth_headers_fn = auth_headers_fn  # titik injeksi header otentikasi
        self.allowed_hosts = allowed_hosts

    def prepare(self, method: str, path: str, json_body: Optional[Dict[str, Any]] = None,
                headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Bangun komponen request tanpa mengirim (mudah diuji, tanpa jaringan)."""
        url = path if path.startswith("http") else self.base_url + path
        hdrs = {"Accept": "application/json"}
        if self.auth_headers_fn:  # contoh: Bearer token / API key
            hdrs.update(self.auth_headers_fn())
        if headers:
            hdrs.update(headers)
        data = None
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        return {"url": url, "method": method.upper(), "headers": hdrs, "data": data}

    def call(self, method: str, path: str, json_body: Optional[Dict[str, Any]] = None,
             headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Eksekusi request; selalu return dict (status/body atau error/hint)."""
        req_info = self.prepare(method, path, json_body, headers)
        url = req_info["url"]
        host = urllib.parse.urlparse(url).hostname or ""
        if self.allowed_hosts is not None and host not in self.allowed_hosts:
            return {"error": f"host '{host}' tidak diizinkan", "hint": "tambahkan ke allowed_hosts"}
        try:
            req = urllib.request.Request(url, data=req_info["data"],
                                         headers=req_info["headers"],
                                         method=req_info["method"])
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read(self.max_bytes + 1)
                if len(raw) > self.max_bytes:
                    return {"error": "respons melebihi max_bytes", "hint": "naikkan max_bytes"}
                return self._bentuk_hasil(resp.status, dict(resp.headers), raw)
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read(self.max_bytes)
            except Exception:
                raw = b""
            return self._bentuk_hasil(exc.code, dict(exc.headers or {}), raw)
        except (urllib.error.URLError, socket.timeout, OSError, ValueError) as exc:
            return {"error": f"jaringan gagal: {exc}", "hint": "periksa URL/konektivitas"}
        except Exception as exc:  # degradasi total tanpa raise
            return {"error": f"kegagalan tak terduga: {exc}", "hint": "lihat log internal"}

    @staticmethod
    def _bentuk_hasil(status: int, headers: Dict[str, str], raw: bytes) -> Dict[str, Any]:
        teks = raw.decode("utf-8", errors="replace")
        hasil: Dict[str, Any] = {"status": status, "headers": headers, "body": teks}
        try:
            hasil["json"] = json.loads(teks)
        except (json.JSONDecodeError, ValueError):
            pass
        return hasil


# ---------------------------------------------------------------------------
# SMOKE — lulus tanpa dependensi pihak ketiga, tanpa jaringan nyata
# ---------------------------------------------------------------------------

_SPESIMEN = """
{
  "openapi": "3.0.0",
  "info": {"title": "Toko", "version": "1.0"},
  "servers": [{"url": "https://api.toko.example"}],
  "paths": {
    "/pets/{petId}": {
      "get": {
        "operationId": "getPet",
        "summary": "Ambil hewan peliharaan",
        "parameters": [{"name": "petId", "in": "path", "required": true,
                        "schema": {"type": "integer"}}]
      }
    },
    "/pets": {
      "post": {
        "operationId": "createPet",
        "requestBody": {"content": {"application/json": {
          "schema": {"$ref": "#/components/schemas/Pet"}}}}
      }
    }
  },
  "components": {"schemas": {"Pet": {"type": "object", "required": ["name"],
    "properties": {"name": {"type": "string"}, "tag": {"type": "string"}}}}}
}
"""


def _t_parse_tools() -> str:
    spec = load_spec(_SPESIMEN)
    assert "error" not in spec, spec.get("error")
    tools = spec_to_tools(spec)
    byname = {t["name"]: t for t in tools}
    assert "getPet" in byname and "createPet" in byname
    gp = byname["getPet"]["inputSchema"]["properties"]
    assert gp["petId"]["type"] == "integer" and gp["petId"]["in"] == "path"
    assert byname["getPet"]["inputSchema"]["required"] == ["petId"]
    cp = byname["createPet"]["inputSchema"]["properties"]
    assert cp["name"]["type"] == "string" and cp["name"]["in"] == "body", cp
    assert server_dasar(spec).startswith("https://")
    return f"{len(tools)} tool, ref body terurai (name/tag)"


def _t_yaml_lazy() -> str:
    hasil = load_spec("openapi: 3.0.0\ninfo:\n  title: x\npaths: {}\n")
    if "error" in hasil:
        assert "pyyaml" in hasil["hint"], hasil
        return "pyyaml absen -> error+hint anggun"
    assert hasil.get("openapi") == "3.0.0"
    return "yaml terurai via pyyaml"


def _t_caller_error() -> str:
    caller = SafeHTTPCaller(timeout=0.4)
    hasil = caller.call("GET", "http://127.0.0.1:1/tidak-ada")
    assert "error" in hasil and "hint" in hasil, hasil
    return f"jaringan gagal anggun: {str(hasil['error'])[:40]}..."


def _t_caller_prepare() -> str:
    caller = SafeHTTPCaller("https://api.toko.example",
                            auth_headers_fn=lambda: {"Authorization": "Bearer t0k3n"})
    info = caller.prepare("post", "/pets", json_body={"name": "kucing"})
    assert info["url"] == "https://api.toko.example/pets"
    assert info["headers"]["Authorization"] == "Bearer t0k3n"
    assert json.loads(info["data"]) == {"name": "kucing"}
    host_dilarang = SafeHTTPCaller(allowed_hosts=["api.toko.example"])
    tolak = host_dilarang.call("GET", "http://jahat.example/x")
    assert "error" in tolak and "host" in tolak["error"]
    return "injeksi auth + whitelist host bekerja"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (tanpa jaringan nyata)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn: Callable[[], str]) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("parse_tools", _t_parse_tools)
    _cek("yaml_lazy", _t_yaml_lazy)
    _cek("caller_error", _t_caller_error)
    _cek("caller_prepare", _t_caller_prepare)
    return hasil


if __name__ == "__main__":  # eksekusi langsung file
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
