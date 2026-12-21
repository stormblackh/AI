"""
Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API Integration & Physical IoT Bridge),
Teknik 15.2: OAuth2 & Encrypted Credential Vault.

- Alur OAuth2 authorization-code + PKCE: pembangkit state/verifier/challenge S256,
  penyusun URL authorize dan request pertukaran token (urllib).
- CredentialVault: penyimpanan berkas terenkripsi — cryptography.Fernet bila ada,
  fallback murni: kunci scrypt (hashlib.scrypt) + keystream SHA-256 + HMAC-SHA256.
- Auto-refresh token (expires_at + pembangun refresh grant, pengirim bisa diinjeksi).
- Filter redaksi rahasia agar rahasia tidak pernah tercatat di log.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

MAGIC = b"KVAULT1"  # penanda format fallback murni


def b64url(data: bytes) -> str:
    """Base64-url tanpa padding (gaya RFC 7636)."""
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def gen_state() -> str:
    """Pembangkit parameter state anti-CSRF."""
    return secrets.token_urlsafe(24)


def gen_pkce() -> Dict[str, str]:
    """Bangkit pasangan PKCE (verifier, challenge S256, method)."""
    verifier = secrets.token_urlsafe(64)[:128]
    challenge = b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    return {"verifier": verifier, "challenge": challenge, "method": "S256"}


def authorize_url(endpoint: str, client_id: str, redirect_uri: str,
                  state: str, challenge: str, scope: str = "") -> str:
    """Susun URL authorization endpoint dengan PKCE."""
    params: Dict[str, str] = {"response_type": "code", "client_id": client_id,
                              "redirect_uri": redirect_uri, "state": state,
                              "code_challenge": challenge,
                              "code_challenge_method": "S256"}
    if scope:
        params["scope"] = scope
    return endpoint + ("&" if "?" in endpoint else "?") + urllib.parse.urlencode(params)


def token_exchange_request(token_url: str, code: str, client_id: str, redirect_uri: str,
                           verifier: str, client_secret: str = "") -> Dict[str, Any]:
    """Susun request pertukaran kode->token siap urllib (tanpa mengirim)."""
    data: Dict[str, str] = {"grant_type": "authorization_code", "code": code,
                            "client_id": client_id, "redirect_uri": redirect_uri,
                            "code_verifier": verifier}
    if client_secret:
        data["client_secret"] = client_secret
    return {"url": token_url, "method": "POST",
            "headers": {"Content-Type": "application/x-www-form-urlencoded"},
            "data": urllib.parse.urlencode(data).encode("ascii")}


def refresh_request(token_url: str, refresh_token: str, client_id: str) -> Dict[str, Any]:
    """Susun request refresh grant siap urllib."""
    data = {"grant_type": "refresh_token", "refresh_token": refresh_token,
            "client_id": client_id}
    return {"url": token_url, "method": "POST",
            "headers": {"Content-Type": "application/x-www-form-urlencoded"},
            "data": urllib.parse.urlencode(data).encode("ascii")}


def _kirim_request(req: Dict[str, Any], timeout: float = 8.0) -> Dict[str, Any]:
    """Kirim request urllib; return dict (token atau error/hint)."""
    try:
        r = urllib.request.Request(req["url"], data=req["data"],
                                   headers=req["headers"], method=req["method"])
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"error": f"gagal kirim: {exc}", "hint": "periksa endpoint/koneksi"}


# ------------------------- kriptografi fallback murni -------------------------

def _derive_key(password: str, salt: bytes) -> bytes:
    """Turunkan kunci 32-byte via hashlib.scrypt (stdlib)."""
    return hashlib.scrypt(password.encode("utf-8"), salt=salt,
                          n=2 ** 14, r=8, p=1, dklen=32)


def _keystream(key: bytes, nonce: bytes, panjang: int) -> bytes:
    """Keystream deterministik SHA-256(counter) — fallback murni mirip CTR."""
    blok: List[bytes] = []
    dibuat = 0
    pencacah = 0
    while dibuat < panjang:
        blok.append(hashlib.sha256(key + nonce + pencacah.to_bytes(8, "big")).digest())
        dibuat += 32
        pencacah += 1
    return b"".join(blok)[:panjang]


def _xor(data: bytes, ks: bytes) -> bytes:
    return bytes(a ^ b for a, b in zip(data, ks))


def _enkrip_murni(password: str, plaintext: bytes) -> bytes:
    """Enkripsi terautentikasi murni: scrypt + XOR keystream + HMAC (encrypt-then-MAC)."""
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    key = _derive_key(password, salt)
    ct = _xor(plaintext, _keystream(key, nonce, len(plaintext)))
    tag = hmac.new(key, b"auth:" + nonce + ct, hashlib.sha256).digest()
    return MAGIC + salt + nonce + ct + tag


def _dekrip_murni(password: str, blob: bytes) -> Optional[bytes]:
    """Dekripsi fallback murni; None bila tag HMAC tidak cocok / format salah."""
    if not blob.startswith(MAGIC) or len(blob) < len(MAGIC) + 16 + 16 + 32:
        return None
    ofs = len(MAGIC)
    salt, nonce = blob[ofs:ofs + 16], blob[ofs + 16:ofs + 32]
    ct, tag = blob[ofs + 32:-32], blob[-32:]
    key = _derive_key(password, salt)
    harapan = hmac.new(key, b"auth:" + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, harapan):
        return None  # password salah atau blob dirusak
    return _xor(ct, _keystream(key, nonce, len(ct)))


def fernet_tersedia() -> bool:
    """Deteksi ketersediaan cryptography (lazy, tanpa import permanen)."""
    try:
        from cryptography.fernet import Fernet  # type: ignore # lazy
        return True
    except ImportError:
        return False


# ------------------------------- redaksi log ---------------------------------

_POLA_RAHASIA = ("password", "passwd", "secret", "token", "api_key", "apikey",
                 "authorization", "bearer", "credential", "private_key", "refresh")


def redact_secrets(obj: Any, ekstra: Tuple[str, ...] = ()) -> Any:
    """Filter rekursif agar rahasia tidak pernah masuk log."""
    if isinstance(obj, dict):
        bersih: Dict[str, Any] = {}
        for k, v in obj.items():
            klow = str(k).lower()
            if any(p in klow for p in _POLA_RAHASIA) or str(k) in ekstra:
                bersih[k] = "***REDACTED***"
            else:
                bersih[k] = redact_secrets(v, ekstra)
        return bersih
    if isinstance(obj, list):
        return [redact_secrets(x, ekstra) for x in obj]
    return obj


# ---------------------------------- vault ------------------------------------

class CredentialVault:
    """Vault berbasis berkas: kredensial terenkripsi + auto-refresh token."""

    def __init__(self, path: str, password: str, gunakan_fernet: bool = True) -> None:
        self.path = path
        self.password = password
        self.gunakan_fernet = gunakan_fernet and fernet_tersedia()
        self._data: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(path):
            muat = self.load()
            if "error" in muat:
                raise ValueError(str(muat["error"]))

    def _dekrip(self, blob: bytes) -> Optional[bytes]:
        """Dekrip blob: Fernet bila tersedia, fallback murni sebaliknya."""
        if self.gunakan_fernet:
            try:
                from cryptography.fernet import Fernet, InvalidToken  # lazy
                key = base64.urlsafe_b64encode(
                    _derive_key(self.password, b"vault-salt-v1"))
                return Fernet(key).decrypt(blob)
            except InvalidToken:
                return None
        return _dekrip_murni(self.password, blob)

    def _enkrip(self, plain: bytes) -> bytes:
        if self.gunakan_fernet:
            from cryptography.fernet import Fernet  # lazy
            key = base64.urlsafe_b64encode(_derive_key(self.password, b"vault-salt-v1"))
            return Fernet(key).encrypt(plain)
        return _enkrip_murni(self.password, plain)

    def load(self) -> Dict[str, Any]:
        """Muat isi vault; return {'ok': True} atau {'error','hint'}."""
        try:
            with open(self.path, "rb") as f:
                blob = f.read()
        except OSError as exc:
            return {"error": f"gagal baca: {exc}", "hint": "periksa izin berkas"}
        plain = self._dekrip(blob)
        if plain is None:
            return {"error": "dekripsi gagal (password salah / blob rusak)",
                    "hint": "verifikasi password vault"}
        self._data = json.loads(plain.decode("utf-8"))
        return {"ok": True, "jumlah": len(self._data)}

    def save(self) -> Dict[str, Any]:
        """Simpan seluruh isi vault terenkripsi ke berkas (mode 0600)."""
        blob = self._enkrip(json.dumps(self._data).encode("utf-8"))
        try:
            with open(self.path, "wb") as f:
                f.write(blob)
            os.chmod(self.path, 0o600)  # hanya pemilik yang boleh membaca
        except OSError as exc:
            return {"error": f"gagal tulis: {exc}", "hint": "periksa direktori"}
        return {"ok": True, "bytes": len(blob)}

    # -- API entri --
    def put(self, nama: str, entri: Dict[str, Any]) -> Dict[str, Any]:
        """Simpan entri kredensial (token/secret)."""
        self._data[nama] = dict(entri)
        return {"ok": True, "nama": nama}

    def get(self, nama: str) -> Optional[Dict[str, Any]]:
        return self._data.get(nama)

    def hapus(self, nama: str) -> bool:
        return self._data.pop(nama, None) is not None

    def daftar(self) -> List[str]:
        return sorted(self._data.keys())

    def get_valid_access(self, nama: str, min_ttl: float = 60.0,
                         token_url: str = "", client_id: str = "",
                         pengirim: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
                         ) -> Dict[str, Any]:
        """Ambil access token; bila hampir kadaluarsa lakukan auto-refresh.

        pengirim: callable(request)->respons dict (untuk uji); default urllib.
        """
        entri = self._data.get(nama)
        if not entri:
            return {"error": f"entri '{nama}' tidak ada", "hint": "put() dulu"}
        now = time.time()
        if entri.get("access_token") and entri.get("expires_at", 0) - now > min_ttl:
            return {"ok": True, "access_token": entri["access_token"], "refreshed": False}
        if not entri.get("refresh_token"):
            return {"error": "token kedaluwarsa tanpa refresh_token",
                    "hint": "ulangi alur OAuth2"}
        req = refresh_request(token_url or entri.get("token_url", ""),
                              entri["refresh_token"], client_id or entri.get("client_id", ""))
        kirim = pengirim if pengirim is not None else _kirim_request
        hasil = kirim(req)
        if "error" in hasil or "access_token" not in hasil:
            return {"error": "refresh gagal", "hint": str(hasil.get("error", hasil))[:80]}
        entri["access_token"] = hasil["access_token"]
        entri["expires_at"] = now + float(hasil.get("expires_in", 3600))
        if hasil.get("refresh_token"):
            entri["refresh_token"] = hasil["refresh_token"]
        return {"ok": True, "access_token": entri["access_token"], "refreshed": True}


# ---------------------------------------------------------------------------
# SMOKE — lulus tanpa dependensi pihak ketiga, tanpa jaringan
# ---------------------------------------------------------------------------

def _t_pkce() -> str:
    p = gen_pkce()
    assert 43 <= len(p["verifier"]) <= 128 and p["method"] == "S256"
    assert len(p["challenge"]) == 43  # sha256 -> 32 byte -> 43 karakter b64url
    ulang = b64url(hashlib.sha256(p["verifier"].encode()).digest())
    assert ulang == p["challenge"], "challenge deterministik"
    url = authorize_url("https://auth.example/o/authorize", "cid", "http://cb",
                        gen_state(), p["challenge"], "read")
    assert "code_challenge_method=S256" in url and "response_type=code" in url
    return f"verifier={len(p['verifier'])}, challenge S256 deterministik"


def _t_vault_roundtrip() -> str:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "vault.bin")
        v = CredentialVault(path, "sandi-rahasia", gunakan_fernet=False)
        v.put("toko", {"access_token": "abc123", "refresh_token": "r1",
                       "expires_at": time.time() + 3600, "client_id": "cid"})
        simpan = v.save()
        assert simpan.get("ok"), simpan
        with open(path, "rb") as f:
            blob = f.read()
        assert b"abc123" not in blob, "plaintext bocor di berkas!"
        assert blob.startswith(MAGIC), "format fallback murni"
        v2 = CredentialVault(path, "sandi-rahasia", gunakan_fernet=False)
        assert v2.get("toko")["access_token"] == "abc123"
        # password salah harus gagal
        try:
            CredentialVault(path, "salah", gunakan_fernet=False)
            raise AssertionError("password salah seharusnya ditolak")
        except ValueError:
            pass
    return "enkripsi fallback murni roundtrip + anti-bocor + tolak password salah"


def _t_auto_refresh() -> str:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        v = CredentialVault(os.path.join(td, "v.bin"), "pw", gunakan_fernet=False)
        v.put("api", {"access_token": "lama", "refresh_token": "r-tok",
                      "expires_at": time.time() - 10, "token_url": "https://t.example",
                      "client_id": "cid"})
        panggilan = []

        def pengirim(req: Dict[str, Any]) -> Dict[str, Any]:
            panggilan.append(req)
            return {"access_token": "baru987", "expires_in": 7200,
                    "refresh_token": "r-tok2"}

        hasil = v.get_valid_access("api", min_ttl=60, pengirim=pengirim)
        assert hasil.get("ok") and hasil["refreshed"], hasil
        assert hasil["access_token"] == "baru987"
        assert b"grant_type=refresh_token" in panggilan[0]["data"]
        assert v.get("api")["expires_at"] > time.time() + 3600
        # token masih segar -> tidak refresh ulang
        lagi = v.get_valid_access("api", min_ttl=60, pengirim=pengirim)
        assert lagi["refreshed"] is False and len(panggilan) == 1
    return "auto-refresh sekali, cache token segar"


def _t_redaksi() -> str:
    log = {"Authorization": "Bearer xyz", "api_key": "sk-123",
           "user": {"password": "p", "nama": "Budi"}, "items": [{"token": "t"}]}
    bersih = redact_secrets(log)
    assert bersih["Authorization"] == "***REDACTED***"
    assert bersih["user"]["nama"] == "Budi" and bersih["user"]["password"] == "***REDACTED***"
    assert bersih["items"][0]["token"] == "***REDACTED***"
    return "kunci sensitif ter-redaksi, nilai biasa utuh"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (tanpa jaringan)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn: Callable[[], str]) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("pkce", _t_pkce)
    _cek("vault_roundtrip", _t_vault_roundtrip)
    _cek("auto_refresh", _t_auto_refresh)
    _cek("redaksi", _t_redaksi)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
