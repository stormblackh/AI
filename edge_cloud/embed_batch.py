"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.7: Batched Embedding & Reranker Microservice.

Mikroservis embedding batch di localhost (http.server threading):
- Endpoint POST /embed {"texts": [...]} -> vektor batch; GET /metrics, /health.
- Jendela penggabungan antrean (coalescing): request yang datang berdekatan
  digabung jadi SATU batch embedding (hemat pemanggilan model).
- Embedder pluggable: default HashEmbedder murni (deterministik, sha256),
  bisa diganti model nyata (mis. Ollama embeddings).
- Metrik: ukuran batch, latency, jumlah request/batch; klien urllib ringan.
Hanya mendengarkan 127.0.0.1; server dijalankan eksplisit (bukan saat import).
"""
from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["HashEmbedder", "BatchWorker", "EmbedMicroservice", "embed_client",
           "SMOKE"]


class HashEmbedder:
    """Embedder murni deterministik: hash sha256 -> vektor L2-normalisasi.

    Bukan embedding semantik sungguhan, tetapi stabil, cepat, tanpa dependensi,
    dan berguna sebagai backend uji/plug-in fallback.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        hasil: List[List[float]] = []
        for teks in texts:
            vektor = []
            for i in range(self.dim):
                h = hashlib.sha256(f"{i}|{teks}".encode("utf-8")).digest()
                vektor.append((h[0] << 8 | h[1]) / 65535.0 - 0.5)
            norm = sum(x * x for x in vektor) ** 0.5 or 1.0
            hasil.append([round(x / norm, 6) for x in vektor])
        return hasil


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Kemiripan kosinus murni."""
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5 or 1.0
    nb = sum(y * y for y in b) ** 0.5 or 1.0
    return dot / (na * nb)


class _Req:
    """Satu permintaan dalam antrean batch."""

    def __init__(self, texts: List[str]) -> None:
        self.texts = texts
        self.selesai = threading.Event()
        self.hasil: Optional[List[List[float]]] = None
        self.error: Optional[str] = None


class BatchWorker(threading.Thread):
    """Thread pekerja: kumpulkan antrean selama jendela coalescing lalu embed."""

    def __init__(self, embedder: Any, jendela_s: float = 0.05,
                 antrean: Optional["queue.Queue[_Req]"] = None) -> None:
        super().__init__(daemon=True, name="kilo-embed-batch")
        self.embedder = embedder
        self.jendela_s = jendela_s
        self.antrean: "queue.Queue[_Req]" = antrean or queue.Queue()
        self.metrik: Dict[str, Any] = {"request": 0, "batch": 0,
                                       "ukuran_batch": [], "latency_ms": [],
                                       "teks_total": 0}
        self._kunci = threading.Lock()
        self._berhenti = threading.Event()

    def run(self) -> None:
        while not self._berhenti.is_set():
            try:
                pertama = self.antrean.get(timeout=0.2)
            except queue.Empty:
                continue
            # jendela coalescing: kumpulkan request yang menyusul
            tumpuk: List[_Req] = [pertama]
            batas = time.time() + self.jendela_s
            while time.time() < batas:
                try:
                    tumpuk.append(self.antrean.get(timeout=max(0, batas - time.time())))
                except queue.Empty:
                    break
            mulai = time.time()
            semua_teks = [t for r in tumpuk for t in r.texts]
            try:
                vektor = self.embedder.embed_batch(semua_teks)
            except Exception as exc:  # embedder gagal -> semua request diberi error
                for r in tumpuk:
                    r.error = f"embedder gagal: {exc}"
                    r.selesai.set()
                continue
            # potong hasil kembali per request
            ofs = 0
            for r in tumpuk:
                r.hasil = vektor[ofs:ofs + len(r.texts)]
                ofs += len(r.texts)
                r.selesai.set()
            with self._kunci:
                self.metrik["request"] += len(tumpuk)
                self.metrik["batch"] += 1
                self.metrik["ukuran_batch"].append(len(semua_teks))
                self.metrik["teks_total"] += len(semua_teks)
                self.metrik["latency_ms"].append(
                    round((time.time() - mulai) * 1000, 2))

    def stop(self) -> None:
        self._berhenti.set()

    def snapshot_metrik(self) -> Dict[str, Any]:
        with self._kunci:
            uk = list(self.metrik["ukuran_batch"])
            lat = list(self.metrik["latency_ms"])
            return {"request": self.metrik["request"], "batch": self.metrik["batch"],
                    "teks_total": self.metrik["teks_total"],
                    "rata_batch": round(sum(uk) / len(uk), 2) if uk else 0.0,
                    "p95_latency_ms": round(sorted(lat)[int(len(lat) * 0.95) - 1], 2)
                    if lat else 0.0}


def _buat_handler(worker: BatchWorker) -> type:
    """Pabrik handler HTTP yang menutup atas worker."""

    class Handler(BaseHTTPRequestHandler):
        """Handler: /embed, /metrics, /health (log dibisukan)."""

        def log_message(self, fmt: str, *args) -> None:  # type: ignore[override]
            pass  # minim noise log

        def _json(self, kode: int, data: Dict[str, Any]) -> None:
            badan = json.dumps(data).encode()
            self.send_response(kode)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(badan)))
            self.end_headers()
            self.wfile.write(badan)

        def do_GET(self) -> None:  # noqa: N802 (nama API http.server)
            if self.path == "/health":
                self._json(200, {"ok": True, "layanan": "embed-batch"})
            elif self.path == "/metrics":
                self._json(200, worker.snapshot_metrik())
            else:
                self._json(404, {"error": "endpoint tidak dikenal"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/embed":
                self._json(404, {"error": "endpoint tidak dikenal"})
                return
            try:
                panjang = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(panjang).decode() or "{}")
                teks = data.get("texts", [])
                if not isinstance(teks, list) or not teks:
                    self._json(400, {"error": "field 'texts' wajib daftar tak kosong"})
                    return
                req = _Req([str(t) for t in teks])
                worker.antrean.put(req)
                if not req.selesai.wait(timeout=30.0):
                    self._json(504, {"error": "timeout batch"})
                    return
                if req.error:
                    self._json(500, {"error": req.error})
                    return
                self._json(200, {"dim": len(req.hasil[0]) if req.hasil else 0,
                                 "vektor": req.hasil})
            except (json.JSONDecodeError, ValueError) as exc:
                self._json(400, {"error": f"JSON tidak valid: {exc}"})

    return Handler


class EmbedMicroservice:
    """Mikroservis embedding batch di 127.0.0.1 (port ephemeral default)."""

    def __init__(self, embedder: Optional[Any] = None, jendela_s: float = 0.05,
                 dim: int = 64) -> None:
        self.worker = BatchWorker(embedder or HashEmbedder(dim=dim),
                                  jendela_s=jendela_s)
        self._server: Optional[ThreadingHTTPServer] = None

    def start(self, host: str = "127.0.0.1", port: int = 0
              ) -> Dict[str, Any]:
        """Jalankan server + worker; return url dasar."""
        try:
            self._server = ThreadingHTTPServer((host, port),
                                                _buat_handler(self.worker))
        except OSError as exc:
            return {"error": f"tidak bisa mendengarkan {host}:{port}: {exc}",
                    "hint": "port terpakai? gunakan port=0 (ephemeral)"}
        self.worker.start()
        threading.Thread(target=self._server.serve_forever, daemon=True,
                         kwargs={"poll_interval": 0.1}).start()
        return {"ok": True, "url": f"http://{host}:{self._server.server_port}"}

    def stop(self) -> Dict[str, Any]:
        self.worker.stop()
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        return {"ok": True}

    @property
    def url(self) -> str:
        if not self._server:
            raise RuntimeError("microservice belum start()")
        return f"http://127.0.0.1:{self._server.server_port}"


def embed_client(url: str, texts: List[str], timeout: float = 10.0
                 ) -> Dict[str, Any]:
    """Klien ringan: POST /embed via urllib."""
    try:
        req = urllib.request.Request(
            url.rstrip("/") + "/embed",
            data=json.dumps({"texts": texts}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception as exc:
        return {"error": f"klien embed gagal: {exc}",
                "hint": "pastikan microservice berjalan"}


# ---------------------------------------------------------------------------
# SMOKE — server loopback; fallback murni bila bind gagal
# ---------------------------------------------------------------------------

def _t_hash_embedder() -> str:
    emb = HashEmbedder(dim=32)
    v1 = emb.embed_batch(["kopi gayo", "teh hijau"])
    v2 = emb.embed_batch(["kopi gayo"])
    assert len(v1) == 2 and len(v1[0]) == 32
    assert v1[0] == v2[0], "embedding deterministik"
    norm = sum(x * x for x in v1[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-3, "L2 ternormalisasi"
    sama = emb.embed_batch(["kopi gayo"])[0]
    assert cosine(v1[0], sama) > 0.999
    beda = cosine(v1[0], v1[1])
    assert -1.0 <= beda <= 1.0
    return f"dim=32 deterministik, |v|={norm:.3f}, cosine(valid)"


def _t_worker_coalescing() -> str:
    """Uji worker tanpa jaringan: request beruntun digabung satu batch."""
    worker = BatchWorker(HashEmbedder(dim=16), jendela_s=0.15)
    worker.start()
    try:
        reqs = [(_Req([f"teks-{i}"])) for i in range(5)]
        for r in reqs:  # masuk hampir bersamaan -> 1 batch
            worker.antrean.put(r)
        for r in reqs:
            assert r.selesai.wait(timeout=2.0), "worker tidak merespons"
        metrik = worker.snapshot_metrik()
        assert metrik["request"] == 5
        assert metrik["batch"] == 1, f"harus tergabung 1 batch: {metrik}"
        assert metrik["rata_batch"] == 5.0
        for r in reqs:
            assert r.hasil and len(r.hasil[0]) == 16
    finally:
        worker.stop()
    return "5 request beruntun -> 1 batch (coalescing jendela 150 ms)"


def _t_microservice_loopback() -> str:
    """Uji penuh via loopback; fallback laporan bila bind gagal."""
    svc = EmbedMicroservice(jendela_s=0.02, dim=24)
    mulai = svc.start()
    if "error" in mulai:  # lingkungan tanpa loopback -> jalur murni sudah diuji
        return f"bind gagal ({mulai['error'][:40]}), jalur worker murni diuji"
    try:
        r1 = embed_client(svc.url, ["kopi", "teh"])
        assert "vektor" in r1 and r1["dim"] == 24, r1
        r2 = embed_client(svc.url, ["kopi"])
        assert r1["vektor"][0] == r2["vektor"][0], "konsisten antar request"
        # request paralel -> digabung batch oleh jendela coalescing
        hasil: List[Any] = [None, None]

        def panggil(i: int) -> None:
            hasil[i] = embed_client(svc.url, [f"paralel-{i}"])

        ts = [threading.Thread(target=panggil, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5)
        assert all(h and "vektor" in h for h in hasil)
        import urllib.request as _u
        with _u.urlopen(svc.url + "/metrics", timeout=5) as resp:
            metrik = json.loads(resp.read().decode())
        assert metrik["request"] == 4 and metrik["batch"] >= 1
        with _u.urlopen(svc.url + "/health", timeout=5) as resp:
            assert json.loads(resp.read().decode())["ok"]
        gagal = embed_client(svc.url + "/tidak-ada", ["x"])
        assert "error" in gagal
    finally:
        svc.stop()
    return f"loopback penuh: {metrik['request']} request / {metrik['batch']} batch"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (loopback lokal bila tersedia)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("hash_embedder", _t_hash_embedder)
    _cek("worker_coalescing", _t_worker_coalescing)
    _cek("microservice_loopback", _t_microservice_loopback)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
