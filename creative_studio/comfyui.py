"""
Klien API ComfyUI Headless + Builder Workflow Grafis JSON.

Rencana Upgrade — Aspek 11 (Creative Studio: Image, Video & Audio Synthesis),
Teknik 11.1: ComfyUI Headless Workflow API Orchestration; Teknik 11.2:
ControlNet & IP-Adapter Spatial Conditioning. ComfyUIClient: queue/poll/view
via urllib; WorkflowBuilder: graf node siap kirim; ControlNetConditioner &
IPAdapterInjector: spesifikasi conditioning spasial; LocalSimClient: simulasi
server murni-Python (PNG stdlib zlib+struct) untuk uji tanpa server. Tidak ada
akses jaringan saat import.
"""
from __future__ import annotations

import json
import random
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "ComfyUIError",
    "ComfyUIClient",
    "WorkflowBuilder",
    "ControlNetConditioner",
    "IPAdapterInjector",
    "LocalSimClient",
    "link",
    "generate_png_bytes",
]


class ComfyUIError(Exception):
    """Galat umum pipeline ComfyUI (koneksi, polling timeout, output kosong)."""


def link(node_id: str, slot: int = 0) -> List[Any]:
    """Buat referensi output node ComfyUI ``[node_id, slot]`` (link graf)."""
    return [node_id, slot]


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    """Bungkus satu chunk PNG (panjang + tag + data + CRC32)."""
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def generate_png_bytes(width: int, height: int, seed: int = 0, mode: str = "gradient") -> bytes:
    """Buat PNG RGB 8-bit valid dengan stdlib (tanpa Pillow).

    Args: width/height piksel; seed deterministik; mode "gradient"|"noise".
    Return: bytes PNG lengkap (signature, IHDR, IDAT, IEND).
    """
    rng = random.Random(seed)
    raw = bytearray()
    base = rng.randrange(256)
    for y in range(height):
        raw.append(0)  # filter type 0 (None) per scanline
        for x in range(width):
            if mode == "noise":
                raw.extend((rng.randrange(256), rng.randrange(256), rng.randrange(256)))
            else:
                raw.extend((
                    (base + x * 255 // max(1, width - 1)) & 0xFF,
                    (base + y * 255 // max(1, height - 1)) & 0xFF,
                    (base + (x + y) * 127 // max(1, width + height - 2)) & 0xFF,
                ))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
            + _png_chunk(b"IEND", b""))


class WorkflowBuilder:
    """Penyusun graf workflow ComfyUI sebagai dict node ``{id: {class_type, inputs}}``."""

    def __init__(self) -> None:
        """Inisialisasi builder dengan tabel node kosong."""
        self.nodes: Dict[str, Dict[str, Any]] = {}

    def add_node(self, class_type: str, inputs: Dict[str, Any], title: str = "") -> str:
        """Tambahkan satu node; return id baru (string angka monoton).

        Args: class_type nama node ComfyUI; inputs dict (list dua elemen =
            link ``[node_id, slot]``); title opsional untuk ``_meta``.
        """
        node_id = str(len(self.nodes) + 1)
        spec: Dict[str, Any] = {"class_type": class_type, "inputs": dict(inputs)}
        if title:
            spec["_meta"] = {"title": title}
        self.nodes[node_id] = spec
        return node_id

    def add_spec(self, spec: Dict[str, Any]) -> str:
        """Tambahkan node dari spesifikasi ``{"class_type":.., "inputs":..}``."""
        return self.add_node(spec["class_type"], spec.get("inputs", {}), spec.get("title", ""))

    def add_checkpoint_loader(self, checkpoint: str) -> str:
        """Node ``CheckpointLoaderSimple`` (mengeluarkan MODEL, CLIP, VAE)."""
        return self.add_node("CheckpointLoaderSimple", {"ckpt_name": checkpoint}, "Checkpoint")

    def add_clip_text_encode(self, text: str, clip_node: str) -> str:
        """Node ``CLIPTextEncode`` untuk prompt positif/negatif."""
        return self.add_node("CLIPTextEncode", {"text": text, "clip": link(clip_node, 1)}, "CLIP Text")

    def add_empty_latent(self, width: int = 1024, height: int = 1024, batch_size: int = 1) -> str:
        """Node ``EmptyLatentImage`` dengan dimensi tertentu."""
        return self.add_node("EmptyLatentImage", {"width": width, "height": height, "batch_size": batch_size}, "Latent")

    def add_ksampler(self, model_node: str, positive: str, negative: str, latent: str, seed: int = 42,
                     steps: int = 25, cfg: float = 7.0, sampler: str = "euler",
                     scheduler: str = "normal", denoise: float = 1.0) -> str:
        """Node ``KSampler`` lengkap dengan parameter sampling."""
        return self.add_node("KSampler", {
            "model": link(model_node, 0), "positive": link(positive, 0), "negative": link(negative, 0),
            "latent_image": link(latent, 0), "seed": seed, "steps": steps, "cfg": cfg,
            "sampler_name": sampler, "scheduler": scheduler, "denoise": denoise}, "KSampler")

    def add_vae_decode(self, samples_node: str, vae_node: str) -> str:
        """Node ``VAEDecode`` mengubah latent menjadi gambar."""
        return self.add_node("VAEDecode", {"samples": link(samples_node, 0), "vae": link(vae_node, 2)}, "VAE Decode")

    def add_save_image(self, images_node: str, prefix: str = "CreativeStudio") -> str:
        """Node ``SaveImage`` yang menulis output ke folder ComfyUI."""
        return self.add_node("SaveImage", {"images": link(images_node, 0), "filename_prefix": prefix}, "Save")

    def add_conditioning(self, spec: Dict[str, Any]) -> Tuple[List[Any], ...]:
        """Sambungkan paket node conditioning (ControlNet/IP-Adapter) ke graf.

        Args: spec hasil ``build_conditioning``/``build_spec`` berisi ``nodes``
        (spesifikasi ber-id internal) + ``outputs``. Return: tuple link yang
        sudah dipetakan ulang ke id node builder.
        """
        remap: Dict[str, str] = {}
        for node_spec in spec.get("nodes", []):
            new_id = self.add_node(node_spec["class_type"], node_spec.get("inputs", {}), node_spec.get("title", ""))
            remap[node_spec["id"]] = new_id
        return tuple([remap.get(out[0], out[0]), out[1]] for out in spec.get("outputs", []))

    def build_text2img(self, prompt: str, negative: str = "", checkpoint: str = "sd_xl_base_1.0.safetensors",
                       width: int = 1024, height: int = 1024, steps: int = 25, cfg: float = 7.0,
                       seed: int = 42) -> Dict[str, Any]:
        """Rakit graf text-to-image (checkpoint->CLIP->KSampler->Save).

        Args: prompt positif; negative; checkpoint; width/height latent;
        steps/cfg/seed sampling. Return: dict graf node ComfyUI.
        """
        ckpt = self.add_checkpoint_loader(checkpoint)
        pos = self.add_clip_text_encode(prompt, ckpt)
        neg = self.add_clip_text_encode(negative, ckpt)
        latent = self.add_empty_latent(width, height)
        ksampler = self.add_ksampler(ckpt, pos, neg, latent, seed=seed, steps=steps, cfg=cfg)
        self.add_save_image(self.add_vae_decode(ksampler, ckpt))
        return self.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        """Kembalikan salinan dalam graf untuk dikirim ke ``POST /prompt``."""
        return json.loads(json.dumps(self.nodes))


class ControlNetConditioner:
    """Penyusun spesifikasi node ControlNet: pose/canny/depth/lineart.

    Pemetaan kind -> preprocessor: pose=Openpose, canny=CannyEdge,
    depth=DepthAnything, lineart=Lineart (lihat PREPROCESSORS).
    """

    PREPROCESSORS: Dict[str, Dict[str, Any]] = {
        "pose": {"class_type": "ControlNetOpenposePreprocessor",
                 "params": {"detect_hand": "enable", "detect_body": "enable", "detect_face": "enable"}},
        "canny": {"class_type": "CannyEdgePreprocessor", "params": {"low_threshold": 0.4, "high_threshold": 0.8}},
        "depth": {"class_type": "ControlNetDepthAnythingPreprocessor",
                  "params": {"ckpt_name": "depth_anything_v2_fp32.safetensors", "resolution": 512}},
        "lineart": {"class_type": "LineartPreprocessor", "params": {"coarse": "disable"}},
    }

    def __init__(self, control_net_name: str = "control_v11p_sd15_openpose.pth", strength: float = 0.85,
                 start_percent: float = 0.0, end_percent: float = 1.0) -> None:
        """Simpan parameter default ControlNet.

        Args: control_net_name file model; strength 0-2; start/end percent
        jendela aktif langkah 0..1.
        """
        self.control_net_name = control_net_name
        self.strength = strength
        self.start_percent = start_percent
        self.end_percent = end_percent

    def build_conditioning(self, kind: str, image_link: List[Any], positive_link: List[Any],
                           negative_link: List[Any], strength: Optional[float] = None) -> Dict[str, Any]:
        """Bangun paket node ControlNet untuk satu jenis kontrol.

        Args: kind pose|canny|depth|lineart; image_link gambar kontrol;
        positive/negative_link conditioning eksisting; strength override.
        Return: dict ``{"kind", "params", "nodes", "outputs"}``.
        """
        if kind not in self.PREPROCESSORS:
            raise ValueError(f"Jenis ControlNet tidak dikenal: {kind!r} (pilihan: {sorted(self.PREPROCESSORS)})")
        pre = self.PREPROCESSORS[kind]
        eff = self.strength if strength is None else strength
        params = dict(pre["params"])
        return {
            "kind": kind,
            "params": {"strength": eff, "start_percent": self.start_percent, "end_percent": self.end_percent,
                       "preprocessor": pre["class_type"], "preprocessor_params": params},
            "nodes": [
                {"id": "cn_pre", "class_type": pre["class_type"],
                 "inputs": {**params, "image": image_link}, "title": f"Preproc {kind}"},
                {"id": "cn_net", "class_type": "ControlNetLoader",
                 "inputs": {"control_net_name": self.control_net_name}, "title": "Load ControlNet"},
                {"id": "cn_apply", "class_type": "ControlNetApplyAdvanced",
                 "inputs": {"positive": positive_link, "negative": negative_link, "control_net": ["cn_net", 0],
                            "image": ["cn_pre", 0], "strength": eff, "start_percent": self.start_percent,
                            "end_percent": self.end_percent}, "title": "Apply ControlNet"},
            ],
            "outputs": [["cn_apply", 0], ["cn_apply", 1]],
        }


class IPAdapterInjector:
    """Penyusun spesifikasi node IP-Adapter untuk konsistensi gaya/karakter (Teknik 11.2)."""

    def __init__(self, preset: str = "PLUS (high strength)", weight: float = 0.8,
                 weight_type: str = "style and composition") -> None:
        """Simpan konfigurasi default IP-Adapter (preset/weight/weight_type)."""
        self.preset = preset
        self.weight = weight
        self.weight_type = weight_type

    def build_spec(self, model_link: List[Any], image_link: List[Any], weight: Optional[float] = None) -> Dict[str, Any]:
        """Bangun paket node IPAdapterUnifiedLoader + IPAdapter.

        Args: model_link dari checkpoint; image_link referensi; weight bobot.
        Return: dict ``{"kind", "params", "nodes", "outputs"}`` (model terkondisi).
        """
        eff = self.weight if weight is None else weight
        return {
            "kind": "ipadapter",
            "params": {"preset": self.preset, "weight": eff, "weight_type": self.weight_type},
            "nodes": [
                {"id": "ipa_load", "class_type": "IPAdapterUnifiedLoader",
                 "inputs": {"model": model_link, "preset": self.preset}, "title": "Load IP-Adapter"},
                {"id": "ipa_apply", "class_type": "IPAdapter",
                 "inputs": {"model": model_link, "ipadapter": ["ipa_load", 0], "image": image_link,
                            "weight": eff, "weight_type": self.weight_type, "combine_embeds": "concat",
                            "start_at": 0.0, "end_at": 1.0, "embeds_scaling": "V only"}, "title": "Apply IP-Adapter"},
            ],
            "outputs": [["ipa_apply", 0]],
        }


class ComfyUIClient:
    """Klien HTTP ComfyUI (queue -> poll history -> ambil gambar) via urllib."""

    def __init__(self, base_url: str = "http://127.0.0.1:8183", timeout: float = 30.0,
                 poll_interval: float = 0.5, client_id: str = "kilo-swarm-creative") -> None:
        """Simpan konfigurasi koneksi (tanpa membuka koneksi).

        Args: base_url server; timeout HTTP; poll_interval history; client_id.
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.client_id = client_id

    def _open(self, url: str, data: Optional[bytes] = None) -> bytes:
        """Request HTTP via urllib; return body bytes (data=None -> GET).

        Raises: ComfyUIError bila koneksi gagal / status bukan 2xx.
        """
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ComfyUIError(f"Gagal menghubungi ComfyUI di {url}: {exc}") from exc

    def _get_json(self, path: str) -> Any:
        """GET path relatif dan parse JSON."""
        return json.loads(self._open(f"{self.base_url}{path}").decode("utf-8"))

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Any:
        """POST payload JSON ke path relatif dan parse respons."""
        return json.loads(self._open(f"{self.base_url}{path}", data=json.dumps(payload).encode("utf-8")).decode("utf-8"))

    def check_connection(self) -> bool:
        """Cek server hidup lewat ``GET /system_stats`` (True bila sehat)."""
        try:
            stats = self._get_json("/system_stats")
            return isinstance(stats, dict) and "system" in stats
        except ComfyUIError:
            return False

    def queue_prompt(self, workflow: Dict[str, Any]) -> str:
        """Masukkan graf workflow ke antrian eksekusi; return ``prompt_id``.

        Raises: ComfyUIError bila server menolak workflow/tidak terjangkau.
        """
        resp = self._post_json("/prompt", {"prompt": workflow, "client_id": self.client_id})
        if "prompt_id" not in resp:
            raise ComfyUIError(f"Respons /prompt tanpa prompt_id: {resp}")
        return resp["prompt_id"]

    def poll_history(self, prompt_id: str, timeout: float = 300.0) -> Dict[str, Any]:
        """Tunggu prompt muncul di ``/history/<id>``; return entri history.

        Args: prompt_id dari ``queue_prompt``; timeout detik.
        Raises: ComfyUIError bila melebihi timeout.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            hist = self._get_json(f"/history/{prompt_id}")
            if prompt_id in hist:
                return hist[prompt_id]
            time.sleep(self.poll_interval)
        raise ComfyUIError(f"Timeout menunggu history untuk prompt {prompt_id}")

    def fetch_image(self, filename: str, subfolder: str = "", img_type: str = "output") -> bytes:
        """Unduh bytes gambar hasil render dari endpoint ``/view``."""
        query = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": img_type})
        return self._open(f"{self.base_url}/view?{query}")

    def generate(self, workflow: Dict[str, Any], output_dir: Optional[str] = None,
                 timeout: float = 300.0) -> List[Dict[str, Any]]:
        """Pipeline penuh: queue -> poll -> unduh (dan simpan) gambar.

        Args: workflow graf; output_dir penyimpanan (None=tidak tulis file);
        timeout polling. Return: list dict ``{"filename","subfolder","path",
        "bytes"}``. Raises: ComfyUIError bila gagal/tanpa output.
        """
        prompt_id = self.queue_prompt(workflow)
        entry = self.poll_history(prompt_id, timeout=timeout)
        results: List[Dict[str, Any]] = []
        for node_out in entry.get("outputs", {}).values():
            for img in node_out.get("images", []):
                data = self.fetch_image(img.get("filename", ""), img.get("subfolder", ""), img.get("type", "output"))
                item: Dict[str, Any] = {"filename": img.get("filename", ""), "subfolder": img.get("subfolder", ""),
                                        "bytes": data, "path": None}
                if output_dir:
                    import os
                    os.makedirs(output_dir, exist_ok=True)
                    item["path"] = os.path.join(output_dir, item["filename"])
                    with open(item["path"], "wb") as fh:
                        fh.write(data)
                results.append(item)
        if not results:
            raise ComfyUIError(f"Prompt {prompt_id} selesai tanpa output gambar")
        return results


class LocalSimClient(ComfyUIClient):
    """Simulasi server ComfyUI murni-Python (pengujian tanpa jaringan).

    Endpoint /prompt, /history/<id>, /view, /system_stats dilayani dari memori;
    gambar dari ``generate_png_bytes``. Tiap prompt butuh ``poll_rounds``
    polling sebelum selesai (mensimulasikan render).
    """

    def __init__(self, poll_rounds: int = 2, width: int = 32, height: int = 24, seed: int = 7) -> None:
        """Siapkan state simulasi: poll_rounds, dimensi PNG, seed gambar."""
        super().__init__()
        self.poll_rounds = max(1, poll_rounds)
        self.width, self.height, self.seed = width, height, seed
        self._queue_seq = 0
        self._poll_counts: Dict[str, int] = {}
        self._history: Dict[str, Dict[str, Any]] = {}

    def _open(self, url: str, data: Optional[bytes] = None) -> bytes:
        """Layani request simulasi dari memori (tanpa socket)."""
        path = url.replace(self.base_url, "").split("?")[0]
        if path == "/prompt":
            self._queue_seq += 1
            prompt_id = f"sim-{self._queue_seq:06d}"
            self._poll_counts[prompt_id] = 0
            return json.dumps({"prompt_id": prompt_id, "number": self._queue_seq,
                               "node_errors": {}}).encode("utf-8")
        if path.startswith("/history/"):
            prompt_id = path.split("/history/")[-1]
            count = self._poll_counts.get(prompt_id, 0) + 1
            self._poll_counts[prompt_id] = count
            if count >= self.poll_rounds:
                fname = f"sim_{prompt_id}.png"
                self._history[prompt_id] = {
                    "prompt": [],
                    "outputs": {"1": {"images": [{"filename": fname, "subfolder": "", "type": "output"}]}},
                    "status": {"completed": True},
                }
                return json.dumps({prompt_id: self._history[prompt_id]}).encode("utf-8")
            return json.dumps({}).encode("utf-8")
        if path == "/view":
            fname = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("filename", ["sim.png"])[0]
            return generate_png_bytes(self.width, self.height, seed=self.seed + sum(ord(c) for c in fname))
        if path == "/system_stats":
            return json.dumps({"system": {"os": "sim", "ram_total": 0}, "devices": []}).encode("utf-8")
        raise ComfyUIError(f"Endpoint simulasi tidak dikenal: {path}")
