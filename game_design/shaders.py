"""
Sintesis Shader & Material Prosedural (GLSL/HLSL).

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation), Teknik 16.5: Shader & Procedural Material Code Synthesis —
pustaka template GLSL (air gerstner-ish normal scroll, api noise + color
ramp, toon, dissolve, tekstur prosedural fbm), ShaderSynth param -> source
GLSL fragment valid dengan deklarasi uniform, transliterasi varian HLSL,
dan validasi opsional via wrapper binari glslangValidator (jalur murni
tetap tersedia lewat syntax_check).
"""
from __future__ import annotations

import re
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

# Kerangka template fragment shader: deklarasi uniform disuntikkan di __DECLS__,
# jumlah oktaf fbm di __OCTAVES__, badan shader per template di _BODIES.
_TEMPLATE = """// Dibangkitkan oleh game_design.shaders (Teknik 16.5)
precision mediump float;
__DECLS__
out vec4 fragColor;

float hash21(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vnoise(vec2 p){
    vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i); float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0)); float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float fbm(vec2 p){
    float v = 0.0; float a = 0.5;
    for (int i = 0; i < __OCTAVES__; i++) { v += a * vnoise(p); p *= 2.0; a *= 0.5; }
    return v;
}

void main(){
    vec2 uv = gl_FragCoord.xy / u_resolution;
    __BODY__
}
"""

# Parameter default per template (nama -> nilai bawaan; tipe uniform disimpulkan).
_PARAMS: Dict[str, Dict[str, object]] = {
    "water": {"u_time": 0.0, "u_speed": 0.8, "u_wave_scale": 6.0,
              "u_specular": 1.0, "u_opacity": 0.95, "u_resolution": (1280.0, 720.0)},
    "fire": {"u_time": 0.0, "u_speed": 1.2, "u_intensity": 1.0,
             "u_resolution": (1280.0, 720.0)},
    "toon": {"u_color": (0.9, 0.6, 0.2), "u_toon_threshold": 0.5,
             "u_outline": 0.8, "u_resolution": (1280.0, 720.0)},
    "dissolve": {"u_progress": 0.4, "u_edge_width": 0.08,
                 "u_color": (0.8, 0.8, 0.85), "u_resolution": (1280.0, 720.0)},
    "fbm_texture": {"u_scale": 5.0, "u_color_a": (0.1, 0.3, 0.1),
                    "u_color_b": (0.55, 0.45, 0.2), "u_color_c": (0.05, 0.05, 0.08),
                    "u_resolution": (1280.0, 720.0)},
}

# Badan main() per template — semua uniform di _PARAMS dipakai (valid GLSL ES).
_BODIES: Dict[str, str] = {
    "water": """
    // Air: dua lapis fbm bergulir (gerstner-ish) -> normal -> spekular.
    vec2 p1 = uv * u_wave_scale + vec2(u_time * u_speed, 0.0);
    vec2 p2 = uv * u_wave_scale - vec2(u_time * u_speed * 0.7, u_time * 0.15);
    float h = (fbm(p1) + fbm(p2)) * 0.5;
    float e = 0.02;
    float hx = fbm((uv + vec2(e, 0.0)) * u_wave_scale + vec2(u_time * u_speed, 0.0));
    float hy = fbm((uv + vec2(0.0, e)) * u_wave_scale - vec2(u_time * u_speed * 0.7, 0.0));
    vec3 n = normalize(vec3(h - hx, h - hy, 0.35));
    vec3 deep = vec3(0.0, 0.08, 0.22);
    vec3 shallow = vec3(0.10, 0.45, 0.60);
    vec3 col = mix(deep, shallow, smoothstep(0.2, 0.8, h));
    vec3 lightdir = normalize(vec3(0.3, 0.5, 0.8));
    col += pow(max(dot(n, lightdir), 0.0), 24.0) * u_specular;
    fragColor = vec4(col, u_opacity);""",
    "fire": """
    // Api: fbm digulir ke atas + color ramp tiga warna.
    float n = fbm(uv * vec2(3.0, 4.0) + vec2(0.0, -u_time * u_speed));
    float shape = clamp(uv.y + (n - 0.5) * 0.55, 0.0, 1.0);
    vec3 c_core = vec3(1.0, 0.92, 0.35);
    vec3 c_mid = vec3(0.95, 0.30, 0.03);
    vec3 c_tip = vec3(0.08, 0.0, 0.0);
    vec3 col = shape < 0.5 ? mix(c_mid, c_core, shape * 2.0) : mix(c_core, c_tip, (shape - 0.5) * 2.0);
    float alpha = smoothstep(1.0, 0.35, shape) * u_intensity;
    fragColor = vec4(col, alpha);""",
    "toon": """
    // Toon/shading sel: fbm sebagai pengganti pencahayaan + outline tepi.
    float d = fbm(uv * 8.0) * 0.35 + 0.5;
    float lit = step(u_toon_threshold, d);
    vec3 col = u_color * (0.45 + 0.55 * lit);
    float e = 0.03;
    float gx = fbm((uv + vec2(e, 0.0)) * 8.0) - fbm((uv - vec2(e, 0.0)) * 8.0);
    float gy = fbm((uv + vec2(0.0, e)) * 8.0) - fbm((uv - vec2(0.0, e)) * 8.0);
    float outline = step(0.25, length(vec2(gx, gy))) * u_outline;
    fragColor = vec4(mix(col, vec3(0.05, 0.05, 0.08), outline), 1.0);""",
    "dissolve": """
    // Dissolve: fbm sebagai mask + rim terbakar di tepi progres.
    float n = fbm(uv * 5.0);
    float mask = step(u_progress, n);
    float rim = smoothstep(u_progress, u_progress + u_edge_width, n);
    vec3 col = u_color * mask + vec3(1.0, 0.5, 0.1) * (1.0 - rim) * (1.0 - mask) * 2.0;
    fragColor = vec4(col, mask);""",
    "fbm_texture": """
    // Tekstur prosedural: fbm dua skala + grain halus.
    float b1 = fbm(uv * u_scale);
    float b2 = fbm(uv * u_scale * 2.3 + 7.7);
    vec3 col = mix(u_color_a, u_color_b, smoothstep(0.2, 0.8, b1));
    col = mix(col, u_color_c, b2 * 0.5);
    col *= 0.85 + 0.15 * vnoise(uv * u_scale * 16.0);
    fragColor = vec4(col, 1.0);""",
}


def _decl_for(name: str, default: object) -> str:
    """Baris deklarasi uniform GLSL dari nama + nilai bawaan (inferensi tipe)."""
    if isinstance(default, bool):
        return f"uniform bool {name};"
    if isinstance(default, int):
        return f"uniform int {name};"
    if isinstance(default, float):
        return f"uniform float {name};"
    if isinstance(default, (tuple, list)):
        n = len(default)
        if n in (2, 3, 4):
            return f"uniform vec{n} {name};"
    if isinstance(default, str):
        return f"uniform sampler2D {name};"
    return f"uniform float {name};"


class ShaderSynth:
    """Sintesis shader dari template + dict parameter pengguna."""

    def __init__(self, octaves: int = 4) -> None:
        self.octaves = max(1, min(8, int(octaves)))

    def synthesize(self, name: str, params: Optional[Dict[str, object]] = None) -> str:
        """Bangun source GLSL fragment valid untuk template `name`."""
        if name not in _BODIES:
            raise KeyError(f"template shader tak dikenal: {name} (pilihan: {sorted(_BODIES)})")
        merged: Dict[str, object] = dict(_PARAMS[name])
        merged.update(params or {})
        decls = "\n".join(_decl_for(k, v) for k, v in sorted(merged.items()))
        # Uniform u_* yang dipakai badan tapi lupa dideklarasikan -> deklarasi float.
        used = set(re.findall(r"u_[a-zA-Z0-9_]+", _BODIES[name]))
        for u in sorted(used - set(merged)):
            decls += f"\nuniform float {u};"
        src = (_TEMPLATE.replace("__DECLS__", decls)
               .replace("__OCTAVES__", str(self.octaves))
               .replace("__BODY__", _BODIES[name]))
        ok, err = self.syntax_check(src)
        if not ok:
            raise ValueError(f"shader tersintesis tidak valid: {err}")
        return src

    # ------------------------------------------------------------------
    # Transliterasi GLSL -> HLSL (perubahan leksikal pada bawaan umum).
    # ------------------------------------------------------------------
    def to_hlsl(self, name: str, params: Optional[Dict[str, object]] = None) -> str:
        """Transliterasi source GLSL hasil synthesize menjadi varian HLSL."""
        src = self.synthesize(name, params)
        rules: List[Tuple[str, str]] = [
            ("precision mediump float;", "// HLSL: presisi implisit"),
            ("out vec4 fragColor;", "float4 fragColor;"),
            ("gl_FragCoord", "input.pos"),
            ("vec2", "float2"), ("vec3", "float3"), ("vec4", "float4"),
            ("mat2", "float2x2"), ("mat3", "float3x3"), ("mat4", "float4x4"),
            ("fract(", "frac("), ("mix(", "lerp("), ("mod(", "fmod("),
            ("texture2D(", "tex2D("),
            ("uniform ", ""),  # konstanta global HLSL tanpa kata 'uniform'
        ]
        for a, b in rules:
            src = src.replace(a, b)
        # main() GLSL -> PSMain HLSL dengan input SV_Position + return.
        src = src.replace("void main(){", "float4 PSMain(PS_INPUT input) : SV_Target\n{")
        header = ("struct PS_INPUT\n{\n    float4 pos : SV_Position;\n};\n")
        src = header + src
        i = src.rfind("}")
        src = src[:i] + "    return fragColor;\n" + src[i:]
        return src

    # ------------------------------------------------------------------
    # Validasi.
    # ------------------------------------------------------------------
    def syntax_check(self, source: str) -> Tuple[bool, str]:
        """Pemeriksaan sintaks murni-python: keseimbangan kurung, main, uniform."""
        if source.count("{") != source.count("}"):
            return False, f"kurung kurawal tak seimbang ({source.count('{')} vs {source.count('}')})"
        if source.count("(") != source.count(")"):
            return False, "kurung biasa tak seimbang"
        if "void main()" not in source:
            return False, "tidak ada fungsi void main()"
        used = set(re.findall(r"\bu_[a-zA-Z0-9_]+\b", source))
        declared = set(re.findall(r"uniform\s+\w+\s+(u_[a-zA-Z0-9_]+)", source))
        missing = used - declared
        if missing:
            return False, f"uniform dipakai tapi tak dideklarasikan: {sorted(missing)}"
        return True, "ok"

    def validate(self, source: str, workdir: Optional[str] = None) -> Tuple[bool, str]:
        """Validasi via binari glslangValidator bila tersedia; fallback sintaks murni."""
        binary = shutil.which("glslangValidator")
        if not binary:
            ok, msg = self.syntax_check(source)
            hint = ("glslangValidator tidak ditemukan — hanya syntax_check murni. "
                    "Instal binari: 'apt install glslang-tools' / 'choco install glslang'.")
            return ok, f"{msg}; {hint}" if ok else msg
        import tempfile
        with tempfile.TemporaryDirectory(dir=workdir) as tmp:
            path = f"{tmp}/shader.frag"
            with open(path, "w", encoding="utf-8") as f:
                f.write(source)
            try:
                proc = subprocess.run([binary, path], capture_output=True,
                                      text=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired) as exc:
                return False, f"glslangValidator gagal dijalankan: {exc}"
            return proc.returncode == 0, (proc.stdout or proc.stderr or "")[-400:]
