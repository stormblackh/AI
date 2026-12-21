"""
Pengikatan Status Dua-Arah UI↔Agen + Inspektor Elemen Visual.

Rencana Upgrade — Aspek 14 (Interactive Generative UI & Live Artifact Canvas),
Teknik 14.2: Bidirectional UI-to-Agent State Binding
Teknik 14.10: Visual DOM Element Inspector for User Feedback

Isi modul:
- ``Binding`` / ``binding_schema``: skema pengikatan element-id ↔ state-key
  beserta event dan transformasi nilai (number/string/boolean/json).
- ``bridge_js``: generator snippet jembatan JS postMessage yang mengirim
  delta status dari elemen kanvas (input/slider/tombol) ke agen induk, dan
  ``apply_state_js`` untuk arah sebaliknya (agen → UI).
- ``AgentStateStore``: penyimpanan status sisi-agen yang menerapkan delta
  dengan validasi, riwayat perubahan, dan langganan (subscriber).
- Teknik 14.10: ``annotate_elements`` (data-agent-id), ``inspector_js``
  (klik → payload JSON), dan ``highlight_overlay_css`` (CSS sorotan).

Murni Python stdlib; tanpa jaringan saat import.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = [
    "Binding", "binding_schema", "bridge_js", "apply_state_js",
    "AgentStateStore", "annotate_elements", "inspector_js",
    "highlight_overlay_css", "build_feedback_payload",
]

# ---------------------------------------------------------------- Teknik 14.2

VALID_EVENTS = ("input", "change", "click")
VALID_TRANSFORMS = ("string", "number", "boolean", "json")
VALID_DIRECTIONS = ("to_agent", "from_agent", "both")


@dataclass
class Binding:
    """Satu aturan pengikatan: elemen UI ↔ kunci status agen.

    :param element_id: atribut ``id`` elemen HTML di kanvas.
    :param state_key: kunci status pada ``AgentStateStore``.
    :param event: DOM event pemicu (input/change/click).
    :param transform: cara mengubah nilai teks DOM menjadi nilai Python-like.
    :param direction: arah aliran data (to_agent/from_agent/both).
    """

    element_id: str
    state_key: str
    event: str = "input"
    transform: str = "number"
    direction: str = "both"

    def validate(self) -> List[str]:
        """Validasi aturan; kembalikan daftar galat (kosong = valid)."""
        errs = []
        if not re.fullmatch(r"[A-Za-z][\w\-:]*", self.element_id or ""):
            errs.append("element_id tidak valid: %r" % self.element_id)
        if not re.fullmatch(r"[A-Za-z_][\w\-\.]*", self.state_key or ""):
            errs.append("state_key tidak valid: %r" % self.state_key)
        if self.event not in VALID_EVENTS:
            errs.append("event harus salah satu %s" % (VALID_EVENTS,))
        if self.transform not in VALID_TRANSFORMS:
            errs.append("transform harus salah satu %s" % (VALID_TRANSFORMS,))
        if self.direction not in VALID_DIRECTIONS:
            errs.append("direction harus salah satu %s" % (VALID_DIRECTIONS,))
        return errs


def binding_schema(bindings: List[Binding]) -> Dict[str, Any]:
    """Susun skema pengikatan (JSON-serializable) untuk diserahkan ke JS."""
    schema = {"version": 1, "bindings": []}
    for b in bindings:
        errs = b.validate()
        if errs:
            raise ValueError("; ".join(errs))
        schema["bindings"].append({
            "elementId": b.element_id, "stateKey": b.state_key,
            "event": b.event, "transform": b.transform,
            "direction": b.direction,
        })
    return schema


_BRIDGE_JS = """<script>
/* Jembatan dua-arah UI -> Agen (postMessage) berdasarkan skema binding. */
(function () {
  var SCHEMA = __SCHEMA__;
  function coerce(raw, transform) {
    if (transform === 'number') { var n = parseFloat(raw); return isNaN(n) ? null : n; }
    if (transform === 'boolean') { return raw === true || raw === 'true' || raw === 'on'; }
    if (transform === 'json') { try { return JSON.parse(raw); } catch (e) { return null; } }
    return String(raw);
  }
  SCHEMA.bindings.forEach(function (b) {
    if (b.direction === 'from_agent') { return; }
    var el = document.getElementById(b.elementId);
    if (!el) { return; }
    el.addEventListener(b.event, function () {
      var raw = (b.event === 'click') ? (el.dataset.pressed === '1')
                                      : (el.type === 'checkbox' ? el.checked : el.value);
      if (b.event === 'click') { el.dataset.pressed = raw ? '0' : '1'; }
      parent.postMessage({type: 'agent_state_delta', key: b.stateKey,
                          value: coerce(raw, b.transform), elementId: b.elementId,
                          event: b.event, ts: Date.now()}, '*');
    });
  });
  window.addEventListener('message', function (ev) {
    var m = ev.data;
    if (!m || m.type !== 'agent_state_apply') { return; }
    SCHEMA.bindings.forEach(function (b) {
      if (b.stateKey !== m.key || b.direction === 'to_agent') { return; }
      var el = document.getElementById(b.elementId);
      if (!el) { return; }
      if (el.type === 'checkbox') { el.checked = !!m.value; }
      else { el.value = m.value; }
    });
  });
})();
</script>"""


def bridge_js(bindings: List[Binding]) -> str:
    """Generator snippet jembatan JS postMessage untuk daftar pengikatan."""
    schema = binding_schema(bindings)
    return _BRIDGE_JS.replace(
        "__SCHEMA__", json.dumps(schema, ensure_ascii=False))


def apply_state_js(state_key: str, value: Any) -> str:
    """Snippet JS sisi induk: dorong nilai status agen ke dalam kanvas."""
    return ("window.agentFrame = window.agentFrame || document.querySelector"
            "('.agent-canvas-frame');"
            "agentFrame && agentFrame.contentWindow.postMessage("
            "{type: 'agent_state_apply', key: %s, value: %s}, '*');"
            % (json.dumps(state_key), json.dumps(value)))


def coerce_value(raw: Any, transform: str) -> Any:
    """Penerapan transformasi nilai di sisi Python (cermin JS ``coerce``)."""
    if transform == "number":
        try:
            return float(raw) if "." in str(raw) else int(str(raw))
        except (TypeError, ValueError):
            return None
    if transform == "boolean":
        return raw is True or str(raw).lower() in ("true", "on", "1")
    if transform == "json":
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return None
    return str(raw)


class AgentStateStore:
    """Penyimpanan status sisi-agen yang menerapkan delta dari kanvas.

    Delta datang dari event postMessage kanvas (sudah dibaca oleh lapisan
    integrasi) lalu di-apply dengan validasi transform + riwayat audit.
    """

    def __init__(self, initial: Optional[Dict[str, Any]] = None) -> None:
        self._state: Dict[str, Any] = dict(initial or {})
        self._transforms: Dict[str, str] = {}
        self._history: List[Dict[str, Any]] = []
        self._subscribers: List[Callable[[str, Any, Any], None]] = []

    def register(self, bindings: List[Binding]) -> None:
        """Daftarkan peta kunci → transform dari skema pengikatan."""
        for b in bindings:
            errs = b.validate()
            if errs:
                raise ValueError("; ".join(errs))
            self._transforms[b.state_key] = b.transform

    def apply_delta(self, delta: Dict[str, Any]) -> Tuple[bool, str]:
        """Terapkan satu delta ``{key, value, elementId?, event?}``.

        :return: tuple (berhasil, pesan).
        """
        key = delta.get("key")
        if not key or not isinstance(key, str):
            return False, "delta tanpa 'key' yang valid"
        transform = self._transforms.get(key, "string")
        value = coerce_value(delta.get("value"), transform)
        if transform == "number" and value is None:
            return False, "nilai %r bukan angka untuk kunci %r" % (
                delta.get("value"), key)
        old = self._state.get(key)
        self._state[key] = value
        self._history.append({
            "key": key, "old": old, "new": value, "ts": delta.get("ts"),
            "elementId": delta.get("elementId"), "event": delta.get("event"),
        })
        for cb in list(self._subscribers):
            cb(key, old, value)
        return True, "kunci %r diperbarui" % key

    def apply_postmessage(self, message: Dict[str, Any]) -> List[Tuple[bool, str]]:
        """Terapkan pesan postMessage mentah (delta tunggal atau batch)."""
        if message.get("type") != "agent_state_delta":
            return [(False, "tipe pesan tidak dikenal: %r" % message.get("type"))]
        return [self.apply_delta(message)]

    def get(self, key: str, default: Any = None) -> Any:
        """Ambil nilai status saat ini."""
        return self._state.get(key, default)

    @property
    def state(self) -> Dict[str, Any]:
        """Salinan status saat ini."""
        return dict(self._state)

    @property
    def history(self) -> List[Dict[str, Any]]:
        """Riwayat perubahan (audit trail)."""
        return list(self._history)

    def subscribe(self, callback: Callable[[str, Any, Any], None]) -> None:
        """Langganan perubahan: callback(key, nilai_lama, nilai_baru)."""
        self._subscribers.append(callback)


# --------------------------------------------------------------- Teknik 14.10

_ID_RE_TMPL = r'(<[^>]*?\bid="%s"[^>]*?)>'


def annotate_elements(html_text: str,
                      mapping: Dict[str, str]) -> str:
    """Tambahkan atribut ``data-agent-id`` pada elemen ber-ID tertentu.

    :param html_text: HTML kanvas.
    :param mapping: peta ``element_id -> agent_id`` yang mudah disebut agen.
    :return: HTML dengan anotasi (elemen tanpa ID dibiarkan).
    """
    out = html_text
    for element_id, agent_id in mapping.items():
        pattern = _ID_RE_TMPL % re.escape(element_id)
        out, n = re.subn(
            pattern, r'\1 data-agent-id="%s">' % agent_id, out, count=1)
        if n == 0:
            # fallback: elemen pertama dengan class selector sederhana
            out = out.replace("<body", '<body data-agent-id="%s"' % agent_id, 1) \
                if element_id == "body" else out
    return out


_INSPECTOR_JS = """<script>
/* Inspektor visual: klik elemen -> payload JSON balik ke agen. */
(function () {
  var last = null;
  document.addEventListener('click', function (ev) {
    var el = ev.target.closest('[data-agent-id]');
    if (!el) { return; }
    ev.preventDefault(); ev.stopPropagation();
    var r = el.getBoundingClientRect();
    if (last) { last.classList.remove('agent-inspect-focus'); }
    el.classList.add('agent-inspect-focus'); last = el;
    var payload = {
      type: 'agent_element_feedback',
      agentId: el.getAttribute('data-agent-id'),
      domId: el.id || null,
      tag: el.tagName.toLowerCase(),
      role: el.getAttribute('role'),
      text: (el.innerText || '').trim().slice(0, 280),
      rect: {x: Math.round(r.x), y: Math.round(r.y),
             w: Math.round(r.width), h: Math.round(r.height)},
      attrs: Object.fromEntries(Array.from(el.attributes).map(function (a) {
        return [a.name, a.value.slice(0, 120)];
      })),
      ts: Date.now()
    };
    parent.postMessage(payload, '*');
  }, true);
})();
</script>"""


def inspector_js() -> str:
    """Snippet inspektor: klik elemen ber-``data-agent-id`` → postMessage."""
    return _INSPECTOR_JS


def highlight_overlay_css(color: str = "#2563eb") -> str:
    """CSS sorotan overlay untuk elemen yang dapat di-inspect/di-revisi."""
    return (
        "<style>[data-agent-id]{cursor:crosshair;position:relative}"
        "[data-agent-id]:hover{outline:2px dashed %(c)s;outline-offset:2px}"
        ".agent-inspect-focus{outline:3px solid %(c)s !important;"
        "box-shadow:0 0 0 6px %(c)s33;border-radius:4px}</style>"
    ) % {"c": color}


def build_feedback_payload(agent_id: str, tag: str, text: str,
                           rect: Optional[Dict[str, int]] = None,
                           dom_id: Optional[str] = None) -> Dict[str, Any]:
    """Bangun payload umpan balik elemen di sisi Python (untuk pengujian/log).

    Ini cermin dari payload yang dikirim ``inspector_js`` di browser,
    sehingga pipeline agen dapat diuji tanpa peramban.
    """
    return {
        "type": "agent_element_feedback", "agentId": agent_id,
        "domId": dom_id, "tag": tag.lower(), "text": text.strip()[:280],
        "rect": rect or {"x": 0, "y": 0, "w": 0, "h": 0},
    }
