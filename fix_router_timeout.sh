#!/usr/bin/env bash
# fix_router_timeout.sh — audit model NVIDIA, temukan yang MASIH HIDUP,
# tes jalur cepat lewat router, dan buat laporan untuk patch global-deadline.
# Pakai:  bash fix_router_timeout.sh [nvapi_key]
# (key otomatis diambil dari .env bila tidak diberikan)
set -u
cd "$(dirname "$0")"

ROUTER="${SWARM_ROUTER_URL:-http://127.0.0.1:8100}"
KEY="${SWARM_ROUTER_KEY:-sw-a1f964b4e63639bba285e2a0b96c39bb}"
NV="https://integrate.api.nvidia.com/v1"
RPT="LAPORAN_ROUTER.txt"
TMO=15    # detik maks per model (audit langsung)

say(){ printf '\n=== %s ===\n' "$*"; }
log(){ printf '%s\n' "$*" | tee -a "$RPT"; }

: > "$RPT"
log "LAPORAN ROUTER N-AI — $(date '+%Y-%m-%d %H:%M:%S')"
log "Router: $ROUTER | audit per model: timeout ${TMO}s"

NVKEY="${1:-$(grep -hoE 'nvapi-[A-Za-z0-9._-]+' .env .env.* *.env 2>/dev/null | head -1 || true)}"
[ -n "${NVKEY:-}" ] || { echo "[X] Key nvapi- tidak ditemukan di .env. Pakai: bash $0 nvapi-xxxx"; exit 1; }

# ---------------------------------------------------------------- 1. daftar model
say "1. Daftar model NVIDIA (langsung dari upstream)"
code=$(curl -s -m 15 -o /tmp/nv_models.json -w '%{http_code}' \
       -H "Authorization: Bearer $NVKEY" "$NV/models" 2>/dev/null || echo 000)
if [ "$code" != "200" ]; then
  echo "[X] Gagal ambil daftar model dari NVIDIA (HTTP $code). Coba lagi / cek jaringan."
  exit 1
fi
python3 -c 'import json; d=json.load(open("/tmp/nv_models.json")); print("\n".join(sorted(m["id"] for m in d.get("data",[]))))' > /tmp/nv_model_list.txt
n=$(grep -c . /tmp/nv_model_list.txt)
log "Model NVIDIA ditemukan: $n"

# ---------------------------------------------------------------- 2. audit per model
say "2. Test chat kecil per model (paralel 5, timeout ${TMO}s) — mohon tunggu..."
AUD="/tmp/nv_audit.$$"; rm -rf "$AUD"; mkdir -p "$AUD"
i=0
while IFS= read -r m; do
  [ -z "$m" ] && continue
  (
    out=$(curl -s -m "$TMO" -w '\n%{http_code} %{time_total}' \
          -H "Authorization: Bearer $NVKEY" -H 'Content-Type: application/json' \
          -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one word: pong\"}],\"max_tokens\":10}" \
          "$NV/chat/completions" 2>/dev/null)
    code=$(printf '%s' "$out" | tail -1 | awk '{print $1}')
    t=$(printf '%s' "$out" | tail -1 | awk '{print $2}')
    body=$(printf '%s' "$out" | sed '$d')
    if [ "$code" = "200" ]; then
      has=$(printf '%s' "$body" | python3 -c 'import json,sys
try:
    d=json.load(sys.stdin); c=d["choices"][0]["message"].get("content") or ""
    print("Y" if c.strip() else "N")
except Exception:
    print("N")' 2>/dev/null)
      [ "$has" = "Y" ] && st="WORKS" || st="EMPTY200"
    elif [ "$code" = "000" ] || [ -z "${code:-}" ]; then
      st="HANG"; t="-"
    else
      st="ERR$code"
    fi
    printf '%s|%s|%s\n' "$st" "$m" "$t" > "$AUD/$(printf '%s' "$m" | tr '/' '_').res"
  ) &
  i=$((i+1)); [ $((i % 5)) -eq 0 ] && wait
done < /tmp/nv_model_list.txt
wait
cat "$AUD"/*.res | sort > /tmp/nv_audit_all.txt
rm -rf "$AUD"

# ---------------------------------------------------------------- 3. ringkasan
say "3. Hasil audit"
log ""
log "--- WORKS (hidup & menjawab, urut tercepat) ---"
grep '^WORKS' /tmp/nv_audit_all.txt | sort -t'|' -k3 -g | tee -a "$RPT"
log ""
log "--- HANG (timeout — sumber stuck thinking) ---"
grep '^HANG' /tmp/nv_audit_all.txt | tee -a "$RPT" || echo "(tidak ada)"
log ""
log "--- ERROR / EMPTY (mati atau bukan model chat) ---"
{ grep -E '^(ERR|EMPTY)' /tmp/nv_audit_all.txt || echo "(tidak ada)"; } | tee -a "$RPT"

BEST=$(grep '^WORKS' /tmp/nv_audit_all.txt | sort -t'|' -k3 -g | head -1 | cut -d'|' -f2)
BEST2=$(grep '^WORKS' /tmp/nv_audit_all.txt | sort -t'|' -k3 -g | sed -n 2p | cut -d'|' -f2)

# ---------------------------------------------------------------- 4. tool-calling
say "4. Test tool-calling pada model tercepat (cek DEGRADED)"
for m in $BEST $BEST2; do
  [ -z "$m" ] && continue
  body=$(curl -s -m 25 \
        -H "Authorization: Bearer $NVKEY" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"Call the ping tool now\"}],\"max_tokens\":60,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"description\":\"reply pong\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]}" \
        "$NV/chat/completions" 2>/dev/null)
  if printf '%s' "$body" | grep -qi 'degraded'; then
    log "$m : DEGRADED (function-calling rusak di sisi NVIDIA)"
  elif printf '%s' "$body" | grep -q 'tool_calls'; then
    log "$m : TOOLS_OK (menjawab dengan tool_call)"
  elif printf '%s' "$body" | grep -q '"content"'; then
    log "$m : TOOLS_200_TAPI_TANPA_TOOLCALL (jawab teks saja — lihat LAPORAN)"
  else
    log "$m : TOOLS_GAGAL (body dipotong/lihat laporan)"
  fi
  printf '%s\n' "--- body $m ---" "$body" | head -c 600 >> "$RPT"; printf '\n' >> "$RPT"
done

# ---------------------------------------------------------------- 5. lewat router
say "5. Test lewat ROUTER dengan model tercepat (batas 60s)"
if [ -n "$BEST" ]; then
  start=$(date +%s)
  rcode=$(curl -s -m 60 -o /tmp/rtr_test.json -w '%{http_code}' \
        -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$BEST\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one word: pong\"}],\"max_tokens\":10}" \
        "$ROUTER/v1/chat/completions" 2>/dev/null || echo 000)
  rdur=$(( $(date +%s) - start ))
  log "Router + $BEST -> HTTP $rcode dalam ${rdur}s"
  head -c 300 /tmp/rtr_test.json 2>/dev/null | tee -a "$RPT"; printf '\n' | tee -a "$RPT"
else
  log "Tidak ada model NVIDIA yang WORKS — coba jalur OpenRouter (or_keys ada di router)."
fi

# ---------------------------------------------------------------- 6. config router
say "6. Pengaturan timeout/retry di nvidia_key_router.py (untuk patch)"
{ grep -n -iE 'timeout|retry|attempt|deadline' nvidia_key_router.py | head -40 || echo "(tidak ada yang cocok)"; } | tee -a "$RPT"
log ""
log "--- env knob yang dibaca router ---"
{ grep -oE '(SWARM|NV|ROUTER)_[A-Z_]+' nvidia_key_router.py | sort -u || echo "(tidak ada)"; } | tee -a "$RPT"

# ---------------------------------------------------------------- 7. kesimpulan
say "7. Kesimpulan & langkah berikut"
if [ -n "$BEST" ]; then
  log "MODEL TERCEPAT YANG HIDUP: $BEST"
  if [ "${rcode:-}" = "200" ] && [ "${rdur:-99}" -le 30 ]; then
    log ""
    log ">>> UNBLOCK CEPAT (tanpa nunggu patch): pakai model '$BEST' langsung di Kilo."
    log "    Tambah di config.json Kilo, dalam provider.swarm.models :"
    log '    "N_ai_fast": {'
    log "        \"name\": \"FAST ($BEST)\","
    log '        "tool_call": true, "attachment": true,'
    log '        "limit": { "context": 131072, "output": 8192 }'
    log '    }'
    log '    lalu ganti "model": "swarm/N_ai"  ->  "swarm/N_ai_fast"  dan Reload Window.'
  else
    log "    (Router tetap lambat walau modelnya hidup -> masalah di rantai retry router;"
    log "     kirim LAPORAN_ROUTER.txt untuk dibuatkan patch global-deadline.)"
  fi
else
  log "SEMUA model NVIDIA mati/hang -> kemungkinan insiden upstream NVIDIA."
  log "Solusi sementara: pakai model OpenRouter lewat router (daftar: curl -s -H"
  log "\"Authorization: Bearer $KEY\" $ROUTER/v1/models)"
fi
log ""
log "Laporan lengkap tersimpan: $RPT — kirim isinya ke aku untuk patch router"
log "(global deadline 180s + per-attempt 30s + max attempt + buang model non-chat dari rantai)."
