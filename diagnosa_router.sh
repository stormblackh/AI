#!/usr/bin/env bash
# diagnosa_router.sh — diagnosis cepat router swarm N-AI + upstream NVIDIA
# Pakai:  bash diagnosa_router.sh [router_key]
# Taruh di folder AI-swarm, jalankan dari dalam folder itu.
set -u

ROUTER="${SWARM_ROUTER_URL:-http://127.0.0.1:8100}"
KEY="${1:-${SWARM_ROUTER_KEY:-sw-a1f964b4e63639bba285e2a0b96c39bb}}"
NV_ENDPOINT="${NV_ENDPOINT:-https://integrate.api.nvidia.com/v1/models}"

say(){ printf '\n=== %s ===\n' "$*"; }

say "1. Health router ($ROUTER)"
h1=$(curl -s -o /tmp/diag_health.json -w '%{http_code}' -m 8 "$ROUTER/health" 2>/dev/null || echo FAIL)
echo "HTTP: $h1"
head -c 300 /tmp/diag_health.json 2>/dev/null; echo
[ "$h1" = "200" ] || echo "[!] Router tidak sehat -> jalankan: ./swarmctl.sh restart"

say "2. Auth /v1/models (key router)"
h2=$(curl -s -o /tmp/diag_models.json -w '%{http_code}' -m 8 \
     -H "Authorization: Bearer $KEY" "$ROUTER/v1/models" 2>/dev/null || echo FAIL)
n=$(grep -o '"id"' /tmp/diag_models.json 2>/dev/null | wc -l)
echo "HTTP: $h2 | jumlah model terdaftar: $n"
if [ "$h2" = "401" ]; then
  echo "[!] Key router DITOLAK -> Kilo yang pakai key salah tidak akan bisa chat."
  echo "    Pastikan apiKey di config Kilo = sw-... (hardcoded), bukan {env:...}, lalu Reload Window."
fi

say "3. Chat completion kecil (batas 120s) — ukur kecepatan router"
start=$(date +%s)
h3=$(curl -s -o /tmp/diag_chat.json -w '%{http_code}' -m 120 \
     -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
     -d '{"model":"N_ai","messages":[{"role":"user","content":"balas satu kata: pong"}],"max_tokens":16}' \
     "$ROUTER/v1/chat/completions" 2>/dev/null || echo FAIL)
dur=$(( $(date +%s) - start ))
echo "HTTP: $h3 | durasi: ${dur}s"
head -c 400 /tmp/diag_chat.json 2>/dev/null; echo
if [ "$h3" != "200" ]; then
  echo "[!] Chat gagal — baca body error di atas (400=upstream menolak, 401=key salah, FAIL=timeout/router mati)."
fi
if [ "$dur" -gt 60 ]; then
  echo "[!] LAMBAT (${dur}s) — rantai retry router terlalu panjang (key/model mati diputar semua)."
  echo "    Hapus key mati (bagian 4) dan/atau pangkas timeout retry di nvidia_key_router.py."
fi

say "4. Test tiap key NVIDIA (dicari di .env / .env.* / *.env)"
keys=$(grep -hoE 'nvapi-[A-Za-z0-9._-]+' .env .env.* *.env 2>/dev/null | sort -u)
if [ -z "$keys" ]; then
  echo "Tidak menemukan key 'nvapi-...' di file .env."
  echo "Cari manual lokasi key:  grep -rn 'nvapi-' --include='*.env' .  (atau cek cara router memuat key)"
else
  i=0; bad=0
  while IFS= read -r k; do
    i=$((i+1))
    kc=$(curl -s -o /dev/null -w '%{http_code}' -m 15 \
         -H "Authorization: Bearer $k" "$NV_ENDPOINT" 2>/dev/null || echo FAIL)
    if [ "$kc" = "200" ]; then st="OK"; else st="GAGAL(HTTP $kc) -> hapus dari daftar key"; bad=$((bad+1)); fi
    echo "key#$i (...${k: -4}): $st"   # hanya 4 digit akhir, key tidak diprint penuh
  done <<< "$keys"
  [ "$bad" -gt 0 ] && echo "[!] $bad key mati/kadaluarsa — setiap request yang muter ke key itu memakan timeout (sumber 'thinking' panjang)."
fi

say "5. Ringkasan & langkah lanjut"
echo "- Health: $h1 | Auth models: $h2 | Chat: $h3 (${dur}s)"
echo "- Urutan perbaikan:"
echo "  1) Hapus key NVIDIA yang GAGAL dari config router, lalu: ./swarmctl.sh restart"
echo "  2) Pastikan config Kilo baru (apiKey hardcoded sw-...) terpasang + Reload Window (Ctrl+Shift+P)"
echo "  3) Ulangi chat kecil: bash diagnosa_router.sh  — harus cepat (<60s, idealnya <15s)"
echo "  4) Kalau masih >60s, kirim output ini ke aku untuk dibuatkan patch 'global deadline':"
echo "     grep -n -iE 'timeout|retry|max_attempt|deadline' nvidia_key_router.py | head -40"
