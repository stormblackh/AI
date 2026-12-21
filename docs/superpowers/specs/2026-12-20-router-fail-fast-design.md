# Desain: Fail-fast router N-AI

## Intent

Pastikan chat Kilo gagal dengan jelas dalam batas waktu singkat, bukan tampak
"thinking" selama puluhan menit saat kandidat upstream gagal, tanpa mengganti
routing N-AI yang dirancang untuk tugas beragam dengan satu model cepat saja.
Log saat ini menunjukkan request 404 karena model ID yang dipilih tidak ada di
config, serta request 400 setelah sekitar 12 menit; router saat ini dapat
mencoba hingga 8 kandidat dengan timeout baca sampai 240 detik per percobaan.

## Goals dan non-goals

- Batasi seluruh waktu satu chat, termasuk streaming, auto-continue, dan
  percobaan failover, sekitar 150 detik.
- Batasi satu percobaan upstream sekitar 30 detik dan jumlah percobaan agar total
  waktu tetap dalam batas.
- Pertahankan routing dinamis, prioritas role, vision, dan tool N-AI; jangan
  mengunci semua chat ke model cepat.
- Gunakan `poolside/laguna-xs-2.1`, yang sudah terbukti menjawab dan mendukung
  tool-call, sebagai fallback teks setelah kandidat berprioritas tinggi gagal;
  jangan jadikan fallback untuk request gambar tanpa bukti dukungan vision.
- Samakan model terpilih dan model agent Kilo dengan ID yang didefinisikan
  (`swarm/N_ai`).
- Timeout/failover berakhir dengan error yang jelas, bukan respons sukses kosong:
  JSON HTTP 504 untuk non-stream dan frame error eksplisit untuk SSE yang sudah
  mengirim header.
- Tidak mengubah desain routing gambar, tool, atau katalog lainnya.

## Pendekatan

1. **Config Kilo saja** — memperbaiki 404, tetapi retry router masih dapat lama.
2. **Deadline router + config (dipilih)** — deadline total, batas per percobaan,
   batas percobaan, pertahankan kandidat berkualitas tinggi lalu tambahkan model
   sehat sebagai fallback teks, dan sinkronkan ID Kilo; menjaga failover tanpa
   menunggu puluhan menit atau mengorbankan routing multimodal/tool.
3. **Env timeout/retry saja** — perubahan kecil tetapi tidak menjamin batas total
   karena waktu percobaan dapat terakumulasi.

Pendekatan 2 dipilih untuk menutup penyebab timeout sekaligus mismatch model.

## Constraints dan keputusan implementasi

- Gunakan asyncio/httpx yang sudah ada; jangan menambah dependency.
- Deadline harus meliputi relay SSE dan continuation, bukan hanya menunggu header
  upstream; sekitar 150 detik total.
- Saat deadline habis, batalkan/bersihkan response upstream dan lepaskan slot key;
  SSE yang sudah dimulai mengirim frame error OpenAI-style lalu `[DONE]` karena
  status HTTP tidak dapat diubah setelah header terkirim.
- Perubahan file config Kilo hanya menyentuh referensi model, bukan kredensial;
  semua agent kembali memakai ID gabungan yang didefinisikan `swarm/N_ai`.
- Validasi dengan tes terarah untuk deadline, failover yang dibatasi, alias/model
  yang dikenal, dan jalur SSE; uji router tanpa mengirim prompt pengguna ke API.

## Calls tersisa untuk implementer

Pilih nilai default yang aman di sekitar batas di atas dan format error 504 yang
kompatibel dengan endpoint OpenAI; pertahankan perilaku sehat yang sudah ada.
