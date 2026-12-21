"""
knowledge_twin — Rencana Upgrade — Aspek 13 (Personal Knowledge Twin &
Cross-App Ecosystem Sync).

Paket "otak kedua" pribadi: ingesti dokumen multi-format, sitasi presisi
tingkat paragraf, podcast dua host, sinkronisasi lintas-aplikasi, graf
memori temporal, kartu hafalan, dan auditor kontradiksi:
- ingest       (Teknik 13.1): pipeline txt/md/csv/json/html (pdf/docx/epub
               pihak-ketiga lazy) → Markdown ternormalisasi + manifes.
- citations    (13.3): grounding sitasi paragraf + catatan kaki Markdown.
- podcast      (13.4, 13.15): skrip dialog dua host + mode briefing audio.
- sync         (13.5): ICS murni, merge UID dua arah, CalDAV/IMAP/VaultSync.
- memory_graph (13.6, 13.11, 13.14): decay temporal, Zettelkasten, CRM.
- study        (13.7, 13.12): kartu SM-2 + kuis + panduan belajar/mind-map.
- audit        (13.8-13.10, 13.13): kontradiksi, celah, brankas enkripsi,
               briefing Eisenhower, pengawas FS inkremental.

Seluruh modul: stdlib-only saat import, dependensi eksternal lazy, tanpa
jaringan saat import; SMOKE() agregat lulus tanpa pihak ketiga (submodul
belum punya SMOKE sendiri, sehingga agregat memakai uji inline per modul).
"""
from __future__ import annotations

import sys
import tempfile
import warnings
from datetime import date
from pathlib import Path
from typing import Callable, List, Tuple

from . import audit, citations, ingest, memory_graph, podcast, study, sync
from .audit import (EncryptionVault, FSWatcherIndex, compile_briefing,
                    detect_contradictions, eisenhower, gap_report)
from .citations import CitationIndex, ground_answer, render_footnotes
from .ingest import IngestionRegistry, html_to_markdown, ingest_file
from .memory_graph import (CRMMemory, MemoryGraph, augment_note,
                           decay_weight, extract_keywords, suggest_links)
from .podcast import (MODES, NullTTSEngine, PodcastSynthesizer,
                      TTSDipatcher, to_script_markdown)
from .study import (QuizSession, build_outline, generate_cards,
                    mindmap_mermaid, sm2_review, study_guide_markdown)
from .sync import (CalDAVClient, IMAPSync, VaultSync, merge_by_uid,
                   parse_ics, write_ics)

__all__ = [
    "audit", "citations", "ingest", "memory_graph", "podcast", "study",
    "sync", "EncryptionVault", "FSWatcherIndex", "compile_briefing",
    "detect_contradictions", "eisenhower", "gap_report", "CitationIndex",
    "ground_answer", "render_footnotes", "IngestionRegistry",
    "html_to_markdown", "ingest_file", "CRMMemory", "MemoryGraph",
    "augment_note", "decay_weight", "extract_keywords", "suggest_links",
    "MODES", "NullTTSEngine", "PodcastSynthesizer", "TTSDipatcher",
    "to_script_markdown", "QuizSession", "build_outline", "generate_cards",
    "mindmap_mermaid", "sm2_review", "study_guide_markdown", "CalDAVClient",
    "IMAPSync", "VaultSync", "merge_by_uid", "parse_ics", "write_ics",
    "SMOKE", "main",
]

__version__ = "13.0.0"


# ----------------------------------------------------------- uji inline

def _t_ingest_html() -> Tuple[bool, str]:
    """Teknik 13.1: HTML → Markdown (heading, tebal, tautan, list)."""
    html = ("<h1>Judul</h1><p>Halo <b>dunia</b> dan "
            "<a href='http://x'>tautan</a>.</p><ul><li>item</li></ul>")
    md = html_to_markdown(html)
    ok = ("# Judul" in md and "**dunia**" in md
          and "[tautan](http://x)" in md and "- item" in md)
    return ok, "heading/tebal/tautan/list: %r" % md[:48]


def _t_ingest_registry() -> Tuple[bool, str]:
    """Teknik 13.1: registry + manifes checksum (ingesti ulang dilewati)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "catatan.md").write_text(
            "# Satu\n\n### Loncat\n\nisi catatan", encoding="utf-8")
        (root / "data.csv").write_text("nama,usia\nA,30\nB,25\n",
                                       encoding="utf-8")
        reg = IngestionRegistry(manifest_path=root / "manifest.json")
        m1, _meta1, baru1 = reg.ingest_file(root / "catatan.md")
        _m2, _meta2, baru2 = reg.ingest_file(root / "catatan.md")
        mc, metac, _ = reg.ingest_file(root / "data.csv")
        ok = (baru1 and not baru2 and "## Loncat" in m1  # heading dirapatkan
              and metac.get("rows") == 2 and "| nama | usia |" in mc)
        return ok, "md baru=%s reuse=%s, csv rows=%s" % (
            baru1, baru2, metac.get("rows"))


def _t_citations_grounding() -> Tuple[bool, str]:
    """Teknik 13.3: grounding klaim → paragraf + catatan kaki + [!]."""
    idx = CitationIndex(":memory:")
    idx.index_document("doc1", "Laporan", [
        ["Produksi pabrik meningkat dua kali lipat tahun ini.",
         "Catatan tambahan tentang mutu."],
        ["Kesimpulan akhir laporan tahunan."]])
    gs = ground_answer("Produksi pabrik meningkat dua kali lipat.", idx)
    ok = (len(gs) == 1 and gs[0].grounded
          and gs[0].citation == "doc1#hlm.1\u00b61"
          and gs[0].block.page == 1 and gs[0].block.para == 1)
    # klaim tanpa dukungan sumber → penanda [!] pada catatan kaki
    idx.index_document("d", "Doc", [["fakta terverifikasi sumber"]])
    gs2 = ground_answer("Fakta terverifikasi sumber. Klaim liar.", idx)
    foot = render_footnotes(gs2, idx)
    ok = ok and "[1]" in foot and "[!]" in foot
    return ok, "sitasi=%s skor=%.2f, footnotes [1]+[!]" % (
        gs[0].citation, gs[0].score)


def _t_podcast_sintesis() -> Tuple[bool, str]:
    """Teknik 13.4/13.15: skrip dua host + variasi templat + pacing."""
    doc = ("# Topik Satu\n\nKalimat pertama cukup panjang bermakna. "
           "Kalimat kedua juga bermakna penuh.\n\n# Topik Dua\n\n"
           "Isi topik dua berisi kalimat bermakna cukup panjang.")
    script = PodcastSynthesizer("debat").generate(doc, "Podcast Uji")
    lines = script["lines"]
    pasang_ok = all(lines[i]["speaker"] != lines[i + 1]["speaker"]
                    for i in range(1, len(lines) - 2, 2))  # tanya≠jawab
    ok = (len(lines) >= 8 and pasang_ok
          and all(ln["voice_tag"] for ln in lines)
          and script["meta"]["lines"] == len(lines)
          and lines[-1]["section"] == "penutup")
    md = to_script_markdown(script)
    return ok and "Host A" in md, "mode=debat, %d baris, 2 seksi" % len(lines)


def _t_podcast_tts() -> Tuple[bool, str]:
    """Teknik 13.4: dispatch TTS senyap (NullTTSEngine) per tag suara."""
    doc = "# Topik\n\nKalimat bermakna cukup panjang untuk diringkas."
    script = PodcastSynthesizer("eksekutif").generate(doc)
    hasil = TTSDipatcher(NullTTSEngine()).render_script(script)
    ok = (len(hasil) == len(script["lines"])
          and all(h["audio_bytes"] == 0 for h in hasil))
    return ok, "%d baris tersintesis senyap" % len(hasil)


def _t_sync_ics() -> Tuple[bool, str]:
    """Teknik 13.5: parse/tulis ICS round-trip + folding RFC 5545."""
    ics = ("BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\nUID:u1\r\n"
           "DTSTAMP:20260101T000000Z\r\nDTSTART:20260115T090000Z\r\n"
           "SUMMARY:%s\r\nEND:VEVENT\r\nBEGIN:VTODO\r\nUID:t1\r\n"
           "DUE:20260120T170000Z\r\nSUMMARY:Tugas\r\nEND:VTODO\r\n"
           "END:VCALENDAR\r\n" % ("Rapat panjang " + "x" * 90))
    events, todos = parse_ics(ics)
    ok = (len(events) == 1 and len(todos) == 1
          and events[0]["dtstart"] == "2026-01-15 09:00:00Z")
    ev2, td2 = parse_ics(write_ics(events, todos))
    ok = ok and ev2[0]["uid"] == "u1" and td2[0]["summary"] == "Tugas"
    lipat = any(l.startswith(" ") for l in write_ics(events, todos)
                .split("\r\n"))
    return ok and lipat, "event+todo round-trip, folding 75-karakter aktif"


def _t_sync_merge() -> Tuple[bool, str]:
    """Teknik 13.5: merge dua arah berbasis UID (DTSTAMP terbaru menang)."""
    local = [{"uid": "u1", "dtstamp": "2026-01-02", "summary": "A lokal"},
             {"uid": "u2", "dtstamp": "2026-01-01", "summary": "B lokal"}]
    remote = [{"uid": "u2", "dtstamp": "2026-01-03", "summary": "B remote"},
              {"uid": "u3", "dtstamp": "2026-01-01", "summary": "C remote"}]
    h = merge_by_uid(local, remote)
    push = {e["uid"] for e in h["to_push"]}
    pull = {e["uid"] for e in h["to_pull"]}
    ok = (push == {"u1"} and pull == {"u2", "u3"} and len(h["merged"]) == 3
          and not h["conflict"])
    return ok, "push=%s pull=%s merged=3" % (sorted(push), sorted(pull))


def _t_sync_vault() -> Tuple[bool, str]:
    """Teknik 13.5/13.11: backlink dua arah brankas Markdown (konvergen)."""
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp)
        (vault / "a.md").write_text("# A\n\nlihat [[b]] ya\n", encoding="utf-8")
        (vault / "b.md").write_text("# B\n\nisi catatan b", encoding="utf-8")
        vs = VaultSync(vault)
        balik = vs.backlinks()
        ubah1 = vs.sync_backlinks()
        vs.sync_backlinks()          # seksi backlink b → tautan balik ke a
        ubah3 = vs.sync_backlinks()  # titik-tetap: tidak ada lagi perubahan
        teks_b = (vault / "b.md").read_text(encoding="utf-8")
        ok = (balik.get("b") == ["a"] and len(ubah1) == 1 and ubah3 == []
              and "## Backlinks" in teks_b and "- [[a]]" in teks_b)
        return ok, "b<-[a] tersinkron, konvergen (fixed point)"


def _t_memory_decay() -> Tuple[bool, str]:
    """Teknik 13.6: peluruhan eksponensial + laporan entitas usang."""
    g = MemoryGraph(":memory:")
    g.observe("Python", "teknologi", [("FastAPI", "framework")], ts=10.0)
    g.observe("Cobol Lama", "teknologi", ts=0.0)
    segar = next(r for r in g.snapshot(now_day=11.0) if r["name"] == "Python")
    stale = g.staleness_report(now_day=100.0)
    ok = (segar["hit_count"] == 1 and segar["weight"] > 0
          and decay_weight(0, 1) > decay_weight(30, 1)
          and decay_weight(0, 5) > decay_weight(0, 1)
          and any(r["name"] == "Cobol Lama" for r in stale)
          and g.edges() and g.edges()[0][2] == "framework")
    return ok, "segar w=%.3f, usang=%d entitas" % (segar["weight"],
                                                   len(stale))


def _t_memory_crm() -> Tuple[bool, str]:
    """Teknik 13.14: CRM — interaksi, komitmen, saran aksi berikutnya."""
    crm = CRMMemory(":memory:")
    crm.add_contact("Budi")
    crm.log_interaction("Budi", "rapat", "bahas proposal",
                        topics=["proposal"], ts=1.0)
    crm.add_commitment("Budi", "kirim proposal", due_day=5.0)
    aksi = crm.suggest_next_action("Budi", now_day=10.0)
    ok = (aksi["action"] == "kejar_tenggat"
          and crm.topic_tags("Budi") == ["proposal"]
          and len(crm.interactions("Budi")) == 1
          and crm.complete_commitment(1)
          and crm.suggest_next_action("Budi", now_day=10.0)["action"]
          != "kejar_tenggat")
    return ok, "aksi=%s lalu komitmen selesai" % aksi["action"]


def _t_memory_zettelkasten() -> Tuple[bool, str]:
    """Teknik 13.11: kata kunci TF + saran tautan cosine + augmentasi."""
    teks = ("machine learning melatih model dari dataset. dataset melatih "
            "model machine learning berulang kali.")
    kata = extract_keywords(teks, top=4)
    saran = suggest_links(teks, {"ML dasar": "machine learning model dataset",
                                 "Memasak": "resep rendang santan pedas"})
    note = augment_note(teks, {"ML dasar": "machine learning model dataset"})
    top = [k for k, _ in kata]
    ok = ("machine" in top and "dataset" in top
          and saran and saran[0][0] == "ML dasar"
          and "#machine" in note and "[[ML dasar]]" in note)
    return ok, "top=%s, saran=%s" % (top[:3], saran[:1])


def _t_study_kartu() -> Tuple[bool, str]:
    """Teknik 13.7: kartu QA+cloze dari catatan + penjadwal SM-2."""
    md = ("# Aljabar\n\nPersamaan linear adalah hubungan antara dua "
          "variabel.\n\n**Eksponen** menyederhanakan perkalian berulang.")
    kartu = generate_cards(md, mode="both")
    qa = [k for k in kartu if k.kind == "qa"]
    cz = [k for k in kartu if k.kind == "cloze"]
    k2 = sm2_review(qa[0], 4)
    ok = (qa and any(k.front == "Apa itu Persamaan linear?" for k in qa)
          and cz and "{{c1::" in cz[0].front
          and k2.interval_days == 1 and k2.ease > 2.5 and k2.due is not None)
    return ok, "%d kartu (qa=%d cloze=%d), SM-2 interval=1" % (
        len(kartu), len(qa), len(cz))


def _t_study_kuis() -> Tuple[bool, str]:
    """Teknik 13.7: sesi kuis + pencocokan jawaban ternormalisasi."""
    kartu = generate_cards("# Topik\n\nIntegral adalah kebalikan turunan.\n\n"
                           "Turunan adalah laju perubahan fungsi.", mode="qa")
    sesi = QuizSession(kartu)
    benar = sesi.answer("kebalikan dari turunan")["correct"]  # urutan beda
    sesi.run_all(lambda _c: "jawaban ngawur")  # kartu kedua dijawab salah
    skor = sesi.score()
    ok = (benar and skor["total"] == 2 and skor["correct"] == 1
          and abs(skor["accuracy"] - 0.5) < 1e-9)
    return ok, "jawaban urutan-bebas benar; akurasi %s" % skor["accuracy"]


def _t_study_panduan() -> Tuple[bool, str]:
    """Teknik 13.12: kerangka → panduan belajar + mind-map Mermaid."""
    md = ("# Dasar\n\n## Variabel\n\nvariabel menyimpan nilai\n\n"
          "# Lanjut\n\n## Fungsi\n\nfungsi memetakan input output")
    outline = build_outline(md)
    panduan = study_guide_markdown(outline)
    peta = mindmap_mermaid(outline, root="Materi")
    ok = (len(outline) == 2 and outline[0]["children"][0]["title"] == "Variabel"
          and panduan.startswith("# Panduan Belajar")
          and peta.startswith("mindmap") and "root((Materi))" in peta
          and "Fungsi" in peta)
    return ok, "2 bab, panduan + mindmap ter-render"


def _t_audit_kontradiksi() -> Tuple[bool, str]:
    """Teknik 13.8: kontradiksi entitas-sama nilai-beda + normalisasi unit."""
    docs = {"laporan-q1": "Pendapatan adalah 500 juta rupiah.",
            "laporan-q2": "Pendapatan mencapai 900 juta rupiah.",
            "agenda": "Rapat dijadwalkan pada 2026-01-10 pagi."}
    konflik = detect_contradictions(docs)
    klaim = audit.extract_claims("Pendapatan adalah 500 juta rupiah.")
    ok = (len(konflik) == 1 and konflik[0]["kind"] == "nilai"
          and konflik[0]["docs"] == ["laporan-q1", "laporan-q2"]
          and klaim and abs(klaim[0]["normalized"] - 5e8) < 1e-6)
    return ok, "1 konflik nilai 500jt vs 900jt terdeteksi"


def _t_audit_celah() -> Tuple[bool, str]:
    """Teknik 13.8: laporan celah topik wajib yang belum tercakup."""
    lap = gap_report(["analisis data", "teleportasi kuantum"],
                     {"catatan": "materi analisis data dengan python"})
    ok = (lap["covered"] == ["analisis data"]
          and lap["gaps"][0]["topic"] == "teleportasi kuantum"
          and lap["coverage"] == 0.5)
    return ok, "coverage=%.1f, celah=%s" % (
        lap["coverage"], [g["topic"] for g in lap["gaps"]])


def _t_audit_brankas() -> Tuple[bool, str]:
    """Teknik 13.9: brankas terenkripsi (fallback XOR+HMAC, tanpa pihak ketiga)."""
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # fallback memancarkan warning
        v = EncryptionVault(Path(tmp) / "vault.db", "sandi-rahasia",
                            mode="insecure-fallback")
        v.store("d1", "isi rahasia", meta={"sumber": "uji"})
        ambil = v.retrieve("d1")
        ok = (v.mode == "insecure-fallback"
              and ambil["content"] == "isi rahasia"
              and ambil["meta"]["sumber"] == "uji" and v.list_docs() == ["d1"]
              and v.delete("d1") and v.list_docs() == [])
        v.close()
    return ok, "store/retrieve/delete roundtrip mode=%s" % v.mode


def _t_audit_briefing() -> Tuple[bool, str]:
    """Teknik 13.10: briefing harian + matriks Eisenhower."""
    brief = compile_briefing(
        kalender=[{"time": "09:00", "title": "Standup", "location": "Zoom"}],
        tenggat_catatan=[{"title": "Laporan", "due": "2026-01-10",
                          "source": "catatan"}],
        email_headers=[{"subject": "Invoice", "from": "bos@x.co"}],
        tugas=[{"title": "Kirim laporan", "important": True,
                "due": "2026-01-03"}],
        today=date(2026, 1, 1))
    ok = ("# Briefing Harian" in brief and "Standup" in brief
          and eisenhower({"important": True, "due": "2026-01-03"},
                         today=date(2026, 1, 1)) == "Q1"
          and "- Kirim laporan" in brief and "Aksi pertama" in brief)
    return ok, "agenda+tenggat+email+Q1 terkompilasi"


def _t_audit_watcher() -> Tuple[bool, str]:
    """Teknik 13.13: pengawas FS polling — tambah/ubah + re-ingesti kata."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a.md").write_text("isi awal catatan", encoding="utf-8")
        w = FSWatcherIndex(":memory:")
        n = w.index_tree(root)
        kosong = w.poll(root)
        (root / "b.md").write_text("berkas baru muncul", encoding="utf-8")
        (root / "a.md").write_text("isi awal catatan diubah", encoding="utf-8")
        jenis = sorted(e["kind"] for e in w.poll(root))
        st = w.stats()
        ok = (n == 1 and kosong == [] and jenis == ["added", "modified"]
              and st["files"] == 2 and st["words"] > 0)
        w.close()
    return ok, "kejadian=%s, indeks words=%d" % (jenis, st["words"])


# daftar uji inline (urutan = urutan teknik dalam Aspek 13)
_UJI: List[Tuple[str, Callable[[], Tuple[bool, str]]]] = [
    ("ingest.html_md", _t_ingest_html),
    ("ingest.registry", _t_ingest_registry),
    ("citations.grounding", _t_citations_grounding),
    ("podcast.sintesis", _t_podcast_sintesis),
    ("podcast.tts_senyap", _t_podcast_tts),
    ("sync.ics_roundtrip", _t_sync_ics),
    ("sync.merge_uid", _t_sync_merge),
    ("sync.vault_backlinks", _t_sync_vault),
    ("memory_graph.decay", _t_memory_decay),
    ("memory_graph.crm", _t_memory_crm),
    ("memory_graph.zettelkasten", _t_memory_zettelkasten),
    ("study.kartu_sm2", _t_study_kartu),
    ("study.kuis", _t_study_kuis),
    ("study.panduan", _t_study_panduan),
    ("audit.kontradiksi", _t_audit_kontradiksi),
    ("audit.celah", _t_audit_celah),
    ("audit.brankas", _t_audit_brankas),
    ("audit.briefing", _t_audit_briefing),
    ("audit.watcher_fs", _t_audit_watcher),
]


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Agregasi SMOKE knowledge_twin (uji inline per modul karena submodul
    tidak menyediakan SMOKE sendiri); kegagalan satu uji terisolasi."""
    hasil: List[Tuple[str, bool, str]] = []
    for nama, fn in _UJI:
        try:
            ok, detail = fn()
            hasil.append((nama, bool(ok), str(detail)))
        except Exception as exc:  # kegagalan terisolasi per uji
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))
    return hasil


def main() -> int:
    """Entry __main__: cetak PASS|FAIL per uji + ringkasan SMOKE: X/Y PASS."""
    hasil = SMOKE()
    for nama, ok, detail in hasil:
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
    lulus = sum(1 for _, ok, _ in hasil if ok)
    print(f"SMOKE: {lulus}/{len(hasil)} PASS")
    return 0 if lulus == len(hasil) else 1


if __name__ == "__main__":  # python -m knowledge_twin memakai __main__.py
    sys.exit(main())
