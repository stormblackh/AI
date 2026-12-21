---
name: devops-deploy
description: Deploy: docker/compose/rsync/ssh, staging dulu, health check, rollback
---
# Skill: devops-deploy

**Kapan dipakai:** membangun image, deploy ke server staging/produksi, CI/CD, Docker, compose, Kubernetes, rsync + ssh.

## Alat yang tersedia
- `swarm_deploy kind=ssh` (host,user,port,command) — perintah jarak jauh
- `swarm_deploy kind=rsync` (host,user,local,remote,delete,exclude) — sinkronisasi file
- `swarm_deploy kind=compose` (action: up|down|build|ps|logs|restart, file)
- `swarm_deploy kind=docker` (args: ["build","-t","nama","."])
- `swarm_shell` — build/test lokal; `swarm_git` — tag/commit rilis

## Prosedur standar
1. **Preflight:** `swarm_shell` → cek `docker version`, `docker compose config -q`, linter/test.
2. **Image:** build dengan tag versi + latest (`docker build -t app:$(git rev-parse --short HEAD) .`).
3. **Deploy staging dulu, baru produksi.** Verifikasi health endpoint lewat `swarm_http GET`.
4. **Rollback rencana:** simpan image tag lama; kalau health gagal → `compose down` + up tag lama.
5. **Log & status:** `compose logs --tail=100`; error 5xx beruntun = rollback.

## Checklist sebelum menyebut "terdeploy"
- [ ] health endpoint merespons 200 (bukti: output swarm_http)
- [ ] container status Up (bukti: compose ps)
- [ ] tidak ada error fatal di 100 baris log terakhir
- [ ] rollback tag tercatat di notes/ atau README

## Anti-pattern
- Deploy produksi tanpa staging/health check
- `--delete` rsync tanpa daftar exclude yang jelas
- Menyimpan secret di Dockerfile/env plain (gunakan file .env perm 600)

