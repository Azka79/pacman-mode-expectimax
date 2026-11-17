# Rencana Perbaikan Agen Pac-Man: dari E5 ke E6/E7

> Judul paper: *Topology-Bounded Asynchronous Expectimax for Real-Time Stochastic Adversarial Environments*
> Lingkup: **hanya agen Pac-Man** yang dikembangkan. Agen ghost memakai standar UC Berkeley CS188 (`RandomGhost` dan `DirectionalGhost`) tanpa modifikasi.
> Dokumen ini dibuat dari pembacaan `cpu_affinity.py`, `shm_snapshot.py`, `strategic_worker.py`, `async_topology_expectimax.py`, `maze_distance.py`, `mode_fsm.py`, `baselines.py`, `runner.py`, dan `README.md`.

---

## 0. Ringkasan eksekutif dan koreksi atas analisis sebelumnya

Dua hal dari analisis saya sebelumnya perlu dikoreksi setelah membaca `runner.py`:

1. **Ghost pada benchmark adalah `RandomGhost`** (`ghostAgents.RandomGhost(i + 1)`), bukan `DirectionalGhost`. Model "mengejar 80%" hanya berlaku untuk `DirectionalGhost`. Untuk `RandomGhost`, distribusinya seragam atas aksi legal. **Namun** aksi legal ghost CS188 tidak pernah mencakup `Stop`, dan tidak mencakup arah balik kecuali satu-satunya pilihan. Kode worker saat ini (`get_legal_moves`) memakai semua tetangga non-tembok, jadi **model transisi ghost di worker salah** pada dua hal: ada gerakan berbalik, dan tidak ada kecepatan setengah saat scared.
2. **Batas horizon interaksi yang benar adalah `d > 2r`** (bukan `2r+1`). Penurunannya ada di bagian 4.2.

Diagnosis inti (rinci di bagian 2): osilasi dan winrate rendah berasal dari kombinasi (a) guidance asinkron basi yang dipakai pada state yang berbeda, (b) model transisi worker yang tidak setia pada aturan CS188, (c) fusi dua evaluator yang berbeda skala plus bonus FSM yang menggandakan suku evaluator, (d) ambang keras tanpa hysteresis, dan (e) Python murni terlalu lambat sehingga kedalaman efektif dangkal.

Strategi: **jangan langsung memperbaiki async**. Bangun dulu fondasi sinkron yang benar dan cepat (E6), buktikan ia mengalahkan E4, baru tambahkan async berbasis *pondering* dan *post-decision transposition table* (E7). E5 dibekukan sebagai baseline `v0` agar ablasi dan perbandingan di paper tetap sah.

| Kode | Isi | Fungsi di paper |
|---|---|---|
| E1-E5 | Kode saat ini (dibekukan, tag `v0-baseline`) | Baseline dan ablasi historis |
| **E6** | Sinkron: forward model setia CS188, evaluator tunggal, FSM v2, filter keselamatan topologi, iterative deepening dengan interaction-horizon pruning, Numba | Kontribusi 1 dan 2 (kualitas keputusan) |
| **E7** | E6 + pondering asinkron + TT post-decision lock-free + inferensi tipe ghost | Kontribusi 3 (async edge) |

---

## 1. Fakta aturan CS188 yang wajib dipatuhi forward model

Semua nilai berikut **harus dibaca dari `berkeley_engine/pacman.py`** (bukan di-hardcode dari dokumen ini) dan divalidasi lewat differential test di fase P1.

| Aturan | Detail | Dampak pada kode saat ini |
|---|---|---|
| Urutan giliran | Pac-Man (indeks 0), lalu ghost 1..n berurutan | Worker sudah mengikuti urutan, tetapi tanpa arah ghost |
| Kecepatan ghost | 1.0 saat aktif, 0.5 saat scared (posisi bisa pecahan, mis. 3.5) | `int(gx)` di snapshot memotong posisi pecahan: **informasi hilang** |
| Aksi legal ghost | Tanpa `Stop`; tanpa berbalik arah kecuali buntu | Worker mengizinkan berbalik: **model salah** |
| Penalti waktu | -1 per gerakan Pac-Man | Sudah ada |
| Food / capsule | +10 per food; capsule membuat semua ghost scared (`SCARED_TIME`) | Sudah ada (40) |
| Makan ghost scared | +200, ghost kembali ke posisi awal, `scaredTimer=0` | Worker hanya mengatur timer=0, **tidak me-respawn ghost** |
| Menang / kalah | +500 saat food habis; -500 saat tertabrak ghost aktif | Sudah ada |
| Toleransi tabrakan | `COLLISION_TOLERANCE` (Manhattan, sekitar 0.7) | Untuk posisi bulat setara "sel sama" |
| Timer scared | Saat timer menjadi 1, posisi ghost di-snap ke titik grid terdekat | Belum dimodelkan |
| `DirectionalGhost` | `bestProb=0.8` menuju/menjauhi Pac-Man dengan jarak **Manhattan**, sisanya seragam | Dipakai untuk uji generalisasi (P7) |

Catatan: game CS188 bersifat *turn-based* dan `NullGraphics` tidak punya jeda waktu antar langkah. Akibatnya worker asinkron praktis tidak punya waktu di antara dua panggilan `get_action`. Ini sebab langsung staleness tinggi, dan harus ditangani oleh protokol waktu (P5).

---

## 2. Daftar masalah (bug dan cacat desain) pada kode saat ini

| ID | Lokasi | Masalah | Dampak |
|---|---|---|---|
| D1 | `async_topology_expectimax.py` | `seq_id` hanya membuktikan urutan snapshot, bukan kesamaan state. Q dari `seq-1` atau `seq-2` dipakai di state baru dengan bobot `0.7^staleness` | Noise keputusan, sumber utama "bingung" |
| D2 | `strategic_worker.py` | Worker fixed-depth, bukan anytime. Saat deadline lewat, sebagian aksi bernilai `-1e9` dan aksi lain dihitung pada kedalaman berbeda | Perbandingan Q tidak adil |
| D3 | `strategic_worker.py` | Transisi ghost salah (lihat bagian 1); ghost di luar jarak 6 dibekukan tanpa bukti galat; ghost yang dimakan tidak di-respawn | Expectimax salah model |
| D4 | `shm_snapshot.py` | Arah ghost tidak disimpan; posisi pecahan dipotong `int()`; posisi awal ghost tidak ada | Memblokir D3 diperbaiki |
| D5 | `mode_fsm.py` | Ambang keras (`threat_radius=3`) tanpa hysteresis. EAT menarik makanan, FLEE mendorong menjauh: limit cycle di jarak 3-4 | Mondar-mandir |
| D6 | `mode_fsm.py` | Bonus FSM bersifat depth-1 tetapi ditambahkan ke Q hasil search dalam; menggandakan suku jarak yang sudah ada di evaluator | Bias bertentangan dengan search |
| D7 | Evaluator (reflex dan worker) | Penalti ghost berundak (`<=1: -400`, `<=3: -80/d`), tidak ada gradien di jarak >=4; tie-break `legal[0]` deterministik | Local minimum dan siklus |
| D8 | Core 0 | Klaim "O(1)" tidak akurat: `generatePacmanSuccessor` (deep copy `GameState`) dan `min` atas semua food di tiap aksi | Latensi naik pada `originalClassic` |
| D9 | `runner.py` | `raw_agent = agent_factory()` dipanggil lagi di akhir tiap episode tanpa dipakai | Overhead dan kebingungan pool E5 |
| D10 | `runner.py` | Tidak ada batas langkah: Pac-Man yang berosilasi tidak pernah mengakhiri episode, dan tidak ada metrik osilasi | Tidak bisa mengukur masalah utama |
| D11 | Worker Python murni | Expectimax Python di Pi 5 hanya puluhan ribu node per detik; d=3-4 dalam 14 ms hampir mustahil | Kedalaman efektif dangkal |
| D12 | Protokol | Worker 14 ms vs jendela Core 0 4.5 ms vs game tanpa jeda: worker hampir selalu terlambat | Async tidak berguna |
| D13 | Statistik | N=250 memberi setengah-lebar CI Wilson sekitar 6 poin persentase di winrate 50% | Perbedaan kecil tidak terbukti |

---

## 3. Prinsip desain

1. **Satu forward model setia aturan CS188** yang dipakai Core 0 dan semua worker, diverifikasi lawan `berkeley_engine` secara otomatis.
2. **Satu evaluator** `E(s)` untuk semua komponen; FSM hanya mengatur bobot, tidak menambah bonus aksi.
3. **Hasil asinkron hanya dipakai jika kunci state-nya cocok persis** (hash), tidak pernah berdasarkan "umur".
4. **Hanya hasil kedalaman yang selesai penuh** yang boleh di-commit (anytime, iterative deepening).
5. **Keselamatan lebih dulu**: filter topologi menyaring aksi berbahaya sebelum nilai dipakai sebagai pemilih.
6. **Setiap klaim paper punya ablasi sendiri** dan tag git sendiri.
7. **Reproduksibilitas**: tiap hasil mencatat hash commit, seed, konfigurasi, suhu dan throttling Pi.

---

## 4. Arsitektur target dan kontribusi

### 4.1 Diagram alur E7

```text
                     game loop (Core 0, proses utama)
  state s_t ──► publish(s_t) ─────────────────────────────┐
     │                                                     ▼
     │                                     Shared Memory: snapshot + TT lock-free (2^N entri)
     │                                                     ▲   ▲   ▲
     ├─► safety_filter (pocket/trap, 1-ply survive)        │   │   │
     ├─► FSM v2 → bobot halus w_t                    W1 (d≤2..) W2 (d≤3..) W3 (d≤4..)
     ├─► TT.probe(post-decision hash tiap aksi)       iterative deepening, Lazy-SMP
     ├─► fallback reflex O(1) (E yang sama)           + interaction-horizon pruning
     ├─► anti-osilasi (tabu, komitmen, deteksi siklus)│
     └─► pilih aksi, return                           └─► SETELAH keputusan: pondering
                                                          atas hasil ghost yang mungkin
                                                          (s_{t+1} kandidat) di sisa tick
```

### 4.2 Kontribusi ilmiah (kandidat, semuanya **harus diverifikasi terhadap literatur** sebelum diklaim)

**N1. Interaction-Horizon Pruning (formalisasi "topology-bounded").**
Definisi: pada node dengan sisa kedalaman `r` ply (satu ply = satu gerakan Pac-Man + satu putaran gerakan semua ghost), ghost `g` dengan jarak maze `d(p,g) > 2r` **tidak dapat menabrak** Pac-Man dalam `r` ply.
Bukti ringkas: setiap gerakan Pac-Man mengurangi jarak paling banyak 1, dan setiap gerakan ghost aktif paling banyak 1 (ghost scared 0.5). Setelah `k` putaran penuh jarak >= `d - 2k`; tabrakan terakhir yang mungkin terjadi setelah gerakan ghost ke-`r` membutuhkan `d - 2r <= 0`. Maka jika `d > 2r`, tidak ada tabrakan dalam horizon. Ghost seperti itu **dibekukan** (satu transisi tanpa percabangan chance).
Invarian: ghost yang dibekukan tetap memenuhi syarat di node anak, karena jarak sebenarnya turun paling banyak `2k` setelah `k` ply, sedangkan sisa kedalaman turun `k`, sehingga `d - 2k > 2(r - k)` selalu terpenuhi bila `d > 2r`.
Galat nilai leaf: bila term ghost di `E` berbentuk `K * exp(-d/tau)`, galat akibat pembekuan <= `K * exp(-(d - 2r)/tau)`.
Pemangkasan **eksak untuk kejadian tabrakan** dan terbatas secara terbukti untuk suku potensial. Heuristik lama `dist > 6` konstan dan tidak sadar sisa kedalaman.

**N2. Pondering dan Post-Decision TT untuk expectimax stokastik asinkron.**
Hasil search dari `s_t` mencakup `s_{t+1}` sebagai cucu pohon. Worker menulis nilai tiap state yang ditemuinya ke TT lock-free yang dikunci hash Zobrist. Setelah Core 0 memutuskan, worker melakukan *pondering* atas semua hasil ghost yang mungkin dari post-decision state (jumlahnya kecil karena ghost CS188 tidak berbalik: sekitar 1-3 gerakan per ghost). Pada tick berikutnya Core 0 cukup melakukan probe TT. Ini yang membuat latensi worker "tersembunyi" di balik waktu tick.

**N3. Analisis kantong buntu berbasis topologi (2-core peeling).**
Kupas sel berderajat 1 secara iteratif untuk mendapatkan kantong buntu bertipe pohon dan panjangnya `L`. Memasuki kantong aman hanya jika jarak ghost aktif ke mulut kantong `> 2L + 1`. Dihitung sekali per layout, probe O(1) per aksi.

**N4. FSM dengan hysteresis dan bobot evaluator yang dihaluskan** (ablatable dan mudah dijelaskan).

**N5. Inferensi tipe ghost online** (Random vs Directional) untuk uji generalisasi di luar protokol utama.

**N6. Evaluasi edge**: latensi p50/p95/p99, tingkat deadline-miss, utilisasi per core, energi per game di Raspberry Pi 5.

Pembeda yang jujur: tiap komponen punya preseden terpisah (Lazy SMP, lockless hashing, *-minimax, pondering pada mesin catur, MCTS untuk Ms. Pac-Man). Novelty ada pada **kombinasi, horizon interaksi terbukti, TT post-decision untuk chance node, dan evaluasi di perangkat edge**. Lakukan survei literatur (kata kunci: *Lazy SMP*, *lockless transposition table*, *Star1 / Star2 expectimax pruning*, *pondering*, *real-time Ms. Pac-Man MCTS*, *options / macro-actions*, *anytime expectimax*, *edge game AI latency*) dan verifikasi sendiri setiap sitasi sebelum menulis.

---

## 5. Alur kerja git

### 5.1 Strategi cabang

```text
main        : hanya rilis fase yang lolos gate (tag)
develop     : integrasi
feat/pX-*   : satu cabang per fase
fix/*, exp/*: perbaikan kecil dan percobaan eksperimen
```

### 5.2 Konvensi pesan commit (Conventional Commits)

| Tipe | Pemakaian | Contoh |
|---|---|---|
| `feat` | fitur baru | `feat(engine): add flat forward model with CS188 ghost rules` |
| `fix` | perbaikan bug | `fix(shm): store ghost direction and half-step positions` |
| `perf` | optimasi | `perf(search): numba-jit expectimax core` |
| `refactor` | tanpa ubah perilaku | `refactor(eval): unify leaf evaluator` |
| `test` | uji | `test(engine): differential test vs berkeley_engine` |
| `exp` | hasil eksperimen | `exp(p4): E6 vs E4 smallClassic N=500 win 71.2%` |
| `docs` | dokumentasi | `docs: add improvement plan` |
| `chore` | infrastruktur | `chore: ignore numba cache` |

Scope: `engine`, `eval`, `fsm`, `search`, `shm`, `tt`, `worker`, `agent`, `runner`, `telemetry`, `infer`, `edge`, `paper`.

### 5.3 Setup awal (sekali)

```bash
git checkout main && git pull
git tag -a v0-baseline -m "Frozen E1-E5 baseline before improvement plan"
git push origin v0-baseline
git checkout -b develop && git push -u origin develop

cat >> .gitignore <<'EOF'
__pycache__/
*.pyc
*.nbi
*.nbc
.numba_cache/
results/raw/
EOF
git add .gitignore IMPROVEMENT_PLAN.md
git commit -m "docs: add improvement plan" -m "Defines phases P0-P9, gates and git workflow for E6/E7"
git push
```

### 5.4 Ritual akhir tiap fase (dipakai ulang di semua fase)

```bash
# 1. uji dan smoke test lulus
python -m pytest tests -q
python -m experiments.runner --agents <AGEN> --layouts smallClassic --episodes 20

# 2. jalankan eksperimen gate (lihat tiap fase), simpan ringkasan ke ledger
python -m experiments.ledger --append --phase pX --tag vX-<nama>

# 3. commit hasil (hanya ringkasan CSV dan ledger, bukan raw)
git add results/summary results/LEDGER.md
git commit -m "exp(pX): <agen> <layout> N=<n> win <x>% steps/win <y> p95 <z> ms"

# 4. tag dan merge
git tag -a vX-<nama> -m "<fase selesai: ringkasan metrik gate>"
git checkout develop && git merge --no-ff feat/pX-<nama> -m "merge: phase pX <nama>"
git push origin develop --tags
```

### 5.5 Perintah pemantauan perubahan

```bash
git log --oneline --graph --decorate --all            # peta riwayat
git diff v0-baseline..HEAD --stat                      # ringkasan perubahan sejak baseline
git diff v2-eval..v3-fsm -- fsm/ evaluator/            # perubahan antar fase
git log -p --follow -- fsm/mode_fsm_v2.py              # sejarah satu file
git show v4-search:results/LEDGER.md | tail -n 20      # hasil pada tag tertentu
git tag -n                                             # daftar tag beserta pesan
git bisect start HEAD v0-baseline                      # cari commit penyebab regresi
git bisect run python -m experiments.regression_check --agent E6 --layout smallClassic --episodes 60 --min-win 0.60
```

`experiments/regression_check.py` mengembalikan exit code 0/1 sesuai ambang, sehingga `git bisect run` bisa otomatis. Isi ambang dari baseline yang Anda ukur di P0.

### 5.6 Aturan integritas hasil

- Telemetri wajib mencatat `git describe --always --dirty`; hasil dari working tree kotor **tidak boleh** masuk ledger.
- Satu commit `exp(...)` tidak boleh bercampur dengan perubahan kode.
- Hasil mentah per episode di `results/raw/` (di-ignore); hanya `results/summary/*.csv` dan `LEDGER.md` yang dilacak.

---

## 6. Struktur repo target

```text
engine/                         # BARU
  layout_compiler.py            # indeks sel, tabel tetangga, derajat, peeling kantong buntu
  forward_model.py              # step_pacman / step_ghosts (numba, array datar)
  zobrist.py                    # hash state dan post-decision state
evaluator/
  maze_distance.py              # tetap
  unified_eval.py               # BARU: evaluator tunggal berbobot
  food_field.py                 # BARU: jarak-ke-food terdekat (multi-source BFS)
fsm/
  mode_fsm.py                   # tetap (E2-E5)
  mode_fsm_v2.py                # BARU: hysteresis, dwell time, bobot halus
agents/
  sync_topology_expectimax.py   # BARU: E6
  async_pondering_expectimax.py # BARU: E7
  oscillation_guard.py          # BARU: tabu, komitmen, detektor siklus
edge/
  shm_snapshot.py               # tetap (E5); v2 baru di bawah
  shm_v2.py                     # BARU: snapshot lengkap (arah, respawn, doubled-coords)
  tt_shm.py                     # BARU: TT lock-free (XOR checksum ala Hyatt)
  worker_v2.py                  # BARU: iterative deepening, Lazy-SMP, pondering
  pacer.py                      # BARU: protokol tick real-time
inference/
  ghost_belief.py               # BARU: posterior tipe ghost
experiments/
  runner.py                     # diperbarui: katalog E6/E7, --tick-ms, --ghost, --max-steps
  telemetry.py                  # diperbarui: metrik osilasi, git hash
  ledger.py                     # BARU
  regression_check.py           # BARU
  tune_cmaes.py                 # BARU (P8)
tests/
  test_forward_model.py  test_horizon.py  test_tt.py  test_fsm_v2.py  test_guard.py
results/ (summary/, raw/, LEDGER.md, BASELINE.md)
docs/ (paper_map.md)
```

---

## 7. Rencana fase

Gate di bawah memakai **perbandingan relatif terhadap baseline P0**, karena angka absolut belum diukur. Isi nilai konkretnya di `results/BASELINE.md` setelah P0.

### P0. Pembekuan baseline dan instrumentasi

**Tujuan**: bisa mengukur masalah (osilasi, stall, winrate) secara objektif sebelum mengubah apa pun.

**Cabang**: `feat/p0-instrumentation`

```bash
git checkout develop && git checkout -b feat/p0-instrumentation
```

**Langkah dan commit**

1. `fix(runner)`: hapus `raw_agent = agent_factory()` di akhir loop episode (D9).
   ```bash
   git commit -am "fix(runner): remove stray agent re-instantiation at end of episode loop"
   ```
2. `feat(telemetry)`: tambah metrik berbasis jejak posisi Pac-Man di `TimedAgentWrapper`:
   - `revisit_ratio`: fraksi langkah dengan `pos_t == pos_{t-2}` (pola A-B-A).
   - `unique_ratio`: sel unik / jumlah langkah.
   - `stall_steps`: langkah berturut-turut tanpa food baru (jendela W=50).
   - `steps_per_pellet`, `steps_to_win`.
   - `git_hash`, `layout`, `ghost_type`, `cpu_temp`, `throttled` (dari `vcgencmd measure_temp` dan `vcgencmd get_throttled` di Pi).
   ```bash
   git commit -am "feat(telemetry): add oscillation, stall and provenance metrics"
   ```
3. `feat(runner)`: opsi `--max-steps` (default 3000), dengan `pac_agent.game = game` lalu `game.gameOver = True` saat batas terlewati; episode dihitung kalah dengan flag `stalled=True`. Opsi `--ghost random|directional` (memetakan ke `ghostAgents.RandomGhost` / `DirectionalGhost`). Tambah layout `capsuleClassic`, `trickyClassic`, `trappedClassic`, `minimaxClassic`, `contestClassic` ke `choices`.
   ```bash
   git commit -am "feat(runner): add --max-steps, --ghost and extra Berkeley layouts"
   ```
4. `feat(stat)`: ekspor Wilson CI 95% dan uji dua proporsi di `stat_analysis.py`; tambah `experiments/ledger.py`.
   ```bash
   git add experiments/ledger.py && git commit -am "feat(stat): Wilson CI, two-proportion test and ledger appender"
   ```
5. Ukur baseline (lakukan di Pi 5 dengan pendinginan aktif dan governor `performance`):
   ```bash
   sudo cpupower frequency-set -g performance      # atau echo performance ke scaling_governor
   for L in smallClassic mediumClassic originalClassic; do
     python -m experiments.runner --agents B3 B4 E1 E4 E5 --layouts $L --episodes 250 --ghost random
   done
   git add results/summary results/LEDGER.md results/BASELINE.md
   git commit -m "exp(p0): baseline B3 B4 E1 E4 E5 on 3 layouts N=250 (RandomGhost)"
   ```

**Alasan**: tanpa metrik osilasi dan batas langkah, klaim "Pac-Man sering mondar-mandir" tidak bisa diuji, dan episode yang macet bisa menggantung selamanya. Wilson CI diperlukan karena N=250 hanya mampu membedakan selisih winrate besar (D13).

**Gate P0**: `BASELINE.md` terisi (win%, CI, `revisit_ratio`, `stall_steps`, p95 latensi, violations) untuk semua agen. Tag: `v0-baseline` (sudah ada) dan `v1-instrumented`.

---

### P1. Forward model setia CS188 (fondasi)

**Cabang**: `feat/p1-forward-model`

**Tujuan**: satu implementasi transisi yang identik dengan Berkeley, cepat (array datar, Numba), dipakai Core 0 dan worker.

**Logika**

- `layout_compiler.py`: petakan sel non-tembok ke indeks `0..N-1`; tabel `nbr[N,4]` (urutan N, S, E, W; -1 untuk tembok); `deg[N]`; `dist[N,N]` dari LUT yang ada; posisi awal ghost; daftar kantong buntu (P3).
- `forward_model.py` (fungsi murni, `@njit`):
  - `legal_pacman(s)`: aksi non-tembok tanpa `Stop`.
  - `legal_ghost(s, g)`: aksi non-tembok tanpa `Stop`; tanpa arah balik kecuali buntu.
  - `step_pacman(s, a)`: -1 waktu, +10 food, +500 saat food habis, capsule menjadi scared (timer = `SCARED_TIME`), cek tabrakan (makan ghost scared +200 dan respawn ke posisi awal dengan timer 0; tabrak ghost aktif -500).
  - `step_ghost(s, g, a)`: kecepatan 1.0 aktif; 0.5 scared (representasi posisi dalam **koordinat dua kali lipat** agar bilangan bulat); pembaruan arah; dekremen timer; snap posisi saat timer menjadi 1; cek tabrakan.
- Koordinat ganda dipakai juga di snapshot SharedMemory (menggantikan `int(gx)` yang memotong 3.5 menjadi 3).

**Commit**

```bash
git checkout develop && git checkout -b feat/p1-forward-model
git add engine/ && git commit -m "feat(engine): layout compiler with neighbor table, degree and ghost starts"
git commit -am "feat(engine): flat forward model with CS188 ghost rules (no-reverse, half-speed, respawn)"
git add engine/zobrist.py && git commit -m "feat(engine): zobrist hashing for state and post-decision state"
git add tests/test_forward_model.py && git commit -m "test(engine): differential test vs berkeley_engine over random rollouts"
```

**Uji diferensial** (`tests/test_forward_model.py`): untuk tiap layout, jalankan >= 10.000 transisi acak (Pac-Man acak, ghost `RandomGhost`) pada `berkeley_engine` dan forward model dengan keputusan ghost yang sama (injeksikan aksi ghost yang diamati). Bandingkan posisi, arah, timer, skor, food, capsule, win/lose. Semua harus identik.

**Alasan**: model transisi yang salah membuat search yang sempurna pun menghasilkan keputusan yang salah (D3, D4). Differential test menutup seluruh kelas bug ini sekaligus. Forward model datar juga menghilangkan deep copy `GameState` (D8).

**Gate P1**: 0 mismatch pada semua layout; throughput `step_*` > 1 juta transisi per detik di laptop (catat angka di Pi). Tag `v2-engine`.

---

### P2. Evaluator tunggal dan medan potensial

**Cabang**: `feat/p2-unified-eval`

**Logika**

```text
E(s; w) = score
        - w_f   * D_food[pac]                    # jarak ke food terdekat (tabel multi-source BFS)
        - w_n   * jumlah_food
        - w_c   * D_capsule[pac]   (hanya jika ada capsule dan ada ghost aktif dalam radius)
        - w_cap * jumlah_capsule
        - K     * sum_{ghost aktif}  exp(-d_g / tau)       # medan potensial halus
        + w_s   * sum_{ghost scared} [d_g < timer_g_eff] / (d_g + 1)
        - w_t   * trap(pac, ghost aktif)                    # penalti masuk kantong buntu berbahaya
        + w_v   * |Voronoi_pac|                              # opsional, ablatable
```

- `food_field.py`: satu BFS multi-sumber per perubahan food menghasilkan `D_food[N]`. Karena food bisa termakan di dalam pohon, simpan **3 food terdekat berlabel** per sel dan lewati yang sudah termakan.
- Nilai awal bobot: salin konstanta lama (`1.5, 4.0, 2.0, 20.0`) agar perubahan perilaku murni dari struktur, lalu `K` dan `tau` dipilih supaya `K*exp(-1/tau)` setara kira-kira -400 di jarak 1.
- Evaluator yang **sama** dipakai Core 0 (reflex) dan worker; fungsi dipanggil dengan vektor bobot `w`.

**Commit**

```bash
git checkout develop && git checkout -b feat/p2-unified-eval
git add evaluator/food_field.py && git commit -m "feat(eval): multi-source BFS food field with 3 nearest labeled foods"
git add evaluator/unified_eval.py && git commit -m "feat(eval): unified weighted evaluator with smooth ghost potential field"
git commit -am "refactor(agent): route E5 core-0 reflex through unified evaluator" -m "Behavior-preserving flag --eval=legacy|unified"
```

**Alasan**: penalti berundak tidak punya gradien di jarak >= 4 sehingga menciptakan "dinding semu" yang memicu siklus (D7). Satu evaluator menghapus konflik skala antara Core 0 dan worker (D6). Tabel `D_food` menjadikan evaluasi leaf O(1) menggantikan O(F) (D8).

**Eksperimen gate** (E5 dengan evaluator baru vs lama, sync mode tidak diperlukan karena hanya evaluator yang berubah):
```bash
python -m experiments.runner --agents E5 --layouts smallClassic mediumClassic --episodes 250
```
**Gate P2**: `revisit_ratio` tidak naik, latensi leaf turun, winrate non-inferior. Tag `v3-eval`.

---

### P3. FSM v2, anti-osilasi, dan filter keselamatan topologi

**Cabang**: `feat/p3-fsm-guard`

**3a. FSM v2 (`mode_fsm_v2.py`)**

- **Hysteresis (pemicu Schmitt)**: masuk FLEE pada `d_active <= 3`; keluar hanya jika `d_active > 5`. Pasangan serupa untuk RAID dan CHASE.
- **Dwell time**: minimal 3 tick per mode (kecuali ancaman langsung `d <= 1`).
- **Bobot halus**: tiap mode punya vektor bobot target `w*(mode)`; bobot efektif `w_t = (1 - beta) * w_{t-1} + beta * w*(mode)` dengan `beta` sekitar 0.3.
- **Hapus** `compute_soft_guidance` (bonus per-aksi). Pengaruh FSM hanya lewat bobot evaluator, yang sama dipakai di seluruh pohon.

**Alasan**: ini langsung menyerang limit cycle EAT-vs-FLEE pada ambang jarak 3-4 (D5). Menghapus bonus per-aksi menyelesaikan bias dan penggandaan suku (D6). Bobot yang berubah kontinu membuat lanskap nilai tidak melompat.

**3b. Penjaga osilasi (`oscillation_guard.py`)**

1. **Penalti kunjungan**: `-lambda * visits(sel, N langkah terakhir)`, juga sebagai pemecah seri; tie-break `legal[0]` diganti penalti ini lalu acak ber-seed.
2. **Komitmen target**: pilih cluster food aman terdekat dan pertahankan sampai tercapai atau ada ancaman; replan hanya saat pemicu.
3. **Detektor siklus**: jendela 12 posisi terakhir; jika pola dengan periode `p` dalam {2, 3, 4} berulang >= 2 kali tanpa food baru, aktifkan mode *escape*: pilih target jauh yang aman dan matikan tarikan food terdekat selama K langkah.

**Alasan**: menjamin agen tidak terkunci walaupun evaluator masih punya local minimum. Frekuensi aktivasi detektor sekaligus menjadi metrik laporan.

**3c. Filter keselamatan topologi (`engine/layout_compiler.py` + agen)**

1. **Survival 1-ply**: buang aksi yang membuat jarak ke ghost aktif <= 1 setelah gerak.
2. **Pocket check**: dengan hasil 2-core peeling, panjang kantong `L`. Masuk kantong aman hanya jika jarak ghost aktif ke mulut `> 2L + 1`, atau `scaredTimer` semua ghost >= `2L + margin`.
3. Jika semua aksi tidak aman, pilih aksi yang memaksimalkan waktu bertahan (jarak ghost terbesar, jumlah jalan keluar terbanyak).

**Alasan**: jebakan lorong buntu yang baru menutup di langkah ke-5 tidak terlihat oleh depth-3. Biayanya O(1) per aksi dan membuat search tidak perlu sangat dalam untuk menghindari jebakan.

**Commit**

```bash
git checkout develop && git checkout -b feat/p3-fsm-guard
git add fsm/mode_fsm_v2.py tests/test_fsm_v2.py && git commit -m "feat(fsm): hysteresis, dwell time and smoothed mode weights"
git add agents/oscillation_guard.py tests/test_guard.py && git commit -m "feat(agent): tabu penalty, target commitment and cycle detector"
git commit -am "feat(engine): 2-core peeling for dead-end pockets and trap-safe filter"
git commit -am "refactor(fsm): remove per-action soft guidance bonus" -m "FSM now only modulates evaluator weights"
```

**Eksperimen gate (ablasi, dijalankan terpisah per flag)**:
```bash
python -m experiments.runner --agents E5 --layouts smallClassic mediumClassic --episodes 250 --ablate no_hysteresis
python -m experiments.runner --agents E5 --layouts smallClassic mediumClassic --episodes 250 --ablate no_guard
python -m experiments.runner --agents E5 --layouts smallClassic mediumClassic --episodes 250
```
**Gate P3**: `revisit_ratio` dan `stall_steps` turun signifikan terhadap `v0-baseline`; kematian di kantong buntu turun; winrate non-inferior. Tag `v4-fsm-guard`.

---

### P4. Inti search sinkron E6 (iterative deepening, horizon pruning, Numba)

**Cabang**: `feat/p4-sync-search`

**Tujuan**: bukti bahwa kualitas keputusan sudah lebih baik **sebelum** async. E6 harus mengalahkan E4.

**Logika**

- `_search(state, depth_r, deadline)` berbasis forward model, `@njit`, array datar.
- **Iterative deepening**: `for d in 1..d_max: Q_d = root_Q(d)`; jika timeout di tengah, buang `Q_d` parsial; hanya commit hasil lengkap. Bandingkan aksi **hanya pada kedalaman yang sama**.
- **Interaction-horizon pruning (N1)**: di tiap node chance, ghost dengan `d_maze > 2r` dibekukan (satu transisi tanpa cabang).
- **Model chance node**: seragam atas `legal_ghost` (tanpa berbalik); untuk scared, ghost bergerak setiap 2 tick (bit fase).
- **Move ordering**: aksi hasil iterasi sebelumnya lebih dulu; aksi yang menjauh dari ghost terdekat berikutnya.
- **Nilai batas** untuk pemangkasan Star1: karena nilai berada di sekitar [-500, +500+skor], hitung batas `[L, U]` dan pangkas cabang chance yang mustahil memengaruhi maksimum (terapkan jika terbukti mempercepat; ukur di ablasi).
- **Cache numba**: `@njit(cache=True)` dan pemanasan saat start sesi (waktu kompilasi tidak boleh masuk ke pengukuran latensi).
- Agen E6 = P1 + P2 + P3 + P4, **tanpa** worker.

**Commit**

```bash
git checkout develop && git checkout -b feat/p4-sync-search
git add agents/sync_topology_expectimax.py && git commit -m "feat(search): iterative-deepening expectimax on flat forward model"
git commit -am "feat(search): interaction-horizon pruning (d > 2r) with frozen far ghosts"
git add tests/test_horizon.py && git commit -m "test(search): pruned vs full expectimax equal collision outcomes within horizon"
git commit -am "perf(search): numba njit core with warm-up and cached compilation"
git commit -am "feat(runner): register E6 (sync topology-bounded expectimax) with ablation flags"
```

**Uji `test_horizon.py`**: pada state acak, bandingkan expectimax penuh vs pruned untuk kedalaman kecil; probabilitas dan nilai tabrakan harus identik; selisih nilai total harus <= bound galat N1.

**Alasan**: Python murni di Pi 5 hanya puluhan ribu node per detik (D11); Numba dengan array datar bisa puluhan kali lebih cepat, yang menjadi sumber peningkatan winrate terbesar. Iterative deepening menghapus ketidakadilan perbandingan Q (D2).

**Eksperimen gate**:
```bash
for L in smallClassic mediumClassic originalClassic capsuleClassic trickyClassic; do
  python -m experiments.runner --agents E1 E4 E6 --layouts $L --episodes 500 --ghost random
done
python -m experiments.runner --agents E6 --layouts mediumClassic --episodes 500 --ablate no_horizon
```
**Gate P4**: E6 win% >= E4 pada seluruh layout dengan CI tidak tumpang tindih di minimal 2 layout; deadline-miss <= baseline; kedalaman rata-rata naik. **Jika gate gagal, jangan lanjut ke P5**; lakukan debug (bisect) karena async tidak akan memperbaiki fondasi yang salah. Tag `v5-sync-e6`.

---

### P5. Protokol waktu real-time (pacer)

**Cabang**: `feat/p5-realtime-protocol`

**Masalah**: game CS188 turn-based dan tanpa jeda; worker tidak punya waktu di antara `get_action` (D12).

**Logika**

- `pacer.py`: tetapkan periode tick `T` (default 40 ms = 25 Hz, konsisten dengan `TIME_BUDGET_MS`). Pada `getAction`, tunggu hingga `tick_start + T` (tidur kasar lalu spin pada 0.5 ms terakhir), lalu mulai pengukuran keputusan.
- Dua metrik terpisah: **latensi keputusan Core 0** (harus `<= T_d`, mis. 10 ms) dan **durasi tick**.
- Mode anggaran:
  - `--budget-mode time`: realistis, tidak deterministik (untuk hasil edge).
  - `--budget-mode nodes`: worker dibatasi jumlah node, Core 0 menunggu penghalang (barrier) per tick. **Deterministik**, dipakai untuk ablasi algoritmik yang terpisah dari efek penjadwalan OS.
- Pacing hanya diaktifkan untuk agen asinkron (`--tick-ms 40`); agen sinkron tidak diuntungkan.

**Biaya waktu**: 250 episode x sekitar 300 langkah x 40 ms sekitar 50 menit per konfigurasi di mode `time`. Gunakan N=50-100 untuk pengembangan dan N penuh hanya untuk hasil akhir.

**Commit**

```bash
git checkout develop && git checkout -b feat/p5-realtime-protocol
git add edge/pacer.py && git commit -m "feat(edge): fixed-period tick pacer with spin-wait tail"
git commit -am "feat(runner): add --tick-ms and --budget-mode time|nodes"
git commit -am "feat(telemetry): log tick overrun, decision latency and per-core utilization"
```

**Gate P5**: overrun tick < 1%; mode `nodes` menghasilkan jejak identik pada dua kali run dengan seed sama. Tag `v6-pacer`.

---

### P6. Async E7: worker v2, TT post-decision, pondering

**Cabang**: `feat/p6-async-pondering`

**6a. Snapshot v2 (`shm_v2.py`)**: tambah arah ghost, koordinat ganda, bit fase kecepatan, posisi awal ghost (tulis sekali di `configure_layout`), dan `hash` Zobrist state. Tetap seqlock; ukuran header tidak mengubah offset LUT jarak.

**6b. TT lock-free (`tt_shm.py`)**

- Entri 16 byte: `[key XOR data, data]` (uint64). `data` mengemas: nilai (int16 fixed-point, **nilai-ke-depan**, yaitu hasil search dikurangi skor jalur), kedalaman (uint8), aksi terbaik (2 bit), flag eksak, usia.
- Pembacaan dianggap valid hanya jika `(key XOR data) == hash` (deteksi baca/tulis robek ala Hyatt, tanpa lock).
- Ukuran awal 2^18 entri (4 MB); penggantian "kedalaman lebih dalam menang" dengan usia.

**Catatan penting**: nilai di TT harus **tidak bergantung pada skor yang sudah terkumpul** di jalur (nilai-ke-depan), kalau tidak entri tidak bisa dipakai ulang di state yang sama dari jalur berbeda. `E` direpresentasikan sebagai `skor_jalur + Phi(leaf)`; simpan `Phi`-based value-to-go.

**6c. Worker v2 (`worker_v2.py`) dengan Lazy SMP**

- Tiap worker menjalankan iterative deepening dari root yang sama dengan **kedalaman awal dan urutan gerak berbeda** (diversifikasi), berbagi TT.
- Worker menulis hasil root (Q per aksi, kedalaman) dengan kunci `hash(s_t)`, bukan `seq_id`.

**6d. Pondering (N2)**: setelah Core 0 memilih aksi `a*`, ia mempublikasikan *post-decision state* `sigma`. Worker menghitung himpunan kemungkinan state berikutnya `{s'}` (gabungan gerakan semua ghost; kecil karena tanpa berbalik), mengurutkan menurut probabilitas, membagi antar worker, dan mencari tiap `s'` sampai kedalaman yang muat di sisa tick; hasil masuk TT.

**6e. Keputusan Core 0 (urutan di `get_action`)**

```text
1.  h <- hash(s_t); publish(s_t)
2.  A <- aksi legal tanpa Stop
3.  A_safe <- safety_filter(s_t, A)                         # P3c
4.  FSM v2 update -> bobot halus w_t                         # P3a
5.  untuk a in A_safe: sigma_a <- post_decision_hash(s_t, a)
       (Q_tt[a], d[a]) <- TT.probe(h, a)                     # nilai dari search yang lalu/pondering
6.  Q_reflex[a] <- r(s,a) + E_w(succ(s,a))                   # depth-1, evaluator SAMA, forward model sendiri
7.  jika ada a dengan d[a] < d_min dan waktu < T_d: poll TT singkat
8.  d* <- min_a d[a] (kedalaman bersama);  Q[a] <- Q_tt pada d* jika ada, selain itu Q_reflex
9.  Q[a] -= lambda * visit_penalty(a) + komitmen_target      # P3b
10. pilih argmax Q; tie-break acak ber-seed; jika detektor siklus aktif: mode escape
```

**Alasan**: fusi bobot `0.7^staleness` hilang sepenuhnya (D1). Hasil worker yang terlambat satu tick tetap **eksak** bila state sama, karena `s_{t+1}` adalah cucu pohon `s_t`. Pondering mengubah waktu tick yang menganggur menjadi kedalaman search tanpa menambah latensi Core 0.

**Commit**

```bash
git checkout develop && git checkout -b feat/p6-async-pondering
git add edge/shm_v2.py && git commit -m "feat(shm): v2 snapshot with ghost direction, doubled coords and respawn starts"
git add edge/tt_shm.py tests/test_tt.py && git commit -m "feat(tt): lock-free shared TT with XOR checksum and value-to-go entries"
git add edge/worker_v2.py && git commit -m "feat(worker): iterative-deepening Lazy-SMP worker writing root Q by state hash"
git commit -am "feat(worker): predictive pondering over ghost-outcome successors"
git add agents/async_pondering_expectimax.py && git commit -m "feat(agent): E7 async pondering expectimax on core 0 with TT probe"
git commit -am "feat(runner): register E7 and ablations (no_tt, no_pondering, workers=1|2|3)"
```

**Uji `test_tt.py`**: banyak proses menulis/membaca bersamaan; nol entri korup yang lolos checksum; nilai probe sama dengan nilai yang ditulis.

**Eksperimen gate**:
```bash
python -m experiments.runner --agents E6 E7 --layouts smallClassic mediumClassic originalClassic \
       --episodes 250 --tick-ms 40 --budget-mode time
python -m experiments.runner --agents E7 --layouts mediumClassic --episodes 250 --tick-ms 40 --ablate no_tt
python -m experiments.runner --agents E7 --layouts mediumClassic --episodes 250 --tick-ms 40 --ablate no_pondering
python -m experiments.runner --agents E7 --layouts mediumClassic --episodes 250 --tick-ms 40 --workers 1
```
**Gate P6**: E7 >= E6 pada win% dengan latensi Core 0 lebih rendah, atau kedalaman efektif lebih besar pada latensi yang sama. Setiap ablasi (no_tt, no_pondering) harus memperburuk E7 secara terukur; jika tidak, komponen itu **tidak boleh diklaim sebagai kontribusi**. Tag `v7-async-e7`.

---

### P7. Inferensi tipe ghost (uji generalisasi)

**Cabang**: `feat/p7-ghost-inference`

**Logika (`inference/ghost_belief.py`)**: per ghost, simpan posterior atas tipe `z` dalam {Random, Directional}.
- Setelah tiap tick, amati aksi ghost (arah yang tercatat di `ghostState.configuration.direction`) dan state post-decision sebelum ghost bergerak (posisi Pac-Man setelah ia bergerak).
- Likelihood: Random `1/|L|`; Directional `bestProb/|best| * [a in best] + (1 - bestProb)/|L|`, dengan `best` = aksi yang meminimalkan jarak Manhattan ke Pac-Man (memaksimalkan saat scared), `|L|` = aksi legal tanpa berbalik.
- Pembaruan Bayes dengan batas bawah 0.02 (hindari kunci mati).
- Distribusi chance node = campuran `sum_z p(z) P(a | z)`.

**Alasan dan keterbatasan jujur**: pada protokol utama (RandomGhost) posterior akan konvergen ke Random sehingga gain mendekati nol; nilai fitur ini ada pada tabel generalisasi terhadap DirectionalGhost dan pada pembuktian bahwa agen tidak overfit ke satu tipe ghost. Jangan klaim sebagai penyebab kenaikan winrate utama.

**Commit**

```bash
git checkout develop && git checkout -b feat/p7-ghost-inference
git add inference/ghost_belief.py && git commit -m "feat(infer): Bayesian ghost-type posterior (Random vs Directional)"
git commit -am "feat(search): mixture chance model driven by ghost posterior"
git commit -am "test(infer): posterior convergence on simulated ghost traces"
```

**Eksperimen gate**:
```bash
python -m experiments.runner --agents E6 E7 --layouts mediumClassic --episodes 250 --ghost directional
python -m experiments.runner --agents E7 --layouts mediumClassic --episodes 250 --ghost directional --ablate no_inference
```
Tag `v8-inference`.

---

### P8. Penyetelan bobot dan distilasi (opsional)

**Cabang**: `feat/p8-tuning`

- **CMA-ES** (`pip install cma`) atas vektor bobot `w` (evaluator + target FSM) menggunakan **E6 sinkron** (cepat, deterministik).
- **Pisahkan seed**: latih pada seed 0..199, laporkan pada seed 1000..1249 (jangan menyetel pada seed pengujian). Objektif: `winrate - alpha * (latensi/anggaran) - beta * revisit_ratio`.
- (Opsional) distilasi: latih evaluator linear kecil dari Q hasil search kedalaman besar secara offline, deploy sebagai reflex Core 0.

```bash
git checkout develop && git checkout -b feat/p8-tuning
git add experiments/tune_cmaes.py && git commit -m "feat(tune): CMA-ES weight tuning with train/test seed split"
git add config_tuned.json && git commit -m "exp(p8): tuned weights from CMA-ES (train seeds 0-199)"
```
Tag `v9-tuned`.

---

### P9. Eksperimen akhir, statistik, dan artefak paper

**Cabang**: `exp/p9-final`

**Matriks eksperimen**

| Faktor | Nilai |
|---|---|
| Agen | B1-B4, E1, E4, E5, **E6, E7**, varian ablasi |
| Layout | smallClassic, mediumClassic, originalClassic, capsuleClassic, trickyClassic, contestClassic |
| Ghost | Random (utama), Directional (generalisasi) |
| Jumlah ghost | 1-4 (layout default, tambah variasi lewat `--num-ghosts`) |
| Episode | **N >= 500** per konfigurasi pada layout utama (N=250 memberi CI sekitar +/-6 poin di win 50%) |
| Seed | `1000..1000+N-1`, terpisah dari seed tuning |

**Metrik**: win% dengan CI Wilson 95%, skor rata-rata, langkah per kemenangan, `revisit_ratio`, `stall`, latensi p50/p95/p99, deadline-miss rate, nodes per detik, kedalaman rata-rata, utilisasi per core, **energi per game** (power meter USB-C atau INA219; catat juga suhu dan `get_throttled`).

**Ablasi wajib**: tanpa FSM v2, tanpa hysteresis, tanpa penjaga osilasi, tanpa filter pocket, tanpa horizon pruning, tanpa TT, tanpa pondering, sync vs async, workers 1/2/3, tanpa inferensi.

**Grafik**: kurva Pareto win% vs latensi Core 0, win% vs total CPU-ms per keputusan (untuk adil terhadap agen sinkron), speedup 1 menuju 3 core, histogram kedalaman, kurva osilasi per versi (v0 hingga v9).

**Praktik Pi 5**: governor `performance`, pendinginan aktif, `isolcpus=1,2,3` di `cmdline.txt` bila perlu, `gc.freeze()` setelah inisialisasi, catat versi Python/Numba/NumPy, jalankan benchmark dalam kondisi suhu stabil.

```bash
git checkout develop && git checkout -b exp/p9-final
python -m experiments.runner --agents B3 B4 E1 E4 E5 E6 E7 --layouts smallClassic mediumClassic originalClassic \
       --episodes 500 --tick-ms 40 --ghost random
python -m experiments.stat_analysis --latex results/tables
git add results/summary results/tables results/LEDGER.md
git commit -m "exp(p9): final benchmark all agents N=500 on Pi 5"
git tag -a v10-paper-final -m "Frozen results used in the paper"
git push origin develop --tags
```

---

## 8. Pemetaan fase ke bagian paper

| Bagian paper | Isi | Fase |
|---|---|---|
| Problem and Setting | Aturan CS188, ghost Random/Directional, anggaran 40 ms | 1 |
| Method A: Forward model dan evaluator | Evaluator tunggal, medan potensial | P1, P2 |
| Method B: Mode FSM v2 dan penjaga | Hysteresis, bobot halus, anti-osilasi, filter pocket | P3 |
| Method C: Topology-Bounded Search | N1 (teorema dan bukti), iterative deepening | P4 |
| Method D: Asynchronous Architecture | TT post-decision, Lazy SMP, pondering, protokol tick | P5, P6 |
| Method E: Opponent Inference | Posterior tipe ghost | P7 |
| Experiments | Baseline, ablasi, Pareto, edge (latensi, energi) | P0, P9 |
| Threats to Validity | Non-determinisme async, ukuran sampel, seed tuning terpisah | P5, P8, P9 |

---

## 9. Daftar risiko

| Risiko | Mitigasi |
|---|---|
| Numba sulit dipasang di Pi 5 / Python versi baru | Uji `pip install numba` di fase P4 awal; fallback Cython atau array datar murni NumPy; catat versi |
| Waktu kompilasi JIT mengganggu pengukuran | `cache=True` dan pemanasan saat start sesi, dikeluarkan dari latensi |
| Non-determinisme async menyulitkan reproduksi | Mode `--budget-mode nodes` untuk ablasi algoritmik; mode `time` hanya untuk klaim edge |
| Pondering tidak memberi gain terukur | Ablasi `no_pondering` menentukan; jika tidak signifikan, turunkan dari klaim kontribusi |
| E6 tidak mengalahkan E4 pada P4 | Hentikan sebelum P5; `git bisect` terhadap `v4-fsm-guard`, periksa differential test |
| Overfit bobot pada seed uji | Pisahkan seed tuning (0-199) dan seed laporan (1000+) |
| Klaim novelty ternyata sudah ada | Survei literatur sebelum menulis; framing pada kombinasi, bukti N1, dan evaluasi edge |
| Batas LUT 32x32 | Semua layout Berkeley standar muat; tambahkan assert saat `configure_layout` |

---

## 10. Checklist pemantauan

- [ ] P0 baseline terukur, `BASELINE.md` terisi, tag `v1-instrumented`
- [ ] P1 differential test 0 mismatch, tag `v2-engine`
- [ ] P2 evaluator tunggal, tag `v3-eval`
- [ ] P3 FSM v2, penjaga, filter pocket, tag `v4-fsm-guard`
- [ ] P4 E6 mengalahkan E4 (gate keras), tag `v5-sync-e6`
- [ ] P5 pacer dan mode nodes deterministik, tag `v6-pacer`
- [ ] P6 E7 dengan TT dan pondering, tiap ablasi terbukti, tag `v7-async-e7`
- [ ] P7 inferensi tipe ghost, tag `v8-inference`
- [ ] P8 bobot ditala (opsional), tag `v9-tuned`
- [ ] P9 hasil final N >= 500, tabel LaTeX, tag `v10-paper-final`
- [ ] Survei literatur dan verifikasi sitasi untuk N1-N6
