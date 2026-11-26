"""
Runner benchmark terpadu untuk Paper 2 (TB-FSM, TB-LAYA, TB-JEV, TB-GD1)
pada skenario --ghost random | directional | mixed di Raspberry Pi 5 (25 Hz / 40 ms).

Contoh uji cepat (3 seed):
  python benchmarks/run_eval.py --router fsm --layout originalClassic --ghost mixed --seeds 1000-1002
  python benchmarks/run_eval.py --router jev --layout originalClassic --ghost mixed --seeds 1000-1002 --use-probabilities

Contoh benchmark penuh (N=100, auto-resume):
  python benchmarks/run_eval.py --router jev --layout originalClassic --ghost mixed --seeds 1000-1099 \
      --use-probabilities --out results/paper2/tb_jev_original_mixed.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

# Pastikan root repo & berkeley_engine masuk sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
BERKELEY_DIR = REPO_ROOT / "berkeley_engine"
for p in (str(REPO_ROOT), str(BERKELEY_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import layout as cs188_layout  # noqa: E402
import pacman  # noqa: E402
import textDisplay  # noqa: E402

from agents.modular_tb_agent import ModularTBExpectimaxAgent  # noqa: E402
from envs.ghost_factory import VALID_GHOST_MODES, make_ghosts  # noqa: E402
from evaluator.tuned_weights import resolve_tuned_targets  # noqa: E402
from evaluator.unified_eval import make_default_weights  # noqa: E402
from fsm.mode_fsm_v2 import MODE_TARGET_WEIGHTS, TacticalMode  # noqa: E402
from routers.decision_routers import LayaBackend  # noqa: E402
from routers.registry import VALID_ROUTERS, create_router  # noqa: E402


def load_layout(name: str):
    """Load `<name>.lay` langsung dari berkeley_engine/layouts/ via cs188 tryToLoad."""
    filename = name if name.endswith(".lay") else name + ".lay"
    return cs188_layout.tryToLoad(str(BERKELEY_DIR / "layouts" / filename))


def _compute_revisit_ratio(positions: List[Tuple[int, int]]) -> float:
    """
    Menggunakan compute_trajectory_metrics dari experiments/runner.py jika tersedia
    agar definisi Revisit Ratio 100% konsisten dengan Paper 1.
    """
    try:
        from experiments.runner import compute_trajectory_metrics

        metrics = compute_trajectory_metrics(positions)
        if isinstance(metrics, dict) and "revisit_ratio" in metrics:
            return float(metrics["revisit_ratio"])
    except Exception:
        pass

    # Fallback standar: rasio langkah kembali ke sel yang baru dikunjungi dalam window 8 langkah
    if len(positions) <= 2:
        return 0.0
    revisits = 0
    for i in range(2, len(positions)):
        if positions[i] in positions[max(0, i - 8) : i]:
            revisits += 1
    return revisits / float(len(positions))


class RealTimeTimedWrapper:
    """
    Pembungkus agen CS188 untuk mencatat latensi murni per tick (ms),
    mendeteksi pelanggaran deadline 25 Hz (40 ms), dan menjaga pacing 25 Hz nyata.
    """

    def __init__(
        self,
        agent: ModularTBExpectimaxAgent,
        *,
        deadline_ms: float = 40.0,
        max_steps: int = 1500,
        stall_limit: int = 80,
        pace_realtime: bool = True,
    ) -> None:
        self.agent = agent
        self.deadline_ms = float(deadline_ms)
        self.period_s = self.deadline_ms / 1000.0
        self.max_steps = int(max_steps)
        self.stall_limit = int(stall_limit)
        self.pace_realtime = bool(pace_realtime)

        self.game = None
        self.dt_ms_list: List[float] = []
        self.depths: List[int] = []
        self.nodes_list: List[int] = []
        self.positions: List[Tuple[int, int]] = []
        self.violations: int = 0
        self.stalled: bool = False
        self._last_food: Optional[int] = None
        self._no_food_streak: int = 0
        self._next_tick_time: Optional[float] = None

    def registerInitialState(self, state) -> None:
        self.agent.registerInitialState(state)
        self.dt_ms_list = []
        self.depths = []
        self.nodes_list = []
        self.positions = []
        self.violations = 0
        self.stalled = False
        self._last_food = int(state.getNumFood())
        self._no_food_streak = 0
        self._next_tick_time = time.perf_counter()

    def getAction(self, state) -> str:
        pos = state.getPacmanPosition()
        self.positions.append((int(round(pos[0])), int(round(pos[1]))))

        cur_food = int(state.getNumFood())
        if self._last_food is not None and cur_food < self._last_food:
            self._no_food_streak = 0
        else:
            self._no_food_streak += 1
        self._last_food = cur_food

        if len(self.dt_ms_list) >= self.max_steps or (
            self.stall_limit > 0 and self._no_food_streak >= self.stall_limit
        ):
            self.stalled = True
            if self.game is not None:
                self.game.gameOver = True
            return "Stop"

        # Jaga siklus 25 Hz nyata agar delay async router proporsional dengan dunia nyata
        if self.pace_realtime and self._next_tick_time is not None:
            now = time.perf_counter()
            if now < self._next_tick_time:
                time.sleep(self._next_tick_time - now)
            self._next_tick_time = max(time.perf_counter(), self._next_tick_time) + self.period_s

        gc.disable()
        t0 = time.perf_counter()
        try:
            action = self.agent.get_action(state)
        finally:
            t1 = time.perf_counter()
            gc.enable()
            if hasattr(pacman.GameState, "explored"):
                pacman.GameState.explored.clear()

        dt_ms = (t1 - t0) * 1000.0
        self.dt_ms_list.append(dt_ms)
        self.depths.append(int(self.agent.last_completed_depth))
        self.nodes_list.append(int(self.agent.nodes_expanded))
        if dt_ms > self.deadline_ms:
            self.violations += 1
        return action


# Nama komponen vektor bobot, urut sesuai make_default_weights()/UnifiedEvaluator.
_WEIGHT_KEYS = (
    "w_f", "w_n", "w_c", "w_cap", "ghost_k", "ghost_tau", "w_s", "w_t", "w_v", "cap_radius",
)

# Override per-mode di atas MODE_TARGET_WEIGHTS; hanya komponen yang disebut yang diganti.
TUNING_PRESETS: Dict[str, Dict[int, Dict[str, float]]] = {
    "none": {},
    # L2: penalti kantong buntu (trap) lebih keras saat kabur, ghost decay lebih landai
    "l2_evade_trap": {
        int(TacticalMode.FLEE_GHOST): {"w_t": 340.0, "ghost_tau": 1.30},
    },
    # L2: bonus teritori aman Voronoi dinyalakan (default: hanya evade yang > 0)
    "l2_voronoi": {
        int(TacticalMode.EAT_PELLETS): {"w_v": 0.15},
        int(TacticalMode.FLEE_GHOST): {"w_v": 0.9},
        int(TacticalMode.RAID_POWER): {"w_v": 0.2},
    },
}


def build_mode_targets(preset: str, weights_path: str = "") -> Dict[int, np.ndarray]:
    """Target bobot per-mode FSM: MODE_TARGET_WEIGHTS, atau hasil tuning bila --weights-path diisi."""
    targets = None
    if weights_path:
        _, targets = resolve_tuned_targets(weights_path)
    if not targets:
        targets = {
            int(m): np.array(v, dtype=np.float64) for m, v in MODE_TARGET_WEIGHTS.items()
        }

    overrides = TUNING_PRESETS[preset]
    if not overrides:
        return targets

    out: Dict[int, np.ndarray] = {}
    for mode, vec in targets.items():
        vals = dict(zip(_WEIGHT_KEYS, (float(x) for x in vec)))
        vals.update(overrides.get(mode, {}))
        out[mode] = make_default_weights(**vals)
    return out


def parse_seeds(spec: str) -> List[int]:
    spec = spec.strip()
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def load_completed_seeds(out_path: Optional[Path]) -> Set[int]:
    if out_path is None or not out_path.exists():
        return set()
    done: Set[int] = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "seed" in rec:
                done.add(int(rec["seed"]))
        except json.JSONDecodeError:
            continue
    return done


def compute_belief_accuracy(p_dir_vec: List[float], ghost_labels: List[str]) -> float:
    if not p_dir_vec or not ghost_labels:
        return 0.0
    n = min(len(p_dir_vec), len(ghost_labels))
    correct = 0
    for i in range(n):
        pred = "directional" if p_dir_vec[i] >= 0.5 else "random"
        if pred == ghost_labels[i]:
            correct += 1
    return correct / float(n)


def warmup_system(lay, agent: ModularTBExpectimaxAgent, router) -> None:
    print("[WARMUP] Mengompilasi kernel Numba JIT & mempersiapkan router...", flush=True)
    t0 = time.perf_counter()
    # Warmup model lokal LAYA sebelum episode 1
    backend = getattr(router, "backend", None)
    if isinstance(backend, LayaBackend):
        laya_ms = backend.warmup()
        print(f"[WARMUP] LayaBackend siap dalam {laya_ms:.1f} ms.", flush=True)

    # 1 langkah dummy pada layout target untuk memicu kompilasi Numba penuh
    ghosts, _ = make_ghosts(lay.getNumGhosts(), "random", seed=0)
    rules = pacman.ClassicGameRules(timeout=30)
    dummy_game = rules.newGame(
        lay, agent, ghosts, textDisplay.NullGraphics(), quiet=True, catchExceptions=False
    )
    agent.registerInitialState(dummy_game.state)
    _ = agent.get_action(dummy_game.state)
    # Tunggu sebentar jika ada background call warmup
    time.sleep(0.05)
    print(f"[WARMUP] Selesai dalam {(time.perf_counter() - t0) * 1000.0:.1f} ms.\n", flush=True)


def run_single_episode(
    seed: int,
    lay,
    agent: ModularTBExpectimaxAgent,
    ghost_mode: str,
    *,
    deadline_ms: float,
    max_steps: int,
    stall_limit: int,
    pace_realtime: bool,
    use_gui: bool,
    meta: Optional[dict] = None,
) -> dict:
    gc.collect()
    random.seed(seed)
    np.random.seed(seed)

    if use_gui:
        import graphicsDisplay

        display = graphicsDisplay.PacmanGraphics(1.0, frameTime=0.05)
    else:
        display = textDisplay.NullGraphics()

    ghosts, ghost_labels = make_ghosts(lay.getNumGhosts(), ghost_mode, seed=seed)
    wrapper = RealTimeTimedWrapper(
        agent,
        deadline_ms=deadline_ms,
        max_steps=max_steps,
        stall_limit=stall_limit,
        pace_realtime=pace_realtime,
    )
    rules = pacman.ClassicGameRules(timeout=30)
    game = rules.newGame(
        lay, wrapper, ghosts, display, quiet=(not use_gui), catchExceptions=False
    )
    wrapper.game = game

    t_ep0 = time.perf_counter()
    game.run()
    wall_s = time.perf_counter() - t_ep0

    dt = wrapper.dt_ms_list
    steps = len(dt)
    win = bool(game.state.isWin() and not wrapper.stalled)
    score = float(game.state.getScore())
    revisit_ratio = _compute_revisit_ratio(wrapper.positions)
    violation_pct = (100.0 * wrapper.violations / steps) if steps > 0 else 0.0

    telemetry = agent.get_episode_telemetry()
    p_dir_final = agent.get_belief_vector()
    belief_acc = compute_belief_accuracy(p_dir_final, ghost_labels)
    mode_counts = dict(Counter(agent.mode_history))

    return {
        "seed": seed,
        "router": agent.router.name,
        "ghost_mode": ghost_mode,
        "ghost_labels": ghost_labels,
        "win": win,
        "stalled": wrapper.stalled,
        "score": round(score, 2),
        "steps": steps,
        "wall_s": round(wall_s, 2),
        "revisit_pct": round(revisit_ratio * 100.0, 2),
        "mean_dt_ms": round(float(np.mean(dt)), 3) if dt else 0.0,
        "p95_dt_ms": round(float(np.percentile(dt, 95)), 3) if dt else 0.0,
        "max_dt_ms": round(float(np.max(dt)), 3) if dt else 0.0,
        "violation_pct": round(violation_pct, 3),
        "mean_depth": round(float(np.mean(wrapper.depths)), 2) if wrapper.depths else 0.0,
        "mode_counts": mode_counts,
        "router_calls": telemetry["router_stats"].get("calls", []),
        "mean_nodes": round(float(np.mean(wrapper.nodes_list)), 1) if wrapper.nodes_list else 0.0,
        "mean_router_ms": telemetry["mean_router_ms"],
        "mean_search_ms": telemetry["mean_search_ms"],
        "emergency_ticks": telemetry["emergency_ticks"],
        "belief_final_p_dir": [round(x, 3) for x in p_dir_final],
        "belief_acc_pct": round(belief_acc * 100.0, 1),
        "api_calls": telemetry["router_stats"].get("total_calls", 0),
        "api_errors": telemetry["router_stats"].get("error_count", 0),
        "mean_api_ms": telemetry["router_stats"].get("mean_api_ms", 0.0),
        "cost_usd": telemetry["router_stats"].get("total_cost_usd", 0.0),
        **(meta or {}),
    }


def print_summary(records: List[dict], args) -> None:
    if not records:
        print("\nTidak ada episode untuk diringkas.")
        return

    n = len(records)
    win_rate = 100.0 * sum(1 for r in records if r["win"]) / n
    mean_score = float(np.mean([r["score"] for r in records]))
    std_score = float(np.std([r["score"] for r in records]))
    mean_revisit = float(np.mean([r["revisit_pct"] for r in records]))
    mean_dt = float(np.mean([r["mean_dt_ms"] for r in records]))
    p95_dt = float(np.mean([r["p95_dt_ms"] for r in records]))
    max_dt = float(np.max([r["max_dt_ms"] for r in records]))
    mean_viol = float(np.mean([r["violation_pct"] for r in records]))
    mean_belief = float(np.mean([r["belief_acc_pct"] for r in records]))
    mean_calls = float(np.mean([r["api_calls"] for r in records]))
    ok_latencies = [
        float(c["latency_ms"])
        for r in records
        for c in r.get("router_calls", [])
        if c.get("ok") and c.get("latency_ms") is not None
    ]
    if ok_latencies:
        mean_api_ms = float(np.mean(ok_latencies))
        p95_api_ms = float(np.percentile(ok_latencies, 95))
    else:
        fallback = [float(r["mean_api_ms"]) for r in records if r.get("api_calls", 0) > 0]
        mean_api_ms = float(np.mean(fallback)) if fallback else 0.0
        p95_api_ms = 0.0
    total_api_errors = sum(int(r.get("api_errors", 0)) for r in records)
    total_cost = sum(float(r["cost_usd"]) for r in records)

    print("\n" + "=" * 72)
    print(
        f"RINGKASAN | Router={records[0]['router']} | Layout={args.layout} | "
        f"Ghost={args.ghost} | N={n} | use_probs={args.use_probabilities}"
    )
    print("=" * 72)
    print(f"  Win Rate           : {win_rate:6.2f}%")
    print(f"  Cumulative Reward  : {mean_score:7.1f} +- {std_score:.1f}")
    print(f"  Revisit Ratio      : {mean_revisit:6.2f}%")
    print(f"  Local DT (Mean/P95): {mean_dt:6.2f} ms / {p95_dt:6.2f} ms (Max: {max_dt:.2f} ms)")
    print(f"  Deadline Violation : {mean_viol:6.2f}% (Batas: {args.deadline_ms:.1f} ms)")
    print(f"  Belief Accuracy    : {mean_belief:6.1f}%")
    print(
        f"  Router Calls/Ep    : {mean_calls:6.1f} | Mean API: {mean_api_ms:.1f} ms | "
        f"P95 API: {p95_api_ms:.1f} ms | Errors: {total_api_errors} | "
        f"Total Cost: ${total_cost:.5f}"
    )
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark terpadu TB-FSM / TB-LAYA / TB-JEV / TB-GD1.")
    parser.add_argument("--router", choices=VALID_ROUTERS, required=True)
    parser.add_argument("--layout", default="originalClassic")
    parser.add_argument("--ghost", choices=VALID_GHOST_MODES, default="mixed")
    parser.add_argument("--seeds", default="1000-1002", help="Rentang '1000-1099' atau daftar '1000,1001'.")
    parser.add_argument("--deadline-ms", type=float, default=40.0, help="Batas 25 Hz (40 ms).")
    parser.add_argument("--search-deadline-ms", type=float, default=10.0, help="Batas pencarian lokal TB-EM (ms).")
    parser.add_argument("--max-nodes", type=int, default=4500, help="Batas node per langkah TB-EM.")
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--stall-limit", type=int, default=80)
    parser.add_argument("--use-probabilities", action="store_true", help="Campur bobot memakai probabilitas router.")
    parser.add_argument("--no-inference", action="store_true", help="Matikan inferensi Bayesian campuran pada kernel.")
    parser.add_argument("--no-pace", action="store_true", help="Matikan jeda 25 Hz (hanya untuk debug cepat TB-FSM).")
    parser.add_argument("--laya-threads", type=int, default=2)
    parser.add_argument("--cooldown-ticks", type=int, default=8)
    parser.add_argument("--periodic-ticks", type=int, default=25)
    parser.add_argument(
        "--tuning-preset",
        choices=list(TUNING_PRESETS),
        default="none",
        help="Override bobot per-mode di atas MODE_TARGET_WEIGHTS.",
    )
    parser.add_argument("--weights-path", default="", help="JSON record bobot hasil tuning (opsional).")
    parser.add_argument("--out", default="", help="Path file .jsonl untuk simpan hasil + auto-resume.")
    parser.add_argument("--verbose-calls", action="store_true", help="Cetak tiap panggilan router per episode.")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    lay = load_layout(args.layout)
    if lay is None:
        raise SystemExit(f"Layout '{args.layout}' tidak ditemukan di berkeley_engine/layouts/.")

    seeds = parse_seeds(args.seeds)
    out_path = Path(args.out) if args.out else None
    done_seeds = load_completed_seeds(out_path)
    pending_seeds = [s for s in seeds if s not in done_seeds]

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if done_seeds:
            print(f"[RESUME] {len(done_seeds)} seed sudah selesai di {out_path}; sisa {len(pending_seeds)} seed.")

    router = create_router(
        args.router,
        use_probabilities=args.use_probabilities,
        min_cooldown_ticks=args.cooldown_ticks,
        periodic_ticks=args.periodic_ticks,
        laya_threads=args.laya_threads,
        targets=build_mode_targets(args.tuning_preset, args.weights_path),
    )
    ablate = ("no_inference",) if args.no_inference else ()
    agent = ModularTBExpectimaxAgent(
        router=router,
        deadline_s=args.search_deadline_ms / 1000.0,
        max_nodes_per_move=args.max_nodes,
        ablate=ablate,
    )

    try:
        if pending_seeds:
            warmup_system(lay, agent, router)

        session_records: List[dict] = []
        for idx, seed in enumerate(pending_seeds, start=1):
            rec = run_single_episode(
                seed=seed,
                lay=lay,
                agent=agent,
                ghost_mode=args.ghost,
                deadline_ms=args.deadline_ms,
                max_steps=args.max_steps,
                stall_limit=args.stall_limit,
                pace_realtime=(not args.no_pace),
                use_gui=args.gui,
                meta={
                    "layout": args.layout,
                    "use_probabilities": args.use_probabilities,
                    "search_deadline_ms": args.search_deadline_ms,
                    "max_nodes": args.max_nodes,
                    "tuning_preset": args.tuning_preset,
                },
            )
            if out_path is not None:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            session_records.append(rec)

            status = "WIN " if rec["win"] else ("STAL" if rec["stalled"] else "LOSE")
            print(
                f"[{idx:3d}/{len(pending_seeds):3d}] seed={seed} {status} | "
                f"score={rec['score']:7.1f} | steps={rec['steps']:3d} | "
                f"revisit={rec['revisit_pct']:5.1f}% | "
                f"dt={rec['mean_dt_ms']:5.2f}ms (p95={rec['p95_dt_ms']:5.2f}ms) | "
                f"viol={rec['violation_pct']:4.1f}% | "
                f"d={rec['mean_depth']:4.1f} | modes={rec['mode_counts']} | "
                f"belief={rec['belief_acc_pct']:5.1f}% | calls={rec['api_calls']:2d}"
                + (f" | err={rec['api_errors']}" if rec["api_errors"] > 0 else ""),
                flush=True,
            )
            if args.verbose_calls:
                for c in rec["router_calls"]:
                    print(
                        f"      tick={c.get('tick')} reason={c.get('reason')} "
                        f"choice={c.get('choice')} p={c.get('probabilities')} "
                        f"lat={c.get('latency_ms')}ms err={c.get('error')}",
                        flush=True,
                    )

        # Muat seluruh rekaman (termasuk dari sesi sebelumnya bila resume) untuk ringkasan.
        # Tanpa --out, ringkas rekaman sesi ini (session_records) agar tetap tercetak.
        all_records: List[dict] = list(session_records)
        if out_path is not None and out_path.exists():
            seed_set = set(seeds)
            all_records = [
                json.loads(line)
                for line in out_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            all_records = [r for r in all_records if int(r.get("seed", -1)) in seed_set]
        print_summary(all_records, args)
    finally:
        router.close()


if __name__ == "__main__":
    main()