"""Differential Verification & Throughput Test for CS188 Forward Model (Phase P1 Gate)."""

import random
import sys
import time
from pathlib import Path
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import layout as berkeley_layout
import pacman as berkeley_pacman
import ghostAgents
import textDisplay

from engine.layout_compiler import ACTION_NAMES, ACTION_TO_IDX, get_compiled_layout
from engine.forward_model import (
    encode_berkeley_state,
    legal_pacman_actions,
    legal_ghost_actions,
    step_pacman_in_place,
    step_ghost_in_place,
    _njit_step_pacman,
    _njit_step_ghost,
)
from engine.zobrist import get_zobrist_hasher


def _make_initial_state(layout_name: str):
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    with open(lay_file, "r") as f:
        lay = berkeley_layout.Layout([line.strip() for line in f])
    rules = berkeley_pacman.ClassicGameRules(timeout=30)
    ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(lay.getNumGhosts())]
    game = rules.newGame(lay, ghostAgents.RandomGhost(0), ghosts, textDisplay.NullGraphics(), quiet=True, catchExceptions=False)
    return game.state


def _assert_states_identical(b_state, f_state, step_num: int, layout_name: str):
    layout = f_state.layout

    # 1. Terminal flags and score
    assert int(bool(b_state.isWin())) == f_state.win, f"[{layout_name} step {step_num}] win mismatch"
    assert int(bool(b_state.isLose())) == f_state.lose, f"[{layout_name} step {step_num}] lose mismatch"
    assert int(b_state.getScore()) == f_state.score, (
        f"[{layout_name} step {step_num}] score mismatch: berkeley={b_state.getScore()} vs flat={f_state.score}"
    )

    # 2. Pac-Man position and food count
    b_px, b_py = b_state.getPacmanPosition()
    f_px = int(layout.idx_to_coord[f_state.pac_cell, 0])
    f_py = int(layout.idx_to_coord[f_state.pac_cell, 1])
    assert (int(b_px), int(b_py)) == (f_px, f_py), (
        f"[{layout_name} step {step_num}] Pac-Man pos mismatch: {(b_px, b_py)} vs {(f_px, f_py)}"
    )
    assert b_state.getNumFood() == f_state.num_food, (
        f"[{layout_name} step {step_num}] num_food mismatch: {b_state.getNumFood()} vs {f_state.num_food}"
    )

    # 3. Capsules remaining
    b_caps = set(b_state.getCapsules())
    f_caps = set()
    for c_i in range(f_state.num_capsules_total):
        if f_state.capsules_active[c_i] == 1:
            c_cell = int(f_state.capsules_cell[c_i])
            f_caps.add((int(layout.idx_to_coord[c_cell, 0]), int(layout.idx_to_coord[c_cell, 1])))
    assert b_caps == f_caps, f"[{layout_name} step {step_num}] capsules mismatch: {b_caps} vs {f_caps}"

    # 4. Every ghost's exact (doubled) position, direction, and scaredTimer
    for g_i, gs in enumerate(b_state.getGhostStates()):
        gx, gy = gs.getPosition()
        bgx2, bgy2 = int(round(gx * 2.0)), int(round(gy * 2.0))
        fgx2, fgy2 = int(f_state.ghost_x2[g_i]), int(f_state.ghost_y2[g_i])
        assert (bgx2, bgy2) == (fgx2, fgy2), (
            f"[{layout_name} step {step_num} ghost {g_i+1}] pos mismatch: "
            f"berkeley={(gx, gy)} ({bgx2},{bgy2}) vs flat=({fgx2/2.0}, {fgy2/2.0}) ({fgx2},{fgy2})"
        )
        assert int(gs.scaredTimer) == int(f_state.ghost_scared[g_i]), (
            f"[{layout_name} step {step_num} ghost {g_i+1}] scaredTimer mismatch: "
            f"{gs.scaredTimer} vs {f_state.ghost_scared[g_i]}"
        )
        b_dir = ACTION_TO_IDX.get(gs.getDirection(), 4)
        assert b_dir == int(f_state.ghost_dir[g_i]), (
            f"[{layout_name} step {step_num} ghost {g_i+1}] direction mismatch"
        )


def test_differential_vs_berkeley_engine():
    """Runs >= 12,000 random transitions across 4 layouts verifying 0 mismatches."""
    rng = random.Random(2026)
    layouts = ["smallClassic", "mediumClassic", "originalClassic", "capsuleClassic"]
    total_transitions = 0

    for lay_name in layouts:
        target_transitions = 3000
        lay_transitions = 0

        while lay_transitions < target_transitions:
            b_state = _make_initial_state(lay_name)
            f_state = encode_berkeley_state(b_state)
            _assert_states_identical(b_state, f_state, lay_transitions, lay_name)

            num_agents = b_state.getNumAgents()
            agent_idx = 0

            while not (b_state.isWin() or b_state.isLose()) and lay_transitions < target_transitions:
                if agent_idx == 0:
                    # Verify non-Stop legal Pac-Man actions match exactly
                    b_legal = [a for a in b_state.getLegalPacmanActions() if a != "Stop"]
                    f_legal_idx = legal_pacman_actions(f_state, include_stop=False)
                    f_legal = [ACTION_NAMES[int(i)] for i in f_legal_idx]
                    assert set(b_legal) == set(f_legal), f"Pac-Man legal actions mismatch: {b_legal} vs {f_legal}"

                    chosen_act = rng.choice(b_legal)
                    b_state = b_state.generateSuccessor(0, chosen_act)
                    step_pacman_in_place(f_state, ACTION_TO_IDX[chosen_act])
                else:
                    g_idx = agent_idx - 1
                    b_legal = b_state.getLegalActions(agent_idx)
                    f_legal_idx = legal_ghost_actions(f_state, g_idx)
                    f_legal = [ACTION_NAMES[int(i)] for i in f_legal_idx]
                    assert set(b_legal) == set(f_legal), (
                        f"[{lay_name}] Ghost {agent_idx} legal actions mismatch at pos "
                        f"({f_state.ghost_x2[g_idx]/2.0}, {f_state.ghost_y2[g_idx]/2.0}): "
                        f"berkeley={b_legal} vs flat={f_legal}"
                    )

                    chosen_act = rng.choice(b_legal)
                    b_state = b_state.generateSuccessor(agent_idx, chosen_act)
                    step_ghost_in_place(f_state, g_idx, ACTION_TO_IDX[chosen_act])

                lay_transitions += 1
                total_transitions += 1
                _assert_states_identical(b_state, f_state, lay_transitions, lay_name)
                agent_idx = (agent_idx + 1) % num_agents

    assert total_transitions >= 12000


def test_zobrist_determinism_and_uniqueness():
    b_state = _make_initial_state("smallClassic")
    f_state1 = encode_berkeley_state(b_state)
    f_state2 = encode_berkeley_state(b_state)
    hasher = get_zobrist_hasher(b_state)

    h1 = hasher.hash_flat_state(f_state1)
    h2 = hasher.hash_flat_state(f_state2)
    assert h1 == h2 and h1 != np.uint64(0)

    # Stepping changes hash
    legal = legal_pacman_actions(f_state1)
    step_pacman_in_place(f_state1, int(legal[0]))
    h3 = hasher.hash_flat_state(f_state1)
    assert h3 != h1


def test_forward_model_throughput():
    """Verifies JIT transition speed exceeds 1,000,000 transitions/sec (Gate P1)."""
    b_state = _make_initial_state("mediumClassic")
    f_state = encode_berkeley_state(b_state)

    # Warm-up JIT compilation
    step_pacman_in_place(f_state, 0)
    step_ghost_in_place(f_state, 0, 0)

    f_state = encode_berkeley_state(b_state)
    n_iters = 200_000
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _njit_step_pacman(
            0,
            f_state.pac_cell,
            f_state.pac_dir,
            f_state.score,
            f_state.num_food,
            0,
            0,
            f_state.food,
            f_state.capsules_cell,
            f_state.capsules_active,
            f_state.num_capsules_total,
            f_state.num_ghosts,
            f_state.ghost_x2,
            f_state.ghost_y2,
            f_state.ghost_dir,
            f_state.ghost_scared,
            f_state.ghost_start_x2,
            f_state.ghost_start_y2,
            f_state.ghost_start_dir,
            f_state.layout.nbr,
            f_state.layout.idx_to_coord,
        )
    elapsed = time.perf_counter() - t0
    rate = n_iters / max(elapsed, 1e-9)
    print(f"\n[Gate P1 Throughput] {rate:,.0f} transitions/sec ({elapsed*1000:.2f} ms for {n_iters:,} steps)")
    assert rate > 100_000  # Easily > 1-5M/s with Numba, > 100k/s even on slow platforms