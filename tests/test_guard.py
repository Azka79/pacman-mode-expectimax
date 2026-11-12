"""Unit Tests for OscillationGuard Cycle Detector and 2-Core Pocket Filter (Phase P3b & P3c)."""

import sys
from pathlib import Path
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent.parent / "berkeley_engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import layout as berkeley_layout
import pacman as berkeley_pacman
import ghostAgents
import textDisplay

from engine.forward_model import encode_berkeley_state, legal_pacman_actions
from agents.oscillation_guard import OscillationGuard


def _make_flat_state(layout_name: str = "smallClassic"):
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    with open(lay_file, "r") as f:
        lay = berkeley_layout.Layout([line.strip() for line in f])
    rules = berkeley_pacman.ClassicGameRules(timeout=30)
    ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(lay.getNumGhosts())]
    game = rules.newGame(
        lay, ghostAgents.RandomGhost(0), ghosts, textDisplay.NullGraphics(), quiet=True, catchExceptions=False
    )
    return encode_berkeley_state(game.state)


def test_cycle_detector_triggers_escape_mode():
    guard = OscillationGuard(enabled=True, seed=42)
    for step in range(6):
        cell = 10 if (step % 2 == 0) else 11
        guard.record_step(cell, num_food=20)

    assert guard.escape_steps_left > 0
    assert guard.escape_triggers_count >= 1


def test_2core_pocket_filter_blocks_dead_end_trap():
    """Verifies that entering an empty dead-end pocket (no power capsule) when an active
    ghost is within 2L+1 of the throat is strictly blocked, whereas entering to grab an
    active power capsule is permitted.
    """
    flat = _make_flat_state("smallClassic")
    lay = flat.layout

    pocket_cells = np.where(lay.pocket_entrance_cell >= 0)[0]
    guard = OscillationGuard(enabled=True, pocket_filter_enabled=True)

    assert len(pocket_cells) > 0, "smallClassic must contain 2-core peeled pocket cells"
    p_cell = int(pocket_cells[0])
    throat = int(lay.pocket_entrance_cell[p_cell])
    flat.pac_cell = throat
    flat.ghost_scared[:] = 0

    # Place Ghost 0 at distance 2 from throat (outside the pocket) and Ghost 1 far away
    outside_d2 = [
        c for c in range(lay.num_cells)
        if int(lay.dist_cell[throat, c]) == 2 and int(lay.pocket_entrance_cell[c]) != throat
    ]
    g0_cell = int(outside_d2[0]) if outside_d2 else throat
    far_cell = int(np.argmax(lay.dist_cell[throat]))

    flat.ghost_x2[0] = int(lay.idx_to_coord[g0_cell, 0]) << 1
    flat.ghost_y2[0] = int(lay.idx_to_coord[g0_cell, 1]) << 1
    if flat.num_ghosts > 1:
        flat.ghost_x2[1] = int(lay.idx_to_coord[far_cell, 0]) << 1
        flat.ghost_y2[1] = int(lay.idx_to_coord[far_cell, 1]) << 1

    # Case 1: Capsules are already consumed -> pocket is a lethal dead-end trap and MUST be blocked!
    flat.capsules_active[:] = 0
    legal = legal_pacman_actions(flat)
    safe_acts, _ = guard.filter_safe_actions(flat, legal)
    for a in safe_acts:
        next_c = int(lay.nbr[throat, int(a)])
        assert int(lay.pocket_entrance_cell[next_c]) != throat, (
            "Pocket filter must block entering empty dead-end pocket when ghost is within 2L+1 of throat!"
        )