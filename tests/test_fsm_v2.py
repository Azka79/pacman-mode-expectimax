"""Unit Tests for ModeFSMv2 Hysteresis, Dwell Time, and Smooth Weights (Phase P3a)."""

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

from engine.forward_model import encode_berkeley_state
from fsm.mode_fsm_v2 import ModeFSMv2, TacticalMode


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


def test_schmitt_trigger_hysteresis_and_dwell_time():
    """Verifies FLEE enters at d<=3, stays locked at d=4..5, and exits only at d>5 after dwell time."""
    flat = _make_flat_state("smallClassic")
    fsm = ModeFSMv2(beta=0.3, min_dwell=3, use_hysteresis=True)

    # Clear capsules so RAID_POWER doesn't trigger
    flat.capsules_active[:] = 0
    pac_c = flat.pac_cell
    lay = flat.layout

    # Find cells at exact distances 2, 4, and 7 from Pac-Man
    cell_d2 = int(np.where(lay.dist_cell[pac_c] == 2)[0][0])
    cell_d4 = int(np.where(lay.dist_cell[pac_c] == 4)[0][0])
    cell_d7 = int(np.where(lay.dist_cell[pac_c] >= 7)[0][0])

    # Place ghost 1 far away
    flat.ghost_x2[1] = int(lay.idx_to_coord[cell_d7, 0]) << 1
    flat.ghost_y2[1] = int(lay.idx_to_coord[cell_d7, 1]) << 1

    # 1. Advance 3 ticks at safe distance (d=7) -> EAT_PELLETS
    flat.ghost_x2[0] = int(lay.idx_to_coord[cell_d7, 0]) << 1
    flat.ghost_y2[0] = int(lay.idx_to_coord[cell_d7, 1]) << 1
    for _ in range(3):
        mode, _ = fsm.update(flat)
    assert mode == TacticalMode.EAT_PELLETS

    # 2. Move ghost to d=2 -> triggers FLEE_GHOST
    flat.ghost_x2[0] = int(lay.idx_to_coord[cell_d2, 0]) << 1
    flat.ghost_y2[0] = int(lay.idx_to_coord[cell_d2, 1]) << 1
    mode, w_flee1 = fsm.update(flat)
    assert mode == TacticalMode.FLEE_GHOST

    # 3. Move ghost to d=4 (inside hysteresis band 3 < d <= 5) for 5 ticks -> MUST stay FLEE_GHOST!
    flat.ghost_x2[0] = int(lay.idx_to_coord[cell_d4, 0]) << 1
    flat.ghost_y2[0] = int(lay.idx_to_coord[cell_d4, 1]) << 1
    for _ in range(5):
        mode, _ = fsm.update(flat)
    assert mode == TacticalMode.FLEE_GHOST, "Schmitt trigger must prevent premature exit at d=4!"

    # 4. Move ghost to d=7 (> 5) -> exits back to EAT_PELLETS
    flat.ghost_x2[0] = int(lay.idx_to_coord[cell_d7, 0]) << 1
    flat.ghost_y2[0] = int(lay.idx_to_coord[cell_d7, 1]) << 1
    mode, _ = fsm.update(flat)
    assert mode == TacticalMode.EAT_PELLETS