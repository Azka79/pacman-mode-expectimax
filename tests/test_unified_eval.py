"""Unit Tests for Multi-Source BFS FoodField and UnifiedEvaluator (Phase P2)."""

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
from evaluator.food_field import FoodField
from evaluator.unified_eval import UnifiedEvaluator, DEFAULT_WEIGHTS


def _make_state(layout_name: str = "smallClassic"):
    lay_file = ENGINE_DIR / "layouts" / f"{layout_name}.lay"
    with open(lay_file, "r") as f:
        lay = berkeley_layout.Layout([line.strip() for line in f])
    rules = berkeley_pacman.ClassicGameRules(timeout=30)
    ghosts = [ghostAgents.RandomGhost(i + 1) for i in range(lay.getNumGhosts())]
    game = rules.newGame(
        lay, ghostAgents.RandomGhost(0), ghosts, textDisplay.NullGraphics(), quiet=True, catchExceptions=False
    )
    return game.state


def test_food_field_top3_and_in_tree_consumption():
    """Verifies that FoodField returns exact shortest distances even after 1, 2, or 3 nearest foods are eaten."""
    state = _make_state("mediumClassic")
    flat = encode_berkeley_state(state)
    ff = FoodField(flat.layout)
    ff.update(flat.food)

    for cell_idx in range(flat.layout.num_cells):
        food_copy = flat.food.copy()
        for eaten_step in range(4):
            # True minimum distance by full scan
            active_indices = np.nonzero(food_copy)[0]
            expected_min = int(np.min(flat.layout.dist_cell[cell_idx, active_indices]))
            queried_min = ff.query_distance(cell_idx, food_copy)
            assert queried_min == expected_min, (
                f"Cell {cell_idx} after eating {eaten_step} nearest foods: "
                f"queried={queried_min} vs expected={expected_min}"
            )
            # Eat the currently nearest food and test again!
            nearest_c = active_indices[int(np.argmin(flat.layout.dist_cell[cell_idx, active_indices]))]
            food_copy[nearest_c] = 0


def test_unified_evaluator_smooth_gradient():
    """Verifies smooth ghost potential gradient at distances d=1..6 (fixes D7)."""
    state = _make_state("smallClassic")
    ev = UnifiedEvaluator(DEFAULT_WEIGHTS)
    ev.bind_state(state)
    flat = encode_berkeley_state(state, ev.layout)
    ev.update_root_food(flat)

    # Place Pac-Man at a known cell and vary ghost 0 distance along walkable cells
    pac_c = flat.pac_cell
    flat.ghost_scared[:] = 0
    # Move ghost 1 far away
    far_cell = int(np.argmax(flat.layout.dist_cell[pac_c]))
    flat.ghost_x2[1] = int(flat.layout.idx_to_coord[far_cell, 0]) << 1
    flat.ghost_y2[1] = int(flat.layout.idx_to_coord[far_cell, 1]) << 1

    vals_by_dist = {}
    for c in range(flat.layout.num_cells):
        d = int(flat.layout.dist_cell[pac_c, c])
        if 1 <= d <= 6 and d not in vals_by_dist:
            flat.ghost_x2[0] = int(flat.layout.idx_to_coord[c, 0]) << 1
            flat.ghost_y2[0] = int(flat.layout.idx_to_coord[c, 1]) << 1
            vals_by_dist[d] = ev.evaluate_flat_phi(flat)

    # Confirm strictly increasing value as active ghost distance increases from 1 to 6
    for d in range(1, 6):
        if d in vals_by_dist and (d + 1) in vals_by_dist:
            assert vals_by_dist[d + 1] > vals_by_dist[d], (
                f"Potential must strictly increase with ghost distance: d={d} ({vals_by_dist[d]}) vs d={d+1} ({vals_by_dist[d+1]})"
            )