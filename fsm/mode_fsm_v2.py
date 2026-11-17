"""ModeFSM v2: Schmitt-Trigger Hysteresis, Dwell Time, and Smooth Weight Modulation (Phase P3a).

Eliminates per-action `compute_soft_guidance` bonuses (fixing D5 & D6).
Instead, each tactical mode defines a target weight vector w*(mode) for UnifiedEvaluator,
and the active weight vector transitions smoothly via exponential moving average:
    w_t = (1 - beta) * w_{t-1} + beta * w*(mode)
"""

from enum import IntEnum
import numpy as np
from engine.forward_model import FlatState
from evaluator.unified_eval import make_default_weights


class TacticalMode(IntEnum):
    EAT_PELLETS = 0
    FLEE_GHOST = 1
    RAID_POWER = 2
    CHASE_GHOST = 3


# Target weight vectors w*(mode) for UnifiedEvaluator
MODE_TARGET_WEIGHTS: dict[int, np.ndarray] = {
    int(TacticalMode.EAT_PELLETS): make_default_weights(
        w_f=1.8, w_n=4.5, w_c=2.0, w_cap=20.0, ghost_k=1297.0, ghost_tau=0.85, w_s=90.0, w_t=160.0, w_v=0.0, cap_radius=8.0
    ),
    int(TacticalMode.FLEE_GHOST): make_default_weights(
        w_f=0.6, w_n=2.0, w_c=4.5, w_cap=25.0, ghost_k=1800.0, ghost_tau=1.15, w_s=50.0, w_t=260.0, w_v=0.6, cap_radius=10.0
    ),
    int(TacticalMode.RAID_POWER): make_default_weights(
        w_f=0.8, w_n=3.0, w_c=9.0, w_cap=45.0, ghost_k=1400.0, ghost_tau=0.90, w_s=110.0, w_t=180.0, w_v=0.0, cap_radius=12.0
    ),
    int(TacticalMode.CHASE_GHOST): make_default_weights(
        w_f=1.2, w_n=3.5, w_c=1.0, w_cap=15.0, ghost_k=1297.0, ghost_tau=0.80, w_s=220.0, w_t=140.0, w_v=0.0, cap_radius=6.0
    ),
}


class ModeFSMv2:
    """4-State Tactical FSM with Schmitt-trigger hysteresis, dwell-time locking, and smooth weights."""

    __slots__ = (
        "beta",
        "min_dwell",
        "use_hysteresis",
        "current_mode",
        "dwell_steps",
        "weights",
        "targets",
    )

    def __init__(
        self,
        beta: float = 0.30,
        min_dwell: int = 3,
        use_hysteresis: bool = True,
        targets: dict = None,
    ):
        """`targets` optionally replaces MODE_TARGET_WEIGHTS (Phase P8 tuned weights).

        It must map every `TacticalMode` value to a 10-element weight vector. The FSM
        still only *smooths* `w_t` toward a mode target — P8 changes which targets are
        used, never the modulation rule (no per-action bonuses).
        """
        self.beta = float(beta) if use_hysteresis else 1.0
        self.min_dwell = int(min_dwell) if use_hysteresis else 1
        self.use_hysteresis = bool(use_hysteresis)
        self.targets = dict(targets) if targets is not None else MODE_TARGET_WEIGHTS
        missing = [int(m) for m in TacticalMode if int(m) not in self.targets]
        if targets is not None and missing:
            raise ValueError(f"targets missing modes {missing}")
        self.current_mode = TacticalMode.EAT_PELLETS
        self.dwell_steps = 0
        self.weights = self._initial_weights()

    def _initial_weights(self) -> np.ndarray:
        return np.asarray(
            self.targets[int(TacticalMode.EAT_PELLETS)], dtype=np.float64
        ).copy()

    def reset(self) -> None:
        self.current_mode = TacticalMode.EAT_PELLETS
        self.dwell_steps = 0
        self.weights = self._initial_weights()

    def _extract_tactical_distances(self, flat_state: FlatState) -> tuple[float, float, int, float]:
        lay = flat_state.layout
        pac_c = flat_state.pac_cell
        dist_row = lay.dist_cell[pac_c]
        px2 = int(lay.idx_to_coord[pac_c, 0]) << 1
        py2 = int(lay.idx_to_coord[pac_c, 1]) << 1

        min_active_d = 999.0
        min_scared_d = 999.0
        max_scared_timer = 0

        for g_i in range(flat_state.num_ghosts):
            gx2 = int(flat_state.ghost_x2[g_i])
            gy2 = int(flat_state.ghost_y2[g_i])
            gc = int(lay.cell_to_idx[gx2 >> 1, gy2 >> 1])
            if gc < 0:
                gc = int(lay.cell_to_idx[(gx2 + 1) >> 1, (gy2 + 1) >> 1])
            grid_d = float(dist_row[gc]) if gc >= 0 else 99.0
            frac_d = (abs(px2 - gx2) + abs(py2 - gy2)) * 0.5
            d_g = frac_d if grid_d <= 2.0 else grid_d

            timer = int(flat_state.ghost_scared[g_i])
            if timer > 2:
                if d_g < min_scared_d:
                    min_scared_d = d_g
                if timer > max_scared_timer:
                    max_scared_timer = timer
            else:
                if d_g < min_active_d:
                    min_active_d = d_g

        min_cap_d = 999.0
        for c_i in range(flat_state.num_capsules_total):
            if flat_state.capsules_active[c_i] == 1:
                cc = int(flat_state.capsules_cell[c_i])
                cd = float(dist_row[cc])
                if cd < min_cap_d:
                    min_cap_d = cd

        return min_active_d, min_scared_d, max_scared_timer, min_cap_d

    def update(self, flat_state: FlatState) -> tuple[TacticalMode, np.ndarray]:
        """Updates tactical mode with Schmitt-trigger hysteresis and smooths evaluator weights."""
        min_active_d, min_scared_d, max_scared_t, min_cap_d = self._extract_tactical_distances(flat_state)
        self.dwell_steps += 1

        # 1. Immediate life-threatening override (d_active <= 1.5 bypasses dwell lock)
        if min_active_d <= 1.5:
            if min_cap_d <= 1.5:
                next_mode = TacticalMode.RAID_POWER
            else:
                next_mode = TacticalMode.FLEE_GHOST
        elif self.use_hysteresis and self.dwell_steps < self.min_dwell:
            # Maintain current mode until minimum dwell time is satisfied
            next_mode = self.current_mode
        else:
            if not self.use_hysteresis:
                # Legacy hard thresholds (for --ablate no_hysteresis comparison)
                if min_active_d <= 3.0:
                    next_mode = TacticalMode.RAID_POWER if min_cap_d <= 3.0 else TacticalMode.FLEE_GHOST
                elif min_scared_d <= 6.0 and max_scared_t > min_scared_d:
                    next_mode = TacticalMode.CHASE_GHOST
                else:
                    next_mode = TacticalMode.EAT_PELLETS
            else:
                # Schmitt-trigger hysteresis state transitions
                cur = self.current_mode
                if cur == TacticalMode.FLEE_GHOST:
                    # Exit FLEE only when active ghost distance > 5.0 (or capsule raid / safe chase)
                    if min_cap_d <= 3.0 and min_active_d <= 5.0:
                        next_mode = TacticalMode.RAID_POWER
                    elif min_active_d <= 5.0:
                        next_mode = TacticalMode.FLEE_GHOST
                    elif min_scared_d <= 6.0 and max_scared_t > min_scared_d + 2:
                        next_mode = TacticalMode.CHASE_GHOST
                    else:
                        next_mode = TacticalMode.EAT_PELLETS

                elif cur == TacticalMode.RAID_POWER:
                    # Stay in RAID_POWER until capsule is eaten (min_cap_d > 50) or ghost retreats > 7
                    if min_cap_d <= 5.0 and min_active_d <= 7.0:
                        next_mode = TacticalMode.RAID_POWER
                    elif min_active_d <= 3.0:
                        next_mode = TacticalMode.FLEE_GHOST
                    elif min_scared_d <= 6.0 and max_scared_t > min_scared_d + 2:
                        next_mode = TacticalMode.CHASE_GHOST
                    else:
                        next_mode = TacticalMode.EAT_PELLETS

                elif cur == TacticalMode.CHASE_GHOST:
                    if min_active_d <= 3.0:
                        next_mode = TacticalMode.FLEE_GHOST
                    elif min_scared_d <= 8.0 and max_scared_t > min_scared_d + 1:
                        next_mode = TacticalMode.CHASE_GHOST
                    else:
                        next_mode = TacticalMode.EAT_PELLETS

                else:  # Currently EAT_PELLETS
                    if min_active_d <= 5.0 and min_cap_d <= 3.0:
                        next_mode = TacticalMode.RAID_POWER
                    elif min_active_d <= 3.0:
                        next_mode = TacticalMode.FLEE_GHOST
                    elif min_scared_d <= 6.0 and max_scared_t > min_scared_d + 2:
                        next_mode = TacticalMode.CHASE_GHOST
                    else:
                        next_mode = TacticalMode.EAT_PELLETS

        if next_mode != self.current_mode:
            self.current_mode = next_mode
            self.dwell_steps = 0

        target_w = self.targets[int(self.current_mode)]
        self.weights = (1.0 - self.beta) * self.weights + self.beta * target_w
        return self.current_mode, self.weights