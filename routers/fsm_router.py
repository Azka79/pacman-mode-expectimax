"""
Pembungkus baseline TB-FSM menggunakan fsm/mode_fsm_v2.py (ModeFSMv2)
agar berbagi kontrak antarmuka yang sama persis dengan TB-LAYA, TB-JEV, dan TB-GD1.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from fsm.mode_fsm_v2 import ModeFSMv2
from routers.base import ID_TO_MODE, MODE_ORDER, RouterContext, RouterOutput


class FSMRouter:
    """Baseline router deterministik lokal (Hysteresis FSM)."""

    def __init__(
        self,
        name: str = "TB-FSM",
        *,
        beta: float = 0.30,
        min_dwell: int = 3,
        use_hysteresis: bool = True,
        targets: Optional[dict] = None,
    ) -> None:
        self.name = name
        self.beta = float(beta)
        self.min_dwell = int(min_dwell)
        self.use_hysteresis = bool(use_hysteresis)
        self.targets = targets
        self._fsm: ModeFSMv2 = self._build_fsm()
        self._mode_counts: Dict[str, int] = {m: 0 for m in MODE_ORDER}
        self._total_ticks = 0

    def _build_fsm(self) -> ModeFSMv2:
        kwargs = {
            "beta": self.beta,
            "min_dwell": self.min_dwell,
            "use_hysteresis": self.use_hysteresis,
        }
        if self.targets is not None:
            kwargs["targets"] = self.targets
        return ModeFSMv2(**kwargs)

    def reset(self) -> None:
        self._fsm = self._build_fsm()
        self._mode_counts = {m: 0 for m in MODE_ORDER}
        self._total_ticks = 0

    def update(self, ctx: RouterContext) -> RouterOutput:
        if ctx.raw_state is None:
            raise ValueError(
                "FSMRouter membutuhkan ctx.raw_state (FlatState) untuk memanggil ModeFSMv2.update()."
            )

        mode_enum, weights = self._fsm.update(ctx.raw_state)
        mode_id = int(mode_enum)
        mode_name = ID_TO_MODE.get(mode_id, "collect")
        weights_arr = np.ascontiguousarray(weights, dtype=np.float64)

        self._total_ticks += 1
        self._mode_counts[mode_name] = self._mode_counts.get(mode_name, 0) + 1

        probs = {m: (1.0 if m == mode_name else 0.0) for m in MODE_ORDER}
        return RouterOutput(
            weights=weights_arr,
            mode_name=mode_name,
            mode_id=mode_id,
            probabilities=probs,
            emergency_triggered=(ctx.min_active_ghost_dist <= 1.5),
        )

    def get_episode_stats(self) -> dict:
        return {
            "router_name": self.name,
            "backend": "local-hysteresis-fsm",
            "use_probabilities": False,
            "total_calls": self._total_ticks,
            "error_count": 0,
            "mean_api_ms": 0.0,
            "max_api_ms": 0.0,
            "total_cost_usd": 0.0,
            "mode_counts": dict(self._mode_counts),
        }

    def close(self) -> None:
        pass