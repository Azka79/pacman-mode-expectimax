"""Factory terpusat untuk membangun salah satu dari 4 router: fsm, laya, jev, gd1."""

from __future__ import annotations

from typing import Optional

from routers.base import BaseTacticalRouter
from routers.decision_routers import AsyncDecisionRouter, LayaBackend, OpenRouterBackend
from routers.fsm_router import FSMRouter

VALID_ROUTERS = ("fsm", "laya", "jev", "gd1")


def create_router(
    router_type: str,
    *,
    beta: float = 0.30,
    use_probabilities: bool = False,
    use_hysteresis: bool = True,
    min_dwell: int = 3,
    min_cooldown_ticks: int = 8,
    periodic_ticks: int = 25,
    danger_dist_threshold: float = 5.0,
    emergency_override: bool = True,
    laya_threads: int = 2,
    api_key: Optional[str] = None,
    api_timeout_s: float = 8.0,
    targets: Optional[dict] = None,
) -> BaseTacticalRouter:
    key = router_type.strip().lower()

    if key == "fsm":
        return FSMRouter(
            name="TB-FSM",
            beta=beta,
            min_dwell=min_dwell,
            use_hysteresis=use_hysteresis,
            targets=targets,
        )

    if key == "laya":
        backend = LayaBackend(preload=False, num_threads=laya_threads)
        return AsyncDecisionRouter(
            name="TB-LAYA",
            backend=backend,
            beta=beta,
            use_probabilities=use_probabilities,
            min_cooldown_ticks=min_cooldown_ticks,
            periodic_ticks=periodic_ticks,
            danger_dist_threshold=danger_dist_threshold,
            emergency_override=emergency_override,
        )

    if key == "jev":
        backend = OpenRouterBackend(
            model_id="typesafe/jev-1.14",
            api_key=api_key,
            timeout_s=api_timeout_s,
        )
        return AsyncDecisionRouter(
            name="TB-JEV",
            backend=backend,
            beta=beta,
            use_probabilities=use_probabilities,
            min_cooldown_ticks=min_cooldown_ticks,
            periodic_ticks=periodic_ticks,
            danger_dist_threshold=danger_dist_threshold,
            emergency_override=emergency_override,
        )

    if key == "gd1":
        backend = OpenRouterBackend(
            model_id="google/gemini-decision-1",
            api_key=api_key,
            timeout_s=api_timeout_s,
        )
        return AsyncDecisionRouter(
            name="TB-GD1",
            backend=backend,
            beta=beta,
            use_probabilities=use_probabilities,
            min_cooldown_ticks=min_cooldown_ticks,
            periodic_ticks=periodic_ticks,
            danger_dist_threshold=danger_dist_threshold,
            emergency_override=emergency_override,
        )

    raise ValueError(f"Router '{router_type}' tidak dikenal. Pilihan valid: {VALID_ROUTERS}")