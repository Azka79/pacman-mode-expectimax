"""Modular tactical policy routers for TB-EM (TB-FSM, TB-LAYA, TB-JEV, TB-GD1)."""

from routers.base import (
    DEFAULT_MODE_WEIGHTS,
    ID_TO_MODE,
    MODE_ORDER,
    MODE_TO_ID,
    BaseTacticalRouter,
    RouterContext,
    RouterOutput,
    TACTICAL_CHOICES,
    TACTICAL_QUESTIONS,
    compute_target_weights,
    format_state_text,
)
from routers.decision_routers import (
    AsyncDecisionRouter,
    LayaBackend,
    OpenRouterBackend,
)
from routers.fsm_router import FSMRouter
from routers.registry import VALID_ROUTERS, create_router

__all__ = [
    "BaseTacticalRouter",
    "DEFAULT_MODE_WEIGHTS",
    "ID_TO_MODE",
    "MODE_ORDER",
    "MODE_TO_ID",
    "RouterContext",
    "RouterOutput",
    "TACTICAL_CHOICES",
    "TACTICAL_QUESTIONS",
    "compute_target_weights",
    "format_state_text",
    "AsyncDecisionRouter",
    "LayaBackend",
    "OpenRouterBackend",
    "FSMRouter",
    "VALID_ROUTERS",
    "create_router",
]