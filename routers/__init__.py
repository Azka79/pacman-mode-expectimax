"""Modular tactical policy routers for TB-EM (TB-FSM, TB-LAYA, TB-JEV, TB-GD1)."""

from routers.base import (
    DEFAULT_MODE_WEIGHTS,
    MODE_ORDER,
    MODE_TO_ID,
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

__all__ = [
    "DEFAULT_MODE_WEIGHTS",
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
]