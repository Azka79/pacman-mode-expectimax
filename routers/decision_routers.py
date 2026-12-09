"""
Implementasi backend dan pembungkus asinkron untuk:
- TB-LAYA : LayaBackend (lokal offline, preload=False agar hemat RAM di Pi 5)
- TB-JEV  : OpenRouterBackend("typesafe/jev-1.14")
- TB-GD1  : OpenRouterBackend("google/gemini-decision-1")
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Protocol

import numpy as np

from routers.base import (
    DEFAULT_MODE_WEIGHTS,
    MODE_ORDER,
    MODE_TO_ID,
    RouterContext,
    RouterOutput,
    TACTICAL_QUESTIONS,
    compute_target_weights,
    format_state_text,
)


def load_openrouter_api_key(key_name: str = "OPENROUTER_API_KEY") -> str:
    """Membaca API key dari environment variable atau file .env di root repo."""
    if os.environ.get(key_name):
        return os.environ[key_name].strip()

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                return v.strip().strip('"').strip("'")
    return ""


@dataclass(frozen=True, slots=True)
class BackendResult:
    ok: bool
    choice: str
    probabilities: Dict[str, float]
    confidence: float
    latency_ms: float
    input_tokens: int = 0
    cost_usd: float = 0.0
    error: str = ""


class DecisionBackend(Protocol):
    backend_name: str

    def predict(self, state_text: str) -> BackendResult:
        ...


def _parse_decision_response(data: dict, latency_ms: float) -> BackendResult:
    """Parser bersama karena laya, jev-1.14, dan gemini-decision-1 punya skema identik."""
    ans = data.get("answers", {}).get("tactical_mode", {})
    raw_choice = str(ans.get("choice", "collect")).strip().lower()
    choice = raw_choice if raw_choice in MODE_TO_ID else "collect"

    raw_probs = ans.get("probabilities", {}) or {}
    probs: Dict[str, float] = {}
    for mode in MODE_ORDER:
        val = raw_probs.get(mode, 0.0)
        try:
            probs[mode] = float(val)
        except (TypeError, ValueError):
            probs[mode] = 0.0

    try:
        confidence = float(ans.get("confidence", probs.get(choice, 0.0)))
    except (TypeError, ValueError):
        confidence = 0.0

    usage = data.get("usage", {}) or {}
    try:
        input_tokens = int(usage.get("input_tokens", 0) or 0)
    except (TypeError, ValueError):
        input_tokens = 0
    try:
        cost_usd = float(usage.get("cost", 0.0) or 0.0)
    except (TypeError, ValueError):
        cost_usd = 0.0

    return BackendResult(
        ok=True,
        choice=choice,
        probabilities=probs,
        confidence=confidence,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        cost_usd=cost_usd,
    )


class LayaBackend:
    """Backend lokal offline untuk TB-LAYA (wajib preload=False di Raspberry Pi 5)."""

    def __init__(self, preload: bool = False, num_threads: int = 2) -> None:
        self.backend_name = "laya-local"
        self.preload = preload
        self.num_threads = max(1, num_threads)
        self._router = None
        self._init_lock = threading.Lock()

    def warmup(self) -> float:
        """Memuat model 1x sebelum benchmark dimulai agar tidak ada delay awal di episode 1."""
        t0 = time.perf_counter()
        self._ensure_loaded()
        _ = self.predict(
            "Active threats: active ghost 1 at distance 6.0 (uncertain type p_dir 0.50). "
            "Scared ghosts: 0. Power capsules remaining: 2, nearest at distance 5.0. "
            "Food pellets remaining: 40, nearest at distance 2.0. Revisit ratio: 0.00."
        )
        return (time.perf_counter() - t0) * 1000.0

    def _ensure_loaded(self) -> None:
        if self._router is not None:
            return
        with self._init_lock:
            if self._router is not None:
                return
            val = str(self.num_threads)
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(var, val)
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            try:
                import torch

                torch.set_num_threads(self.num_threads)
            except Exception:
                pass
            from laya import Router

            self._router = Router(preload=self.preload)

    def predict(self, state_text: str) -> BackendResult:
        t0 = time.perf_counter()
        try:
            self._ensure_loaded()
            raw = self._router.predict({"body": state_text}, TACTICAL_QUESTIONS)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return _parse_decision_response(raw, dt_ms)
        except Exception as e:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return BackendResult(
                ok=False,
                choice="collect",
                probabilities={},
                confidence=0.0,
                latency_ms=dt_ms,
                error=str(e),
            )


class OpenRouterBackend:
    """Backend OpenRouter /api/alpha/decisions untuk TB-JEV dan TB-GD1."""

    ENDPOINT = "https://openrouter.ai/api/alpha/decisions"

    def __init__(
        self,
        model_id: str,
        api_key: Optional[str] = None,
        timeout_s: float = 8.0,
    ) -> None:
        self.model_id = model_id
        self.backend_name = model_id
        self.api_key = api_key or load_openrouter_api_key("OPENROUTER_API_KEY")
        self.timeout_s = timeout_s
        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY tidak ditemukan. Simpan key di file .env terlebih dahulu."
            )

    def warmup(self) -> float:
        """Koneksi awal ringan (tidak perlu panggilan tambahan, langsung return 0)."""
        return 0.0

    def predict(self, state_text: str) -> BackendResult:
        payload = {
            "model": self.model_id,
            "state": {"body": state_text},
            "questions": TACTICAL_QUESTIONS,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.ENDPOINT,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/Azka79/pacman-mode-expectimax",
                "X-Title": "TB-EM Modular Tactical Router",
            },
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            parsed = json.loads(body)
            return _parse_decision_response(parsed, dt_ms)
        except urllib.error.HTTPError as e:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            err_body = e.read().decode("utf-8", errors="replace")[:300]
            return BackendResult(
                ok=False,
                choice="collect",
                probabilities={},
                confidence=0.0,
                latency_ms=dt_ms,
                error=f"HTTP {e.code}: {err_body}",
            )
        except Exception as e:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return BackendResult(
                ok=False,
                choice="collect",
                probabilities={},
                confidence=0.0,
                latency_ms=dt_ms,
                error=str(e),
            )


class AsyncDecisionRouter:
    """
    Pembungkus non-blocking untuk backend lambat (LAYA, JEV, GD1).
    - update(ctx) selalu selesai dalam < 0.1 ms di thread utama Pac-Man.
    - Pemanggilan ke backend dijalankan di 1 background thread jika kondisi pemicu aktif
      dan tidak ada panggilan lain yang sedang berjalan.
    - Bobot dihaluskan dengan rumus yang sama seperti ModeFSMv2:
      w_t = (1 - beta) * w_{t-1} + beta * w_target.
    """

    def __init__(
        self,
        name: str,
        backend: DecisionBackend,
        *,
        beta: float = 0.30,
        use_probabilities: bool = False,
        min_cooldown_ticks: int = 8,
        periodic_ticks: int = 25,
        danger_dist_threshold: float = 5.0,
        emergency_override: bool = True,
        emergency_dist: float = 1.5,
        mode_weights: Mapping[str, np.ndarray] = DEFAULT_MODE_WEIGHTS,
    ) -> None:
        self.name = name
        self.backend = backend
        self.beta = float(beta)
        self.use_probabilities = bool(use_probabilities)
        self.min_cooldown_ticks = int(min_cooldown_ticks)
        self.periodic_ticks = int(periodic_ticks)
        self.danger_dist_threshold = float(danger_dist_threshold)
        self.emergency_override = bool(emergency_override)
        self.emergency_dist = float(emergency_dist)
        self.mode_weights = {
            k: np.ascontiguousarray(v, dtype=np.float64) for k, v in mode_weights.items()
        }

        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"router-{name}")
        self._episode_id = 0
        self._in_flight = False
        self._pending_future = None

        self._current_weights = self.mode_weights["collect"].copy()
        self._target_weights = self.mode_weights["collect"].copy()
        self._current_mode = "collect"
        self._current_probs: Dict[str, float] = {"collect": 1.0}

        self._last_trigger_tick = -999
        self._prev_in_danger = False
        self._prev_has_scared = False
        self._prev_capsules = -1
        self._call_logs: List[dict] = []

    def reset(self) -> None:
        """Reset status per-episode tanpa memuat ulang model backend."""
        with self._lock:
            pending = self._pending_future
            self._pending_future = None
        if pending is not None:
            try:
                pending.result(timeout=10.0)
            except Exception:
                pass
        with self._lock:
            self._episode_id += 1
            self._in_flight = False
            self._pending_future = None
            self._current_weights = self.mode_weights["collect"].copy()
            self._target_weights = self.mode_weights["collect"].copy()
            self._current_mode = "collect"
            self._current_probs = {"collect": 1.0}
            self._last_trigger_tick = -999
            self._prev_in_danger = False
            self._prev_has_scared = False
            self._prev_capsules = -1
            self._call_logs = []

    def _check_trigger(self, ctx: RouterContext) -> Optional[str]:
        """Menentukan apakah perubahan kondisi cukup penting untuk memanggil model."""
        in_danger = ctx.min_active_ghost_dist <= self.danger_dist_threshold
        has_scared = ctx.max_scared_timer > 0 and len(ctx.scared_ghost_dists) > 0

        reason: Optional[str] = None
        if ctx.tick == 0 or self._last_trigger_tick < 0:
            reason = "episode_start"
        elif in_danger != self._prev_in_danger:
            reason = "enter_danger" if in_danger else "exit_danger"
        elif has_scared != self._prev_has_scared:
            reason = "ghost_scared_start" if has_scared else "ghost_scared_end"
        elif self._prev_capsules >= 0 and ctx.capsules_remaining != self._prev_capsules:
            reason = "capsule_consumed"
        elif (ctx.tick - self._last_trigger_tick) >= self.periodic_ticks:
            reason = "periodic_refresh"

        # Selalu perbarui state terakhir untuk deteksi perubahan berikutnya
        self._prev_in_danger = in_danger
        self._prev_has_scared = has_scared
        self._prev_capsules = ctx.capsules_remaining

        if reason is None:
            return None

        # Terapkan cooldown kecuali untuk awal episode atau perubahan bahaya/scared
        urgent = reason in ("episode_start", "enter_danger", "ghost_scared_start", "capsule_consumed")
        if not urgent and (ctx.tick - self._last_trigger_tick) < self.min_cooldown_ticks:
            return None
        return reason

    def _run_background_call(self, episode_id: int, tick: int, reason: str, state_text: str) -> None:
        res = self.backend.predict(state_text)
        new_target = compute_target_weights(
            choice=res.choice,
            probabilities=res.probabilities,
            mode_weights=self.mode_weights,
            use_probabilities=self.use_probabilities,
        )
        with self._lock:
            self._in_flight = False
            # Abaikan jika hasil terlambat datang setelah episode berganti
            if episode_id != self._episode_id:
                return
            self._call_logs.append(
                {
                    "tick": tick,
                    "reason": reason,
                    "ok": res.ok,
                    "choice": res.choice,
                    "probabilities": res.probabilities,
                    "confidence": res.confidence,
                    "latency_ms": round(res.latency_ms, 2),
                    "input_tokens": res.input_tokens,
                    "cost_usd": res.cost_usd,
                    "error": res.error,
                }
            )
            if res.ok:
                self._target_weights = new_target
                self._current_mode = res.choice
                self._current_probs = dict(res.probabilities)

    def update(self, ctx: RouterContext) -> RouterOutput:
        """Dipanggil setiap tick (25 Hz). Tidak pernah memblokir loop utama."""
        trigger_reason = self._check_trigger(ctx)

        with self._lock:
            if trigger_reason is not None and not self._in_flight:
                self._in_flight = True
                self._last_trigger_tick = ctx.tick
                ep_id = self._episode_id
                state_text = format_state_text(ctx)
                self._pending_future = self._executor.submit(
                    self._run_background_call, ep_id, ctx.tick, trigger_reason, state_text
                )

            # Pengaman darurat jarak sangat dekat (sama seperti ModeFSMv2: min_active_d <= 1.5)
            emergency = (
                self.emergency_override and ctx.min_active_ghost_dist <= self.emergency_dist
            )
            if emergency:
                self._current_weights = self.mode_weights["evade"].copy()
                mode_name = "evade"
                probs = dict(self._current_probs)
            else:
                self._current_weights = np.ascontiguousarray(
                    (1.0 - self.beta) * self._current_weights + self.beta * self._target_weights,
                    dtype=np.float64,
                )
                mode_name = self._current_mode
                probs = dict(self._current_probs)

            weights_out = self._current_weights.copy()

        return RouterOutput(
            weights=weights_out,
            mode_name=mode_name,
            mode_id=MODE_TO_ID[mode_name],
            probabilities=probs,
            emergency_triggered=emergency,
        )

    def get_episode_stats(self) -> dict:
        with self._lock:
            logs = list(self._call_logs)
        ok_latencies = [x["latency_ms"] for x in logs if x["ok"]]
        errors = [x for x in logs if not x["ok"]]
        total_cost = sum(float(x.get("cost_usd", 0.0)) for x in logs)
        return {
            "router_name": self.name,
            "backend": self.backend.backend_name,
            "use_probabilities": self.use_probabilities,
            "total_calls": len(logs),
            "error_count": len(errors),
            "mean_api_ms": round(float(np.mean(ok_latencies)), 2) if ok_latencies else 0.0,
            "max_api_ms": round(float(np.max(ok_latencies)), 2) if ok_latencies else 0.0,
            "total_cost_usd": round(total_cost, 6),
            "calls": logs,
        }

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)