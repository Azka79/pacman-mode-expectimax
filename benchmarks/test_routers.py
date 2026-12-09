"""
Skrip tes mandiri untuk mengukur kecepatan (ms), pemakaian RAM (MB),
dan melihat bentuk respons asli dari:
1. laya (lokal, preload=False agar hemat RAM di Pi 5)
2. typesafe/jev-1.14 (OpenRouter /api/alpha/decisions)
3. google/gemini-decision-1 (OpenRouter /api/alpha/decisions)
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def get_rss_mb() -> float:
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) / 1024.0
    return -1.0


def log(msg: str) -> None:
    rss = get_rss_mb()
    prefix = f"[RAM {rss:6.1f} MB] " if rss >= 0 else ""
    print(f"{prefix}{msg}", flush=True)


def load_env_key(key_name: str = "OPENROUTER_API_KEY") -> str:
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


# Teks dibuat faktual tanpa kalimat negasi ("No dangerous...") agar tidak mengecoh model
TEST_SCENARIOS = [
    {
        "name": "Skenario 1: Ghost pengejar dekat, kapsul terjangkau",
        "body": (
            "Active pursuing ghost at distance 3 (DirectionalGhost prob 0.88). "
            "Second active ghost at distance 9 (RandomGhost prob 0.72). "
            "Scared ghosts: 0. Nearest power capsule at distance 4. "
            "Remaining food: 45. Revisit ratio: 0.03."
        ),
    },
    {
        "name": "Skenario 2: Semua ghost sedang takut (scared), aman untuk mengejar",
        "body": (
            "Active ghosts: 0. All ghosts are vulnerable and edible. "
            "Nearest scared ghost at distance 4 with 22 ticks left on scared timer. "
            "Second scared ghost at distance 6. "
            "Remaining food: 30. Revisit ratio: 0.05."
        ),
    },
]

TACTICAL_CHOICES = {
    "collect": "Area is safe; prioritize eating food pellets efficiently",
    "evade": "Active ghost is close and threatening; prioritize survival and distance",
    "hunt": "Ghosts are scared and edible with timer left; chase scared ghosts for bonus points",
    "capsule": "Active ghost is close and a power capsule is nearby to turn ghosts scared",
}

QUESTIONS = {
    "tactical_mode": {
        "type": "choice",
        "instructions": "Which tactical strategy should Pac-Man prioritize right now?",
        "criteria": TACTICAL_CHOICES,
    }
}


def configure_cpu_threads(num_threads: int) -> None:
    val = str(max(1, num_threads))
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TOKENIZERS_PARALLELISM",
    ):
        os.environ[var] = "false" if var == "TOKENIZERS_PARALLELISM" else val


def test_laya(preload: bool, num_threads: int) -> None:
    print("\n" + "=" * 60, flush=True)
    log(f"TES LOKAL: laya (preload={preload}, threads={num_threads})")
    print("=" * 60, flush=True)

    configure_cpu_threads(num_threads)
    try:
        import torch

        torch.set_num_threads(max(1, num_threads))
    except Exception:
        pass

    try:
        from laya import Router
    except ImportError:
        log("[SKIP] Paket 'laya' belum terinstal di environment Python ini.")
        return

    router = Router(preload=preload)
    t_warm = time.perf_counter()
    _ = router.predict({"body": TEST_SCENARIOS[0]["body"]}, QUESTIONS)
    log(f"Warmup selesai: {(time.perf_counter() - t_warm) * 1000.0:.2f} ms")

    for sc in TEST_SCENARIOS:
        log(f"--- {sc['name']} ---")
        t1 = time.perf_counter()
        result = router.predict({"body": sc["body"]}, QUESTIONS)
        dt_ms = (time.perf_counter() - t1) * 1000.0
        log(f"Latensi : {dt_ms:.2f} ms")
        log(f"Output  : {result}")


def _post_json(url: str, api_key: str, payload: dict, timeout_s: float = 15.0) -> tuple[int, float, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/local-pacman-research",
            "X-Title": "PacMan Real-Time Router Smoke Test",
        },
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, (time.perf_counter() - t0) * 1000.0, body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return e.code, (time.perf_counter() - t0) * 1000.0, body
    except Exception as e:
        return -1, (time.perf_counter() - t0) * 1000.0, f"Request error: {e}"


def test_openrouter_model(model_id: str, api_key: str) -> None:
    print("\n" + "=" * 60, flush=True)
    log(f"TES CLOUD (OpenRouter): {model_id}")
    print("=" * 60, flush=True)

    if not api_key:
        log("[ERROR] OPENROUTER_API_KEY tidak ditemukan di environment atau file .env.")
        return

    for sc in TEST_SCENARIOS:
        log(f"--- {sc['name']} ---")
        payload = {
            "model": model_id,
            "state": {"body": sc["body"]},
            "questions": QUESTIONS,
        }
        status, dt_ms, body = _post_json(
            "https://openrouter.ai/api/alpha/decisions", api_key, payload
        )
        log(f"[POST /api/alpha/decisions] HTTP {status} | {dt_ms:.2f} ms")
        print(f"Full response:\n{body}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test router lokal (laya) dan cloud (OpenRouter).")
    parser.add_argument("--target", choices=["cloud", "laya", "all"], default="cloud")
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    api_key = load_env_key("OPENROUTER_API_KEY")

    if args.target in ("cloud", "all"):
        test_openrouter_model("typesafe/jev-1.14", api_key)
        test_openrouter_model("google/gemini-decision-1", api_key)

    if args.target in ("laya", "all"):
        test_laya(preload=args.preload, num_threads=args.threads)


if __name__ == "__main__":
    main()