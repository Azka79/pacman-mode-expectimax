"""
Skrip tes mandiri untuk mengukur kecepatan (ms) dan melihat bentuk respons asli dari:
1. laya (lokal)
2. typesafe/jev-1.14 (OpenRouter)
3. google/gemini-decision-1 (OpenRouter)
"""

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_env_key(key_name: str = "OPENROUTER_API_KEY") -> str:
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


# Dua contoh skenario kondisi Pac-Man buatan untuk mengetes respons router
TEST_SCENARIOS = [
    {
        "name": "Skenario 1: Ghost pengejar sangat dekat, kapsul terjangkau",
        "body": (
            "Nearest active ghost is 3 steps away (estimated DirectionalGhost, prob 0.88). "
            "Second active ghost is 9 steps away (estimated RandomGhost, prob 0.72). "
            "No scared ghosts. Nearest power capsule is 4 steps away. "
            "45 food pellets remaining. Revisit ratio is low (0.03)."
        ),
    },
    {
        "name": "Skenario 2: Ghost sedang takut (scared), aman untuk mengejar",
        "body": (
            "No active dangerous ghosts nearby. "
            "Two scared ghosts are 4 and 6 steps away with 22 ticks remaining on scared timer. "
            "30 food pellets remaining. Revisit ratio is 0.05."
        ),
    },
]

TACTICAL_CHOICES = {
    "collect": "Ghost is far or safe; focus on eating food pellets efficiently",
    "evade": "Active ghost is dangerously close; prioritize survival and distance",
    "hunt": "Ghosts are scared with enough timer left; actively chase scared ghosts",
    "capsule": "Active ghost is close and a power capsule is reachable to turn the tide",
}


def test_laya() -> None:
    print("\n" + "=" * 60)
    print("1. TES LOKAL: laya")
    print("=" * 60)
    try:
        from laya import Router
    except ImportError:
        print("[SKIP] Paket 'laya' belum terinstal di environment Python ini.")
        return

    t0 = time.perf_counter()
    router = Router(preload=True)
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Waktu load Router(preload=True): {load_ms:.2f} ms")

    questions = {
        "tactical_mode": {
            "type": "choice",
            "instructions": "Which tactical strategy should Pac-Man prioritize right now?",
            "criteria": TACTICAL_CHOICES,
        }
    }

    # 1x warmup agar pengukuran latensi berikutnya mencerminkan kondisi steady-state
    t_warm = time.perf_counter()
    _ = router.predict({"body": TEST_SCENARIOS[0]["body"]}, questions)
    print(f"Waktu panggilan pertama (warmup): {(time.perf_counter() - t_warm) * 1000.0:.2f} ms")

    for sc in TEST_SCENARIOS:
        t1 = time.perf_counter()
        result = router.predict({"body": sc["body"]}, questions)
        dt_ms = (time.perf_counter() - t1) * 1000.0
        print(f"\n--- {sc['name']} ---")
        print(f"Latensi : {dt_ms:.2f} ms")
        print(f"Output  : {result}")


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
    print("\n" + "=" * 60)
    print(f"TES CLOUD (OpenRouter): {model_id}")
    print("=" * 60)

    if not api_key:
        print("[ERROR] OPENROUTER_API_KEY tidak ditemukan di environment atau file .env.")
        return

    criteria_lines = "\n".join(f"- {k}: {v}" for k, v in TACTICAL_CHOICES.items())

    for sc in TEST_SCENARIOS:
        print(f"\n--- {sc['name']} ---")

        # Uji 1: Endpoint Decisions API OpenRouter
        decisions_payload = {
            "model": model_id,
            "input": (
                f"Pac-Man State: {sc['body']}\n"
                f"Criteria:\n{criteria_lines}\n"
                "Choose the best tactical mode."
            ),
            "choices": list(TACTICAL_CHOICES.keys()),
        }
        status, dt_ms, body = _post_json(
            "https://openrouter.ai/api/alpha/decisions", api_key, decisions_payload
        )
        print(f"[POST /api/alpha/decisions] HTTP {status} | {dt_ms:.2f} ms")
        print(f"Raw response: {body[:600]}")

        # Jika endpoint alpha menolak format/path, otomatis cek endpoint chat/completions
        if status != 200:
            chat_payload = {
                "model": model_id,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a Pac-Man tactical router. Reply with ONLY one word "
                            "from: collect, evade, hunt, capsule."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"State: {sc['body']}\nCriteria:\n{criteria_lines}",
                    },
                ],
                "max_tokens": 16,
                "temperature": 0.0,
            }
            c_status, c_ms, c_body = _post_json(
                "https://openrouter.ai/api/v1/chat/completions", api_key, chat_payload
            )
            print(f"[Fallback /api/v1/chat/completions] HTTP {c_status} | {c_ms:.2f} ms")
            print(f"Raw response: {c_body[:600]}")


def main() -> None:
    api_key = load_env_key("OPENROUTER_API_KEY")
    test_laya()
    test_openrouter_model("typesafe/jev-1.14", api_key)
    test_openrouter_model("google/gemini-decision-1", api_key)


if __name__ == "__main__":
    main()