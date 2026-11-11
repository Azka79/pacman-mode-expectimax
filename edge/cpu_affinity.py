"""CPU Core Affinity Manager for Raspberry Pi 5 (ARM Cortex-A76) and Windows."""

import os
import sys


def pin_process_to_cores(core_ids: list[int]) -> bool:
    """Pins the current process to specific physical CPU cores.
    - Core 0: Tactical Process (Game Loop + FSM + O(1) Reflex)
    - Cores 1, 2, 3: Strategic Expectimax Worker Processes
    """
    try:
        # 1. Standar POSIX / Linux (Raspberry Pi OS 64-bit)
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(core_ids))
            return True

        # 2. Fallback Windows / Cross-platform via psutil (jika tersedia)
        import psutil
        psutil.Process(os.getpid()).cpu_affinity(core_ids)
        return True
    except Exception:
        return False