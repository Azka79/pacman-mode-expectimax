"""Worker v2: Lazy-SMP Expectimax Worker with Pondering (Phase P6)."""
from __future__ import annotations
import time
from multiprocessing import Process
from typing import Optional
import numpy as np
from edge.cpu_affinity import pin_process_to_cores
from edge.shm_v2 import (
    SharedMemoryBridgeV2, STATUS_RUNNING,
    STATUS_EPISODE_DONE, STATUS_TERMINATE,
)
from edge.tt_shm import TranspositionTableSHM, make_value_to_go


class WorkerProcessV2:
    """One pondering worker with Lazy-SMP diversity."""

    __slots__ = ("worker_id", "_process", "_shm_name", "_tt_shm_name")

    def __init__(self, worker_id=0, shm_name="", tt_shm_name=""):
        self.worker_id = int(worker_id)
        self._shm_name = str(shm_name)
        self._tt_shm_name = str(tt_shm_name)
        self._process = None

    def start(self):
        self._process = Process(
            target=_worker_main,
            args=(self.worker_id, self._shm_name, self._tt_shm_name),
            daemon=True,
        )
        self._process.start()

    def is_alive(self):
        return self._process is not None and self._process.is_alive()

    def terminate(self):
        if self._process is not None and self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=2.0)

    @property
    def exitcode(self):
        return self._process.exitcode if self._process else None


def _build_flat_from_snapshot(snap, layout):
    """Reconstruct FlatState from SHM snapshot dict."""
    from engine.forward_model import FlatState
    food_2d = snap.get("food")
    w = int(snap.get("width", 0))
    h = int(snap.get("height", 0))
    num_cells = layout.num_cells
    food_mask = np.zeros(num_cells, dtype=np.uint8)
    if food_2d is not None:
        for x in range(min(w, food_2d.shape[0])):
            for y in range(min(h, food_2d.shape[1])):
                if food_2d[x, y] > 0:
                    idx = int(layout.cell_to_idx[x, y])
                    if idx >= 0:
                        food_mask[idx] = 1
    pac_cell = int(snap.get("px", 0))
    pac_dir = int(snap.get("pac_dir", 4))
    ghosts = snap.get("ghosts", [])
    ng = len(ghosts)
    gx2 = np.zeros(ng, dtype=np.int16)
    gy2 = np.zeros(ng, dtype=np.int16)
    gsc = np.zeros(ng, dtype=np.int16)
    gdir = np.zeros(ng, dtype=np.int8)
    gsx2 = np.zeros(ng, dtype=np.int16)
    gsy2 = np.zeros(ng, dtype=np.int16)
    gsdir = np.zeros(ng, dtype=np.int8)
    for i, g in enumerate(ghosts):
        gx2[i] = int(g[0])
        gy2[i] = int(g[1])
        gsc[i] = int(g[2])
        spx = int(g[3])
        spy = int(g[4])
        gsx2[i] = spx * 2 if spx < 100 else spx
        gsy2[i] = spy * 2 if spy < 100 else spy
        gdir[i] = int(g[5])
        gsdir[i] = int(g[5])
    score = int(snap.get("score", 0))
    nf = int(snap.get("num_food", 0))
    caps = snap.get("capsules", [])
    nc = len(caps)
    cc = np.empty(max(1, nc), dtype=np.int16)
    ca = np.zeros(max(1, nc), dtype=np.uint8)
    return FlatState(
        layout=layout, pac_cell=pac_cell, pac_dir=pac_dir,
        score=score, num_food=nf, win=1 if nf <= 0 else 0, lose=0,
        food=food_mask, num_capsules_total=nc,
        capsules_cell=cc, capsules_active=ca,
        num_ghosts=ng, ghost_x2=gx2, ghost_y2=gy2,
        ghost_dir=gdir,
        ghost_scared=gsc, ghost_start_x2=gsx2,
        ghost_start_y2=gsy2, ghost_start_dir=gsdir,
    )
