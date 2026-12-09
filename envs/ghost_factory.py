"""
Pembuat daftar ghost CS188 yang mendukung:
- random      : semua RandomGhost
- directional : semua DirectionalGhost
- mixed       : setengah DirectionalGhost + setengah RandomGhost,
                dengan urutan indeks dikocok secara deterministik berdasarkan seed.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

VALID_GHOST_MODES = ("random", "directional", "mixed")


def _import_ghost_agents():
    try:
        from berkeley_engine import ghostAgents

        return ghostAgents
    except ImportError:
        import ghostAgents  # type: ignore

        return ghostAgents


def make_ghosts(
    num_ghosts: int,
    ghost_type: str = "random",
    seed: Optional[int] = None,
) -> Tuple[List[object], List[str]]:
    """
    Mengembalikan (daftar_objek_ghost, daftar_label_ground_truth).
    Label ground truth ('random' / 'directional') dipakai untuk mengevaluasi
    akurasi inferensi Bayesian pada mode mixed.
    """
    mode = ghost_type.strip().lower()
    if mode not in VALID_GHOST_MODES:
        raise ValueError(
            f"ghost_type '{ghost_type}' tidak valid. Pilihan: {VALID_GHOST_MODES}"
        )

    ghost_agents = _import_ghost_agents()

    if mode == "random":
        labels = ["random"] * num_ghosts
    elif mode == "directional":
        labels = ["directional"] * num_ghosts
    else:
        # Mode mixed: 50/50 pada layout berjumlah genap (2 atau 4 ghost)
        n_dir = num_ghosts // 2 if num_ghosts >= 2 else num_ghosts
        n_rand = num_ghosts - n_dir
        labels = ["directional"] * n_dir + ["random"] * n_rand
        # Kocok urutan slot secara deterministik terhadap seed (tanpa mengganggu RNG global)
        rng = random.Random(seed)
        rng.shuffle(labels)

    ghosts: List[object] = []
    for idx, label in enumerate(labels):
        ghost_index = idx + 1  # Konvensi CS188: ghost dimulai dari indeks 1
        if label == "directional":
            ghosts.append(ghost_agents.DirectionalGhost(ghost_index))
        else:
            ghosts.append(ghost_agents.RandomGhost(ghost_index))

    return ghosts, labels