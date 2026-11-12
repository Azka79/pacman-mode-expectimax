# Experimental Results Ledger

| Timestamp | Phase | Tag | Git Hash | Layout | Ghost | Agent | N | Win % (95% CI) | Mean Reward ± SE | Steps/Win | Revisit % | Stall Steps | P95 DT (ms) | Viol |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `B3_Reflex_BFS` | 10 | 100.0% [72.25, 100.0] | 1409.2 ± 66.81 | 100.8 | 12.75% | 17.6 | 1.258 | 1 |
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `B4_BehaviorTree` | 10 | 70.0% [39.68, 89.22] | 779.3 ± 188.42 | 122.0 | 14.64% | 27.5 | 0.694 | 0 |
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `E1_Expectimax_D2_NoFSM` | 10 | 100.0% [72.25, 100.0] | 1466.0 ± 84.75 | 104.0 | 10.78% | 20.7 | 39.646 | 10 |
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `E4_FSM_FastBounded_Expectimax` | 10 | 100.0% [72.25, 100.0] | 1654.1 ± 45.1 | 115.9 | 13.03% | 24.4 | 18.948 | 0 |
| 2026-11-12 18:12 | p3 | v4-fsm-guard | `v1-instrumented-1-g905d763-dirty` | smallClassic | random | `E5_AsyncTopology_MultiCore_Edge` | 10 | 100.0% [72.25, 100.0] | 1629.2 ± 50.21 | 120.8 | 4.17% | 31.3 | 16.893 | 0 |
