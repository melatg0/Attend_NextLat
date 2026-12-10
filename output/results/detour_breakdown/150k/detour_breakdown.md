# Detour breakdown (paired trials, p = 0.75 random valid detours)

Outcomes per run. *Valid* (the reported detour metric) = reached + wrong end + no end.

| run | n | reached dest. | legal, wrong end | legal, no end (passed dest.) | illegal turn | valid (reported) |
|---|---|---|---|---|---|---|
| NextLat | 1000 | 52.8% | 9.3% | 22.5% (29) | 15.4% | 84.6% |
| Share 0.10 | 1000 | 47.6% | 4.2% | 25.0% (37) | 23.2% | 76.8% |
| Share 0.25 | 1000 | 50.3% | 6.1% | 26.1% (33) | 17.5% | 82.5% |
| Share 0.50 | 1000 | 51.1% | 6.0% | 26.5% (29) | 16.4% | 83.6% |

Paired tests against NextLat (exact McNemar, two-sided; b = ref only, c = other only).

| run | metric | ref | other | b | c | p |
|---|---|---|---|---|---|---|
| Share 0.10 | valid | 84.6% | 76.8% | 176 | 98 | 2.84e-06 |
| Share 0.10 | reached destination | 52.8% | 47.6% | 167 | 115 | 0.00233 |
| Share 0.25 | valid | 84.6% | 82.5% | 129 | 108 | 0.194 |
| Share 0.25 | reached destination | 52.8% | 50.3% | 145 | 120 | 0.14 |
| Share 0.50 | valid | 84.6% | 83.6% | 121 | 111 | 0.555 |
| Share 0.50 | reached destination | 52.8% | 51.1% | 148 | 131 | 0.338 |

Where illegal turns happen.

| run | illegal trips | first illegal step (25/50/75%) | route still feasible at that step | median steps, legal trips |
|---|---|---|---|---|
| NextLat | 154 | 72 / 84 / 90 | 25 (16%) | 95 |
| Share 0.10 | 232 | 74 / 83 / 91 | 39 (17%) | 95 |
| Share 0.25 | 175 | 70 / 81 / 89 | 34 (19%) | 95 |
| Share 0.50 | 164 | 67 / 76 / 88 | 40 (24%) | 95 |

Illegal-turn rate per model-chosen step, by forced detours immediately before it. Feasible = a legal turn could still reach the destination in the step budget (detours are only forced then). Forced steps come from replaying each trial's seeded RNG; steps whose replay is ambiguous are left out.

| run | regime | 0 before | 1 before | 2 before | 3+ before | all |
|---|---|---|---|---|---|---|
| NextLat | feasible | 0.10% (3/3067) | 0.10% (2/2078) | 0.18% (3/1634) | 0.16% (7/4250) | 0.14% (15/11029) |
| NextLat | infeasible | 0.77% (125/16230) | 0.00% (0/9) | 0.00% (0/11) | 0.00% (0/21) | 0.77% (125/16271) |
| Share 0.10 | feasible | 0.22% (7/3185) | 0.18% (4/2182) | 0.25% (4/1600) | 0.21% (9/4378) | 0.21% (24/11345) |
| Share 0.10 | infeasible | 1.13% (182/16038) | 0.00% (0/6) | 0.00% (0/3) | 0.00% (0/31) | 1.13% (182/16078) |
| Share 0.25 | feasible | 0.13% (4/3090) | 0.24% (5/2123) | 0.26% (4/1551) | 0.19% (8/4281) | 0.19% (21/11045) |
| Share 0.25 | infeasible | 0.83% (138/16638) | 0.00% (0/5) | 0.00% (0/4) | 0.00% (0/21) | 0.83% (138/16668) |
| Share 0.50 | feasible | 0.13% (4/3033) | 0.20% (4/2048) | 0.00% (0/1550) | 0.41% (17/4164) | 0.23% (25/10795) |
| Share 0.50 | infeasible | 0.77% (122/15837) | 0.00% (0/5) | 0.00% (0/9) | 0.00% (0/24) | 0.77% (122/15875) |

- NextLat: replay status partly ambiguous: 725, unique: 275; 79% of steps resolved
- Share 0.10: replay status partly ambiguous: 682, unique: 318; 80% of steps resolved
- Share 0.25: replay status partly ambiguous: 723, unique: 277; 79% of steps resolved
- Share 0.50: replay status partly ambiguous: 724, unique: 276; 78% of steps resolved
