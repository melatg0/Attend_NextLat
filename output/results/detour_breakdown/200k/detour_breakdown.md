# Detour breakdown (paired trials, p = 0.75 random valid detours)

Outcomes per run. *Valid* (the reported detour metric) = reached + wrong end + no end.

| run | n | reached dest. | legal, wrong end | legal, no end (passed dest.) | illegal turn | valid (reported) |
|---|---|---|---|---|---|---|
| NextLat | 1000 | 52.3% | 3.1% | 27.5% (41) | 17.1% | 82.9% |
| Share 0.10 | 1000 | 50.6% | 6.2% | 25.7% (44) | 17.5% | 82.5% |
| Share 0.25 | 1000 | 49.6% | 4.6% | 26.1% (40) | 19.7% | 80.3% |
| Share 0.50 | 1000 | 49.8% | 6.6% | 25.6% (38) | 18.0% | 82.0% |

Paired tests against NextLat (exact McNemar, two-sided; b = ref only, c = other only).

| run | metric | ref | other | b | c | p |
|---|---|---|---|---|---|---|
| Share 0.10 | valid | 82.9% | 82.5% | 122 | 118 | 0.847 |
| Share 0.10 | reached destination | 52.3% | 50.6% | 148 | 131 | 0.338 |
| Share 0.25 | valid | 82.9% | 80.3% | 139 | 113 | 0.115 |
| Share 0.25 | reached destination | 52.3% | 49.6% | 152 | 125 | 0.118 |
| Share 0.50 | valid | 82.9% | 82.0% | 131 | 122 | 0.615 |
| Share 0.50 | reached destination | 52.3% | 49.8% | 147 | 122 | 0.143 |

Where illegal turns happen.

| run | illegal trips | first illegal step (25/50/75%) | route still feasible at that step | median steps, legal trips |
|---|---|---|---|---|
| NextLat | 171 | 74 / 84 / 90 | 21 (12%) | 95 |
| Share 0.10 | 175 | 71 / 79 / 88 | 35 (20%) | 96 |
| Share 0.25 | 197 | 73 / 84 / 90 | 25 (13%) | 96 |
| Share 0.50 | 180 | 67 / 77 / 88 | 22 (12%) | 95 |

Illegal-turn rate per model-chosen step, by forced detours immediately before it. Feasible = a legal turn could still reach the destination in the step budget (detours are only forced then). Forced steps come from replaying each trial's seeded RNG; steps whose replay is ambiguous are left out.

| run | regime | 0 before | 1 before | 2 before | 3+ before | all |
|---|---|---|---|---|---|---|
| NextLat | feasible | 0.07% (2/2983) | 0.10% (2/2040) | 0.13% (2/1562) | 0.05% (2/4171) | 0.07% (8/10756) |
| NextLat | infeasible | 0.88% (142/16174) | 0.00% (0/10) | 0.00% (0/5) | 10.00% (2/20) | 0.89% (144/16209) |
| Share 0.10 | feasible | 0.10% (3/3117) | 0.19% (4/2058) | 0.06% (1/1656) | 0.33% (14/4271) | 0.20% (22/11102) |
| Share 0.10 | infeasible | 0.79% (135/17023) | 0.00% (0/5) | 0.00% (0/6) | 0.00% (0/25) | 0.79% (135/17059) |
| Share 0.25 | feasible | 0.16% (5/3108) | 0.24% (5/2058) | 0.12% (2/1603) | 0.12% (5/4301) | 0.15% (17/11070) |
| Share 0.25 | infeasible | 0.93% (162/17341) | 9.09% (1/11) | 0.00% (0/5) | 4.35% (1/23) | 0.94% (164/17380) |
| Share 0.50 | feasible | 0.13% (4/3024) | 0.05% (1/2123) | 0.31% (5/1589) | 0.12% (5/4170) | 0.14% (15/10906) |
| Share 0.50 | infeasible | 0.95% (154/16216) | 0.00% (0/7) | 0.00% (0/3) | 0.00% (0/24) | 0.95% (154/16250) |

- NextLat: replay status partly ambiguous: 758, unique: 242; 79% of steps resolved
- Share 0.10: replay status partly ambiguous: 697, unique: 303; 80% of steps resolved
- Share 0.25: replay status partly ambiguous: 721, unique: 279; 80% of steps resolved
- Share 0.50: replay status partly ambiguous: 719, unique: 281; 79% of steps resolved
