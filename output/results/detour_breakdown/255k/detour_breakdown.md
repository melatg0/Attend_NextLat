# Detour breakdown (paired trials, p = 0.75 random valid detours)

Outcomes per run. *Valid* (the reported detour metric) = reached + wrong end + no end.

| run | n | reached dest. | legal, wrong end | legal, no end (passed dest.) | illegal turn | valid (reported) |
|---|---|---|---|---|---|---|
| NextLat | 1000 | 54.9% | 8.9% | 24.6% (30) | 11.6% | 88.4% |
| Share 0.10 | 1000 | 54.2% | 4.3% | 25.6% (36) | 15.9% | 84.1% |
| Share 0.25 | 1000 | 56.5% | 8.1% | 20.9% (19) | 14.5% | 85.5% |
| Share 0.50 | 1000 | 52.4% | 4.1% | 25.4% (32) | 18.1% | 81.9% |

Paired tests against NextLat (exact McNemar, two-sided; b = ref only, c = other only).

| run | metric | ref | other | b | c | p |
|---|---|---|---|---|---|---|
| Share 0.10 | valid | 88.4% | 84.1% | 123 | 80 | 0.0031 |
| Share 0.10 | reached destination | 54.9% | 54.2% | 119 | 112 | 0.693 |
| Share 0.25 | valid | 88.4% | 85.5% | 115 | 86 | 0.048 |
| Share 0.25 | reached destination | 54.9% | 56.5% | 122 | 138 | 0.352 |
| Share 0.50 | valid | 88.4% | 81.9% | 138 | 73 | 9.03e-06 |
| Share 0.50 | reached destination | 54.9% | 52.4% | 135 | 110 | 0.125 |

Where illegal turns happen.

| run | illegal trips | first illegal step (25/50/75%) | route still feasible at that step | median steps, legal trips |
|---|---|---|---|---|
| NextLat | 116 | 73 / 83 / 92 | 21 (18%) | 95 |
| Share 0.10 | 159 | 74 / 83 / 90 | 24 (15%) | 95 |
| Share 0.25 | 145 | 72 / 82 / 89 | 21 (14%) | 95 |
| Share 0.50 | 181 | 72 / 81 / 90 | 30 (17%) | 95 |

Illegal-turn rate per model-chosen step, by forced detours immediately before it. Feasible = a legal turn could still reach the destination in the step budget (detours are only forced then). Forced steps come from replaying each trial's seeded RNG; steps whose replay is ambiguous are left out.

| run | regime | 0 before | 1 before | 2 before | 3+ before | all |
|---|---|---|---|---|---|---|
| NextLat | feasible | 0.13% (4/3138) | 0.14% (3/2131) | 0.06% (1/1585) | 0.16% (7/4344) | 0.13% (15/11198) |
| NextLat | infeasible | 0.57% (93/16306) | 0.00% (0/14) | 0.00% (0/10) | 10.00% (2/20) | 0.58% (95/16350) |
| Share 0.10 | feasible | 0.13% (4/3117) | 0.18% (4/2168) | 0.24% (4/1659) | 0.05% (2/4344) | 0.12% (14/11288) |
| Share 0.10 | infeasible | 0.78% (127/16200) | 0.00% (0/9) | 0.00% (0/6) | 4.17% (1/24) | 0.79% (128/16239) |
| Share 0.25 | feasible | 0.10% (3/3041) | 0.10% (2/2055) | 0.06% (1/1597) | 0.17% (7/4079) | 0.12% (13/10772) |
| Share 0.25 | infeasible | 0.75% (117/15659) | 0.00% (0/10) | 0.00% (0/3) | 0.00% (0/20) | 0.75% (117/15692) |
| Share 0.50 | feasible | 0.13% (4/3089) | 0.28% (6/2130) | 0.06% (1/1666) | 0.21% (9/4248) | 0.18% (20/11133) |
| Share 0.50 | infeasible | 0.89% (142/16022) | 0.00% (0/7) | 0.00% (0/8) | 0.00% (0/28) | 0.88% (142/16065) |

- NextLat: replay status partly ambiguous: 743, unique: 257; 79% of steps resolved
- Share 0.10: replay status partly ambiguous: 715, unique: 285; 79% of steps resolved
- Share 0.25: replay status partly ambiguous: 749, unique: 251; 77% of steps resolved
- Share 0.50: replay status partly ambiguous: 720, unique: 280; 79% of steps resolved
