# Detour breakdown (paired trials, p = 0.75 random valid detours)

Outcomes per run. *Valid* (the reported detour metric) = reached + wrong end + no end.

| run | n | reached dest. | legal, wrong end | legal, no end (passed dest.) | illegal turn | valid (reported) |
|---|---|---|---|---|---|---|
| NextLat | 1000 | 48.6% | 4.3% | 31.7% (49) | 15.4% | 84.6% |
| Share 0.10 | 1000 | 44.9% | 6.2% | 25.7% (36) | 23.2% | 76.8% |
| Share 0.25 | 1000 | 46.4% | 4.9% | 27.7% (26) | 21.0% | 79.0% |
| Share 0.50 | 1000 | 44.4% | 5.4% | 27.8% (32) | 22.4% | 77.6% |

Paired tests against NextLat (exact McNemar, two-sided; b = ref only, c = other only).

| run | metric | ref | other | b | c | p |
|---|---|---|---|---|---|---|
| Share 0.10 | valid | 84.6% | 76.8% | 178 | 100 | 3.37e-06 |
| Share 0.10 | reached destination | 48.6% | 44.9% | 172 | 135 | 0.0397 |
| Share 0.25 | valid | 84.6% | 79.0% | 152 | 96 | 0.000455 |
| Share 0.25 | reached destination | 48.6% | 46.4% | 159 | 137 | 0.222 |
| Share 0.50 | valid | 84.6% | 77.6% | 168 | 98 | 2.1e-05 |
| Share 0.50 | reached destination | 48.6% | 44.4% | 163 | 121 | 0.0148 |

Where illegal turns happen.

| run | illegal trips | first illegal step (25/50/75%) | route still feasible at that step | median steps, legal trips |
|---|---|---|---|---|
| NextLat | 154 | 70 / 85 / 92 | 22 (14%) | 96 |
| Share 0.10 | 232 | 68 / 81 / 90 | 34 (15%) | 96 |
| Share 0.25 | 210 | 69 / 80 / 90 | 40 (19%) | 96 |
| Share 0.50 | 224 | 66 / 77 / 88 | 37 (17%) | 96 |

Illegal-turn rate per model-chosen step, by forced detours immediately before it. Feasible = a legal turn could still reach the destination in the step budget (detours are only forced then). Forced steps come from replaying each trial's seeded RNG; steps whose replay is ambiguous are left out.

| run | regime | 0 before | 1 before | 2 before | 3+ before | all |
|---|---|---|---|---|---|---|
| NextLat | feasible | 0.19% (6/3127) | 0.14% (3/2157) | 0.13% (2/1578) | 0.12% (5/4264) | 0.14% (16/11126) |
| NextLat | infeasible | 0.73% (128/17620) | 0.00% (0/8) | 0.00% (0/3) | 0.00% (0/21) | 0.73% (128/17652) |
| Share 0.10 | feasible | 0.03% (1/3114) | 0.14% (3/2093) | 0.06% (1/1578) | 0.41% (18/4387) | 0.21% (23/11172) |
| Share 0.10 | infeasible | 1.12% (195/17429) | 0.00% (0/7) | 0.00% (0/2) | 0.00% (0/18) | 1.12% (195/17456) |
| Share 0.25 | feasible | 0.10% (3/3100) | 0.14% (3/2096) | 0.06% (1/1556) | 0.28% (12/4242) | 0.17% (19/10994) |
| Share 0.25 | infeasible | 0.93% (160/17244) | 0.00% (0/10) | 12.50% (1/8) | 0.00% (0/19) | 0.93% (161/17281) |
| Share 0.50 | feasible | 0.13% (4/3091) | 0.19% (4/2146) | 0.19% (3/1605) | 0.21% (9/4323) | 0.18% (20/11165) |
| Share 0.50 | infeasible | 1.09% (180/16572) | 0.00% (0/8) | 0.00% (0/8) | 0.00% (0/29) | 1.08% (180/16617) |

- NextLat: replay status partly ambiguous: 718, unique: 282; 80% of steps resolved
- Share 0.10: replay status partly ambiguous: 697, unique: 303; 81% of steps resolved
- Share 0.25: replay status partly ambiguous: 714, unique: 286; 80% of steps resolved
- Share 0.50: replay status partly ambiguous: 699, unique: 301; 81% of steps resolved
