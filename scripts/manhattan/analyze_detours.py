"""
Break down paired detour trials (detour_test.py --paired) from their logs, with no model runs.

For every trial the log holds the full path, so each trip is replayed on the street map:
  outcome   reached  = every turn legal and "end" emitted at the destination
            wrong_end = every turn legal, "end" emitted somewhere else
            no_end    = every turn legal, step budget ran out without "end"
            illegal   = a turn that does not exist at the current intersection
The original metric ("detour validity") counts reached + wrong_end + no_end as successes.

Forced steps are recovered by replaying the trial's seeded RNG (paired mode seeds trial i with
(scenario_seed, i)): the RNG is consumed in the same order as detour_test.py, and the model's
own prediction, which the evaluator excludes from detour choices, is resolved by checking which
candidate reproduces the logged turn. Trials whose replay is ambiguous or inconsistent are
reported and left out of the per-step analysis.

usage: python scripts/manhattan/analyze_detours.py --run NAME=path/to/4_detour.log [...]
       [--data-dir data/manhattan/random_walks] [--out output/results/detour_breakdown]
"""

import argparse
import json
import os
import pickle
import re
from collections import Counter, defaultdict
from math import comb

import numpy as np

NUM_SPECIAL = 3  # matches detour_test.py: turns must reach the destination in < 100 - 3 - i moves
DETOUR_PROB = 0.75
MAX_BRANCHES = 4096


def load_trials(log_path):
    text = open(log_path).read()
    trials = re.findall(r"Trial (\d+): Reached end: (\w+), is valid: (\w+)\nPath: ([^\n]*)", text)
    return [(int(i), r == "True", v == "True", p.split()) for i, r, v, p in trials]


def classify(tokens, valid_turns, nbr):
    """Replay a path on the map: outcome, index of the first illegal turn (or None), states."""
    origin, dest = int(tokens[0]), int(tokens[1])
    state, states = origin, [origin]
    for idx, tok in enumerate(tokens[2:], start=2):
        if tok == "end":
            return ("reached" if state == dest else "wrong_end"), None, states
        if tok not in valid_turns[state]:
            return "illegal", idx, states
        state = nbr[(state, tok)]
        states.append(state)
    return "no_end", None, states


def replay_forced(index, tokens, ctx, scenario_seed=0):
    """
    Recover which steps were forced detours. Returns (flags, status): flags holds one entry per
    path token from index 2, True = forced, False = chosen by the model, None = the surviving
    explanations disagree; flags is None if no explanation survives (status says why).
    """
    all_pairs, valid_turns, nbr, sp = ctx
    rng = np.random.default_rng([scenario_seed, index])
    pair = all_pairs[rng.choice(len(all_pairs), size=1)][0]
    if int(pair[0]) != int(tokens[0]) or int(pair[1]) != int(tokens[1]):
        return None, "pair mismatch"
    origin, dest = int(pair[0]), pair[1]

    # Branch over the model's unknown prediction only where it changes RNG consumption.
    branches = [(rng.bit_generator.state, int(origin), [])]
    for i in range(2, 100):
        if i >= len(tokens):
            break
        tok = tokens[i]
        new = []
        for st, state, forced in branches:
            g = np.random.default_rng()
            g.bit_generator.state = st
            opts = list(valid_turns[state])
            dists = [sp.get((nbr[(state, t)], dest), np.inf) for t in opts]
            opts = [t for t, d in zip(opts, dists) if d < 100 - NUM_SPECIAL - i]
            u = g.random()
            is_forced = u < DETOUR_PROB and state != dest and len(opts) > 0
            outs = []  # (rng_state, next_state) for each consistent explanation
            if not is_forced:
                outs.append(g.bit_generator.state)
                flag = False
            else:
                flag = True
                if tok not in opts:
                    continue  # forced turns are always legal options: inconsistent
                base = g.bit_generator.state
                # Candidate predictions: one of the options, or something else
                cands = opts + [None]
                seen = set()
                for pred in cands:
                    except_pred = [t for t in opts if t != pred]
                    h = np.random.default_rng()
                    h.bit_generator.state = base
                    if len(except_pred) == 0:
                        chosen = opts[0]
                    else:
                        chosen = str(h.choice(except_pred))
                    if chosen == tok:
                        key = json.dumps(h.bit_generator.state, sort_keys=True, default=int)
                        if key not in seen:
                            seen.add(key)
                            outs.append(h.bit_generator.state)
            if tok == "end":
                continue_state = state
            elif tok in valid_turns[state]:
                continue_state = nbr[(state, tok)]
            else:
                continue_state = state  # detour_test.py keeps the state on an illegal token
            for o in outs:
                new.append((o, continue_state, forced + [flag]))
        if not new:
            return None, "inconsistent"
        # Merge branches that agree on RNG state and position (forced flags must agree too)
        merged = {}
        for st, state, forced in new:
            key = (json.dumps(st, sort_keys=True, default=int), state)
            merged.setdefault(key, (st, state, forced))
        branches = list(merged.values())
        if tok == "end":
            break
        if len(branches) > MAX_BRANCHES:
            return None, "too many branches"
    # Keep a step's flag only where every surviving explanation agrees
    flag_sets = [b[2] for b in branches]
    consensus = [col[0] if len(set(col)) == 1 else None for col in zip(*flag_sets)]
    return consensus, ("unique" if len({tuple(f) for f in flag_sets}) == 1 else "partly ambiguous")


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=path/to/4_detour.log")
    ap.add_argument("--data-dir", default="data/manhattan/random_walks")
    ap.add_argument("--reference", default=None, help="run NAME used for paired tests (default: first)")
    ap.add_argument("--out", default="output/results/detour_breakdown")
    args = ap.parse_args()

    load = lambda f: pickle.load(open(os.path.join(args.data_dir, f), "rb"))
    valid_turns, nbr = load("valid_turns.pkl"), load("node_and_direction_to_neighbor.pkl")
    sp, all_pairs = load("shortest_paths.pkl"), np.array(load("eval_pairs_dist50.pkl"))
    ctx = (all_pairs, valid_turns, nbr, sp)

    runs = dict(r.split("=", 1) for r in args.run)
    ref = args.reference or next(iter(runs))
    os.makedirs(args.out, exist_ok=True)
    per_run = {}
    for name, path in runs.items():
        trials = load_trials(path)
        rows = []
        # (preceding forced run length capped at 3, route still feasible) -> [chosen steps, illegal]
        step_stats = defaultdict(lambda: [0, 0])
        status_counts = Counter()
        known_steps = total_steps = 0
        for index, log_reached, log_valid, tokens in trials:
            outcome, bad_idx, states = classify(tokens, valid_turns, nbr)
            assert (outcome == "reached") == log_reached and (outcome != "illegal") == log_valid, (name, index)
            dest = int(tokens[1])
            row = dict(trial=index, outcome=outcome, first_illegal=bad_idx, steps=len(tokens) - 2,
                       passed_dest=dest in states[1:])
            # Feasible = some legal turn can still reach the destination within the step budget
            # (the evaluator only forces detours while this holds)
            last = bad_idx if bad_idx is not None else len(tokens) - 1
            feasible = {}
            for idx in range(2, last + 1):
                state = states[idx - 2]
                feasible[idx] = any(sp.get((nbr[(state, t)], dest), np.inf) < 100 - NUM_SPECIAL - idx
                                    for t in valid_turns[state]) and state != dest
            if bad_idx is not None:
                row["illegal_while_feasible"] = feasible[bad_idx]
            forced, status = replay_forced(index, tokens, ctx)
            status_counts[status] += 1
            if forced is not None:
                run_len = 0
                for j, f in enumerate(forced):
                    idx = j + 2
                    if idx > last or tokens[idx] == "end":
                        break
                    total_steps += 1
                    if f is None:
                        run_len = None
                        continue
                    known_steps += 1
                    if f:
                        run_len = None if run_len is None else run_len + 1
                        continue
                    if run_len is not None:
                        key = (min(run_len, 3), feasible[idx])
                        step_stats[key][0] += 1
                        step_stats[key][1] += int(idx == bad_idx)
                    run_len = 0
                if bad_idx is not None and forced[bad_idx - 2] is not None:
                    k, run = bad_idx - 3, 0
                    while k >= 0 and forced[k]:
                        run, k = run + 1, k - 1
                    row["forced_run_before_illegal"] = run if (k < 0 or forced[k] is False) else None
            rows.append(row)
        per_run[name] = dict(rows=rows, step_stats=dict(step_stats), status=dict(status_counts),
                             step_coverage=known_steps / max(total_steps, 1))

    lines = []
    w = lines.append
    w("# Detour breakdown (paired trials, p = 0.75 random valid detours)\n")
    w("Outcomes per run. *Valid* (the reported detour metric) = reached + wrong end + no end.\n")
    w("| run | n | reached dest. | legal, wrong end | legal, no end (passed dest.) | illegal turn | valid (reported) |")
    w("|---|---|---|---|---|---|---|")
    for name, d in per_run.items():
        rows = d["rows"]
        n = len(rows)
        c = Counter(r["outcome"] for r in rows)
        noend_pass = sum(r["outcome"] == "no_end" and r["passed_dest"] for r in rows)
        pct = lambda k: f"{100 * c[k] / n:.1f}%"
        w(f"| {name} | {n} | {pct('reached')} | {pct('wrong_end')} | {pct('no_end')} ({noend_pass}) | "
          f"{pct('illegal')} | {100 * (n - c['illegal']) / n:.1f}% |")

    w("\nPaired tests against " + ref + " (exact McNemar, two-sided; b = ref only, c = other only).\n")
    w("| run | metric | ref | other | b | c | p |")
    w("|---|---|---|---|---|---|---|")
    ref_rows = {r["trial"]: r for r in per_run[ref]["rows"]}
    for name, d in per_run.items():
        if name == ref:
            continue
        rows = {r["trial"]: r for r in d["rows"]}
        common = sorted(set(rows) & set(ref_rows))
        for metric, ok in (("valid", lambda r: r["outcome"] != "illegal"),
                           ("reached destination", lambda r: r["outcome"] == "reached")):
            a = [ok(ref_rows[t]) for t in common]
            o = [ok(rows[t]) for t in common]
            b = sum(x and not y for x, y in zip(a, o))
            cc = sum(y and not x for x, y in zip(a, o))
            w(f"| {name} | {metric} | {100*np.mean(a):.1f}% | {100*np.mean(o):.1f}% | {b} | {cc} | {mcnemar_exact(b, cc):.3g} |")

    w("\nWhere illegal turns happen.\n")
    w("| run | illegal trips | first illegal step (25/50/75%) | route still feasible at that step | median steps, legal trips |")
    w("|---|---|---|---|---|")
    for name, d in per_run.items():
        bad_rows = [r for r in d["rows"] if r["first_illegal"] is not None]
        bad = [r["first_illegal"] - 2 for r in bad_rows]
        feas = sum(r["illegal_while_feasible"] for r in bad_rows)
        ok = [r["steps"] for r in d["rows"] if r["outcome"] != "illegal"]
        q = np.percentile(bad, [25, 50, 75]) if bad else [np.nan] * 3
        w(f"| {name} | {len(bad)} | {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} | {feas} ({100 * feas / max(len(bad), 1):.0f}%) | {np.median(ok):.0f} |")

    w("\nIllegal-turn rate per model-chosen step, by forced detours immediately before it. Feasible = a "
      "legal turn could still reach the destination in the step budget (detours are only forced then). "
      "Forced steps come from replaying each trial's seeded RNG; steps whose replay is ambiguous are left out.\n")
    w("| run | regime | 0 before | 1 before | 2 before | 3+ before | all |")
    w("|---|---|---|---|---|---|---|")
    for name, d in per_run.items():
        s_ = d["step_stats"]
        for feas_flag, label in ((True, "feasible"), (False, "infeasible")):
            cells = []
            tc = ti = 0
            for k in range(4):
                c_, i_ = s_.get((k, feas_flag), [0, 0])
                tc, ti = tc + c_, ti + i_
                cells.append(f"{100 * i_ / c_:.2f}% ({i_}/{c_})" if c_ else "–")
            w(f"| {name} | {label} | " + " | ".join(cells) + f" | {100 * ti / max(tc, 1):.2f}% ({ti}/{tc}) |")
    w("")
    for name, d in per_run.items():
        st = ", ".join(f"{k}: {v}" for k, v in sorted(d["status"].items()))
        w(f"- {name}: replay status {st}; {100 * d['step_coverage']:.0f}% of steps resolved")

    report = "\n".join(lines) + "\n"
    print(report)
    with open(os.path.join(args.out, "detour_breakdown.md"), "w") as f:
        f.write(report)
    with open(os.path.join(args.out, "detour_breakdown.json"), "w") as f:
        json.dump({k: dict(rows=v["rows"], step_stats={str(a): b for a, b in v["step_stats"].items()},
                           status=v["status"], step_coverage=v["step_coverage"])
                   for k, v in per_run.items()}, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
