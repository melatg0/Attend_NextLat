"""
Real vs proxy attention heads during the NextLat latent rollout (Manhattan).

Training rolls the predictor out for `mtp_horizon` steps. Step 1 of the head-specific predictor
reads the transformer's real final-layer head outputs; steps 2+ read proxy heads,
state_to_heads(predicted state), because the transformer never ran on the predicted states.
This script measures, at rollout depths k (default 1, 2, 4, 8), on ordinary and detoured trips:

  nsl1        smooth L1(predicted h_{t+k}, real h_{t+k}) / mean per-dim variance of real h
  kl          KL(next-token dist. from real h_{t+k} || from predicted h_{t+k})
  legal       probability mass the predicted state puts on legal next tokens
              (turns that exist at the current intersection, or "end"); legal_real = same
              for the real state, for reference
  proxy_gap   (head-specific models) 1 - R^2 of the proxy heads fed to step k against the
              real head outputs at that position; at k = 1 the proxy is built from the real
              state, so it isolates the projection itself

Head-specific models are rolled out three ways:
  trained     real heads at step 1, proxies after (as in training)
  real_heads  real head outputs at every step (the swap test)
  all_proxy   proxies at every step, including step 1
If real_heads beats trained by a widening margin at deeper k, proxy mismatch costs accuracy.
If all_proxy is much worse than trained at k = 1, the predictor leans on the real heads.

usage: python scripts/manhattan/probe_proxy_heads.py --model NAME=ckpt.pt=materialized_config.yaml [...]
         --heldout heldout.parquet --detour-log path/to/4_detour.log [...] [--out DIR]
"""

import argparse
import json
import os
import pickle
import re
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, REPO)

import lightning as L  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from core_train import initialize_model  # noqa: E402

DIRECTIONS = {"N", "S", "E", "W", "NE", "NW", "SE", "SW"}


def load_trips(args, tok):
    """Ordinary trips from the held-out split and detoured trips from detour logs (legal prefix)."""
    import pyarrow.parquet as pq

    id_to_word = {v: k for k, v in tok.word_to_id.items()}
    table = pq.read_table(args.heldout)
    col = [c for c in table.column_names if "id" in c or "token" in c or "text" in c][0]
    rows = table.column(col).to_pylist()
    rng = np.random.default_rng(0)
    ordinary = []
    for i in rng.permutation(len(rows)):
        r = rows[i]
        words = r.split() if isinstance(r, str) else [id_to_word[int(x)] for x in r]
        # Packed rows may hold several trips separated by "end": split them
        trip = []
        for w in words:
            trip.append(w)
            if w == "end":
                if len(trip) > 3:
                    ordinary.append(trip)
                trip = []
        if len(ordinary) >= args.num_ordinary:
            break
    ordinary = ordinary[: args.num_ordinary]

    detoured = []
    for path in args.detour_log:
        text = open(path).read()
        for p in re.findall(r"Trial \d+: Reached end: \w+, is valid: \w+\nPath: ([^\n]*)", text):
            words = p.split()
            state, keep = int(words[0]), words[:2]
            for w in words[2:]:
                if w == "end":
                    keep.append(w)
                    break
                if w not in tok.valid_turns[state]:
                    break
                state = tok.node_and_direction_to_neighbor[(state, w)]
                keep.append(w)
            if len(keep) > 3:
                detoured.append(keep)
    return {"ordinary": ordinary, "detoured": detoured}


def encode(trips, tok):
    """Token ids (padded with 'end'), real-token mask, and per-position legal next-token ids."""
    eos = tok.word_to_id["end"]
    T = max(len(t) for t in trips)
    L_MAX = 9  # at most 8 directions plus "end"
    ids = torch.full((len(trips), T), eos, dtype=torch.long)
    valid = torch.zeros((len(trips), T), dtype=torch.bool)  # position holds a real (non-'end') token
    legal_idx = torch.full((len(trips), T, L_MAX), eos, dtype=torch.long)
    legal_mask = torch.zeros((len(trips), T, L_MAX), dtype=torch.bool)
    for b, trip in enumerate(trips):
        state = int(trip[0])
        for p, w in enumerate(trip):
            ids[b, p] = tok.word_to_id[w]
            if w == "end":
                break
            valid[b, p] = True
            if p >= 2:
                state = tok.node_and_direction_to_neighbor[(state, w)]
            if p >= 1:  # the state after reading position p predicts token p+1
                lid = [tok.word_to_id[d] for d in tok.valid_turns[state]] + [eos]
                legal_idx[b, p, : len(lid)] = torch.tensor(lid)
                legal_mask[b, p, : len(lid)] = True
    return ids, valid, legal_idx, legal_mask


def legal_mass(logits, idx, mask):
    """Probability mass on the legal next tokens; idx/mask are (N, L_MAX) on logits' device."""
    probs = logits.float().softmax(-1)
    return (probs.gather(1, idx) * mask).sum(1).cpu()


@torch.no_grad()
def probe_model(wrapper, cfg, sets, tok, depths, batch_size, device):
    model = wrapper.model
    model.eval()
    dyn = model.dynamics_model
    head_specific = bool(cfg.model.head_specific_dynamics)
    modes = ["trained", "real_heads", "all_proxy"] if head_specific else ["trained"]
    max_k = max(depths)
    results = {}
    for set_name, (ids_all, valid_all, legal_idx_all, legal_mask_all) in sets.items():
        acc = defaultdict(lambda: defaultdict(list))  # (mode, k) -> metric -> per-position values
        h_all = []
        for start in range(0, ids_all.size(0), batch_size):
            ids = ids_all[start : start + batch_size].to(device)
            valid = valid_all[start : start + batch_size].to(device)
            legal_idx = legal_idx_all[start : start + batch_size].to(device)
            legal_mask = legal_mask_all[start : start + batch_size].to(device)
            B, T = ids.shape
            if head_specific:
                emb, H, O = model(ids, return_hidden_states=True, return_head_outputs=True)
            else:
                emb, H = model(ids, return_hidden_states=True)
                O = None
            H, emb = H.float(), emb.float()
            real_logits_all = model.lm_head(H)
            h_all.append(H[valid].cpu())
            for mode in modes:
                pred = H
                for i in range(1, max_k + 1):
                    if T - i <= 0:
                        break
                    cur = pred[:, :-1]  # state at position t+i-1 for starts t = 0..T-1-i
                    tokens = emb[:, i:]
                    heads = None
                    if head_specific:
                        real_heads = O[:, i - 1 : T - 1].float()
                        if mode == "real_heads" or (mode == "trained" and i == 1):
                            heads = real_heads
                    if head_specific:
                        pred = dyn(cur, tokens, head_features=heads)
                    else:
                        pred = dyn(cur, tokens)
                    if i not in depths:
                        continue
                    # Valid targets: start t >= 1 (prompt read), every token t..t+i real
                    ok = torch.zeros((B, T - i), dtype=torch.bool, device=device)
                    for s in range(1, T - i):
                        ok[:, s] = valid[:, s : s + i + 1].all(dim=1)
                    if not ok.any():
                        continue
                    target = H[:, i:]
                    sl1 = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)
                    b_idx, s_idx = ok.nonzero(as_tuple=True)
                    p_idx = s_idx + i
                    pred_logits = model.lm_head(pred[b_idx, s_idx])
                    real_logits = real_logits_all[b_idx, p_idx]
                    kl = F.kl_div(pred_logits.float().log_softmax(-1), real_logits.float().log_softmax(-1),
                                  log_target=True, reduction="none").sum(-1)
                    li, lm = legal_idx[b_idx, p_idx], legal_mask[b_idx, p_idx]
                    a = acc[(mode, i)]
                    a["sl1"].append(sl1[b_idx, s_idx].cpu())
                    a["kl"].append(kl.cpu())
                    a["legal"].append(legal_mass(pred_logits, li, lm))
                    a["legal_real"].append(legal_mass(real_logits, li, lm))
                    a["pos"].append(p_idx.cpu())
                    if head_specific and mode == "trained":
                        proxy = dyn.state_to_heads(cur).reshape(B, T - i, dyn.n_head, dyn.head_dim)
                        rh = real_heads
                        a["proxy_se"].append(((proxy - rh) ** 2)[b_idx, s_idx].sum((-1, -2)).cpu())
                        a["real_heads"].append(rh[b_idx, s_idx].reshape(len(b_idx), -1).cpu())
                        a["cos"].append(F.cosine_similarity(proxy[b_idx, s_idx], rh[b_idx, s_idx], dim=-1)
                                        .mean(-1).cpu())
        h = torch.cat(h_all)
        var = h.var(dim=0, unbiased=False).mean().item()
        out = {}
        for (mode, k), a in sorted(acc.items(), key=lambda x: (x[0][0], x[0][1])):
            c = {m: torch.cat(v) for m, v in a.items()}
            pos = c["pos"]
            row = dict(n=int(len(pos)), nsl1=c["sl1"].mean().item() / var, kl=c["kl"].mean().item(),
                       legal=c["legal"].mean().item(), legal_real=c["legal_real"].mean().item())
            late = pos >= 70
            if late.any():
                row["legal_late"] = c["legal"][late].mean().item()
                row["legal_real_late"] = c["legal_real"][late].mean().item()
                row["n_late"] = int(late.sum())
            if "proxy_se" in c:
                rh = c["real_heads"]
                tot = ((rh - rh.mean(0)) ** 2).sum(-1).mean().item()
                row["proxy_gap"] = c["proxy_se"].mean().item() / tot
                row["proxy_cos"] = c["cos"].mean().item()
            out[f"{mode}/k{k}"] = row
        results[set_name] = out
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="NAME=checkpoint.pt=materialized_config.yaml")
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--detour-log", action="append", default=[])
    ap.add_argument("--data-dir", default="data/manhattan/random_walks")
    ap.add_argument("--depths", default="1,2,4,8")
    ap.add_argument("--num-ordinary", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="output/results/proxy_heads")
    args = ap.parse_args()
    depths = [int(x) for x in args.depths.split(",")]

    os.chdir(REPO)
    with open(os.path.join(args.data_dir, "tokenizer.pkl"), "rb") as f:
        tok = pickle.load(f)
    trips = load_trips(args, tok)
    lengths = [len(t) - 3 for t in trips["ordinary"]]  # turns per trip (minus origin, dest, end)
    print(f"ordinary trips: {len(trips['ordinary'])}, turns per trip median {np.median(lengths):.0f}, "
          f"90th pct {np.percentile(lengths, 90):.0f}, max {max(lengths)}, "
          f"share with > 68 turns (sequence position >= 70): {np.mean(np.array(lengths) > 68):.3f}")
    print(f"detoured trips: {len(trips['detoured'])}")
    sets = {k: encode(v, tok) for k, v in trips.items() if v}

    fabric = L.Fabric(accelerator="cuda", devices=1, precision="32-true")
    results = {"trip_lengths": dict(median=float(np.median(lengths)), p90=float(np.percentile(lengths, 90)),
                                    max=int(max(lengths)), share_over_68=float(np.mean(np.array(lengths) > 68)))}
    for spec in args.model:
        name, ckpt, cfg_path = spec.split("=")
        cfg = OmegaConf.merge(OmegaConf.load("defaults.yaml"), OmegaConf.load(cfg_path))
        cfg.model.vocab_size = len(tok.word_to_id)
        cfg.trainer.compile = False
        wrapper = initialize_model(fabric, cfg, tok, initialize_optimizer=False, checkpoint_path=ckpt)
        results[name] = probe_model(wrapper, cfg, sets, tok, depths, args.batch_size, fabric.device)
        del wrapper
        torch.cuda.empty_cache()
        print(name, json.dumps(results[name], indent=1))

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "proxy_heads.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
