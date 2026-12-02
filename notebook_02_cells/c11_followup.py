# ===== Follow-up tests, 2 Dec evening (run after the setup + helper definitions above in this cell) =====
import numpy as np, traceback, time
FU_PATH = f"{OUT}/followup_tests.json"
fu = json.load(open(FU_PATH)) if os.path.exists(FU_PATH) else {}
def fu_save():
    json.dump(fu, open(FU_PATH, "w"), indent=1)

DIMS = (62,)
zc = {}
for L in (2, 3):
    nm = f"model.layers.{L}.mlp.down_proj.weight"
    W = pretrained[nm]
    r, c = divmod(W.abs().argmax().item(), W.shape[1])
    zc[L] = (nm, r, c, W[r, c].item())
print("critical weights:", {L: v[1:] for L, v in zc.items()})

@torch.no_grad()
def zero_at(pairs):
    """pairs: list of (layer, row, col). Sets those weights to zero."""
    P = dict(model.named_parameters())
    for L, r, c in pairs:
        P[f"model.layers.{L}.mlp.down_proj.weight"][r, c] = 0.0

CRIT = {L: (L, zc[L][1], zc[L][2]) for L in (2, 3)}
reset()
base_pl = passage_losses(E_B)
print("baseline wikitext", round(mean_loss(base_pl), 4))

# ---- Test 3: what layers 2 and 3 write into channel 62 with the single weights zeroed, all 50 passages
try:
    if "channel62_single_weights" not in fu:
        res = {}
        for cname, layers in (("baseline", ()), ("zero_L2", (2,)), ("zero_L3", (3,)), ("zero_both", (2, 3))):
            reset()
            zero_at([CRIT[L] for L in layers])
            d, lo, hi = boot_ci(passage_losses(E_B), base_pl)
            a = act_stats(E_B)
            res[cname] = {"dloss": d, "lo": lo, "hi": hi,
                          "L2_writes": a["mlp_write_L2_dim62"]["first_token_mean"],
                          "L3_writes": a["mlp_write_L3_dim62"]["first_token_mean"],
                          "after_L3": a["resid_after_L3_dim62"]["first_token_mean"]}
            print(f"T3 {cname:10s} dloss {d:+.4f} [{lo:.4f},{hi:.4f}]  L2 writes {res[cname]['L2_writes']:8.1f}  "
                  f"L3 writes {res[cname]['L3_writes']:8.1f}  after L3 {res[cname]['after_L3']:8.1f}")
        fu["channel62_single_weights"] = res
        fu_save()
except Exception:
    traceback.print_exc()

# ---- Test 2: controls. Zero other pairs of weights in the same two matrices.
try:
    if "pair_controls" not in fu:
        res = {"next_largest": [], "same_row_random": [], "random_large": []}
        W2, W3 = pretrained[zc[2][0]], pretrained[zc[3][0]]
        def topk_idx(W, k):
            idx = torch.topk(W.abs().flatten(), k).indices
            return [divmod(i.item(), W.shape[1]) for i in idx]
        t2, t3 = topk_idx(W2, 1001), topk_idx(W3, 1001)
        def run(pairs):
            reset()
            zero_at(pairs)
            return boot_ci(passage_losses(E_B), base_pl)
        # (a) the k-th largest weight of each matrix, k = 2..11
        for k in range(1, 11):
            (r2, c2), (r3, c3) = t2[k], t3[k]
            d, lo, hi = run([(2, r2, c2), (3, r3, c3)])
            res["next_largest"].append({"rank": k + 1, "L2": [r2, c2, W2[r2, c2].item()], "L3": [r3, c3, W3[r3, c3].item()], "d": d, "lo": lo, "hi": hi})
            print(f"T2 next-largest rank {k+1:2d}: L2[{r2},{c2}]={W2[r2,c2].item():+.3f} L3[{r3},{c3}]={W3[r3,c3].item():+.3f}  dloss {d:+.4f} [{lo:.4f},{hi:.4f}]")
        rng = np.random.default_rng(0)
        # (b) same output row as the critical weights (writes into channel 62), random other columns
        for i in range(10):
            c2 = int(rng.integers(W2.shape[1])); c3 = int(rng.integers(W3.shape[1]))
            if c2 == zc[2][2] or c3 == zc[3][2]:
                continue
            d, lo, hi = run([(2, zc[2][1], c2), (3, zc[3][1], c3)])
            res["same_row_random"].append({"L2": [zc[2][1], c2, W2[zc[2][1], c2].item()], "L3": [zc[3][1], c3, W3[zc[3][1], c3].item()], "d": d, "lo": lo, "hi": hi})
        # (c) random pairs drawn from the 1000 largest weights of each matrix (excluding the largest)
        for i in range(10):
            (r2, c2), (r3, c3) = t2[int(rng.integers(1, 1001))], t3[int(rng.integers(1, 1001))]
            d, lo, hi = run([(2, r2, c2), (3, r3, c3)])
            res["random_large"].append({"L2": [r2, c2, W2[r2, c2].item()], "L3": [r3, c3, W3[r3, c3].item()], "d": d, "lo": lo, "hi": hi})
        for k in ("next_largest", "same_row_random", "random_large"):
            ds = [x["d"] for x in res[k]]
            print(f"T2 {k:16s} n={len(ds)}  max dloss {max(ds):+.4f}  mean {np.mean(ds):+.4f}")
        d, lo, hi = run([CRIT[2], CRIT[3]])
        res["critical_pair"] = {"d": d, "lo": lo, "hi": hi}
        print(f"T2 critical pair   dloss {d:+.4f} [{lo:.4f},{hi:.4f}]")
        fu["pair_controls"] = res
        fu_save()
except Exception:
    traceback.print_exc()

# ---- Tests 1 and 4: training runs (slow part). Each run is saved as soon as it finishes.
def track_heal():
    P = dict(model.named_parameters())
    out = {f"w_L{L}": P[nm][r, c].item() for L, (nm, r, c, _) in zc.items()}
    a = act_stats(E_B[:5])
    out["L2_writes"] = a["mlp_write_L2_dim62"]["first_token_mean"]
    out["L3_writes"] = a["mlp_write_L3_dim62"]["first_token_mean"]
    out["after_L3"] = a["resid_after_L3_dim62"]["first_token_mean"]
    return out

ALL = [([""], 10.0)]      # every parameter at 10x the learning rate
truns = [("zeroL2L3", (2, 3), 1, None), ("zeroL2L3", (2, 3), 2, None),
         ("none", (), 1, None), ("none", (), 2, None),
         ("zeroL2L3_lr10", (2, 3), 0, ALL), ("none_lr10", (), 0, ALL)]
fu.setdefault("train", {})
for cname, layers, seed, groups in truns:
    key = f"{cname}_s{seed}"
    if key in fu["train"]:
        continue
    try:
        t0 = time.time()
        reset()
        zero_at([CRIT[L] for L in layers])
        p = train_x(C_B, N_STEPS, seed + 1000, groups=groups, track=track_heal)
        fu["train"][key] = p
        fu_save()
        show(key, p, ("probe", "general", "code", "biomed"))
        print("   weights/signal:", [(e["step"], round(e["w_L2"], 5), round(e["w_L3"], 5), round(e["after_L3"], 1)) for e in p],
              "| minutes", round((time.time() - t0) / 60, 1))
    except torch.cuda.OutOfMemoryError:
        print("OUT OF MEMORY on", key, "- stopping the training runs. The quick tests above are saved.")
        gc.collect(); torch.cuda.empty_cache()
        break
    except Exception:
        traceback.print_exc()
        break
reset()
print("FOLLOW-UP FINISHED. runs:", list(fu["train"].keys()), "| file:", FU_PATH)
