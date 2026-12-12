# ===== WORKSHOP EXPERIMENTS, part 2: the runs (11 Dec). Needs part 1. Order = priority. =====
# Every run is saved to workshop.json as soon as it finishes; re-running this cell skips finished runs.
N_SEEDS = globals().get("N_SEEDS", 3)
S300, EV300 = globals().get("S300", 300), globals().get("EV300", (0, 100, 300))
S_LONG = globals().get("S_LONG", 2000)
EV_LONG = globals().get("EV_LONG", (0, 100, 300, 600, 1000, 1500, 2000))
Q05 = globals().get("Q05", "Qwen/Qwen2.5-0.5B")
OLMO = globals().get("OLMO", "allenai/OLMo-1B-0724-hf")
Q15 = globals().get("Q15", "Qwen/Qwen2.5-1.5B")

def section(t): print("\n" + "=" * 20, t, "=" * 20, flush=True)

# ---------------- A. Qwen2.5-0.5B: distillation, matched plain runs, downstream ----------------
section("A. Qwen2.5-0.5B")
load(Q05)
crit = []
for L in (2, 3):
    nm = f"model.layers.{L}.mlp.down_proj.weight"; W = BASE[nm]
    r, c = divmod(int(W.abs().argmax()), W.shape[1]); crit.append((nm, r, c))
print("critical weights:", crit, [float(BASE[n][r, c]) for n, r, c in crit], flush=True)
CH, CH_LAYER, WATCH = crit[0][1], 3, crit
evaluate_only("q05_untouched", [])
evaluate_only("q05_zeroed_step0", crit)
for s in range(N_SEEDS):
    run(f"q05_kd_zeroed_s{s}", crit, S300, s, mode="kd", evals=EV300, ds_at=(S300,) if s == 0 else ())
for s in range(N_SEEDS):
    run(f"q05_lm_zeroed_s{s}", crit, S300, s, evals=EV300, ds_at=(S300,) if s == 0 else ())
run("q05_lm_none_s0", [], S300, 0, evals=EV300, ds_at=(S300,))
run("q05_kd_none_s0", [], S300, 0, mode="kd", evals=EV300)

# ---------------- B. OLMo-1B: does the same thing happen in another family? ----------------
section("B. OLMo-1B")
BIG_OPT, MICRO = True, 2
load(OLMO)
rec = scan()
# the layer and channel with the largest MLP write, as in Yu et al. (2024)
Lb = max(rec, key=lambda L: np.median([a for a, _, _ in rec[L]]))
chb = int(np.bincount([c for _, _, c in rec[Lb]]).argmax())
nm, tops, total = top_contrib(Lb, chb, k=5)
print(f"biggest write: layer {Lb}, channel {chb}, mean write {total:.1f}; top entries (col, contribution):", tops, flush=True)
YU = [(f"model.layers.1.mlp.down_proj.weight", 1764, 1710), (f"model.layers.1.mlp.down_proj.weight", 1764, 8041)]
yu_ok = Lb == 1 and chb == 1764 and {1710, 8041} <= {j for j, _ in tops}
crit_o = YU if yu_ok else [(nm, chb, j) for j, _ in tops[:2]]
print("Yu et al. coordinates confirmed:" , yu_ok, "-> zeroing", crit_o,
      [float(BASE[n][r, c]) for n, r, c in crit_o], flush=True)
CH, CH_LAYER, WATCH = chb, Lb, crit_o
for (n_, r_, c_) in crit_o:                      # each weight alone, no training
    evaluate_only(f"olmo_single_{c_}_step0", [(n_, r_, c_)], ds=False)
evaluate_only("olmo_untouched", [])
evaluate_only("olmo_zeroed_step0", crit_o)
for s in range(N_SEEDS):
    run(f"olmo_lm_zeroed_s{s}", crit_o, S300, s, evals=EV300, ds_at=(S300,) if s == 0 else ())
for s in range(N_SEEDS):
    run(f"olmo_lm_none_s{s}", [], S300, s, evals=EV300, ds_at=(S300,) if s == 0 else ())

# ---------------- C. Qwen2.5-0.5B, longer training ----------------
section("C. Qwen2.5-0.5B, 2000 steps")
BIG_OPT, MICRO = False, 4
load(Q05)
CH, CH_LAYER, WATCH = crit[0][1], 3, crit
for lr in (1e-5, 3e-5):
    run(f"q05_long_zeroed_lr{lr:g}", crit, S_LONG, 0, lr=lr, evals=EV_LONG, ds_at=(S_LONG,))
run("q05_long_none_lr3e-05", [], S_LONG, 0, lr=3e-5, evals=EV_LONG, ds_at=(S_LONG,))

# ---------------- D. Qwen2.5-1.5B: same channel, many weights, retrain ----------------
section("D. Qwen2.5-1.5B")
BIG_OPT, MICRO = True, 2
load(Q15)
crit_15 = []
for L in (1, 2):
    nm, tops, total = top_contrib(L, 408, k=5)
    print(f"layer {L} writes {total:.0f} into channel 408; top 5:", tops, flush=True)
    crit_15 += [(nm, 408, j) for j, _ in tops]
CH, CH_LAYER, WATCH = 408, 2, crit_15
evaluate_only("q15_untouched", [], ds=False)
evaluate_only("q15_zeroed_step0", crit_15, ds=False)
for s in range(N_SEEDS):
    run(f"q15_lm_zeroed_s{s}", crit_15, S300, s, evals=EV300)
for s in range(N_SEEDS):
    run(f"q15_lm_none_s{s}", [], S300, s, evals=EV300)

section("ALL DONE")
print("results:", WS_PATH, "| runs:", list(ws), flush=True)

