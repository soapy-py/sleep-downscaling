# ===== FINAL EXPERIMENTS (11 Dec evening). Needs parts 1 and 2 above. Added by Claude. =====
# E1. Qwen2.5-1.5B on ARC-Easy / LAMBADA / repetition: untouched, ten weights zeroed, and after 300 steps.
# E2. Qwen2.5-0.5B, both weights zeroed, trained 300 steps on a 50/50 mix of Wikipedia and Python code.
# (Distillation from the undamaged model, 3 seeds, bf16 teacher, already ran in part A: q05_kd_*.)

section("E1. Qwen2.5-1.5B downstream")
BIG_OPT, MICRO = True, 2
if globals().get("NAME") != Q15: load(Q15)
if "crit_15" not in globals():
    crit_15 = []
    for L in (1, 2):
        nm, tops, total = top_contrib(L, 408, k=5); crit_15 += [(nm, 408, j) for j, _ in tops]
CH, CH_LAYER, WATCH = 408, 2, crit_15
evaluate_only("q15_untouched_ds", [], ds=True)
evaluate_only("q15_zeroed_step0_ds", crit_15, ds=True)
run("q15_lm_zeroed_s0_ds", crit_15, S300, 0, evals=(0, S300), ds_at=(S300,))
run("q15_lm_none_s0_ds", [], S300, 0, evals=(0, S300), ds_at=(S300,))

section("E2. Qwen2.5-0.5B, mixed Wikipedia + code")
BIG_OPT, MICRO = False, 4
load(Q05)
CH, CH_LAYER, WATCH = crit[0][1], 3, crit
from datasets import load_dataset
code_train = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")["output"][:15000]  # eval uses 16000+
ids = []
for enc in tok(code_train)["input_ids"]:
    ids.extend(enc + [tok.eos_token_id])
n = len(ids) // SEQ
C_CODE = torch.tensor(ids[: n * SEQ]).view(n, SEQ)
C_WIKI = C_B
k = min(len(C_WIKI), len(C_CODE))
C_B = torch.cat([C_WIKI[:k], C_CODE[:k]])         # equal numbers of Wikipedia and code chunks, shuffled by train()
print(f"mixed training set: {k} Wikipedia + {k} code chunks", flush=True)
for s in range(N_SEEDS):
    run(f"q05_mix_zeroed_s{s}", crit, S300, s, evals=EV300, ds_at=(S300,) if s == 0 else ())
for s in range(N_SEEDS):
    run(f"q05_mix_none_s{s}", [], S300, s, evals=EV300, ds_at=(S300,) if s == 0 else ())
C_B = C_WIKI

section("FINAL DONE")
print("results:", WS_PATH, "| runs:", list(ws), flush=True)
