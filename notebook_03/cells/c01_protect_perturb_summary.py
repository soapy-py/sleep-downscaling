# Fill in seed 0 on the L4 (same hardware for every run) and the undamaged baseline, then print a summary.
MORE = [("protect_top_s0", "top", 0, True), ("protect_rand_s0", "random", 0, True)]
MORE += [(f"none_s{s}", None, s, False) for s in (0, 1, 2)]
for key, prot, s, dp in MORE:
    try:
        run_pp(key, prot, s, dp)
    except Exception:
        traceback.print_exc(); gc.collect(); torch.cuda.empty_cache()

import numpy as np
print("\nSUMMARY (mean over seeds, then sd); columns: wiki web code biomed ch")
for run in ["none", "perturb_all", "protect_top", "protect_rand"]:
    ks = sorted(k for k in pp if k.rsplit("_s", 1)[0] == run)
    for when, idx in (("start", 0), ("end", -1)):
        rows = np.array([[pp[k]["log"][idx][d] for d in ("probe", "general", "code", "biomed", "ch")] for k in ks])
        print(f"{run:13s} {when:5s} n{len(ks)} " + " ".join(f"{m:.4f}" for m in rows.mean(0)) + "  sd " + " ".join(f"{v:.4f}" for v in rows.std(0)))
for k in sorted(pp):
    print(k, " ".join(f"{pp[k]['log'][-1][d]:.4f}" for d in ("probe", "general", "code", "biomed")), f"ch {pp[k]['log'][-1]['ch']:.0f}")
print("json at", OUT + "/protect_perturb.json")
