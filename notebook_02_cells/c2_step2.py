# ===== Step 2: no-training sweep of four shrink shapes on two domains, with bootstrap intervals =====
def zero_shot_sweep(tag, path, gs=(0.999, 0.99, 0.95, 0.9)):
    reset()
    base = {"wikitext": passage_losses(E_B), "code": passage_losses(E_C)}
    out = {"model": tag, "baseline": {k: mean_loss(v) for k, v in base.items()}, "rows": []}
    print(tag, "baseline", out["baseline"])
    for kind in ("prop", "sub", "cap", "cap_spare"):
        for g in gs:
            reset()
            spared = shape_shrink(kind, g)
            removed = 100 * (1 - mat_norm() / MN0)
            row = {"shape": kind, "g": g, "norm_removed_pct": removed, "spared_weights": spared}
            for dom, E in (("wikitext", E_B), ("code", E_C)):
                pl = passage_losses(E)
                d, lo, hi = boot_ci(pl, base[dom])
                row[dom] = {"loss": mean_loss(pl), "delta": d, "lo": lo, "hi": hi}
            out["rows"].append(row)
            json.dump(out, open(path, "w"), indent=1)
            print(f"{kind:9s} g={g}  removed {removed:.3f}%  spared {spared:6d}  "
                  f"wikitext {row['wikitext']['delta']:+.4f} [{row['wikitext']['lo']:.4f}, {row['wikitext']['hi']:.4f}]  "
                  f"code {row['code']['delta']:+.4f} [{row['code']['lo']:.4f}, {row['code']['hi']:.4f}]")
    reset()
    return out

try:
    zs25 = zero_shot_sweep("Qwen2.5-0.5B", f"{OUT}/shrink_shapes_ci_qwen25_0.5B.json")
    print("step 2 finished")
except Exception:
    traceback.print_exc()
