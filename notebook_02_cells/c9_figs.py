# ===== Step 6: poster figures (300 DPI) and a summary file, built from the saved results =====
import numpy as np, matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "legend.fontsize": 12, "lines.linewidth": 2.5})

def _load(fname):
    p = os.path.join(OUT, fname)
    return json.load(open(p)) if os.path.exists(p) else None

PO = _load("probe_only_qwen25_0.5B.json") or {}
ZS = _load("shrink_shapes_ci_qwen25_0.5B.json")
Z2 = _load("shrink_shapes_second_model.json")
HK = _load("layer2_3_hooks.json")
QKL = _load("qk_controls.json") or {}
NAMES = {"prop": "proportional", "sub": "subtractive", "cap": "cap largest", "cap_spare": "cap, top 0.01% spared"}
COL = {"prop": "tab:blue", "sub": "tab:orange", "cap": "tab:red", "cap_spare": "tab:green"}
summary = {}

# ---------- Figure 1: shrink shapes with no training ----------
try:
    panels = [("Qwen2.5-0.5B", ZS)] + ([("Qwen3-1.7B", Z2["sweep"])] if Z2 else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(8 * len(panels), 6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, data) in zip(axes, panels):
        summary[f"fig1_{title}"] = data["rows"]
        for kind in ("prop", "sub", "cap", "cap_spare"):
            rows = sorted([r for r in data["rows"] if r["shape"] == kind], key=lambda r: r["norm_removed_pct"])
            x = [r["norm_removed_pct"] for r in rows]
            y = np.array([r["wikitext"]["delta"] for r in rows])
            lo = np.array([r["wikitext"]["lo"] for r in rows]); hi = np.array([r["wikitext"]["hi"] for r in rows])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], marker="o", capsize=4, label=NAMES[kind], color=COL[kind])
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_xlabel("weight norm removed (%)"); ax.set_title(title); ax.grid(alpha=0.3)
    axes[0].set_ylabel("loss increase on Wikipedia text\n(no training, 95% interval)")
    axes[0].legend(loc="upper left")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig1_shape_and_sparing.png", dpi=300); plt.show()
except Exception:
    traceback.print_exc()

# ---------- Figure 2: mechanism ----------
def qk_diff(tag, cond):
    """Loss minus the no-shrink run with the same seed, averaged over seeds."""
    seeds = sorted({k.rsplit("_s", 1)[1] for k in QKL if k.startswith(f"{tag}/{cond}_s")})
    if not seeds:
        return None, None, None
    arr = np.array([[a["probe"] - b["probe"] for a, b in zip(QKL[f"{tag}/{cond}_s{s}"]["log"],
                                                             QKL[f"{tag}/none_s{s}"]["log"])] for s in seeds])
    steps = [e["step"] for e in QKL[f"{tag}/{cond}_s{seeds[0]}"]["log"]]
    return steps, arr.mean(0), arr.std(0)

try:
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    if HK:
        conds = [("baseline", "nothing\ncapped"), ("cap_L2", "layer 2\ncapped"), ("cap_L3", "layer 3\ncapped"), ("cap_L2_L3", "both\ncapped")]
        d = DIMS[1] if "DIMS" in globals() else 62
        w2 = [HK[c]["acts"][f"mlp_write_L2_dim{d}"]["first_token_mean"] for c, _ in conds]
        w3 = [HK[c]["acts"][f"mlp_write_L3_dim{d}"]["first_token_mean"] for c, _ in conds]
        loss = [HK[c]["wikitext_loss"] for c, _ in conds]
        xs = np.arange(len(conds))
        axes[0].bar(xs, w2, color="tab:purple", label="written by layer 2")
        axes[0].bar(xs, w3, bottom=w2, color="tab:olive", label="written by layer 3")
        for i, l in enumerate(loss):
            axes[0].text(i, w2[i] + w3[i], f"loss {l:.2f}", ha="center", va="bottom")
        axes[0].set_xticks(xs); axes[0].set_xticklabels([n for _, n in conds])
        axes[0].set_ylabel(f"signal in channel {d} (first token)"); axes[0].legend()
        axes[0].set_title("Layer 3 writes more when layer 2 is damaged")
        axes[0].set_ylim(0, max(a + b for a, b in zip(w2, w3)) * 1.15)
        summary["fig2_hooks"] = {c: {"loss": l, "L2_write": a, "L3_write": b} for (c, _), l, a, b in zip(conds, loss, w2, w3)}
    for ax, tag, title in ((axes[1], "q25_qkonly", "Qwen2.5-0.5B: queries and keys not normalized"),
                           (axes[2], "q3_qkonly", "Qwen3-1.7B: queries and keys normalized")):
        for cond, lab, col in (("prop_0.8", "shrink queries and keys by 0.8", "tab:blue"),
                               ("lrboost_0.8", "learning-rate boost, no shrink", "tab:orange")):
            st, m, s = qk_diff(tag, cond)
            if st is None:
                continue
            ax.plot(st, m, marker="o", label=lab, color=col); ax.fill_between(st, m - s, m + s, alpha=0.2, color=col)
            summary[f"fig2_{tag}_{cond}"] = {"steps": st, "mean_diff": m.tolist(), "sd": s.tolist()}
        ax.axhline(0, color="black", linewidth=1); ax.set_xlabel("training step"); ax.set_title(title); ax.grid(alpha=0.3)
        ax.set_ylabel("Wikipedia loss minus no-shrink run")
    axes[1].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/fig2_mechanism.png", dpi=300); plt.show()
except Exception:
    traceback.print_exc()

# ---------- Figure 3: recovery under training ----------
def po_curve(cond, field):
    seeds = sorted({k.rsplit("_s", 1)[1] for k in PO if k.rsplit("_s", 1)[0] == cond})
    runs = [PO[f"{cond}_s{s}"] for s in seeds if len(PO[f"{cond}_s{s}"]) > 1]
    if not runs:
        return None, None, None
    steps = [e["step"] for e in runs[0]]
    arr = np.array([[e[field] for e in r] for r in runs])
    return steps, arr.mean(0), arr.std(0)

try:
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    show_conds = [("none", "no shrink", "black"), ("prop_0.8", "proportional 0.8", "tab:blue"),
                  ("continuous_0.8", "continuous 0.8", "tab:cyan"), ("sub_0.8", "subtractive 0.8", "tab:orange"),
                  ("cap_0.999", "cap largest (0.1% of norm)", "tab:red"),
                  ("cap_spare_0.999", "cap, top 0.01% spared", "tab:green")]
    for ax, field, title in ((axes[0], "probe", "Wikipedia (being trained on)"), (axes[1], "general", "General text (not trained on)")):
        for cond, lab, col in show_conds:
            st, m, s = po_curve(cond, field)
            if st is None:
                continue
            ax.plot(st, m, marker="o", markersize=4, label=lab, color=col); ax.fill_between(st, m - s, m + s, alpha=0.2, color=col)
            summary[f"fig3_{field}_{cond}"] = {"steps": st, "mean": m.tolist(), "sd": s.tolist()}
        ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.set_title(title); ax.grid(alpha=0.3, which="both")
    axes[0].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/fig3_recovery.png", dpi=300); plt.show()
except Exception:
    traceback.print_exc()

# ---------- Figure 4: healing after the single critical weight is zeroed ----------
try:
    if any(k.startswith("zeroL2_s") for k in PO):
        fig, axes = plt.subplots(1, 3, figsize=(22, 6))
        d = DIMS[1] if "DIMS" in globals() else 62
        for cond, lab, col in (("none_track", "nothing zeroed", "black"), ("zeroL2", "layer-2 weight zeroed", "tab:red"),
                               ("zeroL2L3", "both weights zeroed", "tab:purple")):
            for ax, field in ((axes[0], "probe"), (axes[1], "w_L2"), (axes[2], f"resid_after_L3_dim{d}_first")):
                st, m, s = po_curve(cond, field)
                if st is None:
                    continue
                ax.plot(st, m, marker="o", label=lab, color=col); ax.fill_between(st, m - s, m + s, alpha=0.2, color=col)
                summary[f"fig4_{field}_{cond}"] = {"steps": st, "mean": m.tolist(), "sd": s.tolist()}
        axes[0].set_title("Loss on Wikipedia"); axes[0].set_yscale("log")
        axes[1].set_title("Value of the layer-2 weight"); axes[2].set_title(f"Signal in channel {d} after layer 3 (first token)")
        for ax in axes:
            ax.set_xlabel("training step"); ax.grid(alpha=0.3)
        axes[0].legend()
        plt.tight_layout(); plt.savefig(f"{OUT}/fig4_healing.png", dpi=300); plt.show()
except Exception:
    traceback.print_exc()

json.dump(summary, open(f"{OUT}/poster_summary.json", "w"), indent=1)
print("saved:", sorted(f for f in os.listdir(OUT) if f.endswith(".png")), "and poster_summary.json")
