# ===== Recovery: rebuild every result file from this notebook's printed output, then redraw the figures =====
# The GPU machine was reclaimed, so its files are gone. The numbers are all still printed above.
# This cell needs no GPU. It reads the printed output, rebuilds the JSON files, and saves figures at 300 DPI.
import json, os, re, ast, shutil, traceback
import numpy as np
import matplotlib.pyplot as plt

OUT = "/content/shrink_vs_decay"
os.makedirs(OUT, exist_ok=True)

def notebook_text():
    from google.colab import _message
    nb = _message.blocking_request("get_ipynb", timeout_sec=120)["ipynb"]
    lines = []
    for cell in nb["cells"]:
        for o in cell.get("outputs", []):
            if o.get("output_type") == "stream":
                t = o.get("text", "")
                lines += ("".join(t) if isinstance(t, list) else t).split("\n")
    return lines

LINES = globals().get("_TEST_LINES") or notebook_text()
print("lines of printed output found:", len(LINES))

# ---- training logs (LOG lines) ----
po_logs, qk_logs, step0 = {}, {}, {}
for ln in LINES:
    m = re.match(r"^LOG (\S+) (\[.*\])\s*$", ln)
    if m:
        key, data = m.group(1), json.loads(m.group(2))
        if data and isinstance(data[0], list):      # the 42-run cell printed lists
            data = [dict(zip(("step", "probe", "general", "code", "biomed", "mnorm"), e)) for e in data]
        (qk_logs if "/" in key else po_logs)[key] = data
    m = re.match(r"^(\S+/\S+) \| loss change at step 0: ([+-][\d.]+)", ln)
    if m:
        step0[m.group(1)] = float(m.group(2))
qk_logs = {k: {"step0_change": step0.get(k), "log": v} for k, v in qk_logs.items()}

# ---- no-training sweeps, layer scan, hooks, single-weight zeroing ----
row_re = re.compile(r"^(prop|sub|cap|cap_spare)\s+g=([\d.]+)\s+removed ([\d.]+)%\s+spared\s+(\d+)\s+"
                    r"wikitext ([+-][\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]\s+code ([+-][\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]")
sweeps, cur = {}, None
scan, all_dp, hooks, hk_cur, zero1 = [], None, {}, None, {}
for ln in LINES:
    m = re.match(r"^(Qwen\S+) baseline (\{.*\})", ln)
    if m:
        cur = m.group(1)
        sweeps[cur] = {"model": cur, "baseline": ast.literal_eval(m.group(2)), "rows": []}
    m = row_re.match(ln)
    if m and cur:
        k, g, rem, sp, d1, l1, h1, d2, l2, h2 = m.groups()
        sweeps[cur]["rows"].append({"shape": k, "g": float(g), "norm_removed_pct": float(rem), "spared_weights": int(sp),
                                    "wikitext": {"delta": float(d1), "lo": float(l1), "hi": float(h1)},
                                    "code": {"delta": float(d2), "lo": float(l2), "hi": float(h2)}})
    m = re.match(r"^cap layer\s+(\d+) down_proj: ([+-][\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]", ln)
    if m:
        scan.append({"layer": int(m.group(1)), "delta": float(m.group(2)), "lo": float(m.group(3)), "hi": float(m.group(4))})
    m = re.match(r"^cap all down_proj together: ([+-][\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]", ln)
    if m:
        all_dp = {"delta": float(m.group(1)), "lo": float(m.group(2)), "hi": float(m.group(3))}
    m = re.match(r"^(baseline|cap_L2|cap_L3|cap_L2_L3) \| wikitext loss ([\d.]+)", ln)
    if m:
        hk_cur = m.group(1)
        hooks[hk_cur] = {"wikitext_loss": float(m.group(2)), "acts": {}}
    m = re.match(r"^\s+(resid_after_\S+|mlp_write_\S+)\s+mean\s+(-?[\d.]+)\s+mean\|x\|\s+(-?[\d.]+)\s+max\|x\|\s+(-?[\d.]+)\s+first token\s+(-?[\d.]+)", ln)
    if m and hk_cur:
        hooks[hk_cur]["acts"][m.group(1)] = {"mean": float(m.group(2)), "mean_abs": float(m.group(3)),
                                             "max_abs": float(m.group(4)), "first_token_mean": float(m.group(5))}
    m = re.match(r"^(zero L2 weight|zero L3 weight|zero both): wikitext ([+-][\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]", ln)
    if m:
        zero1[m.group(1)] = {"delta": float(m.group(2)), "lo": float(m.group(3)), "hi": float(m.group(4))}

q25 = next((v for k, v in sweeps.items() if k.startswith("Qwen2.5")), None)
q3 = next((v for k, v in sweeps.items() if k.startswith("Qwen3")), None)
files = {"probe_only_qwen25_0.5B.json": po_logs, "qk_controls.json": qk_logs,
         "shrink_shapes_ci_qwen25_0.5B.json": q25,
         "shrink_shapes_second_model.json": {"sweep": q3, "layer_scan": scan, "all_down_proj": all_dp},
         "layer2_3_hooks.json": hooks, "single_weight_zeroing.json": zero1}
for fname, obj in files.items():
    json.dump(obj, open(os.path.join(OUT, fname), "w"), indent=1)
print("rebuilt:", {"probe-only runs": len(po_logs), "query/key runs": len(qk_logs),
                   "Qwen2.5 sweep rows": len(q25["rows"]) if q25 else 0, "Qwen3 sweep rows": len(q3["rows"]) if q3 else 0,
                   "layer-scan rows": len(scan), "hook conditions": len(hooks), "zeroing rows": len(zero1)})

# ================= figures =================
plt.rcParams.update({"font.size": 16, "axes.titlesize": 17, "legend.fontsize": 13, "lines.linewidth": 2.5})
NAMES = {"prop": "proportional", "sub": "subtractive", "cap": "cap largest", "cap_spare": "cap, top 0.01% spared"}
COL = {"prop": "tab:blue", "sub": "tab:orange", "cap": "tab:red", "cap_spare": "tab:green"}
summary = {"single_weight_zeroing": zero1, "second_model_layer_scan": scan, "second_model_all_down_proj": all_dp}

def po_curve(cond, field):
    seeds = sorted({k.rsplit("_s", 1)[1] for k in po_logs if k.rsplit("_s", 1)[0] == cond})
    runs = [po_logs[f"{cond}_s{s}"] for s in seeds if len(po_logs[f"{cond}_s{s}"]) > 1 and field in po_logs[f"{cond}_s{s}"][0]]
    if not runs:
        return None, None, None
    arr = np.array([[e[field] for e in r] for r in runs])
    return [e["step"] for e in runs[0]], arr.mean(0), arr.std(0)

def qk_diff(tag, cond):
    seeds = sorted({k.rsplit("_s", 1)[1] for k in qk_logs if k.startswith(f"{tag}/{cond}_s")})
    seeds = [s for s in seeds if f"{tag}/none_s{s}" in qk_logs]
    if not seeds:
        return None, None, None
    arr = np.array([[a["probe"] - b["probe"] for a, b in zip(qk_logs[f"{tag}/{cond}_s{s}"]["log"],
                                                             qk_logs[f"{tag}/none_s{s}"]["log"])] for s in seeds])
    return [e["step"] for e in qk_logs[f"{tag}/{cond}_s{seeds[0]}"]["log"]], arr.mean(0), arr.std(0)

try:   # Figure 1: shrink shapes, no training
    panels = [(t, d) for t, d in (("Qwen2.5-0.5B", q25), ("Qwen3-1.7B", q3)) if d and d["rows"]]
    fig, axes = plt.subplots(1, len(panels), figsize=(8.5 * len(panels), 6.5), sharey=True)
    for ax, (title, data) in zip(np.atleast_1d(axes), panels):
        summary[f"fig1_{title}"] = data["rows"]
        for kind in ("prop", "sub", "cap", "cap_spare"):
            rows = sorted([r for r in data["rows"] if r["shape"] == kind], key=lambda r: r["norm_removed_pct"])
            y = np.array([r["wikitext"]["delta"] for r in rows])
            lo = np.array([r["wikitext"]["lo"] for r in rows]); hi = np.array([r["wikitext"]["hi"] for r in rows])
            ax.errorbar([r["norm_removed_pct"] for r in rows], y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)],
                        marker="o", capsize=4, label=NAMES[kind], color=COL[kind])
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_xlabel("weight norm removed (%)"); ax.set_title(title); ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("loss increase on Wikipedia text\n(no training, 95% interval)")
    np.atleast_1d(axes)[0].legend(loc="upper left")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig1_shape_and_sparing.png", dpi=300); plt.show()
except Exception:
    traceback.print_exc()

try:   # Figure 2: mechanism
    fig, axes = plt.subplots(1, 3, figsize=(24, 6.5))
    conds = [("baseline", "nothing\ncapped"), ("cap_L2", "layer 2\ncapped"), ("cap_L3", "layer 3\ncapped"), ("cap_L2_L3", "both\ncapped")]
    if all(c in hooks for c, _ in conds):
        w2 = [hooks[c]["acts"]["mlp_write_L2_dim62"]["first_token_mean"] for c, _ in conds]
        w3 = [hooks[c]["acts"]["mlp_write_L3_dim62"]["first_token_mean"] for c, _ in conds]
        loss = [hooks[c]["wikitext_loss"] for c, _ in conds]
        xs = np.arange(4)
        axes[0].bar(xs, w2, color="tab:purple", label="written by layer 2")
        axes[0].bar(xs, w3, bottom=w2, color="tab:olive", label="written by layer 3")
        for i, l in enumerate(loss):
            axes[0].text(i, w2[i] + w3[i], f"loss {l:.2f}", ha="center", va="bottom")
        axes[0].set_xticks(xs); axes[0].set_xticklabels([n for _, n in conds])
        axes[0].set_ylabel("signal in channel 62 (first token)"); axes[0].legend(loc="upper right")
        axes[0].set_title("Layer 3 writes more when layer 2 is damaged")
        axes[0].set_ylim(0, max(a + b for a, b in zip(w2, w3)) * 1.3)
        summary["fig2_hooks"] = {c: {"loss": l, "L2_write": a, "L3_write": b} for (c, _), l, a, b in zip(conds, loss, w2, w3)}
    for ax, tag, title in ((axes[1], "q25_qkonly", "Qwen2.5-0.5B\nqueries and keys not normalized"),
                           (axes[2], "q3_qkonly", "Qwen3-1.7B\nqueries and keys normalized")):
        for cond, lab, col in (("prop_0.8", "shrink queries and keys by 0.8", "tab:blue"),
                               ("lrboost_0.8", "learning-rate boost, no shrink", "tab:orange")):
            st, m_, s_ = qk_diff(tag, cond)
            if st is None:
                continue
            ax.plot(st, m_, marker="o", label=lab, color=col); ax.fill_between(st, m_ - s_, m_ + s_, alpha=0.2, color=col)
            summary[f"fig2_{tag}_{cond}"] = {"steps": st, "mean_diff": m_.tolist(), "sd": s_.tolist()}
        ax.axhline(0, color="black", linewidth=1); ax.set_xlabel("training step"); ax.set_title(title); ax.grid(alpha=0.3)
    axes[2].sharey(axes[1])                      # same vertical scale so the two models can be compared
    axes[1].set_ylabel("Wikipedia loss minus no-shrink run"); axes[1].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/fig2_mechanism.png", dpi=300); plt.show()
except Exception:
    traceback.print_exc()

try:   # Figure 3: recovery under training (top: whole run, bottom: zoom on the end)
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    show_conds = [("none", "no shrink", "black"), ("prop_0.8", "proportional 0.8", "tab:blue"),
                  ("continuous_0.8", "continuous 0.8", "tab:cyan"), ("sub_0.8", "subtractive 0.8", "tab:orange"),
                  ("cap_0.999", "cap largest (0.1% of norm)", "tab:red"), ("cap_spare_0.999", "cap, top 0.01% spared", "tab:green")]
    for j, (field, title) in enumerate((("probe", "Wikipedia (being trained on)"), ("general", "General text (not trained on)"))):
        for cond, lab, col in show_conds:
            st, m_, s_ = po_curve(cond, field)
            if st is None:
                continue
            st = np.array(st)
            axes[0, j].plot(st, m_, marker="o", markersize=4, label=lab, color=col)
            axes[0, j].fill_between(st, m_ - s_, m_ + s_, alpha=0.2, color=col)
            if cond != "sub_0.8":
                k = st >= 100
                axes[1, j].plot(st[k], m_[k], marker="o", markersize=5, label=lab, color=col)
                axes[1, j].fill_between(st[k], (m_ - s_)[k], (m_ + s_)[k], alpha=0.2, color=col)
            summary[f"fig3_{field}_{cond}"] = {"steps": st.tolist(), "mean": m_.tolist(), "sd": s_.tolist()}
        axes[0, j].set_yscale("log"); axes[0, j].set_title(title); axes[0, j].grid(alpha=0.3, which="both")
        axes[1, j].set_title("zoom: steps 100 to 300 (subtractive left out)"); axes[1, j].grid(alpha=0.3)
        for i in (0, 1):
            axes[i, j].set_xlabel("training step"); axes[i, j].set_ylabel("loss")
    axes[0, 0].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/fig3_recovery.png", dpi=300); plt.show()
except Exception:
    traceback.print_exc()

try:   # Figure 4: healing after the critical weight is zeroed
    fig, axes = plt.subplots(1, 4, figsize=(28, 6.5))
    for cond, lab, col in (("none_track", "nothing zeroed", "black"), ("zeroL2", "layer-2 weight zeroed", "tab:red"),
                           ("zeroL2L3", "both weights zeroed", "tab:purple")):
        for ax, field in ((axes[0], "probe"), (axes[1], "code"), (axes[2], "w_L2"), (axes[3], "resid_after_L3_dim62_first")):
            st, m_, s_ = po_curve(cond, field)
            if st is None:
                continue
            ax.plot(st, m_, marker="o", label=lab, color=col); ax.fill_between(st, m_ - s_, m_ + s_, alpha=0.2, color=col)
            summary[f"fig4_{field}_{cond}"] = {"steps": st, "mean": m_.tolist(), "sd": s_.tolist()}
    axes[0].set_title("Loss on Wikipedia (trained on)"); axes[0].set_yscale("log")
    axes[1].set_title("Loss on code (not trained on)"); axes[1].set_yscale("log")
    axes[2].set_title("Value of the layer-2 weight"); axes[3].set_title("Signal in channel 62 after layer 3")
    for ax in axes:
        ax.set_xlabel("training step"); ax.grid(alpha=0.3, which="both")
    axes[0].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/fig4_healing.png", dpi=300); plt.show()
except Exception:
    traceback.print_exc()

json.dump(summary, open(f"{OUT}/poster_summary.json", "w"), indent=1)
print("files now in", OUT, ":", sorted(os.listdir(OUT)))
