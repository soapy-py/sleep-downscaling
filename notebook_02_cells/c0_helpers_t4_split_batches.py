# ===== Overnight steps, part 0: shared helpers (definitions only, runs in seconds) =====
# Needs the big pipeline cell and the probe-only cell above to have been run.
import numpy as np, gc, traceback, shutil

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_STEPS = globals().get("N_STEPS", 300)
EVAL_STEPS = globals().get("EVAL_STEPS", {0, 25, 100, 200, 300})
BASE = pretrained                      # the weights every run starts from (swapped when the model changes)
EVALSETS = {"probe": E_B, "general": E_G, "code": E_C, "biomed": E_A}

def reset():
    load_state(BASE)

@torch.no_grad()
def passage_losses(passages):
    """One row per passage: (sum of token losses, number of tokens)."""
    model.eval()
    rows = []
    for t in passages:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
        n = ids.shape[1] - 1
        rows.append((model(ids, labels=ids).loss.item() * n, n))
    return np.array(rows, dtype=np.float64)

def mean_loss(pl):
    return float(pl[:, 0].sum() / pl[:, 1].sum())

def boot_ci(pl_new, pl_base, B=1000, seed=0):
    """Loss change vs. the untouched model, with a 95% bootstrap interval over passages.
    Paired: the same passages are compared before and after."""
    d, n = pl_new[:, 0] - pl_base[:, 0], pl_base[:, 1]
    idx = np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))
    boots = d[idx].sum(1) / n[idx].sum(1)
    return float(d.sum() / n.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

@torch.no_grad()
def shape_shrink(kind, g, only=None):
    """Bring each weight matrix to g times its norm. `only` restricts to matrices whose name contains it.
    Returns how many weights were spared (cap_spare only)."""
    spared = 0
    for n, p in model.named_parameters():
        if not is_matrix(n, p) or (only is not None and only not in n):
            continue
        if kind == "prop":            # every weight times g
            p.mul_(g)
        elif kind == "sub":           # every weight loses the same absolute amount
            p.copy_(solve(p, soft, g * p.norm(), p.abs().max().item()))
        elif kind == "cap":           # cap the largest weights
            m = p.abs().max().item()
            p.copy_(solve(p, lambda x, t: torch.clamp(x, -(m - t), m - t), g * p.norm(), m))
        elif kind == "cap_spare":     # cap, but leave the top 0.01% largest weights untouched
            k_spare = max(1, int(p.numel() * 1e-4))
            thresh = torch.topk(p.abs().flatten(), k_spare).values[-1]
            mask = p.abs() >= thresh
            m = p.abs()[~mask].max().item()
            p.copy_(solve(p, lambda x, t: torch.where(mask, x, torch.clamp(x, -(m - t), m - t)),
                          g * p.norm(), m))
            spared += int(mask.sum().item())
        else:
            raise ValueError(kind)
    return spared

@torch.no_grad()
def scale_named(keys, s):
    """Multiply every parameter (weights and biases) whose name contains one of the keys by s."""
    for n, p in model.named_parameters():
        if any(k in n for k in keys):
            p.mul_(s)

def train_x(chunks, steps, seed, groups=None, trainable=None, evals=("probe", "general", "code", "biomed"),
            track=None, batch=None):
    """Train on `chunks` and log losses at EVAL_STEPS.
    groups:    list of (name keys, learning-rate multiplier); first match wins, everything else gets 1.
    trainable: None trains everything; otherwise only parameters whose name contains one of these keys.
    track:     optional function returning extra numbers to log at each evaluation."""
    batch = batch or BATCH
    assert steps * batch <= len(chunks), "not enough data"
    buckets = {}
    for n, p in model.named_parameters():
        if trainable is not None and not any(k in n for k in trainable):
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        mult = 1.0
        for keys, m_ in (groups or []):
            if any(k in n for k in keys):
                mult = m_
                break
        buckets.setdefault(mult, []).append(p)
    opt = torch.optim.AdamW([{"params": ps, "lr": LR * mult} for mult, ps in buckets.items()], weight_decay=0.0)
    order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(seed))
    log = []
    try:
        for step in range(steps + 1):
            if step in EVAL_STEPS:
                e = {"step": step, "mnorm": mat_norm() / MN0}
                for name in evals:
                    e[name] = mean_loss(passage_losses(EVALSETS[name]))
                if track is not None:
                    e.update(track())
                log.append(e)
            if step == steps:
                break
            xb = chunks[order[step * batch:(step + 1) * batch]]
            model.train()
            opt.zero_grad(set_to_none=True)
            MB = globals().get("MICRO", batch)      # same gradient as one full batch, in smaller pieces to fit a T4
            for i in range(0, batch, MB):
                x = xb[i:i + MB].to(DEV)
                with torch.autocast(DEV, dtype=torch.bfloat16):
                    loss = model(x, labels=x).loss * (x.shape[0] / batch)
                loss.backward()
            opt.step()
    finally:
        for p in model.parameters():
            p.requires_grad_(True)
    return log

def show(key, p, evals):
    a, b = p[0], p[-1]
    print(key, "| norm", round(a["mnorm"], 4), "->", round(b["mnorm"], 4),
          *[f"| {n} {a[n]:.4f} -> {b[n]:.4f}" for n in evals])
    print("LOG", key, json.dumps([{k: (round(v, 5) if isinstance(v, float) else v) for k, v in e.items()} for e in p]))

print("helpers ready on", DEV)
