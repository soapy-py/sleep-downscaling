# ===== PROTECT-AND-PERTURB TESTS (11 Dec). Self-contained: setup + helpers + tests. Added by Claude. =====
import gc, torch
try:
    del model
except NameError:
    pass
gc.collect(); torch.cuda.empty_cache()
import torch, json, os, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

OUT = "/content/shrink_vs_decay"
os.makedirs(OUT, exist_ok=True)

name = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to("cuda")

KEYS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
def is_block(n):
    return any(k in n for k in KEYS)

@torch.no_grad()
def get_state():
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()}

@torch.no_grad()
def load_state(state):
    for n, p in model.named_parameters():
        p.copy_(state[n])

pretrained = get_state()

SEQ = 256
def make_chunks(docs):
    ids = []
    for enc in tok(docs)["input_ids"]:
        ids.extend(enc + [tok.eos_token_id])
    n = len(ids) // SEQ
    return torch.tensor(ids[: n * SEQ]).view(n, SEQ)

def held_out(docs):
    out = [d for d in docs if len(d) > 500][:50]
    assert len(out) == 50, len(out)
    return out

fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
docs_G = [r["text"][:4000] for _, r in zip(range(4000), fw)]
E_G = held_out(docs_G[3500:])

pm = load_dataset("qiaojin/PubMedQA", "pqa_unlabeled", split="train")
def abstract(c):
    return " ".join(c["contexts"]) if isinstance(c, dict) else " ".join(x["contexts"] for x in c)
docs_A = [abstract(c) for c in pm[:9000]["context"]]
E_A = held_out(docs_A[8000:])

wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
C_B = make_chunks([t for t in wt_train["text"] if t.strip()])
E_B = held_out(wt_test["text"])

code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")["output"]
E_C = held_out(code[16000:])
print("probe chunks:", len(C_B))

LR, BATCH = 1e-5, 8
def is_matrix(n, p): return p.ndim == 2 and is_block(n)
@torch.no_grad()
def mat_norm():
    return math.sqrt(sum((p.double() ** 2).sum().item() for n, p in model.named_parameters() if is_matrix(n, p)))
@torch.no_grad()
def solve(x, f, target, hi, iters=40):
    lo = 0.0
    for _ in range(iters):
        mid_t = (lo + hi) / 2
        if f(x, mid_t).norm() > target: lo = mid_t
        else: hi = mid_t
    return f(x, (lo + hi) / 2)
soft = lambda x, t: torch.sign(x) * torch.clamp(x.abs() - t, min=0)
MN0 = mat_norm()
N_STEPS = 300; EVAL_STEPS = {0, 25, 100, 200, 300}
MICRO = 4   # L4: split each batch of 8 into 2 pieces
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
# ===== PROTECT-AND-PERTURB (11 Dec, Deqing's suggestion) =====
# Keep a small set of weights fixed, disturb all the others (shrink + noise), retrain 300 steps on wikitext.
# Conditions: disturb everything / protect the top 0.01% by size in every matrix / protect a random 0.01%.
# Protected weights keep their original value through training (restored after every optimizer step).
import numpy as np, time
PP_PATH = f"{OUT}/protect_perturb.json"
pp = json.load(open(PP_PATH)) if os.path.exists(PP_PATH) else {}
def pp_save(): json.dump(pp, open(PP_PATH, "w"))
SHRINK, NOISE, FRAC = 0.9, 0.1, 1e-4     # w <- 0.9 w + 0.1 * std(W) * noise, for unprotected weights

zc = {}
for L in (2, 3):
    nm = f"model.layers.{L}.mlp.down_proj.weight"; W = pretrained[nm]
    r, c = divmod(W.abs().argmax().item(), W.shape[1]); zc[L] = (nm, r, c, float(W[r, c]))
CH = zc[2][1]
_cap = {}
def _hook(mod, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    _cap["v"] = h[0, 0, CH].item()
@torch.no_grad()
def channel_value(n=20):
    hd = model.model.layers[3].register_forward_hook(_hook); vals = []
    try:
        model.eval()
        for t in E_B[:n]:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
            model(ids); vals.append(_cap["v"])
    finally:
        hd.remove()
    return float(np.mean(vals))
def track():
    P = dict(model.named_parameters())
    return {"w2": P[zc[2][0]][zc[2][1], zc[2][2]].item(), "w3": P[zc[3][0]][zc[3][1], zc[3][2]].item(),
            "ch": channel_value()}

@torch.no_grad()
def perturb(protect, seed):
    """protect: None, 'top' or 'random'. Returns {name: (flat indices, original values)} of protected weights."""
    g = torch.Generator(device=DEV).manual_seed(1000 + seed)
    kept = {}
    for n, p in model.named_parameters():
        if not is_matrix(n, p): continue
        flat = p.view(-1); k = max(1, int(flat.numel() * FRAC))
        if protect == "top":
            idx = torch.topk(flat.abs(), k).indices
        elif protect == "random":
            idx = torch.randperm(flat.numel(), device=DEV, generator=g)[:k]
        else:
            idx = None
        orig = flat[idx].clone() if idx is not None else None
        std = p.std().item()
        p.mul_(SHRINK).add_(NOISE * std * torch.randn(p.shape, device=DEV, generator=g))
        if idx is not None:
            flat[idx] = orig; kept[n] = (idx, orig)
    return kept

def train_p(steps, seed, kept):
    P = dict(model.named_parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    order = torch.randperm(len(C_B), generator=torch.Generator().manual_seed(seed))
    log = []; MB = globals().get("MICRO", BATCH)
    for step in range(steps + 1):
        if step in EVAL_STEPS or step == steps:
            e = {"step": step}
            for k_, E in EVALSETS.items(): e[k_] = mean_loss(passage_losses(E))
            e.update(track()); log.append(e)
            print("  ", step, {k_: round(v, 4) for k_, v in e.items() if k_ != "step"}, flush=True)
        if step == steps: break
        xb = C_B[order[step * BATCH:(step + 1) * BATCH]]
        model.train(); opt.zero_grad(set_to_none=True)
        for i in range(0, BATCH, MB):
            x = xb[i:i + MB].to(DEV)
            with torch.autocast(DEV, dtype=torch.bfloat16):
                loss = model(x, labels=x).loss * (x.shape[0] / BATCH)
            loss.backward()
        opt.step()
        with torch.no_grad():
            for n, (idx, orig) in kept.items():
                P[n].view(-1)[idx] = orig          # protected weights stay fixed
    return log

def run_pp(key, protect, seed, do_perturb=True):
    if key in pp: print("skip (done):", key); return
    t0 = time.time(); reset(); gc.collect(); torch.cuda.empty_cache()
    kept = perturb(protect, seed) if do_perturb else {}
    print(key, "protected weights:", sum(len(v[0]) for v in kept.values()), flush=True)
    log = train_p(N_STEPS, seed, kept)
    P_ = dict(model.named_parameters())
    bad = sum(int((P_[n].view(-1)[idx] != o).sum()) for n, (idx, o) in kept.items())
    assert bad == 0, f'{bad} protected weights moved'
    pp[key] = {"log": log, "minutes": (time.time() - t0) / 60}; pp_save()
    a, b = log[0], log[-1]
    print(f"DONE {key}:", " | ".join(f"{k_} {a[k_]:.3f}->{b[k_]:.3f}" for k_ in EVALSETS),
          f"| ch {a['ch']:.0f}->{b['ch']:.0f} | {pp[key]['minutes']:.1f} min", flush=True)

EVAL_STEPS = {0, 100, 300}
PLAN = []
# L4 rerun (12:30, 11 Dec): seed-0 top/random already printed before the T4 runtime was lost
PLAN = [("perturb_all_s0", None, 0, True)]
for s in (1, 2):
    PLAN += [(f"protect_top_s{s}", "top", s, True), (f"protect_rand_s{s}", "random", s, True),
             (f"perturb_all_s{s}", None, s, True)]
for key, prot, s, dp in PLAN:
    try:
        run_pp(key, prot, s, dp)
    except Exception:
        traceback.print_exc(); gc.collect(); torch.cuda.empty_cache()
print("PROTECT-PERTURB DONE:", list(pp))

