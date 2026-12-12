# ===== WORKSHOP EXPERIMENTS, part 1: setup (11 Dec). Self-contained. Added by Claude. =====
# Model-agnostic helpers: load any causal LM, zero chosen weights, train (next-word or distillation),
# track a residual channel, and score downstream tasks (ARC-Easy, LAMBADA, repetition in generations).
# Results go to /content/shrink_vs_decay/workshop.json after every run.
import gc, os, json, time, math, traceback
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

TEST = globals().get("TEST", False)          # True only in the local dry run
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = globals().get("OUT", "/content/shrink_vs_decay"); os.makedirs(OUT, exist_ok=True)
WS_PATH = f"{OUT}/workshop.json"
ws = json.load(open(WS_PATH)) if os.path.exists(WS_PATH) else {}
def ws_save(): json.dump(ws, open(WS_PATH, "w"))
SEQ, BATCH = globals().get("SEQ", 256), globals().get("BATCH", 8)
MICRO = 4   # each batch of 8 in two pieces (set to 2 for the 1B+ models)
BIG_OPT = False   # True for 1B+ models on a 22.5 GB L4: embeddings frozen, 8-bit Adam states
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
DOMAINS = ("probe", "general", "code", "biomed")

# ---------- raw text, loaded once (tokenizer-independent) ----------
def held_out(docs, n=50):
    out = [d for d in docs if len(d) > 500][:n]
    assert len(out) == n, len(out)
    return out
if "RAW" not in globals():
    from datasets import load_dataset
    fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    docs_G = [r["text"][:4000] for _, r in zip(range(4000), fw)]
    pm = load_dataset("qiaojin/PubMedQA", "pqa_unlabeled", split="train")
    docs_A = [" ".join(c["contexts"]) for c in pm[:9000]["context"]]
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")["output"]
    long_wt = [d for d in wt_test["text"] if len(d) > 500]
    long_code = [d for d in code[16000:] if len(d) > 500]
    RAW = {"probe": held_out(wt_test["text"]), "general": held_out(docs_G[3500:]),
           "code": held_out(code[16000:]), "biomed": held_out(docs_A[8000:]),
           "train": [t for t in wt_train["text"] if t.strip()]}
    # generation prompts: passages NOT in the eval sets, cut to the first 40 words
    PROMPTS = {"wiki": [" ".join(d.split()[:40]) for d in long_wt[50:75]],
               "code": [" ".join(d.split()[:40]) for d in long_code[50:75]]}
    ARC = [r for r in load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")][:500]
    LAMB = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", "default", split="test")][:1000]
    print("raw data ready", flush=True)

# ---------- model ----------
model = globals().get("model")
def load(name_):
    """Load a model in float32 and rebuild the token chunks and the starting weights."""
    global model, tok, C_B, BASE, NAME, teacher
    model = None; teacher = None; gc.collect(); torch.cuda.empty_cache() if DEV == "cuda" else None
    NAME = name_
    tok = AutoTokenizer.from_pretrained(name_)
    model = AutoModelForCausalLM.from_pretrained(name_, dtype=torch.float32).to(DEV)
    ids = []
    for enc in tok(RAW["train"])["input_ids"]:
        ids.extend(enc + [tok.eos_token_id])
    n = len(ids) // SEQ
    C_B = torch.tensor(ids[: n * SEQ]).view(n, SEQ)
    BASE = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
    print(f"loaded {name_}: {sum(p.numel() for p in model.parameters())/1e6:.0f}M params, {n} train chunks", flush=True)

@torch.no_grad()
def reset():
    for k, p in model.named_parameters(): p.copy_(BASE[k])

def layers(): return model.model.layers

@torch.no_grad()
def zero(weights):
    """weights: list of (param name, row, col)."""
    P = dict(model.named_parameters())
    for nm, r, c in weights: P[nm][r, c] = 0.0

# ---------- losses ----------
@torch.no_grad()
def passage_losses(passages):
    model.eval(); rows = []
    for t in passages:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
        n = ids.shape[1] - 1
        rows.append((model(ids, labels=ids).loss.item() * n, n))
    return np.array(rows, dtype=np.float64)
def mean_loss(pl): return float(pl[:, 0].sum() / pl[:, 1].sum())
def losses(): return {d: mean_loss(passage_losses(RAW[d])) for d in DOMAINS}

# ---------- channel tracking: value of residual channel CH at the first token after layer CH_LAYER ----------
CH, CH_LAYER, WATCH = None, None, []     # set per model; WATCH = weights whose values are logged
_cap = {}
def _hook(mod, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    _cap["v"] = h[0, 0, CH].item()
@torch.no_grad()
def channel_value(n=20):
    hd = layers()[CH_LAYER].register_forward_hook(_hook); vals = []
    try:
        model.eval()
        for t in RAW["probe"][:n]:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
            model(ids); vals.append(_cap["v"])
    finally:
        hd.remove()
    return float(np.mean(vals))
def track():
    P = dict(model.named_parameters())
    out = {"ch": channel_value()}
    for i, (nm, r, c) in enumerate(WATCH[:4]): out[f"w{i}"] = P[nm][r, c].item()
    return out

# ---------- finding the critical weights from activations ----------
@torch.no_grad()
def scan(max_layer=6, n=5):
    """For each early layer: largest |output| of the MLP output matrix, where it is (token, channel)."""
    rec = {}
    hs = []
    for L in range(min(max_layer, len(layers()))):
        def h(mod, inp, out, L=L):
            y = out[0].abs(); i = int(y.argmax()); t, c = divmod(i, y.shape[-1])
            rec.setdefault(L, []).append((float(y.max()), t, c))
        hs.append(layers()[L].mlp.down_proj.register_forward_hook(h))
    try:
        model.eval()
        for t in RAW["probe"][:n]:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV); model(ids)
    finally:
        for h_ in hs: h_.remove()
    for L, v in rec.items():
        print(f"  layer {L}: max |MLP out| {np.median([a for a, _, _ in v]):9.1f} at (token, channel) {[(t, c) for _, t, c in v]}")
    return rec

@torch.no_grad()
def top_contrib(L, ch, k=5, n=10):
    """Rank entries of row `ch` of layer L's MLP output matrix by weight x input at the token where
    that channel is largest. Returns [(col, mean contribution)], and the mean total write."""
    nm = f"model.layers.{L}.mlp.down_proj.weight"
    W = dict(model.named_parameters())[nm]
    xs, tot = [], []
    def h(mod, inp, out):
        y = out[0][:, ch]; t = int(y.abs().argmax())
        xs.append(inp[0][0, t].float()); tot.append(float(y[t]))
    hd = layers()[L].mlp.down_proj.register_forward_hook(h)
    try:
        model.eval()
        for t in RAW["probe"][:n]:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV); model(ids)
    finally:
        hd.remove()
    contrib = (W[ch].float() * torch.stack(xs)).mean(0)
    idx = contrib.abs().argsort(descending=True)[:k].tolist()
    return nm, [(j, float(contrib[j])) for j in idx], float(np.mean(tot))

# ---------- downstream tasks ----------
def _ids(text):
    x = tok(text)
    x = x.input_ids if hasattr(x, "input_ids") else x["input_ids"]
    return list(x[0]) if torch.is_tensor(x) else list(x)
def _cont(text):
    b = _ids(text)
    bos = getattr(tok, "bos_token_id", None)
    return b[1:] if bos is not None and len(b) > 1 and b[0] == bos else b

@torch.no_grad()
def cont_logprob(ctx, cont):
    a, b = _ids(ctx), _cont(cont)
    ids = torch.tensor([a + b], device=DEV)
    lp = F.log_softmax(model(ids).logits[0, len(a) - 1:-1].float(), -1)
    return float(lp[torch.arange(len(b), device=DEV), torch.tensor(b, device=DEV)].sum()), len(b)

@torch.no_grad()
def arc_acc():
    """ARC-Easy, 500 questions: pick the answer with the highest mean log-probability per token."""
    model.eval(); right = 0
    for r in ARC:
        ctx = f"Question: {r['question']}\nAnswer:"
        sc = []
        for ch_ in r["choices"]["text"]:
            s, n = cont_logprob(ctx, " " + ch_); sc.append(s / n)
        right += r["choices"]["label"][int(np.argmax(sc))] == r["answerKey"]
    return right / len(ARC)

@torch.no_grad()
def lambada_acc():
    """LAMBADA, 1000 passages: is the last word predicted exactly by greedy decoding?"""
    model.eval(); right = 0
    for t in LAMB:
        ctx, last = t.rsplit(" ", 1)
        a, b = _ids(ctx), _cont(" " + last)
        ids = torch.tensor([a + b], device=DEV)
        pred = model(ids).logits[0, len(a) - 1:-1].argmax(-1).tolist()
        right += pred == b
    return right / len(LAMB)

@torch.no_grad()
def repetition(n_new=100):
    """Share of repeated 4-grams in 100-token greedy continuations (0 = no repeats)."""
    model.eval(); out = {}
    for kind, ps in PROMPTS.items():
        rates = []
        for p in ps:
            ids = torch.tensor([_ids(p)], device=DEV)
            g = model.generate(ids, max_new_tokens=n_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)[0, ids.shape[1]:].tolist()
            grams = [tuple(g[i:i + 4]) for i in range(len(g) - 3)]
            rates.append(1 - len(set(grams)) / max(1, len(grams)))
        out[f"rep4_{kind}"] = float(np.mean(rates))
    return out

def downstream():
    t0 = time.time()
    d = {"arc_easy": arc_acc(), "lambada": lambada_acc(), **repetition()}
    print("    downstream", {k: round(v, 4) for k, v in d.items()}, f"({(time.time()-t0)/60:.1f} min)", flush=True)
    return d

# ---------- training ----------
teacher = None
def get_teacher():
    global teacher
    if teacher is None:
        teacher = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16).to(DEV).eval()
        for p in teacher.parameters(): p.requires_grad_(False)
    return teacher

def train(steps, seed, lr=1e-5, mode="lm", evals=(0, 100, 300), ds_at=()):
    """mode 'lm': next-word loss on wikitext. 'kd': match the untouched model's next-word probabilities."""
    T = get_teacher() if mode == "kd" else None
    params = []
    for n_, p in model.named_parameters():
        on = not (BIG_OPT and ("embed" in n_ or "lm_head" in n_))
        p.requires_grad_(on)
        if on: params.append(p)
    if BIG_OPT:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    need = steps * BATCH
    order = torch.cat([torch.randperm(len(C_B), generator=g) for _ in range(need // len(C_B) + 1)])
    log = []
    for step in range(steps + 1):
        if step in evals or step == steps:
            e = {"step": step, **losses(), **track()}
            if step in ds_at: e.update(downstream())
            log.append(e)
            print("  ", step, {k: round(v, 4) for k, v in e.items() if k != "step"}, flush=True)
        if step == steps: break
        xb = C_B[order[step * BATCH:(step + 1) * BATCH]]
        model.train(); opt.zero_grad(set_to_none=True)
        for i in range(0, BATCH, MICRO):
            x = xb[i:i + MICRO].to(DEV); frac = x.shape[0] / BATCH
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                out = model(x, labels=x if mode == "lm" else None)
                if mode == "kd":
                    with torch.no_grad(): tl = T(x).logits[:, :-1].float()
            if mode == "lm":
                loss = out.loss
            else:
                sl = out.logits[:, :-1].float()
                loss = F.kl_div(F.log_softmax(sl, -1).flatten(0, 1), F.log_softmax(tl, -1).flatten(0, 1),
                                log_target=True, reduction="batchmean")
            (loss * frac).backward()
            del out, loss
        opt.step()
    for p in model.parameters(): p.requires_grad_(True)
    del opt; gc.collect(); torch.cuda.empty_cache() if DEV == "cuda" else None
    return log

def run(key, dmg, steps=300, seed=0, lr=1e-5, mode="lm", evals=(0, 100, 300), ds_at=()):
    if key in ws: print("skip (done):", key, flush=True); return
    t0 = time.time(); print(key, flush=True)
    try:
        reset(); zero(dmg)
        log = train(steps, seed, lr, mode, evals, ds_at)
        ws[key] = {"model": NAME, "damage": [list(x) for x in dmg], "steps": steps, "seed": seed, "lr": lr,
                   "mode": mode, "log": log, "minutes": (time.time() - t0) / 60}
        ws_save()
        a, b = log[0], log[-1]
        print(f"DONE {key}:", " | ".join(f"{d} {a[d]:.3f}->{b[d]:.3f}" for d in DOMAINS),
              f"| ch {a['ch']:.0f}->{b['ch']:.0f} | {ws[key]['minutes']:.1f} min", flush=True)
    except Exception:
        traceback.print_exc(); gc.collect(); torch.cuda.empty_cache() if DEV == "cuda" else None

def evaluate_only(key, dmg, ds=True):
    if key in ws: print("skip (done):", key, flush=True); return
    reset(); zero(dmg)
    e = {**losses(), **track(), **(downstream() if ds else {})}
    ws[key] = {"model": NAME, "damage": [list(x) for x in dmg], "eval": e}; ws_save()
    print("EVAL", key, {k: round(v, 4) for k, v in e.items()}, flush=True)

print("workshop helpers ready on", DEV, flush=True)

