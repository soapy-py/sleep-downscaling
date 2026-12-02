import torch, json, os, math, sys, types
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
try:
    from transformers import Qwen3Config, Qwen3ForCausalLM
    HAVE_Q3 = True
except Exception as e:
    HAVE_Q3 = False; print("no Qwen3 classes:", e)
torch.manual_seed(0)
V = 300
class FakeTok:
    eos_token_id = 1
    def enc(self, t, max_length=None):
        ids = [2 + (ord(c) % (V - 2)) for c in t]
        return ids[:max_length] if max_length else ids
    def __call__(self, x, return_tensors=None, truncation=False, max_length=None):
        if isinstance(x, list):
            return {"input_ids": [self.enc(t) for t in x]}
        ids = self.enc(x, max_length if truncation else None)
        return types.SimpleNamespace(input_ids=torch.tensor([ids]))
def tiny2():
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=V, hidden_size=512, intermediate_size=256, num_hidden_layers=4,
        num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=600))
def tiny3():
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=V, hidden_size=512, intermediate_size=256, num_hidden_layers=5,
        num_attention_heads=8, num_key_value_heads=2, head_dim=64, max_position_embeddings=600))
AutoTokenizer.from_pretrained = classmethod(lambda cls, name, **k: FakeTok())
AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, name, **k: tiny3() if "Qwen3" in name else tiny2())

G = {"__name__": "__main__", "torch": torch, "json": json, "os": os, "math": math,
     "AutoTokenizer": AutoTokenizer, "AutoModelForCausalLM": AutoModelForCausalLM}
# --- what the notebook already defines (copied from the pipeline + probe-only cells) ---
exec(r'''
OUT = "./test_out"
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT): os.remove(os.path.join(OUT, f))
name = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
KEYS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
def is_block(n): return any(k in n for k in KEYS)
@torch.no_grad()
def get_state(): return {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
@torch.no_grad()
def load_state(state):
    for n, p in model.named_parameters(): p.copy_(state[n])
pretrained = get_state()
SEQ = 32
def make_chunks(docs):
    ids = []
    for enc in tok(docs)["input_ids"]: ids.extend(enc + [tok.eos_token_id])
    n = len(ids) // SEQ
    return torch.tensor(ids[: n * SEQ]).view(n, SEQ)
import random
random.seed(0)
def doc(n): return "".join(random.choice("abcdefghij klmnop\n") for _ in range(n))
wt_train = {"text": [doc(200) for _ in range(40)]}
C_B = make_chunks(wt_train["text"])
E_B = [doc(600) for _ in range(12)]; E_G = [doc(600) for _ in range(6)]
E_C = [doc(600) for _ in range(6)]; E_A = [doc(600) for _ in range(6)]
LR, BATCH = 1e-5, 2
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
PO_PATH = f"{OUT}/probe_only_qwen25_0.5B.json"
po_logs = {"none_s0": [{"step": 0}]}
N_STEPS = 4; EVAL_STEPS = {0, 2, 4}
''', G)
cells = sys.argv[1:] or ["c0_helpers", "c1_step1", "c2_step2", "c4_hooks", "c5_qk25", "c6_qwen3"]
for c in cells:
    if c == "c6_qwen3" and not HAVE_Q3: print("SKIP c6"); continue
    print("\n################", c)
    exec(compile(open(f"cells/{c}.py").read(), c, "exec"), G)
print("\nFILES:", sorted(os.listdir(G["OUT"])))
