# Edit map: where each change goes in the vendored trainer

Line numbers refer to `train.py` and `prepare.py` as vendored (see UPSTREAM.md).
They will drift as edits land. Each entry says what the change has to do and
what to watch for. It does not contain the code; that is the point.

## What the trainer does today (read this first)

- `train.py` is one file: model (lines 32-292), optimizer (294-427),
  hyperparameters as module constants (432-452), then a script body that
  builds the model, trains for `TIME_BUDGET` seconds, and prints `val_bpb`.
- Model: GPT with parameter-free RMSNorm (`norm`, line 43: `F.rms_norm`, no
  learnable scale). Pre-norm blocks. QK-norm is already on (line 91). Rotary
  embeddings. Value embeddings on alternating layers with a learned gate
  (`ve_gate`, an n_kv_head x 32 matrix inside each such block). Two per-layer
  scalar vectors, `resid_lambdas` and `x0_lambdas`. ReLU^2 MLP. Sliding-window
  attention pattern "SSSL". Attention runs through a FlashAttention-3 kernel
  fetched from the HF kernels hub (lines 20-24); it picks a different kernel on
  non-H100 GPUs. Whether that kernel runs on the GPU you rent is a thing to
  verify in the first hour, not assume.
- Optimizer: `MuonAdamW`. Everything under `transformer.h` (attention and MLP
  matrices, plus `ve_gate`) is trained with Muon, grouped by shape (lines
  257-262). Embeddings, `lm_head`, value embeddings and the scalars use AdamW
  with `weight_decay=0.0` (lines 251-255). Weight decay on the Muon groups is
  `WEIGHT_DECAY = 0.2` (line 443) but note two things: it is scheduled to zero
  linearly over the run (`get_weight_decay`, line 531-532), and it is
  "cautious" decay (line 352-353): the decay is applied only to entries where
  the update and the weight have the same sign. Neither is the standard
  decoupled weight decay the proposal's baseline A describes. The AdamW path
  (`adamw_step_fused`, line 307: `p.mul_(1 - lr*wd)`) is standard decoupled
  decay.
- Schedules are driven by `progress = training_time / TIME_BUDGET`
  (line 555). LR holds for the first half then warms down linearly to zero
  (`WARMDOWN_RATIO = 0.5`, `FINAL_LR_FRAC = 0.0`).
- No checkpointing anywhere. No `torch.save`.
- Data: `prepare.py` downloads ClimbMix parquet shards (10 by default,
  `--num-shards`) into `~/.cache/autoresearch/data`, trains an 8192-token BPE
  tokenizer, and exposes `make_dataloader(tokenizer, B, T, split)`.
  `_document_batches` (line 254) reads the `text` column of every parquet file
  in `DATA_DIR`, with one pinned shard as validation. `split` only knows
  "train" and "val".
- The model is wrapped in `torch.compile` (line 508). The compiled wrapper's
  `state_dict` has `_orig_mod.` prefixes. Save and load from the underlying
  module.

## Edits, in the order they should land

### 0. Weight-norm logger (first code to write)

Why first: the proposal (section 3.1, last paragraph) says the shrink is only
meaningful if matrix norms have levelled off under decay. With the default
schedule the decay goes to zero, so there is no reason to expect a plateau.
This logger is what tells you whether the 5-minute regime is in the right
place at all. It is also the cheapest way to learn the parameter structure.

What it needs to do: every k steps, compute the Frobenius norm of each matrix
under `transformer.h` (attention c_q, c_k, c_v, c_proj; MLP c_fc, c_proj; and
decide whether `ve_gate` counts) and the total over all of them. Log per-matrix
and total, with the step number, to a file under `runs/`. Later also log the
effective learning rate per matrix (lr times update norm over weight norm) but
start with norms.

Watch for: `model.parameters()` after `torch.compile` goes through the
wrapper; use the module you built before compiling. Use `named_parameters` so
each norm is labelled by its path. Do the norm computation under `no_grad` and
not every step (it syncs the GPU).

### 1. Step budget instead of wall-clock budget

Why: the proposal says all conditions see the same number of steps on the same
data in the same order. A wall-clock budget does not give that; step counts
vary run to run with GPU timing jitter and across GPU types. Keep the
autoresearch 5-minute run as the unmodified baseline number for Deqing, then
switch.

What it needs to do: replace the stop condition (line 603) and the `progress`
computation (line 555) with step-based versions driven by a `TOTAL_STEPS`
constant. Everything that reads `progress` (LR multiplier, decay schedule)
keeps working. Record wall time anyway.

Watch for: `TIME_BUDGET` is imported from `prepare.py` (line 26) and also
printed; remove or leave it, but make sure nothing still stops on it.

### 2. AdamW on the matrices, constant weight decay

Why: baseline A is standard AdamW with decoupled weight decay. Muon's cautious,
scheduled decay is a different operation and the effective-learning-rate
argument in the proposal is made for AdamW.

What it needs to do, in `setup_optimizer` (line 236): the shape-grouped Muon
groups become AdamW groups (`kind='adamw'`) with their own learning rate and
with `weight_decay` taken from the constant. In the training loop (lines
559-563), the Muon-only branch that sets momentum and decay goes away, and
`get_weight_decay` becomes constant (or the decay is simply set once in the
group). Decide and document whether the scalars, embeddings and `ve_gate` get
decay; the proposal's definition of "weight size" excludes embeddings, the
output layer and norm scales (there are no norm scales here), so the clean
choice is decay on attention and MLP matrices only.

Watch for: `MATRIX_LR = 0.04` is a Muon learning rate and is scaled by
`sqrt(rows/cols)` inside `_step_muon` (line 412). AdamW on the same matrices
needs its own learning rate, almost certainly much smaller, and this needs a
short sweep (three or four values, one seed) before any condition runs. This
is a real cost that is not in the proposal. Also the val_bpb will get worse
than the Muon baseline at the same budget; that is expected and fine as long as
every condition uses the same optimizer. Report both numbers.

Open question to settle before this edit: is the effective-learning-rate
argument (lr / weight norm, in normalised layers) as clean under AdamW as the
proposal assumes? Kosson et al. and D'Angelo et al. make it for AdamW and SGD,
so yes for the cited literature, but check the exact statement in Kosson 2024
before writing the control D.

### 3. Checkpoint save and load

Why: the pipeline is pretrain -> midtrain -> shrink -> probe, and every shrink
condition starts from the same checkpoint 0.

What it needs to do: at the end of a phase, save the underlying (uncompiled)
module's `state_dict`, the step count, the seed, the data position (which
shard, which row group, which document index), and the hyperparameters, to
`runs/<run_name>/`. At the start of a phase, optionally load one. Decide now
whether the optimizer state (Adam moments) is saved too. Simplest defensible
choice: do not; reset the optimizer at every phase boundary for every
condition, so the reset is matched. Write that decision down.

Watch for: the compile wrapper prefix (see above). The embeddings are cast to
bf16 in `init_weights` (lines 179-181); loading a state dict into a freshly
built model needs the same dtypes. `init_weights` recomputes rotary buffers;
loading after `init_weights` is the safe order.

### 4. QK-norm off switch

Why: the proposal's prediction is that the shrink is a pure learning-rate
change for everything that feeds into a norm. QK-norm is one of the three
places that are not covered. Turning it off exposes the attention scores.

What it needs to do: a module-level constant (next to the other
hyperparameters) that makes line 91 a no-op when false. One line in the
forward and one constant. Record it in the run config.

Watch for: with QK-norm off, the attention logits scale with the norms of c_q
and c_k, so this model can be less stable; the proposal already says to log
loss spikes in the first 200 steps after a shrink.

### 5. Dataloader for a second corpus plus replay

Why: mid-training on ChemPile and probing on the cofactor items both need the
loader to read a different parquet directory, and mid-training needs a fixed
replay fraction of ClimbMix mixed in.

What it needs to do, in `prepare.py`: `_document_batches` (line 254) takes a
list of parquet paths instead of a split name. A mixing loader draws each
document from the chemistry pool with probability (1 - replay) and from the
pretraining pool with probability replay, from a seeded RNG, so the order is
reproducible and identical across conditions. The validation sets (held-out
ClimbMix shard, held-out ChemPile, cofactor recall items, cofactor reasoning
items) each become their own loader.

Watch for: the packing in `make_dataloader` (best-fit packing, BOS-aligned)
means "same documents in the same order" does not automatically mean "same
tokens in the same batch" unless the RNG and buffer state are the same. Seed
everything and assert on the first batch's hash across two runs before
trusting it.

### 6. The shrink operations and control D

Why last: they are small, numerically subtle, and need everything above.

What each needs to do (all operate on the attention and MLP matrices only, all
under `no_grad`, all on checkpoint 0, all followed by a norm check that the
total now equals N_A to a tolerance you choose and record):

- B: one scalar gamma = N_A / N_0 (ratio of total norms, or of total squared
  norms; decide which norm "weight size" means and use it everywhere).
- B': per matrix, gamma_i = ||W_i^A|| / ||W_i^0||.
- C: per output row (one neuron's incoming weights), scale to that row's norm
  in the pre-mid-training checkpoint, then one global scalar so the total
  equals N_A. Decide what "incoming weights" means for c_q, c_k, c_v (rows of
  the projection) versus c_proj (rows again, but the "neuron" is a residual
  channel). Write it down.
- D: nothing to the weights; the probe-phase learning rate for the matrices is
  multiplied by 1 / gamma from B.

Watch for: whether `N_A` is defined from the end of A's mid-training (the
proposal says so). Store the rank order and histogram of weight magnitudes
before and after each shrink; the proposal commits to reporting that.

## Things the proposal does not mention that the code forces you to decide

- Which GPU. The kernel choice at lines 20-24 and the 5-minute budget were
  tuned for an H100.
- What to do with `ve_gate` and the value embeddings under decay and under the
  shrink.
- Whether optimizer moments survive a phase boundary (see edit 3).
- The AdamW matrix learning rate (see edit 2).
- Norm definition: Frobenius norm summed, or squared norms summed, or
  per-matrix. Pick one, name it in the write-up.
