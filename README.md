# sleep-downscaling

What sleep-like synaptic downscaling adds to weight decay in transformers.


## Question

Sleep downscales synapses multiplicatively: every weight shrinks by a common
factor, so the strong ones stay strong relative to the weak ones. Weight decay
in AdamW also multiplies every weight by a number just under 1 at each step.
This project asks whether a one-shot proportional shrink applied after
mid-training does anything that continuous weight decay, matched to the same
final weight norm, does not. It also asks where in the model any difference
lives and which kind of capability (recall vs reasoning) it moves.

The expected answer is that most of the effect is a learning-rate effect. A
clean negative result with a mechanistic explanation is a successful outcome.

## Pipeline

Every run follows the same four phases on the same data in the same order:

1. Pretrain a small GPT on ClimbMix (Karpathy's autoresearch trainer).
2. Mid-train on chemistry prose from ChemPile with a fixed replay fraction.
3. Apply one condition (below) to the weights.
4. Probe: continue training on a held-out enzyme-cofactor task with decay off
   and measure loss on recall and reasoning items at 100, 250, 500 steps.

Measured throughout: held-out ClimbMix loss (prior capability), held-out
chemistry loss (domain gain), KL to the pre-mid-training checkpoint, per-matrix
weight norms and effective learning rate, attention entropy, and loss spikes.

## Conditions

"Weight size" means the total norm of the attention and MLP matrices only.

| Code | Condition | What it does |
|------|-----------|--------------|
| A | Built-in decay (baseline) | AdamW with constant weight decay throughout. Final matrix norm N_A. |
| 0 | No decay | Same run, decay off. Weights end up larger. All shrinks below start here. |
| B | One global shrink | Multiply every matrix by one factor gamma so total norm equals N_A. |
| B' | One shrink per matrix | Each matrix gets its own factor so it matches its own norm in A. |
| C | One shrink per neuron | Rescale each neuron's incoming weights to its pre-mid-training size, with one global scalar so the total equals N_A. |
| D | Learning-rate control | Checkpoint 0 untouched; probe-phase LR multiplied by 1/gamma. |

If A, B' and D agree, the shrink is a learning-rate change and the sleep
analogy adds nothing at the weight level. If B differs from B', the parts of
the model outside normalisation are responsible. If C differs from B, a
per-neuron set point matters.

Design constraints that must not drift (from the literature review):

- Norm matching between A and the shrink conditions is load-bearing.
- Replay fraction and data order are identical across all conditions.
- At least three seeds, report variance. Ten seeds at the smallest size.
- Uniform weight decay (A) is the baseline to beat, not "no consolidation".

## Setup

Requires one NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run prepare.py        # downloads ClimbMix shards, trains the 8192-token BPE tokenizer (~2 min)
uv run train.py          # one 5-minute training run, prints val_bpb
```

Data and the tokenizer land in `~/.cache/autoresearch/`.

## Layout

```
train.py        model, optimizer, training loop (vendored from autoresearch, being modified)
prepare.py      constants, data download, tokenizer, dataloader, eval (vendored, will be modified for ChemPile)
notes/          working notes: edit map, decisions, run logs
runs/           per-run outputs (gitignored except this folder)
data/           chemistry and cofactor data prep scripts (data itself is gitignored)
UPSTREAM.md     what was vendored, from which commit
```

## Status

- [ ] Unmodified baseline run on a rented GPU; record val_bpb, steps, tok/sec, num_params
- [ ] Weight-norm logger; check whether matrix norms plateau within the budget
- [ ] Step-based budget instead of wall-clock budget
- [ ] AdamW on matrices with constant weight decay (replaces Muon)
- [ ] Checkpoint save/load between phases
- [ ] QK-norm off switch
- [ ] Dataloader accepts an arbitrary parquet directory plus a replay fraction
- [ ] ChemPile subset prepared as parquet
- [ ] Enzyme-cofactor recall and reasoning items built
- [ ] Shrink operations B, B', C and control D
- [ ] Seeds and analysis

See `notes/edit_map.md` for where each change goes.

## Update, 2 Dec 2026

The experiments moved from the from-scratch trainer described above to Qwen2.5-0.5B on Colab, and the question moved from weight shrinking to two critical weights. See `notes/results/SUMMARY_2026-12-02.md` for the current findings, `poster/` for the course poster, `paper/` for the draft write-up, and `notebook_02_cells/` for the code of the latest notebook cells. The plan and checklist above are the original October design and are kept for the record.
