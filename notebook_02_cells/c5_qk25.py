# ===== Step 5 (Qwen2.5 part): query/key-only controls =====
QK = ("q_proj", "k_proj")
QK_PATH = f"{OUT}/qk_controls.json"
qk_logs = json.load(open(QK_PATH)) if os.path.exists(QK_PATH) else {}
QK_EVALS = ("probe", "general")

def qk_run(key, setup, chunks, seed, groups=None, trainable=None):
    if key in qk_logs:
        return
    reset()
    before = mean_loss(passage_losses(E_B))
    setup()
    after = mean_loss(passage_losses(E_B))
    p = train_x(chunks, N_STEPS, seed + 1000, groups=groups, trainable=trainable, evals=QK_EVALS)
    qk_logs[key] = {"step0_change": after - before, "log": p}
    json.dump(qk_logs, open(QK_PATH, "w"))
    print(f"{key} | loss change at step 0: {after - before:+.5f}")
    show(key, p, QK_EVALS)

def qk_suite(tag, chunks, seeds, trainable, with_symmetry):
    S = 1.25
    for seed in seeds:
        qk_run(f"{tag}/none_s{seed}", lambda: None, chunks, seed, trainable=trainable)
        qk_run(f"{tag}/prop_0.8_s{seed}", lambda: scale_named(QK, 0.8), chunks, seed, trainable=trainable)
        qk_run(f"{tag}/lrboost_0.8_s{seed}", lambda: None, chunks, seed, groups=[(QK, 1 / 0.8)], trainable=trainable)
        if with_symmetry:
            # queries up by S and keys down by S: same outputs, different weight sizes
            qk_run(f"{tag}/sym_1.25_s{seed}",
                   lambda: (scale_named(("q_proj",), S), scale_named(("k_proj",), 1 / S)),
                   chunks, seed, trainable=trainable)
            # matching learning-rate control on unscaled weights
            qk_run(f"{tag}/sym_lrctrl_s{seed}", lambda: None, chunks, seed,
                   groups=[(("q_proj",), 1 / S), (("k_proj",), S)], trainable=trainable)

try:
    qk_suite("q25_full", C_B, (0, 1, 2), None, True)       # all weights train
    qk_suite("q25_qkonly", C_B, (0, 1), QK, False)         # only queries and keys train (matches the Qwen3 run)
    reset()
    print("step 5 (Qwen2.5) finished:", len(qk_logs), "runs")
except Exception:
    traceback.print_exc()
