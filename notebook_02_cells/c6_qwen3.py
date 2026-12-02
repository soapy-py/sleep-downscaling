# ===== Steps 3 and 5 (second model): Qwen3-1.7B-Base =====
# Step 3: no-training shape sweep + per-layer capping scan. Step 5: query/key controls.
# Full training of this model does not fit on an L4, so its training runs update queries and keys only.
try:
    _keep = (model.to("cpu"), tok, BASE, MN0, C_B)   # park the small model in regular memory
    model = None
    gc.collect(); torch.cuda.empty_cache()
    name3 = "Qwen/Qwen3-1.7B-Base"
    tok = AutoTokenizer.from_pretrained(name3)
    model = AutoModelForCausalLM.from_pretrained(name3, dtype=torch.float32).to(DEV)
    BASE = get_state()
    MN0 = mat_norm()
    n_layers = len(model.model.layers)
    print("loaded", name3, "| layers", n_layers, "| attention block:", model.model.layers[0].self_attn)

    second = {"sweep": zero_shot_sweep("Qwen3-1.7B-Base", f"{OUT}/shrink_shapes_second_model_sweep.json")}

    base_pl = passage_losses(E_B)
    scan = []
    for L in range(n_layers):
        reset()
        shape_shrink("cap", 0.999, only=f"layers.{L}.mlp.down_proj")
        d, lo, hi = boot_ci(passage_losses(E_B), base_pl)
        scan.append({"layer": L, "delta": d, "lo": lo, "hi": hi})
        print(f"cap layer {L:2d} down_proj: {d:+.4f} [{lo:.4f}, {hi:.4f}]")
    reset()
    shape_shrink("cap", 0.999, only="mlp.down_proj")
    d, lo, hi = boot_ci(passage_losses(E_B), base_pl)
    second["all_down_proj"] = {"delta": d, "lo": lo, "hi": hi}
    print(f"cap all down_proj together: {d:+.4f} [{lo:.4f}, {hi:.4f}]")
    second["layer_scan"] = scan
    json.dump(second, open(f"{OUT}/shrink_shapes_second_model.json", "w"), indent=1)
    print("step 3 finished")

    # query/key controls on Qwen3: check the shrink is applied, then train
    reset()
    qn = "model.layers.0.self_attn.q_proj.weight"
    n0 = dict(model.named_parameters())[qn].norm().item()
    scale_named(QK, 0.8)
    n1 = dict(model.named_parameters())[qn].norm().item()
    print(f"Qwen3 layer-0 q_proj norm before {n0:.4f}, after shrink {n1:.4f}, ratio {n1 / n0:.4f}")
    reset()
    C_B3 = make_chunks([t for t in wt_train["text"] if t.strip()])
    qk_suite("q3_qkonly", C_B3, (0, 1), QK, False)
    print("step 5 (Qwen3) finished:", len(qk_logs), "runs")
except Exception:
    traceback.print_exc()
finally:
    # put the notebook back on Qwen2.5-0.5B
    try:
        model = None
        gc.collect(); torch.cuda.empty_cache()
        model, tok, BASE, MN0, C_B = _keep
        model.to(DEV)
        reset()
        print("back on Qwen2.5-0.5B, wikitext loss", round(mean_loss(passage_losses(E_B)), 4))
    except Exception:
        traceback.print_exc()
