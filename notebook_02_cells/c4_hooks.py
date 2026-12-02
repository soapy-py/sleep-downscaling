# ===== Step 4: what layers 2 and 3 write into residual dimensions 490 and 62, with and without capping =====
DIMS = globals().get("DIMS", (490, 62))

@torch.no_grad()
def act_stats(passages):
    model.eval()
    mlp_out = {}
    hooks = [model.model.layers[L].mlp.register_forward_hook(
                 lambda mod, inp, out, L=L: mlp_out.__setitem__(L, out.detach())) for L in (2, 3)]
    acc = {}
    try:
        for t in passages:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
            hs = model(ids, output_hidden_states=True).hidden_states   # hs[L + 1] = stream after layer L
            for L in (2, 3):
                acc.setdefault(f"resid_after_L{L}_all_dims", []).append(hs[L + 1][0].abs().mean(1).float().cpu())
                for d in DIMS:
                    acc.setdefault(f"resid_after_L{L}_dim{d}", []).append(hs[L + 1][0, :, d].float().cpu())
                    acc.setdefault(f"mlp_write_L{L}_dim{d}", []).append(mlp_out[L][0, :, d].float().cpu())
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for k, v in acc.items():
        v = torch.cat(v)
        out[k] = {"mean": v.mean().item(), "mean_abs": v.abs().mean().item(), "max_abs": v.abs().max().item(),
                  "first_token_mean": float(np.mean([x[0].item() for x in acc[k]]))}
    return out

try:
    hook_passages = E_B[:10]
    hook_out = {}
    for cname, layers in (("baseline", ()), ("cap_L2", (2,)), ("cap_L3", (3,)), ("cap_L2_L3", (2, 3))):
        reset()
        for L in layers:
            shape_shrink("cap", 0.999, only=f"layers.{L}.mlp.down_proj")
        hook_out[cname] = {"wikitext_loss": mean_loss(passage_losses(E_B)), "acts": act_stats(hook_passages)}
        print(cname, "| wikitext loss", round(hook_out[cname]["wikitext_loss"], 4))
        for k, v in hook_out[cname]["acts"].items():
            print(f"   {k:28s} mean {v['mean']:10.3f}  mean|x| {v['mean_abs']:10.3f}  max|x| {v['max_abs']:10.3f}  "
                  f"first token {v['first_token_mean']:10.3f}")
    reset()
    json.dump(hook_out, open(f"{OUT}/layer2_3_hooks.json", "w"), indent=1)
    print("step 4 finished")
except Exception:
    traceback.print_exc()
