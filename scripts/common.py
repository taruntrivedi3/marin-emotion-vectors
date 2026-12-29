import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Working folder for data/, models/ and out/. Defaults to the root of this repo.
W = os.environ.get("W", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BF16_DIR = f"{W}/models/marin-32b-bf16"
REPO = "marin-community/marin-32b-base"
REV = "f19b346615212ff9a6d92c10861a9cdb100cbf97"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_model(gpu_gib=20, cpu_gib=150):
    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        BF16_DIR,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: f"{gpu_gib}GiB", 1: f"{gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"},
        attn_implementation="sdpa",
    )
    model.eval()
    tok = AutoTokenizer.from_pretrained(BF16_DIR)
    where = {}
    for name, dev in model.hf_device_map.items():
        where[str(dev)] = where.get(str(dev), 0) + 1
    log(f"loaded in {time.time() - t:.0f}s; modules per device: {where}")
    return model, tok


@torch.no_grad()
def capture(model, input_ids):
    """Run one sequence; return resid_pre for layers 0..63 plus the final-norm input (index 64),
    and MLP neuron activations act = silu(gate) * up (the input to down_proj) for layers 0..63."""
    layers = model.model.layers
    n = len(layers)
    resid = [None] * (n + 1)
    acts = [None] * n
    handles = []

    def resid_hook(i):
        def fn(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            resid[i] = h[0].to("cpu", torch.float16)
        return fn

    def act_hook(i):
        def fn(module, args):
            acts[i] = args[0][0].to("cpu", torch.float16)
        return fn

    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_pre_hook(resid_hook(i), with_kwargs=True))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(act_hook(i)))
    handles.append(model.model.norm.register_forward_pre_hook(resid_hook(n), with_kwargs=True))
    try:
        dev = model.model.embed_tokens.weight.device
        out = model(input_ids=input_ids.to(dev), use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(resid), torch.stack(acts), out.logits[0, -1].float().cpu()
