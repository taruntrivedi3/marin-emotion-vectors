import json
import os

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import BF16_DIR, REPO, REV, log

src = snapshot_download(REPO, revision=REV, local_files_only=True)
log("source", src)
model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16, device_map="cpu")
log("loaded; dtype", next(model.parameters()).dtype, "params", sum(p.numel() for p in model.parameters()))
os.makedirs(BF16_DIR, exist_ok=True)
model.save_pretrained(BF16_DIR, max_shard_size="5GB", safe_serialization=True)
AutoTokenizer.from_pretrained(src).save_pretrained(BF16_DIR)
with open(f"{BF16_DIR}/SOURCE.json", "w") as f:
    json.dump({"repo": REPO, "revision": REV, "converted": "fp32 -> bf16 via transformers"}, f)
log("saved", BF16_DIR)
