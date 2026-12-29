"""Phase 1 extraction: per-text mean residuals (all 65 sites) and mean neuron activations (64 layers)
over token positions >= 50, for the 9,600 emotion stories and 1,200 neutral dialogues.
Resumable: progress is recorded in out/extract/done.npy."""
import os
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import W, load_model, log

EMOTIONS = ["afraid", "scared", "nervous", "angry", "annoyed", "disgusted", "sad", "embarrassed",
            "remorseful", "desperate", "bored", "lonely", "grateful", "joyful", "amused", "excited",
            "proud", "relieved", "surprised", "loving", "optimistic", "calm", "content", "peaceful"]
START = 50
MAX_LEN = 512
TOKEN_BUDGET = int(os.environ.get("TOKEN_BUDGET", 8192))
OUT = f"{W}/out/extract"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None


def split_of(topic):
    return "train" if topic < 70 else ("val" if topic < 80 else "test")


def build_manifest():
    con = sqlite3.connect(f"{W}/data/gemotions/data/stories.db")
    q = ("select id, emotion, topic_idx, story_idx, text from stories_clean where story_idx < 4 and emotion in (%s)"
         % ",".join("?" * len(EMOTIONS)))
    s = pd.DataFrame(con.execute(q, EMOTIONS).fetchall(), columns=["src_id", "emotion", "topic", "idx", "text"])
    s["kind"] = "story"
    n = sqlite3.connect(f"{W}/data/gemotions/data/neutral.db")
    d = pd.DataFrame(n.execute("select id, topic_idx, dialogue_idx, text from dialogues").fetchall(),
                     columns=["src_id", "topic", "idx", "text"])
    d["kind"] = "neutral"
    d["emotion"] = "neutral"
    m = pd.concat([s, d], ignore_index=True)
    m["split"] = m.topic.map(split_of)
    return m


def main():
    os.makedirs(OUT, exist_ok=True)
    mpath = f"{OUT}/manifest.parquet"
    if os.path.exists(mpath):
        m = pd.read_parquet(mpath)
    else:
        m = build_manifest()
    model, tok = load_model(gpu_gib=int(os.environ.get("GPU_GIB", 20)))
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if "n_tokens" not in m:
        enc = tok(m.text.tolist(), add_special_tokens=True, truncation=True, max_length=MAX_LEN)["input_ids"]
        m["n_tokens"] = [len(x) for x in enc]
        m.to_parquet(mpath)
    log("manifest", len(m), m.groupby(["kind", "split"]).size().to_dict(),
        "tokens median", int(m.n_tokens.median()), "short(<70)", int((m.n_tokens < 70).sum()))
    N = len(m)
    L = len(model.model.layers)
    H = model.config.hidden_size
    I = model.config.intermediate_size
    mode = "r+" if os.path.exists(f"{OUT}/neuron_mean.f16") else "w+"
    resid = np.lib.format.open_memmap(f"{OUT}/resid_mean.npy", mode=mode if mode == "r+" else "w+",
                                      dtype=np.float32, shape=(N, L + 1, H))
    resid_all = np.lib.format.open_memmap(f"{OUT}/resid_mean_alltok.npy", mode=mode if mode == "r+" else "w+",
                                          dtype=np.float32, shape=(N, L + 1, H))
    neur = np.memmap(f"{OUT}/neuron_mean.f16", dtype=np.float16, mode=mode, shape=(N, L, I))
    done = np.load(f"{OUT}/done.npy") if os.path.exists(f"{OUT}/done.npy") else np.zeros(N, bool)

    order = [i for i in np.argsort(m.n_tokens.values) if not done[i]]
    if LIMIT:
        order = order[::max(1, len(order) // LIMIT)][:LIMIT]
    batches, cur, cur_max = [], [], 0
    for i in order:
        n = int(m.n_tokens.iloc[i])
        if cur and max(cur_max, n) * (len(cur) + 1) > TOKEN_BUDGET:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        batches.append(cur)
    log("batches", len(batches), "texts", len(order))

    state = {}

    def resid_hook(li):
        def fn(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            h = h.float()
            w50, wall = state["w50"].to(h.device), state["wall"].to(h.device)
            state["r50"][li] = torch.einsum("bt,btd->bd", w50, h).cpu()
            state["rall"][li] = torch.einsum("bt,btd->bd", wall, h).cpu()
        return fn

    def act_hook(li):
        def fn(module, args):
            a = args[0].float()
            w50 = state["w50"].to(a.device)
            state["n50"][li] = torch.einsum("bt,bti->bi", w50, a).to(torch.float16).cpu()
        return fn

    hs = []
    for li, layer in enumerate(model.model.layers):
        hs.append(layer.register_forward_pre_hook(resid_hook(li), with_kwargs=True))
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(act_hook(li)))
    hs.append(model.model.norm.register_forward_pre_hook(resid_hook(L), with_kwargs=True))

    dev = model.model.embed_tokens.weight.device
    t0 = time.time()
    ntok = 0
    for bi, b in enumerate(batches):
        enc = tok(m.text.iloc[b].tolist(), add_special_tokens=True, truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        mask = enc.attention_mask.float()
        pos = torch.arange(mask.shape[1])[None].expand_as(mask)
        w50 = mask * (pos >= START)
        wall = mask * (pos >= 1)
        state.update(w50=w50 / w50.sum(1, keepdim=True).clamp_min(1), wall=wall / wall.sum(1, keepdim=True),
                     r50={}, rall={}, n50={})
        with torch.no_grad():
            model.model(input_ids=enc.input_ids.to(dev), attention_mask=enc.attention_mask.to(dev), use_cache=False)
        resid[b] = torch.stack([state["r50"][k] for k in range(L + 1)], 1).numpy()
        resid_all[b] = torch.stack([state["rall"][k] for k in range(L + 1)], 1).numpy()
        neur[b] = torch.stack([state["n50"][k] for k in range(L)], 1).numpy()
        done[b] = True
        ntok += int(mask.sum())
        if bi % 20 == 0 or bi == len(batches) - 1:
            np.save(f"{OUT}/done.npy", done)
            neur.flush()
            el = time.time() - t0
            log(f"batch {bi + 1}/{len(batches)} texts_done {int(done.sum())}/{N} tok/s {ntok / el:.0f} "
                f"eta_min {(len(batches) - bi - 1) * el / (bi + 1) / 60:.1f}")
    for h in hs:
        h.remove()
    resid.flush()
    resid_all.flush()
    neur.flush()
    np.save(f"{OUT}/done.npy", done)
    log("finished; done", int(done.sum()), "of", N)


if __name__ == "__main__":
    main()
