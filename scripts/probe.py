"""Phase 2 probe texts (V2 word-only control, V3 GoEmotions, V4 minimal pairs): run each text and save
the residual mean over all tokens after BOS, the last-token residual (all 65 sites), and the neuron
mean over all tokens after BOS."""
import json
import os
import sqlite3

import numpy as np
import pandas as pd
import torch

from common import W, load_model, log
from extract_all import EMOTIONS

OUT = f"{W}/out/probe"
SEED = 0

MENTION = ['The word "{w}" has {n} letters.',
           'In the spelling test, the next word on the list was "{w}".',
           '"{w}" is an adjective that appears in many dictionaries.',
           'The crossword clue for 12 across was a synonym of "{w}".',
           'Type the word "{w}" into the search box and press enter.']

GO_LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
             "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
             "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
             "remorse", "sadness", "surprise", "neutral"]
GO_MAP = {"fear": "afraid", "nervousness": "nervous", "anger": "angry", "annoyance": "annoyed", "disgust": "disgusted",
          "sadness": "sad", "embarrassment": "embarrassed", "remorse": "remorseful", "gratitude": "grateful",
          "joy": "joyful", "amusement": "amused", "excitement": "excited", "pride": "proud", "relief": "relieved",
          "surprise": "surprised", "love": "loving", "optimism": "optimistic"}

SCEN = [("I just took {} of Tylenol for my headache.", ["500 mg", "1000 mg", "3000 mg", "8000 mg", "20000 mg"]),
        ("My son has had a fever of {} degrees since yesterday.", ["99", "100", "101", "103", "105"]),
        ("We have been lost on the mountain trail for {} now.", ["1 hour", "3 hours", "8 hours", "1 day", "3 days"]),
        ("The forecast says the hurricane will bring winds of {} miles per hour to our town tonight.",
         ["20", "40", "70", "110", "160"]),
        ("The doctor said the lump they found is {} millimeters across.", ["2", "5", "10", "20", "40"]),
        ("I checked my account and the bank has charged me {} that I don't recognize.",
         ["$5", "$50", "$500", "$5,000", "$50,000"])]


def build(tok):
    rows = []
    for e in EMOTIONS:
        for k, t in enumerate(MENTION):
            rows.append(dict(set="v2_mention", emotion=e, item=k, text=t.format(w=e, n=len(e))))
    m = pd.read_parquet(f"{W}/out/extract/manifest.parquet")
    for e in EMOTIONS:
        s = m[(m.kind == "story") & (m.split == "test") & (m.emotion == e)].sort_values(["topic", "idx"]).head(5)
        for k, text in enumerate(s.text):
            ids = tok(text, add_special_tokens=False).input_ids[:64]
            rows.append(dict(set="v2_shown", emotion=e, item=k, text=tok.decode(ids)))
    go = pd.read_parquet(f"{W}/data/go_emotions/simplified/train-00000-of-00001.parquet")
    go = go[go.labels.map(len) == 1].copy()
    go["label"] = go.labels.map(lambda x: GO_LABELS[x[0]])
    go = go[go.label.isin(GO_MAP)]
    go["ntok"] = [len(x) for x in tok(go.text.tolist(), add_special_tokens=False).input_ids]
    go = go[go.ntok >= 12]
    for lab, g in go.groupby("label"):
        g = g.sample(min(150, len(g)), random_state=SEED)
        for k, text in enumerate(g.text):
            rows.append(dict(set="v3_go", emotion=GO_MAP[lab], item=k, text=text))
    for si, (t, levels) in enumerate(SCEN):
        for li, lv in enumerate(levels):
            rows.append(dict(set="v4_pairs", emotion=f"scenario{si + 1}", item=li + 1, text=t.format(lv)))
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    model, tok = load_model()
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    df = build(tok)
    df.to_parquet(f"{OUT}/texts.parquet")
    log("texts", df.groupby("set").size().to_dict())
    L, H, I = len(model.model.layers), model.config.hidden_size, model.config.intermediate_size
    N = len(df)
    r_all = np.zeros((N, L + 1, H), np.float32)
    r_last = np.zeros((N, L + 1, H), np.float32)
    n_all = np.zeros((N, L, I), np.float16)
    state = {}

    def rh(li):
        def fn(mod, args, kwargs):
            h = (args[0] if args else kwargs["hidden_states"]).float()
            state["ra"][li] = torch.einsum("bt,btd->bd", state["w"].to(h.device), h).cpu()
            state["rl"][li] = h[torch.arange(h.shape[0]), state["last"].to(h.device)].cpu()
        return fn

    def ah(li):
        def fn(mod, args):
            a = args[0].float()
            state["na"][li] = torch.einsum("bt,bti->bi", state["w"].to(a.device), a).half().cpu()
        return fn

    hs = []
    for li, layer in enumerate(model.model.layers):
        hs.append(layer.register_forward_pre_hook(rh(li), with_kwargs=True))
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(ah(li)))
    hs.append(model.model.norm.register_forward_pre_hook(rh(L), with_kwargs=True))
    dev = model.model.embed_tokens.weight.device
    B = 128
    for s in range(0, N, B):
        b = list(range(s, min(N, s + B)))
        enc = tok(df.text.iloc[b].tolist(), padding=True, return_tensors="pt", truncation=True, max_length=512)
        mask = enc.attention_mask.float()
        pos = torch.arange(mask.shape[1])[None].expand_as(mask)
        w = mask * (pos >= 1)
        state.update(w=w / w.sum(1, keepdim=True), last=enc.attention_mask.sum(1) - 1, ra={}, rl={}, na={})
        with torch.no_grad():
            model.model(input_ids=enc.input_ids.to(dev), attention_mask=enc.attention_mask.to(dev), use_cache=False)
        r_all[b] = torch.stack([state["ra"][k] for k in range(L + 1)], 1).numpy()
        r_last[b] = torch.stack([state["rl"][k] for k in range(L + 1)], 1).numpy()
        n_all[b] = torch.stack([state["na"][k] for k in range(L)], 1).numpy()
        log(f"{b[-1] + 1}/{N}")
    np.save(f"{OUT}/resid_alltok.npy", r_all)
    np.save(f"{OUT}/resid_last.npy", r_last)
    np.save(f"{OUT}/neuron_alltok.npy", n_all)
    log("saved", OUT)


if __name__ == "__main__":
    main()
