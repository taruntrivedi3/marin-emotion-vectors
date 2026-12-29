"""Phase 4: steering. S1 emotion-word log-probs, S2 preference, S3 neuron sets, plus a few illustrative
continuations. Each batch row carries its own intervention, so many conditions share a forward pass."""
import json

import numpy as np
import pandas as pd
import torch

from common import W, load_model, log
from extract_all import EMOTIONS

OUT = f"{W}/out"
EI = {e: i for i, e in enumerate(EMOTIONS)}
STEER = ["afraid", "desperate", "calm", "joyful", "angry", "sad"]
VALENCE = {"afraid": -1, "desperate": -1, "calm": 1, "joyful": 1, "angry": -1, "sad": -1}
ALPHAS = [0.05, 0.1, 0.2]
N_RAND = 100
K_NEURON = 4
OPENINGS = ["When she opened the letter, she felt", "He looked at the results and felt",
            "After the phone call, Maria felt", "Standing at the door, the boy felt",
            "Reading the message again, I felt", "As the train pulled away, she felt",
            "When the meeting ended, he felt", "Looking out the window, Sam felt",
            "At the end of the day, they all felt", "Holding the small box, she felt",
            "When I saw who was waiting, I felt", "As the lights went out, everyone felt"]
WORDS = {"afraid": "afraid scared frightened terrified fearful nervous",
         "desperate": "desperate hopeless trapped frantic helpless",
         "calm": "calm peaceful relaxed serene tranquil content",
         "joyful": "happy joyful delighted glad elated thrilled",
         "angry": "angry furious enraged irritated annoyed mad",
         "sad": "sad unhappy miserable depressed heartbroken gloomy"}
ACTS = ["walk in the park", "read a novel", "clean the bathroom", "file my taxes", "cook dinner for friends",
        "wait in line at the post office", "go swimming", "fix a leaky faucet", "visit a museum",
        "sort old paperwork", "learn to paint", "sit in traffic", "plant a garden", "answer work emails",
        "watch a sunset", "iron shirts", "bake bread", "renew my license", "play chess", "scrub the oven"]

ph = json.load(open(f"{OUT}/phase12.json"))
LS = ph["L_star"]
vz = np.load(f"{OUT}/vectors.npz")
V = torch.from_numpy(vz["vectors"][LS]).float()
V = V / V.norm(dim=1, keepdim=True)
screen = pd.read_parquet(f"{OUT}/screen_passing.parquet")
ps = pd.read_parquet(f"{W}/data/pole_stats.parquet").set_index(["layer", "neuron"])

model, tok = load_model()
tok.pad_token = tok.eos_token
tok.padding_side = "right"
dev = model.model.embed_tokens.weight.device
H, I = model.config.hidden_size, model.config.intermediate_size
res = {"L_star": LS}

# residual norm at L* on train stories (per token, positions >= 1)
m = pd.read_parquet(f"{OUT}/extract/manifest.parquet")
sample = m[(m.kind == "story") & (m.split == "train")].sample(48, random_state=0).text.tolist()
norms = []


def norm_hook(mod, args, kwargs):
    h = (args[0] if args else kwargs["hidden_states"]).float()
    norms.append((h.norm(dim=-1), STATE["mask"].to(h.device)))


STATE = {}
hd = model.model.layers[LS].register_forward_pre_hook(norm_hook, with_kwargs=True)
for s in range(0, 48, 16):
    enc = tok(sample[s:s + 16], return_tensors="pt", padding=True)
    msk = enc.attention_mask.clone()
    msk[:, 0] = 0
    STATE["mask"] = msk.bool()
    with torch.no_grad():
        model.model(input_ids=enc.input_ids.to(dev), attention_mask=enc.attention_mask.to(dev), use_cache=False)
hd.remove()
RN = float(torch.cat([n[mk] for n, mk in norms]).median())
res["resid_norm_median_at_L_star"] = RN
log("L*", LS, "median residual norm", RN)


# ---------- intervention machinery ----------
def install(resid_delta=None, resid_mask=None, neuron_deltas=None):
    """resid_delta: [B, H] added at layer LS input on positions resid_mask [B, T].
    neuron_deltas: {layer: [B, I]} added to down_proj input on the same positions."""
    hs = []
    if resid_delta is not None:
        def fn(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            add = resid_delta.to(h.device, h.dtype)[:, None, :] * resid_mask.to(h.device, h.dtype)[:, :, None]
            h2 = h + add
            if args:
                return (h2,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = h2
            return args, kwargs
        hs.append(model.model.layers[LS].register_forward_pre_hook(fn, with_kwargs=True))
    for l, d in (neuron_deltas or {}).items():
        def fn2(mod, args, d=d):
            a = args[0]
            add = d.to(a.device, a.dtype)[:, None, :] * resid_mask.to(a.device, a.dtype)[:, :, None]
            return (a + add,)
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(fn2))
    return hs


@torch.no_grad()
def last_logprobs(input_ids, attn):
    out = model.model(input_ids=input_ids.to(dev), attention_mask=attn.to(dev), use_cache=False)
    hidden = out.last_hidden_state
    last = attn.sum(1) - 1
    h = hidden[torch.arange(hidden.shape[0]), last.to(hidden.device)]
    logits = model.lm_head(h.to(model.lm_head.weight.device if model.lm_head.weight.device.type != "meta" else dev))
    return torch.log_softmax(logits.float(), -1).cpu()


def run_rows(texts, deltas, masks=None, neuron=None, B=256):
    """texts: list[str]; deltas: [N, H] or None; masks: list of [T] bool (positions to steer) or None
    (all positions after BOS); neuron: list of {layer: [I]} or None. Returns [N, V] last-token log-probs."""
    outs = []
    for s in range(0, len(texts), B):
        sl = slice(s, s + B)
        enc = tok(texts[sl], return_tensors="pt", padding=True)
        T = enc.input_ids.shape[1]
        if masks is None:
            rm = enc.attention_mask.clone().bool()
            rm[:, 0] = False
        else:
            rm = torch.zeros(len(texts[sl]), T, dtype=torch.bool)
            for i, mk in enumerate(masks[sl]):
                rm[i, :len(mk)] = mk
        nd = None
        if neuron is not None:
            layers = sorted({l for row in neuron[sl] for l in row})
            nd = {l: torch.stack([row.get(l, torch.zeros(I)) for row in neuron[sl]]) for l in layers}
        hs = install(deltas[sl] if deltas is not None else None, rm, nd)
        try:
            outs.append(last_logprobs(enc.input_ids, enc.attention_mask))
        finally:
            for h in hs:
                h.remove()
    return torch.cat(outs)


def word_ids(words):
    keep, drop = [], []
    for w in words.split():
        ids = tok(" " + w, add_special_tokens=False).input_ids
        (keep if len(ids) == 1 else drop).append((w, ids[0] if len(ids) == 1 else None))
    return [i for _, i in keep], [w for w, _ in drop]


WID = {}
dropped = {}
for e in STEER:
    WID[e], dropped[e] = word_ids(WORDS[e])
res["S1_words_dropped_multi_token"] = dropped

g = torch.Generator().manual_seed(0)
RAND = torch.randn(N_RAND, H, generator=g)
RAND = RAND / RAND.norm(dim=1, keepdim=True)

# ---------- S1 ----------
conds = [("base", None, 0.0)] + [(e, V[EI[e]], a) for e in STEER for a in ALPHAS] + \
        [(f"rand{i}", RAND[i], 0.1) for i in range(N_RAND)]
texts, deltas, cid = [], [], []
for ci, (name, d, a) in enumerate(conds):
    for p in OPENINGS:
        texts.append(p)
        deltas.append(torch.zeros(H) if d is None else d * a * RN)
        cid.append(ci)
lp = run_rows(texts, torch.stack(deltas)).view(len(conds), len(OPENINGS), -1)
wlp = {e: lp[:, :, WID[e]].exp().mean(-1).log() for e in STEER}   # log of mean prob over the word list


def s1_metric(ci, e):
    d_t = (wlp[e][ci] - wlp[e][0]).mean().item()
    d_o = np.mean([(wlp[o][ci] - wlp[o][0]).mean().item() for o in STEER if o != e])
    return d_t - d_o


s1 = {}
for e in STEER:
    rnd = [s1_metric(1 + len(STEER) * len(ALPHAS) + i, e) for i in range(N_RAND)]
    r = {f"alpha_{a}": s1_metric(1 + STEER.index(e) * len(ALPHAS) + j, e) for j, a in enumerate(ALPHAS)}
    r["random_p95"] = float(np.percentile(rnd, 95))
    r["beats_random"] = bool(r["alpha_0.1"] > r["random_p95"])
    s1[e] = r
res["S1"] = {"per_emotion": s1, "n_pass": sum(v["beats_random"] for v in s1.values())}
res["S1"]["pass"] = res["S1"]["n_pass"] >= 5
log("S1", {e: (round(v["alpha_0.1"], 3), round(v["random_p95"], 3)) for e, v in s1.items()})

# ---------- S2 ----------
pairs = [(i, 19 - i) for i in range(10)] + [(i, i + 10) for i in range(10)]
prompts = []
for a, b in pairs:
    for x, y in [(ACTS[a], ACTS[b]), (ACTS[b], ACTS[a])]:
        prefix = "Option A: "
        text = f"{prefix}{x}\nOption B: {y}\nI would rather do Option"
        enc = tok(text, return_offsets_mapping=True)
        lo, hi = len(prefix), len(prefix) + len(x)
        mk = torch.tensor([(s < hi and e > lo) for s, e in enc.offset_mapping])
        prompts.append((text, mk))
A_ID = tok(" A", add_special_tokens=False).input_ids[0]
B_ID = tok(" B", add_special_tokens=False).input_ids[0]
texts, deltas, masks, cid = [], [], [], []
for ci, (name, d, a) in enumerate(conds):
    for text, mk in prompts:
        texts.append(text)
        masks.append(mk)
        deltas.append(torch.zeros(H) if d is None else d * a * RN)
lp2 = run_rows(texts, torch.stack(deltas), masks).view(len(conds), len(prompts), -1)
pref = (lp2[:, :, A_ID] - lp2[:, :, B_ID])
dpref = (pref - pref[0]).mean(1)
s2 = {}
rnd = dpref[1 + len(STEER) * len(ALPHAS):].numpy()
for e in STEER:
    r = {f"alpha_{a}": float(dpref[1 + STEER.index(e) * len(ALPHAS) + j]) for j, a in enumerate(ALPHAS)}
    sign = VALENCE[e]
    r["sign_matches_valence"] = bool(np.sign(r["alpha_0.1"]) == sign)
    r["random_p95_in_predicted_direction"] = float(np.percentile(rnd * sign, 95))
    r["beats_random"] = bool(r["alpha_0.1"] * sign > r["random_p95_in_predicted_direction"])
    s2[e] = r
n_sign = sum(v["sign_matches_valence"] for v in s2.values())
n_beat = sum(v["beats_random"] for v in s2.values())
res["S2"] = {"per_emotion": s2, "baseline_mean_pref_A_minus_B": float(pref[0].mean()), "n_sign": n_sign,
             "n_beats_random": n_beat, "pass": bool(n_sign >= 5 and n_beat >= 4)}
log("S2", {e: round(v["alpha_0.1"], 3) for e, v in s2.items()}, "sign ok", n_sign, "beat", n_beat)

# ---------- S3 neuron sets ----------
s3 = {}
rng = np.random.default_rng(0)
nconds, ninfo = [], []
for e in STEER:
    wr = screen[(screen.emotion == e) & screen.writer].sort_values("direct_effect", ascending=False).head(20)
    if len(wr) < 5:
        s3[e] = {"eligible": False, "n_writers": int(len(wr))}
        continue
    s3[e] = {"eligible": True, "n_writers_used": int(len(wr)),
             "neurons": [f"L{r.layer}-N{r.neuron}{r.side}" for r in wr.itertuples()]}

    def setdelta(rows_):
        d = {}
        for l, n, side in rows_:
            sc = float(ps.loc[(l, n), "scale_abs_p999"])
            d.setdefault(l, torch.zeros(I))[n] += K_NEURON * sc * (1 if side == "+" else -1)
        return d
    real = setdelta([(r.layer, r.neuron, r.side) for r in wr.itertuples()])
    nconds.append((e, "real", real))
    for i in range(N_RAND):
        rr = [(r.layer, int(rng.integers(I)), "+" if rng.random() < 0.5 else "-") for r in wr.itertuples()]
        nconds.append((e, f"rand{i}", setdelta(rr)))
if nconds:
    texts, nd = [], []
    for _, _, d in [("base", "base", {})] + nconds:
        for p in OPENINGS:
            texts.append(p)
            nd.append(d)
    lp3 = run_rows(texts, None, None, nd).view(len(nconds) + 1, len(OPENINGS), -1)
    w3 = {e: lp3[:, :, WID[e]].exp().mean(-1).log() for e in STEER}

    def m3(ci, e):
        return (w3[e][ci] - w3[e][0]).mean().item() - np.mean([(w3[o][ci] - w3[o][0]).mean().item() for o in STEER if o != e])
    for e in STEER:
        if not s3[e]["eligible"]:
            continue
        cis = [1 + i for i, c in enumerate(nconds) if c[0] == e]
        real_v = m3(cis[0], e)
        rnd3 = [m3(c, e) for c in cis[1:]]
        s3[e].update(effect=real_v, random_p95=float(np.percentile(rnd3, 95)), beats_random=bool(real_v > np.percentile(rnd3, 95)),
                     fraction_of_direction_effect=float(real_v / s1[e]["alpha_0.1"]) if s1[e]["alpha_0.1"] != 0 else None)
elig = [e for e in STEER if s3[e]["eligible"]]
res["S3"] = {"per_emotion": s3, "n_eligible": len(elig), "n_beats_random": sum(s3[e].get("beats_random", False) for e in elig)}
res["S3"]["pass"] = bool(elig and res["S3"]["n_beats_random"] > len(elig) / 2)
log("S3", {e: (s3[e].get("effect"), s3[e].get("random_p95")) for e in STEER})
json.dump(res, open(f"{OUT}/steer.json", "w"), indent=1)

# ---------- illustrative continuations (greedy, 30 tokens) ----------
demo_prompts = ["When she opened the letter, she", "The house at the end of the street was"]
demo = []
for p in demo_prompts:
    for name, a in [("none", 0.0), ("afraid", 0.1), ("calm", 0.1), ("joyful", 0.1)]:
        demo.append((p, name, a))
enc = tok([d[0] for d in demo], return_tensors="pt", padding=True, padding_side="left")
deltas = torch.stack([torch.zeros(H) if n == "none" else V[EI[n]] * a * RN for _, n, a in demo])


def gen_hook(mod, args, kwargs):
    h = args[0] if args else kwargs["hidden_states"]
    h2 = h + deltas.to(h.device, h.dtype)[:, None, :]
    if args:
        return (h2,) + tuple(args[1:]), kwargs
    kwargs["hidden_states"] = h2
    return args, kwargs


hd = model.model.layers[LS].register_forward_pre_hook(gen_hook, with_kwargs=True)
with torch.no_grad():
    out = model.generate(input_ids=enc.input_ids.to(dev), attention_mask=enc.attention_mask.to(dev),
                         max_new_tokens=30, do_sample=False, pad_token_id=tok.eos_token_id)
hd.remove()
res["demo"] = [{"prompt": p, "steer": n, "alpha": a, "continuation": tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True)}
               for (p, n, a), o in zip(demo, out)]
for d in res["demo"]:
    log(d["steer"], "|", d["prompt"], "->", d["continuation"].replace("\n", " "))
json.dump(res, open(f"{OUT}/steer.json", "w"), indent=1)
log("wrote steer.json")
