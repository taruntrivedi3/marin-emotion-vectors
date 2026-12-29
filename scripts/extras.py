"""Extra examples for the post: per-token emotion scores on held-out stories, steered continuations with the
emotion vectors, and continuations while pushing one neuron (L31-N20012). Settings match steer.py: vectors at
layer 36, strength 0.1 x the median residual norm, every position except the first token."""
import json, os, sys, time
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, VECTORS, MANIFEST, OUT = sys.argv[1:5]
LS, RN, ALPHA = 36, 2427.54443359375, 0.1
NL, NN, SCALE = 31, 20012, 1.730937004        # layer, neuron, its scale_abs_p999
torch.set_num_threads(int(os.environ.get("THREADS", 48)))
t0 = time.time()
log = lambda *a: print(f"{time.time()-t0:6.0f}s", *a, flush=True)
z = np.load(VECTORS); EMO = [str(e) for e in z["emotions"]]
V = torch.from_numpy(z["vectors"][LS]).float(); V = V / V.norm(dim=1, keepdim=True)
MU = torch.from_numpy(z["grand"][LS]).float()
tok = AutoTokenizer.from_pretrained(MODEL); tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
log("loaded"); layers = model.model.layers; res = {}

def save(): json.dump(res, open(OUT, "w"), indent=1)

# 1. token scores
m = pd.read_parquet(MANIFEST); m = m[(m.kind == "story") & (m.split == "test") & (m.n_tokens >= 90)]
pick = pd.concat([m[m.emotion == e].sort_values(["idx", "topic"]).head(4) for e in ["afraid", "joyful", "angry", "sad", "calm"]])
enc = tok(pick.text.tolist(), return_tensors="pt", padding=True, padding_side="right")
class Stop(Exception): pass
got = {}
def grab(mod, a, k): got["h"] = (a[0] if a else k["hidden_states"]).float(); raise Stop
hd = layers[LS].register_forward_pre_hook(grab, with_kwargs=True)
with torch.no_grad():
    try: model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, use_cache=False)
    except Stop: pass
hd.remove(); sc = (got["h"] - MU) @ V.T; res["stories"] = []
for i, r in enumerate(pick.itertuples()):
    n = int(enc.attention_mask[i].sum()); mean = sc[i, 50:n].mean(0)
    res["stories"].append(dict(src_id=int(r.src_id), emotion=r.emotion, topic=int(r.topic), guess=EMO[int(mean.argmax())],
        tokens=[tok.decode([t]) for t in enc.input_ids[i, :n].tolist()], scores=sc[i, :n].round(decimals=2).tolist()))
res["emotions"] = EMO; save(); log("stories", [(s["emotion"], s["guess"]) for s in res["stories"]])

# 2 and 3. generation; each row has its own vector push and neuron value
STATE = {}
def mask_for(T): return STATE["mask"] if STATE["mask"].shape[1] == T else torch.ones(STATE["mask"].shape[0], T, dtype=torch.bool)
def h_res(mod, a, k):
    h = a[0] if a else k["hidden_states"]
    h = h + (STATE["dv"][:, None, :] * mask_for(h.shape[1])[:, :, None]).to(h.dtype)
    if a: return (h,) + tuple(a[1:]), k
    k["hidden_states"] = h; return a, k
def h_neu(mod, a):
    x = a[0].clone(); w = mask_for(x.shape[1]) & ~torch.isnan(STATE["nv"])[:, None]
    x[:, :, NN] = torch.where(w, STATE["nv"][:, None].to(x.dtype), x[:, :, NN]); return (x,)
layers[LS].register_forward_pre_hook(h_res, with_kwargs=True); layers[NL].mlp.down_proj.register_forward_pre_hook(h_neu)
OPEN = ["When she opened the letter, she", "The house at the end of the street was", "He looked at the results and felt",
        "After the phone call, Maria felt", "As the train pulled away, she felt", "At the end of the day, they all felt"]
NP = ["At the end of the day, she sat down on the couch and felt", "He looked at the letter on the table and felt",
      "When the door closed behind her, she suddenly felt", "Walking home through the park that evening, he felt",
      "After the phone call ended, she sat quietly and felt", "Standing at the window, he watched the street and felt",
      "As the train pulled out of the station, she felt", "He read the message one more time and felt",
      "Lying in bed that night, she thought about the day and felt", "When he saw his reflection in the mirror, he felt"]
rows = [(p, e, None) for p in OPEN for e in [None, "afraid", "desperate", "calm", "joyful", "angry", "sad"]]
rows += [(p, None, k) for p in NP for k in [None, 4, 8, 16]]
def setup(rows):
    e = tok([r[0] for r in rows], return_tensors="pt", padding=True, padding_side="left")
    first = e.attention_mask.argmax(1); mk = e.attention_mask.bool(); mk[torch.arange(len(rows)), first] = False
    STATE.update(mask=mk, dv=torch.stack([V[EMO.index(r[1])] * ALPHA * RN if r[1] else torch.zeros(V.shape[1]) for r in rows]),
                 nv=torch.tensor([float("nan") if r[2] is None else r[2] * SCALE for r in rows]))
    return e
# check against the logged run: next-word effect of the neuron at k=4
sub = [r for r in rows if r[0] in NP]; e = setup(sub)
with torch.no_grad(): lp = torch.log_softmax(model(**e, use_cache=False, logits_to_keep=1).logits[:, -1].float(), -1)
W = [" hopeless", " worthless", " useless", " empty"]; ids = [tok(w, add_special_tokens=False).input_ids[0] for w in W]
lp = lp[:, ids].view(len(NP), 4, 4); d = lp[:, 1:] - lp[:, :1]
res["neuron_effect"] = {f"k={k}": dict(mean=float(d[:, i].mean()), per_word=dict(zip(W, d[:, i].mean(0).tolist()))) for i, k in enumerate([4, 8, 16])}
save(); log("neuron next-word effect (logged at k=4, last token only: +0.222)", res["neuron_effect"])
e = setup(rows)
with torch.no_grad(): out = model.generate(**e, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
res["gen"] = [dict(prompt=r[0], steer=r[1], k=r[2], text=tok.decode(o[e.input_ids.shape[1]:], skip_special_tokens=True)) for r, o in zip(rows, out)]
save(); log("done")
