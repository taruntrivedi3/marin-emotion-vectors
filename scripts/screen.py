"""Phase 3: emotion-neuron screen over all 64 x 27,648 neurons (both sides), with shuffled-label nulls,
the looseness gate, the named negative control, writer/reader classification and the word-only check."""
import json

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from common import BF16_DIR, W, log
from extract_all import EMOTIONS

OUT = f"{W}/out"
E = len(EMOTIONS)
EI = {e: i for i, e in enumerate(EMOTIONS)}
SYN = {"afraid": "scared", "scared": "afraid", "calm": "peaceful", "peaceful": "calm"}
L, I = 64, 27648
GATE = int(0.001 * L * I * 2)
CONTROL = (47, 26485)

m = pd.read_parquet(f"{OUT}/extract/manifest.parquet")
st = ((m.kind == "story") & (m.n_tokens >= 70)).values
idx = np.where(st)[0]
lab_all = m.emotion.map(EI).values[idx].astype(int)
spl = m.split.values[idx]
log("loading neuron means into RAM")
NM = np.fromfile(f"{OUT}/extract/neuron_mean.f16", dtype=np.float16).reshape(len(m), L, I)
vec = np.load(f"{OUT}/vectors.npz")["vectors"].astype(np.float32)
vhat = vec / np.linalg.norm(vec, axis=2, keepdims=True)
ph = json.load(open(f"{OUT}/phase12.json"))

with open(f"{BF16_DIR}/model.safetensors.index.json") as f:
    wmap = json.load(f)["weight_map"]


def down_w(l):
    name = f"model.layers.{l}.mlp.down_proj.weight"
    with safe_open(f"{BF16_DIR}/{wmap[name]}", "pt") as f:
        return f.get_tensor(name).float()


def stats(A, lab, mask):
    """Per-emotion mean, var, n on rows in mask. A: [n, I] float32 torch."""
    mu = torch.zeros(E, I)
    var = torch.zeros(E, I)
    n = torch.zeros(E)
    for k in range(E):
        r = A[torch.from_numpy(mask & (lab == k))]
        n[k] = r.shape[0]
        mu[k] = r.mean(0)
        var[k] = r.var(0)
    tot_n = n.sum()
    tot_mu = (mu * n[:, None]).sum(0) / tot_n
    tot_ss = ((var * (n[:, None] - 1)) + n[:, None] * (mu - tot_mu) ** 2).sum(0)
    return mu, var, n, tot_mu, tot_ss, tot_n


def cohen(mu, var, n, tot_mu, tot_ss, tot_n):
    nr = tot_n - n
    mu_r = (tot_mu * tot_n - mu * n[:, None]) / nr[:, None]
    ss_e = var * (n[:, None] - 1)
    ss_r = tot_ss - ss_e - n[:, None] * (mu - tot_mu) ** 2 - nr[:, None] * (mu_r - tot_mu) ** 2
    sd = torch.sqrt((ss_e + ss_r.clamp_min(0)) / (tot_n - 2)).clamp_min(1e-6)
    return (mu - mu_r) / sd


def select(A, lab):
    tr, te = spl == "train", spl == "test"
    s_tr, s_te = stats(A, lab, tr), stats(A, lab, te)
    d_tr, d_te = cohen(*s_tr), cohen(*s_te)
    mu_tr, mu_te = s_tr[0], s_te[0]
    # extremeness on test, ignoring synonym partner
    is_max = torch.zeros(E, I, dtype=torch.bool)
    is_min = torch.zeros(E, I, dtype=torch.bool)
    for k, e in enumerate(EMOTIONS):
        others = [j for j in range(E) if j != k and EMOTIONS[j] != SYN.get(e)]
        is_max[k] = mu_te[k] > mu_te[others].max(0).values
        is_min[k] = mu_te[k] < mu_te[others].min(0).values
    plus = (d_tr >= 1.0) & (mu_tr > 0) & (d_te >= 0.5) & is_max
    minus = (d_tr <= -1.0) & (mu_tr < 0) & (d_te <= -0.5) & is_min
    return plus, minus, d_tr, d_te, mu_tr, mu_te


rng = np.random.default_rng(0)
perms = [rng.permutation(lab_all) for _ in range(3)]
rows, null_counts, ctrl = [], np.zeros((3, E), int), {}
de_top = {}
for l in range(L):
    A = torch.from_numpy(NM[idx, l, :].astype(np.float32))
    plus, minus, d_tr, d_te, mu_tr, mu_te = select(A, lab_all)
    Wd = down_w(l)
    v_next = torch.from_numpy(vhat[l + 1])
    proj = v_next @ Wd                      # [E, I]: unit write of each neuron along each emotion vector
    de = mu_tr * proj                       # direct effect toward v_e, mean activation on emotion e
    thr = torch.quantile(de, 0.99, dim=1)
    for k in range(E):
        for side, sel in [("+", plus[k]), ("-", minus[k])]:
            for n in torch.where(sel)[0].tolist():
                rows.append(dict(emotion=EMOTIONS[k], layer=l, neuron=n, side=side, d_train=d_tr[k, n].item(),
                                 d_test=d_te[k, n].item(), mean_e_train=mu_tr[k, n].item(),
                                 mean_e_test=mu_te[k, n].item(), direct_effect=de[k, n].item(),
                                 writer=bool(de[k, n] > 0 and de[k, n] >= thr[k])))
    if l == CONTROL[0]:
        n = CONTROL[1]
        ctrl = {"neuron": f"L{l}-N{n}", "passes_plus": [EMOTIONS[k] for k in range(E) if plus[k, n]],
                "passes_minus": [EMOTIONS[k] for k in range(E) if minus[k, n]],
                "max_abs_d_train": float(d_tr[:, n].abs().max())}
    for p, perm in enumerate(perms):
        pp, mm, *_ = select(A, perm)
        null_counts[p] += (pp.sum(1) + mm.sum(1)).numpy()
    log(f"layer {l}: passing sides {int(plus.sum() + minus.sum())}; running total {len(rows)}")

df = pd.DataFrame(rows)
df.to_parquet(f"{OUT}/screen_passing.parquet")
real = df.groupby("emotion").size().reindex(EMOTIONS, fill_value=0)
null_mean = null_counts.mean(0)
summary = {"n_passing": len(df), "n_writers": int(df.writer.sum()) if len(df) else 0,
           "per_emotion": {e: {"passing": int(real[e]), "writers": int(df[(df.emotion == e) & df.writer].shape[0]) if len(df) else 0,
                               "null_mean": float(null_mean[EI[e]]), "void_by_gate": bool(real[e] > GATE)}
                           for e in EMOTIONS},
           "null_total_mean": float(null_counts.sum(1).mean()), "gate_per_emotion": GATE,
           "real_over_null": float(len(df) / max(null_counts.sum(1).mean(), 1e-9)),
           "named_control": ctrl}
summary["pass_null_10x"] = bool(len(df) >= 10 * null_counts.sum(1).mean())
summary["control_fails_as_required"] = not (ctrl.get("passes_plus") or ctrl.get("passes_minus"))
summary["by_layer"] = df.groupby("layer").size().to_dict() if len(df) else {}

# word-only check on passing sides
try:
    T = pd.read_parquet(f"{OUT}/probe/texts.parquet")
    PN = np.load(f"{OUT}/probe/neuron_alltok.npy", mmap_mode="r")
    sh_hi = []
    for r in df.itertuples():
        s = 1 if r.side == "+" else -1
        sh = PN[((T.set == "v2_shown") & (T.emotion == r.emotion)).values, r.layer, r.neuron].astype(np.float32).mean() * s
        me = PN[((T.set == "v2_mention") & (T.emotion == r.emotion)).values, r.layer, r.neuron].astype(np.float32).mean() * s
        sh_hi.append(bool(sh > me))
    df["shown_gt_mention"] = sh_hi
    summary["word_check_shown_gt_mention_frac"] = float(np.mean(sh_hi)) if sh_hi else None
    df.to_parquet(f"{OUT}/screen_passing.parquet")
except FileNotFoundError:
    log("probe outputs missing; word-only check skipped")
json.dump(summary, open(f"{OUT}/screen.json", "w"), indent=1)
log("done", {k: summary[k] for k in ["n_passing", "n_writers", "null_total_mean", "real_over_null", "pass_null_10x",
                                        "control_fails_as_required"]})
