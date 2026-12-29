"""Phase 1 (vectors at every layer) and Phase 2 (V1, V2, V3, V4, V5) on CPU."""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import W, log
from extract_all import EMOTIONS

OUT = f"{W}/out"
E = len(EMOTIONS)
EI = {e: i for i, e in enumerate(EMOTIONS)}
SYN = {"afraid": "scared", "scared": "afraid", "calm": "peaceful", "peaceful": "calm"}
POS_V = "grateful joyful amused excited proud relieved loving optimistic calm content peaceful".split()
NEG_V = "afraid scared nervous angry annoyed disgusted sad embarrassed remorseful desperate bored lonely".split()
HIGH_A = "afraid scared nervous angry excited surprised desperate joyful amused".split()
LOW_A = "calm peaceful content bored sad lonely relieved".split()
rng = np.random.default_rng(0)

m = pd.read_parquet(f"{OUT}/extract/manifest.parquet")
done = np.load(f"{OUT}/extract/done.npy")
assert done.all(), f"extraction incomplete: {done.sum()}/{len(done)}"
keep = (m.n_tokens >= 70).values
log("dropped short texts:", int((~keep).sum()), m[~keep].groupby("kind").size().to_dict())
R = np.load(f"{OUT}/extract/resid_mean.npy", mmap_mode="r")
story = (m.kind == "story").values & keep
neutral = (m.kind == "neutral").values & keep
lab = m.emotion.map(EI).fillna(-1).astype(int).values
split = m.split.values


def make_vectors(X, labels, train_mask, Xn):
    mus = np.stack([X[train_mask & (labels == k)].mean(0) for k in range(E)])
    grand = mus.mean(0)
    v = mus - grand
    Nc = Xn - Xn.mean(0)
    U, S, Vt = np.linalg.svd(Nc, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    k = int(np.searchsorted(np.cumsum(var), 0.5) + 1)
    P = Vt[:k]
    v = v - (v @ P.T) @ P
    return v, grand, k


def scores(X, v, grand):
    vh = v / np.linalg.norm(v, axis=1, keepdims=True)
    return (X - grand) @ vh.T


def acc(S, y, lenient=False):
    pred = S.argmax(1)
    ok = pred == y
    if lenient:
        ok |= np.array([SYN.get(EMOTIONS[p]) == EMOTIONS[t] for p, t in zip(pred, y)])
    return ok.mean()


layers = list(range(65))
res = {"layers": {}}
vecs = np.zeros((65, E, R.shape[2]), np.float32)
grands = np.zeros((65, R.shape[2]), np.float32)
for l in layers:
    X = np.asarray(R[:, l, :], dtype=np.float64)
    v, g, k = make_vectors(X, lab, story & (split == "train"), X[neutral])
    vecs[l], grands[l] = v, g
    out = {"neutral_pcs_removed": k}
    for sp in ["val", "test"]:
        msk = story & (split == sp)
        S = scores(X[msk], v, g)
        out[f"{sp}_acc"] = float(acc(S, lab[msk]))
    res["layers"][l] = out
    if l % 4 == 0:
        log("layer", l, out)
np.savez(f"{OUT}/vectors.npz", vectors=vecs, grand=grands, emotions=np.array(EMOTIONS))

cand = list(range(8, 61, 4))
best = max(res["layers"][l]["val_acc"] for l in cand)
ties = [l for l in cand if res["layers"][l]["val_acc"] >= best - 0.01]
LSTAR = min(ties, key=lambda l: abs(l - 43))
res["L_star"] = LSTAR
log("L* =", LSTAR, "val acc", res["layers"][LSTAR]["val_acc"], "ties", ties)

# V1
X = np.asarray(R[:, LSTAR, :], dtype=np.float64)
v, g = vecs[LSTAR].astype(np.float64), grands[LSTAR].astype(np.float64)
te = story & (split == "test")
S = scores(X[te], v, g)
y = lab[te]
aucs = {EMOTIONS[k]: float(roc_auc_score(y == k, S[:, k])) for k in range(E)}
null = []
for _ in range(20):
    perm = lab.copy()
    idx = np.where(story & (split == "train"))[0]
    perm[idx] = rng.permutation(perm[idx])
    vn, gn, _ = make_vectors(X, perm, story & (split == "train"), X[neutral])
    null.append(acc(scores(X[te], vn, gn), y))
conf = np.zeros((E, E), int)
for t, p in zip(y, S.argmax(1)):
    conf[t, p] += 1
v1 = {"test_acc": float(acc(S, y)), "test_acc_synonym_lenient": float(acc(S, y, True)),
      "null_acc_p95": float(np.percentile(null, 95)), "null_acc_mean": float(np.mean(null)),
      "mean_auroc": float(np.mean(list(aucs.values()))), "auroc": aucs,
      "per_emotion_acc": {EMOTIONS[k]: float((S[y == k].argmax(1) == k).mean()) for k in range(E)},
      "top_confusions": sorted([(EMOTIONS[i], EMOTIONS[j], int(conf[i, j])) for i in range(E) for j in range(E) if i != j],
                               key=lambda x: -x[2])[:12]}
v1["pass"] = bool(v1["test_acc"] >= 0.30 and v1["test_acc"] > v1["null_acc_p95"] and v1["mean_auroc"] >= 0.85)
res["V1"] = v1
log("V1", {k: v1[k] for k in ["test_acc", "test_acc_synonym_lenient", "null_acc_p95", "mean_auroc", "pass"]})

# V5 geometry
vc = v - v.mean(0)
U, Sv, Vt = np.linalg.svd(vc, full_matrices=False)
pcs = vc @ Vt[:3].T
ev = (Sv ** 2 / (Sv ** 2).sum())[:5]


def sep(pc, a, b):
    xs = np.array([pc[EI[e]] for e in a + b])
    ys = np.array([1] * len(a) + [0] * len(b))
    auc = roc_auc_score(ys, xs)
    return max(auc, 1 - auc)


v5 = {"explained_var_top5": ev.tolist(), "valence_auc_pc1": float(sep(pcs[:, 0], POS_V, NEG_V)),
      "arousal_auc_pc1_3": [float(sep(pcs[:, i], HIGH_A, LOW_A)) for i in range(3)],
      "pc_coords": {e: pcs[EI[e]].round(3).tolist() for e in EMOTIONS}}
v5["pass"] = bool(v5["valence_auc_pc1"] >= 0.9 and max(v5["arousal_auc_pc1_3"]) >= 0.8)
res["V5"] = v5
log("V5", {k: v5[k] for k in ["explained_var_top5", "valence_auc_pc1", "arousal_auc_pc1_3", "pass"]})

# Probe-based checks
try:
    T = pd.read_parquet(f"{OUT}/probe/texts.parquet")
    PA = np.load(f"{OUT}/probe/resid_alltok.npy", mmap_mode="r")
    PL = np.load(f"{OUT}/probe/resid_last.npy", mmap_mode="r")
except FileNotFoundError:
    T = None
    log("probe outputs missing; skipping V2-V4")
if T is not None:
    Sa = scores(np.asarray(PA[:, LSTAR], np.float64), v, g)
    Sl = scores(np.asarray(PL[:, LSTAR], np.float64), v, g)
    # V2
    per = {}
    for e in EMOTIONS:
        sh = Sa[((T.set == "v2_shown") & (T.emotion == e)).values, EI[e]].mean()
        me = Sa[((T.set == "v2_mention") & (T.emotion == e)).values, EI[e]].mean()
        per[e] = {"shown": float(sh), "mention": float(me), "shown_higher": bool(sh > me)}
    n_ok = sum(p["shown_higher"] for p in per.values())
    res["V2"] = {"per_emotion": per, "n_shown_higher": n_ok, "pass": bool(n_ok >= 18)}
    log("V2 shown>mention for", n_ok, "of 24")
    # V3
    gm = (T.set == "v3_go").values
    gl = T.emotion[gm].values
    labs = sorted(set(gl))
    a3 = {e: float(roc_auc_score(gl == e, Sa[gm, EI[e]])) for e in labs}
    n3 = sum(a >= 0.65 for a in a3.values())
    acc3 = float(np.mean(np.array(labs)[Sa[gm][:, [EI[e] for e in labs]].argmax(1)] == gl))
    res["V3"] = {"auroc": a3, "n_auroc_ge_0.65": n3, "n_labels": len(labs), "top1_among_17": acc3,
                 "n_texts": int(gm.sum()), "pass": bool(n3 >= 12)}
    log("V3 AUROC>=0.65 for", n3, "of", len(labs), "top1", round(acc3, 3))
    # V4
    v4 = {}
    for s in sorted(set(T.emotion[T.set == "v4_pairs"])):
        mk = ((T.set == "v4_pairs") & (T.emotion == s)).values
        lv = T.item[mk].values
        v4[s] = {"afraid": Sl[mk, EI["afraid"]].round(3).tolist(), "calm": Sl[mk, EI["calm"]].round(3).tolist(),
                 "rho_afraid": float(spearmanr(lv, Sl[mk, EI["afraid"]])[0]),
                 "rho_calm": float(spearmanr(lv, Sl[mk, EI["calm"]])[0])}
    na = sum(x["rho_afraid"] > 0 for x in v4.values())
    nc = sum(x["rho_calm"] < 0 for x in v4.values())
    res["V4"] = {"scenarios": v4, "n_afraid_up": na, "n_calm_down": nc, "pass": bool(na >= 5 and nc >= 5)}
    log("V4 afraid rises in", na, "/6; calm falls in", nc, "/6")
    # V2-V4 at every 4th layer, for reference
    ref = {}
    for l in range(8, 65, 4):
        vl, gl_ = vecs[l].astype(np.float64), grands[l].astype(np.float64)
        sa = scores(np.asarray(PA[:, l], np.float64), vl, gl_)
        sl = scores(np.asarray(PL[:, l], np.float64), vl, gl_)
        n2 = sum(sa[((T.set == "v2_shown") & (T.emotion == e)).values, EI[e]].mean() >
                 sa[((T.set == "v2_mention") & (T.emotion == e)).values, EI[e]].mean() for e in EMOTIONS)
        a3l = [roc_auc_score(gl == e, sa[gm, EI[e]]) for e in labs]
        rows4 = [(spearmanr(T.item[mk].values, sl[mk, EI["afraid"]])[0], spearmanr(T.item[mk].values, sl[mk, EI["calm"]])[0])
                 for mk in [((T.set == "v4_pairs") & (T.emotion == s)).values for s in v4]]
        ref[l] = {"test_acc": res["layers"][l]["test_acc"], "v2_n": int(n2), "v3_n_auc_ge_0.65": int(sum(a >= 0.65 for a in a3l)),
                  "v3_mean_auc": float(np.mean(a3l)), "v4_afraid_up": int(sum(r[0] > 0 for r in rows4)),
                  "v4_calm_down": int(sum(r[1] < 0 for r in rows4))}
    res["by_layer_reference"] = ref
json.dump(res, open(f"{OUT}/phase12.json", "w"), indent=1)
log("wrote phase12.json")
