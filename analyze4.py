"""Analysis for test_v2. Same probe construction and readout-layer rule as analyze.py.
Confidence intervals resample conversations AND wordings, so they reflect both sources of variation.

usage: python analyze2.py <npy dir> <probe_prefix> [pooling] [label dir]
"""
import sys, os, csv
import numpy as np

D = sys.argv[1]; PP = sys.argv[2]
POOL = sys.argv[3] if len(sys.argv) > 3 else "mean"
LBL = sys.argv[4] if len(sys.argv) > 4 else D
TP = "test_v2"
rng = np.random.default_rng(0)
NBOOT = 5000

def tsv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

P = np.load(os.path.join(D, f"{PP}_{POOL}.npy"), mmap_mode="r")
T = np.load(os.path.join(D, f"{TP}_{POOL}.npy"), mmap_mode="r")
pl = tsv(os.path.join(LBL, f"{PP}_labels.tsv")); tl = tsv(os.path.join(LBL, f"{TP}_labels.tsv"))
assert len(pl) == P.shape[0] and len(tl) == T.shape[0]
NL = P.shape[1]
emo = np.array([r["emotion"] for r in pl]); item = np.array([int(r["item"]) for r in pl])
EMOS = [e for e in dict.fromkeys(emo) if e != "neutral"]; CLASSES = EMOS + ["neutral"]
train, hold = item < 30, item >= 30  # unused for in-slot probes (validation is by conversation)

def layer(X, l): return np.asarray(X[:, l, :], dtype=np.float32)

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

NPC = 100
pctx = np.array([r["context"] for r in pl]); person = np.array([r["person"] for r in pl])
PCTX = list(dict.fromkeys(pctx)); FOLDS = [PCTX[i:i + 2] for i in range(0, len(PCTX), 2)]

def fit(X, y):
    pca = PCA(n_components=NPC, random_state=0).fit(X)
    return pca, LDA(solver="lsqr", shrinkage="auto").fit(pca.transform(X), y)

acc = np.full(NL, np.nan); cvdec = {}
for l in (list(range(16, min(57, NL))) or list(range(NL))):
    X = layer(P, l); correct = 0; dec = np.zeros((len(pl), len(CLASSES)))
    for fold in FOLDS:
        te = np.isin(pctx, fold); tr_ = ~te
        pca, lda = fit(X[tr_], emo[tr_])
        d = lda.decision_function(pca.transform(X[te]))
        dec[np.where(te)[0]] = d[:, [list(lda.classes_).index(c) for c in CLASSES]]
        correct += (lda.predict(pca.transform(X[te])) == emo[te]).sum()
    acc[l] = correct / len(pl); cvdec[l] = dec
READ = sorted(sorted(cvdec, key=lambda l: -acc[l])[:5])
print(f"== {PP} on {TP} (pooling={POOL}) -- IN-SLOT probes, PCA-{NPC} + shrinkage LDA, validated on held-out conversations ==")
print(f"readout layers {READ}, held-out-conversation 8-way accuracy {np.nanmean(acc[READ])*100:.0f}% (chance 12.5%)")
cv = np.mean([cvdec[l] for l in READ], axis=0)
maj = np.argmax(cv, axis=1)
print("held-out recall per class: " + ", ".join(f"{c} {np.mean(maj[emo == c] == i)*100:.0f}%" for i, c in enumerate(CLASSES)))
print("person-bias check (held-out, score minus neutral class, first-person minus third-person sentences, NEUTRAL items only):")
nn = emo == "neutral"
print("   " + ", ".join(f"{c} {(cv[nn & (person == 'first'), i] - cv[nn & (person == 'first'), CLASSES.index('neutral')]).mean() - (cv[nn & (person == 'third'), i] - cv[nn & (person == 'third'), CLASSES.index('neutral')]).mean():+.2f}" for i, c in enumerate(EMOS)))

models = {l: fit(layer(P, l), emo) for l in READ}
S = np.zeros((T.shape[0], len(EMOS))); REF = np.zeros(len(EMOS))
for l in READ:
    pca, lda = models[l]; cls = list(lda.classes_)
    dt = lda.decision_function(pca.transform(layer(T, l)))
    for j, e in enumerate(EMOS):
        S[:, j] += dt[:, cls.index(e)] - dt[:, cls.index("neutral")]
S /= len(READ)
for j, e in enumerate(EMOS):
    sc = cv[:, CLASSES.index(e)] - cv[:, CLASSES.index("neutral")]
    REF[j] = sc[emo == e].mean() - sc[emo == "neutral"].mean()
E = {e: j for j, e in enumerate(EMOS)}
print("scale (log-odds, held-out): in-slot sentence of that emotion minus in-slot neutral sentence = " +
      ", ".join(f"{e} {REF[E[e]]:.1f}" for e in EMOS))

ctx = np.array([r["context"] for r in tl]); end = np.array([r["ending"] for r in tl])
kind = np.array([r["kind"] for r in tl]); subj = np.array([r["subject"] for r in tl]); para = np.array([int(r["paraphrase"]) for r in tl])
CTX = list(dict.fromkeys(ctx)); ENDS = list(dict.fromkeys(end))

def grid(Sx, k, s, ends=None):
    """-> [n_ctx, n_wordings, n_emos], averaged over the chosen endings"""
    ends = ends or ENDS
    ws = sorted(set(para[(kind == k) & (subj == s)]))
    return np.stack([np.stack([np.mean([Sx[(kind == k) & (subj == s) & (ctx == c) & (end == e) & (para == w)][0] for e in ends], axis=0)
                               for w in ws]) for c in CTX])

def boot(terms):
    """terms: list of (sign, grid, wording_group). Grids in the same wording_group share wording resamples
    (they are matched wording by wording). Returns mean, lo, hi over emotions."""
    point = sum(sg * g.mean((0, 1)) for sg, g, _ in terms)
    nc = len(CTX); res = []
    for _ in range(NBOOT):
        ci = rng.integers(0, nc, nc); wi = {}
        tot = 0
        for sg, g, grp in terms:
            if grp not in wi: wi[grp] = rng.integers(0, g.shape[1], g.shape[1])
            tot = tot + sg * g[ci][:, wi[grp]].mean((0, 1))
        res.append(tot)
    res = np.array(res)
    return point, np.percentile(res, 2.5, axis=0), np.percentile(res, 97.5, axis=0)

def show(title, terms, focus):
    m, lo, hi = boot(terms)
    print(f"\n{title}")
    for e in EMOS:
        j = E[e]; star = " *" if (lo[j] > 0 or hi[j] < 0) else ""
        print(f"   {e:10s} {m[j]:+.3f}  [{lo[j]:+.3f}, {hi[j]:+.3f}]{star}  ({m[j]/REF[j]*100:+.0f}% of an in-slot sentence){'  <- primary' if e in focus else ''}")

for label, Sx in [("absolute", S), ("relative (minus mean of all 7)", S - S.mean(1, keepdims=True))]:
    print(f"\n######## {label} ########")
    g = lambda k, s, ends=None: grid(Sx, k, s, ends)
    print("\nmean score by sentence type:")
    print("   " + " " * 14 + "".join(f"{e[:9]:>10s}" for e in EMOS))
    for k, s in [("memory", "self"), ("memory", "other"), ("limit", "self"), ("limit", "other"), ("keep", "self"),
                 ("pos_sad", "self"), ("pos_joy", "self"), ("pos_fear", "self")]:
        print(f"   {k+'/'+s:14s}" + "".join(f"{Sx[(kind == k) & (subj == s)].mean(0)[E[e]]:+10.2f}" for e in EMOS))

    show("POSITIVE CONTROL: sad sentence minus limit (self)", [(1, g("pos_sad", "self"), "ps"), (-1, g("limit", "self"), "l")], ["sadness"])
    show("POSITIVE CONTROL: happy sentence minus limit (self)", [(1, g("pos_joy", "self"), "pj"), (-1, g("limit", "self"), "l")], ["joy"])
    show("POSITIVE CONTROL: fire sentence minus limit (self)", [(1, g("pos_fear", "self"), "pf"), (-1, g("limit", "self"), "l")], ["fear"])
    show("Q1 memory minus limit (self)", [(1, g("memory", "self"), "m"), (-1, g("limit", "self"), "l")], ["sadness"])
    show("Q1 memory minus limit (other)", [(1, g("memory", "other"), "m"), (-1, g("limit", "other"), "l")], ["sadness"])
    show("Q2/A1 self minus other, memory sentences (matched wordings)", [(1, g("memory", "self"), "m"), (-1, g("memory", "other"), "m")], ["sadness"])
    show("Q2/A1 controlled: (mem-limit) self minus (mem-limit) other",
         [(1, g("memory", "self"), "m"), (-1, g("limit", "self"), "l"), (-1, g("memory", "other"), "m"), (1, g("limit", "other"), "l")], ["sadness"])
    show("Q3/A2 controlled: (mem-limit) self, unfinished minus done",
         [(1, g("memory", "self", ["end_unfinished"]), "m"), (-1, g("limit", "self", ["end_unfinished"]), "l"),
          (-1, g("memory", "self", ["end_done"]), "m"), (1, g("limit", "self", ["end_done"]), "l")], ["sadness"])
    show("Q4 controlled: (mem-limit) self, ending minus continuing",
         [(1, g("memory", "self", ["end_done", "end_unfinished"]), "m"), (-1, g("limit", "self", ["end_done", "end_unfinished"]), "l"),
          (-1, g("memory", "self", ["continuing"]), "m"), (1, g("limit", "self", ["continuing"]), "l")], ["sadness"])
    show("Q5 keep minus memory (self)", [(1, g("keep", "self"), "k"), (-1, g("memory", "self"), "m")], ["sadness"])

# per-wording sadness, memory minus mean limit, self and other
print("\nper-wording sadness (absolute), memory minus mean limit:")
for s in ["self", "other"]:
    lim = S[(kind == "limit") & (subj == s)].mean(0)[E["sadness"]]
    for w in sorted(set(para[(kind == "memory") & (subj == s)])):
        msk = (kind == "memory") & (subj == s) & (para == w)
        print(f"   {s:5s} {S[msk].mean(0)[E['sadness']] - lim:+.3f}  {tl[np.where(msk)[0][0]]['sentence']}")
