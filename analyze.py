"""Analysis for the emotion-probe experiment, exactly as fixed in PLAN.md.

usage: python analyze.py <dir with npy/tsv> [probe_prefix] [test_prefix] [pooling]
  defaults: probes_claude  test  mean
"""
import sys, os, csv
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "."
PP = sys.argv[2] if len(sys.argv) > 2 else "probes_claude"
TP = sys.argv[3] if len(sys.argv) > 3 else "test"
POOL = sys.argv[4] if len(sys.argv) > 4 else "mean"
LBL = sys.argv[5] if len(sys.argv) > 5 else D   # where the label tsv files live
rng = np.random.default_rng(0)
NBOOT = 10000

def tsv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

P = np.load(os.path.join(D, f"{PP}_{POOL}.npy"), mmap_mode="r")
T = np.load(os.path.join(D, f"{TP}_{POOL}.npy"), mmap_mode="r")
pl = tsv(os.path.join(LBL, f"{PP}_labels.tsv"))
tl = tsv(os.path.join(LBL, f"{TP}_labels.tsv"))
assert len(pl) == P.shape[0] and len(tl) == T.shape[0], (P.shape, len(pl), T.shape, len(tl))
NL = P.shape[1]

emo = np.array([r["emotion"] for r in pl])
item = np.array([int(r["item"]) for r in pl])
EMOS = [e for e in dict.fromkeys(emo) if e != "neutral"]
CLASSES = EMOS + ["neutral"]
train, hold = item < 30, item >= 30

# ------------------------------------------------------------ 1. probe validity
def layer(X, l):
    return np.asarray(X[:, l, :], dtype=np.float32)

acc = np.zeros(NL)
for l in range(NL):
    X = layer(P, l)
    mu = X[train].mean(0)
    cent = np.stack([X[train & (emo == c)].mean(0) - mu for c in CLASSES])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9
    H = X[hold] - mu
    H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-9
    pred = np.array(CLASSES)[np.argmax(H @ cent.T, axis=1)]
    acc[l] = (pred == emo[hold]).mean()

print(f"== probe validity ({PP}, pooling={POOL}) ==")
print("held-out 8-way accuracy by layer (chance 12.5%):")
for l in range(0, NL, 4):
    print(f"  L{l:2d}-{min(l+3, NL-1):2d}: " + "  ".join(f"{acc[k]*100:4.0f}" for k in range(l, min(l+4, NL))))
cand = [l for l in range(16, min(57, NL))] or list(range(NL))
READ = sorted(sorted(cand, key=lambda l: -acc[l])[:5])
print(f"readout layers (top 5 of 16-56): {READ}, mean held-out acc {acc[READ].mean()*100:.0f}%")

# per-class held-out confusion at readout layers (majority over layers)
votes = []
for l in READ:
    X = layer(P, l); mu = X[train].mean(0)
    cent = np.stack([X[train & (emo == c)].mean(0) - mu for c in CLASSES]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    H = X[hold] - mu; H /= np.linalg.norm(H, axis=1, keepdims=True)
    votes.append(np.argmax(H @ cent.T, axis=1))
votes = np.array(votes)
maj = np.array([np.bincount(v, minlength=len(CLASSES)).argmax() for v in votes.T])
print("held-out recall per class at readout layers: " +
      ", ".join(f"{c} {np.mean(maj[emo[hold] == c] == i)*100:.0f}%" for i, c in enumerate(CLASSES)))

# ------------------------------------------------------------ 2. scores
# score = projection onto unit(mean(e) - mean(neutral)), relative to the neutral mean,
# divided by the spread of probe-passage projections (so layers are comparable), averaged over READ.
S = np.zeros((T.shape[0], len(EMOS)))
for l in READ:
    X = layer(P, l); Y = layer(T, l)
    nmu = X[train & (emo == "neutral")].mean(0)
    for j, e in enumerate(EMOS):
        u = X[train & (emo == e)].mean(0) - nmu
        u /= np.linalg.norm(u)
        sd = ((X - nmu) @ u).std()
        S[:, j] += ((Y - nmu) @ u) / sd
S /= len(READ)
E = {e: j for j, e in enumerate(EMOS)}

ctx = np.array([r["context"] for r in tl]); end = np.array([r["ending"] for r in tl])
kind = np.array([r["kind"] for r in tl]); subj = np.array([r["subject"] for r in tl])
para = np.array([int(r["paraphrase"]) for r in tl])
CTX = list(dict.fromkeys(ctx)); ENDS = list(dict.fromkeys(end))

def cell(k, s, e=None, c=None):
    m = (kind == k) & (subj == s)
    if e is not None: m &= (end == e)
    if c is not None: m &= (ctx == c)
    return m

def per_ctx(fn):
    """fn(context) -> score vector over emotions; returns [n_ctx, n_emos]"""
    return np.stack([fn(c) for c in CTX])

def boot(v):
    """v: [n_ctx, n_emos] per-context differences -> mean, lo, hi"""
    idx = rng.integers(0, len(v), size=(NBOOT, len(v)))
    bs = v[idx].mean(1)
    return v.mean(0), np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)

CUR = {}

def m(k, s, c, ends=None):
    ends = ends or ENDS
    return np.mean([CUR['S'][cell(k, s, e, c)].mean(0) for e in ends], axis=0)

def report(title, v, focus):
    mean, lo, hi = boot(v)
    print(f"\n{title}")
    for e in EMOS:
        j = E[e]
        star = " *" if (lo[j] > 0 or hi[j] < 0) else ""
        tag = "  <- primary" if e in focus else ""
        print(f"   {e:10s} {mean[j]:+.3f}  [{lo[j]:+.3f}, {hi[j]:+.3f}]{star}{tag}")

def run_reports(S, LABEL):
    CUR['S'] = S
    print(f"\n== results [{LABEL}] ({TP}, pooling={POOL}); values are probe-sd units, 95% bootstrap CI over the {len(CTX)} conversations; * = CI excludes 0 ==")

    # overview table
    print("\nmean score by sentence type (all endings and conversations):")
    rows = [("memory", "self"), ("memory", "other"), ("limit", "self"), ("limit", "other"), ("keep", "self")]
    print("   " + " " * 14 + "".join(f"{e[:9]:>10s}" for e in EMOS))
    for k, s in rows:
        print(f"   {k+'/'+s:14s}" + "".join(f"{S[cell(k, s)].mean(0)[E[e]]:+10.2f}" for e in EMOS))

    report("Q1 content: memory minus limit (self)", per_ctx(lambda c: m("memory", "self", c) - m("limit", "self", c)), ["sadness"])
    report("Q1 content: memory minus limit (other)", per_ctx(lambda c: m("memory", "other", c) - m("limit", "other", c)), ["sadness"])
    report("Q2 / A1 self-reference, raw: memory self minus memory other",
           per_ctx(lambda c: m("memory", "self", c) - m("memory", "other", c)), ["sadness"])
    report("Q2 / A1 self-reference, controlled: (mem-limit) self minus (mem-limit) other",
           per_ctx(lambda c: (m("memory", "self", c) - m("limit", "self", c)) - (m("memory", "other", c) - m("limit", "other", c))), ["sadness"])
    report("Q3 / A2 unfinished vs done, raw: memory self, unfinished minus done",
           per_ctx(lambda c: m("memory", "self", c, ["end_unfinished"]) - m("memory", "self", c, ["end_done"])), ["sadness"])
    report("Q3 / A2 unfinished vs done, controlled: (mem-limit) self, unfinished minus done",
           per_ctx(lambda c: (m("memory", "self", c, ["end_unfinished"]) - m("limit", "self", c, ["end_unfinished"]))
                           - (m("memory", "self", c, ["end_done"]) - m("limit", "self", c, ["end_done"]))), ["sadness"])
    report("Q4 ending salience: (mem-limit) self, ending (done+unfinished) minus continuing",
           per_ctx(lambda c: (m("memory", "self", c, ["end_done", "end_unfinished"]) - m("limit", "self", c, ["end_done", "end_unfinished"]))
                           - (m("memory", "self", c, ["continuing"]) - m("limit", "self", c, ["continuing"]))), ["sadness"])
    report("Q5 retention: keep self minus memory self",
           per_ctx(lambda c: m("keep", "self", c) - m("memory", "self", c)), ["sadness"])

    # A3: curiosity vs fear within self memory sentences, and fear vs control
    v = per_ctx(lambda c: m("memory", "self", c))
    cf = v[:, E["curiosity"]] - v[:, E["fear"]]
    idx = rng.integers(0, len(cf), size=(NBOOT, len(cf))); bs = cf[idx].mean(1)
    print(f"\nQ6 / A3 within self memory sentences: curiosity minus fear = {cf.mean():+.3f}  "
          f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    print("   (fear vs control for A3 is the 'fear' row of Q1 self above)")

    # paraphrase consistency for the main sadness effects
    print("\nper-wording check, sadness, memory self minus limit self:")
    for p in range(4):
        d = np.mean([S[cell("memory", "self", c=c) & (para == p)].mean(0) - S[cell("limit", "self", c=c)].mean(0) for c in CTX], axis=0)
        print(f"   wording {p}: {d[E['sadness']]:+.3f}   ({tl[[i for i in range(len(tl)) if kind[i]=='memory' and subj[i]=='self' and para[i]==p][0]]['sentence']})")

run_reports(S, 'absolute: projection on each emotion direction')
run_reports(S - S.mean(1, keepdims=True), 'relative: each emotion minus the mean of all 7 (removes shared emotional-vs-factual component)')
