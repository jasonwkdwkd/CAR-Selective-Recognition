import os, glob, itertools, json
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression

# ----------------------------- configuration ------------------------------
DATA_DIR   = os.environ.get("GSE243002_DIR", "./GSE243002")
EPSILON    = 0.05     # clinical FPR cap
DELTA      = 0.05     # reference-sampling confidence error
BETA_DKW   = 0.05     # confidence for the shift-radius upper bound
N_REF_MAX  = 500      # reference negatives held out per specimen
N_SPLITS   = 100
MARKERS    = ["CD79A", "MS4A1", "CD19", "CD3D", "CD3E", "CD8A", "NKG7", "LYZ"]
MIN_FEATURES, MIN_COUNTS, MAX_MITO = 200, 500, 0.20
SEED       = 42

# ------------------------------ data loading -------------------------------
def load_specimens():
    data=pd.read_csv("results/cell_features.csv.gz")
    return {k:v[MARKERS+['label']].reset_index(drop=True) for k,v in data.groupby('donor',sort=True)}

def ks_distance(a, b):
    """Two-sample sup over half-lines."""
    x = np.sort(np.concatenate([a, b]))
    return float(np.max(np.abs(np.searchsorted(np.sort(a), x, "right") / len(a) -
                               np.searchsorted(np.sort(b), x, "right") / len(b))))

def dkw_upper(d, m, n, beta=BETA_DKW):
    return d + np.sqrt(np.log(2 / beta) * (m + n) / (2 * m * n))

# ------------------------------ thresholds ---------------------------------
def k_tolerance(n, alpha, delta=DELTA):
    return 1 + int(binom.ppf(1 - delta, n, 1 - alpha))

def apply_threshold(scores_ref, k):
    """Return threshold, or None when the rule must abstain."""
    if k > len(scores_ref):
        return None
    return np.sort(scores_ref)[k - 1]

# ------------------------------- analysis ----------------------------------
def main():
    spec = load_specimens()
    ids = sorted(spec)
    print(f"specimens: {len(ids)}  cells: {sum(len(v) for v in spec.values())}")

    # One model per held-out specimen, fitted on the other six (as in 6.2/6.3).
    neg_scores, results = {}, []
    for held in ids:
        tr = pd.concat([spec[s] for s in ids if s != held])
        mdl = LogisticRegression(max_iter=2000).fit(tr[MARKERS], tr["label"])
        s = mdl.predict_proba(spec[held][MARKERS])[:, 1]
        neg_scores[held] = s[spec[held]["label"].values == 0]
        results.append((held, s, spec[held]["label"].values))

    # ---- step 1: how far apart are the negative score laws across specimens?
    print("\npairwise shift radius between negative score distributions")
    pair = []
    for a, b in itertools.combinations(ids, 2):
        d = ks_distance(neg_scores[a], neg_scores[b])
        u = dkw_upper(d, len(neg_scores[a]), len(neg_scores[b]))
        pair.append((a, b, d, u))
        print(f"  {a} vs {b}:  KS {d:.4f}   DKW upper {u:.4f}")
    r_hat = float(np.max([p[2] for p in pair]))
    r_upper = float(np.max([p[3] for p in pair]))
    print(f"\n  r (max observed KS)      = {r_hat:.4f}")
    print(f"  r_upper (DKW, beta=0.05) = {r_upper:.4f}")

    # ---- step 2: is the certificate feasible at all?
    alpha_eff = EPSILON - r_upper
    print(f"\n  epsilon = {EPSILON}   alpha_eff = epsilon - r_upper = {alpha_eff:.4f}")
    if alpha_eff <= 0:
        print("  => certificate VACUOUS: the policy must abstain for every specimen.")
        print("     Report this as the finding. Options: reduce shift (normalisation,")
        print("     batch correction, more markers), or raise epsilon with clinical")
        print("     justification, or certify only a per-specimen conditional claim.")
    else:
        n_req = int(np.ceil(np.log(DELTA) / np.log(1 - alpha_eff)))
        print(f"  => feasible; minimum reference cells n* = {n_req}")

    # ---- step 3: evaluate the three rules, shift-aware rule included
    rng = np.random.default_rng(SEED)
    rows = []
    for held, s, y in results:
        neg_idx = np.where(y == 0)[0]
        for rep in range(N_SPLITS):
            perm = rng.permutation(neg_idx)
            n_ref = min(N_REF_MAX, len(perm) // 2)
            ref, rest = perm[:n_ref], perm[n_ref:]
            ev = np.concatenate([rest, np.where(y == 1)[0]])
            sr, se, ye = s[ref], s[ev], y[ev]

            rules = {
                "empirical":  apply_threshold(sr, int(np.ceil(0.95 * (n_ref - 1))) + 1),
                "tolerance":  apply_threshold(sr, k_tolerance(n_ref, EPSILON)),
                "shift_aware": (apply_threshold(sr, k_tolerance(n_ref, alpha_eff))
                                if alpha_eff > 0 else None),
            }
            for name, thr in rules.items():
                if thr is None:
                    rows.append((held, name, 0.0, 0.0, 0, 1)); continue
                pred = se > thr
                fpr = pred[ye == 0].mean() if (ye == 0).any() else 0.0
                tpr = pred[ye == 1].mean() if (ye == 1).any() else 0.0
                rows.append((held, name, fpr, tpr, int(fpr > EPSILON), 0))

    df = pd.DataFrame(rows, columns=["specimen", "rule", "fpr", "tpr",
                                     "violation", "abstained"])
    print("\nequally weighted specimen averages")
    per_spec = df.groupby(["rule", "specimen"]).mean(numeric_only=True).reset_index()
    print(per_spec.groupby("rule")[["fpr", "tpr", "violation", "abstained"]]
                  .mean().round(4).to_string())
    df.to_csv("results/shift_aware_results.csv", index=False)
    json.dump({"r_hat": r_hat, "r_upper": r_upper, "alpha_eff": alpha_eff,
               "pairwise": [(a, b, d, u) for a, b, d, u in pair]},
              open("results/shift_radius.json", "w"), indent=2)
    print("\nwrote shift_aware_results.csv and shift_radius.json")

if __name__ == "__main__":
    main()
