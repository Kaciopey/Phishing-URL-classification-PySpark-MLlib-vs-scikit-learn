"""Extra analyses on top of final_experiments.py (scikit-learn, host-level folds from prepare):

  threshold  choose a decision threshold that targets a false-positive rate (5% and 1%), selected on
             out-of-fold scores of the training part only, then applied once to the outer test fold
  randomsplit  the same models with random (URL-level) folds versus host-level folds, same sample
  ngram      character n-gram size (2..5) and hashing dimension (2^14, 2^18) with host-level folds
  paired     paired tests across outer folds: Spark vs scikit-learn, and model vs model (needs nested CSVs)
  all        runs the four parts above

Usage: python extras.py all --work work --sample 10000
Put this file next to final_experiments.py. Needs the cleaned.tsv from `prepare`.
"""
import argparse, csv, hashlib, json, os, time
import numpy as np
import pandas as pd

from final_experiments import auc_score, metrics, sklearn_estimator, sklearn_eval

# fixed hyperparameters: the values chosen most often by the nested CV
CFG = {
    "NG-LR": ("NG", "LR", {"reg": 0.1}),
    "NG-NBM": ("NG", "NBM", {"smooth": 1.0}),
    "LX-RF": ("LX", "RF", {"depth": 12, "trees": 100}),
    "NG-RF": ("NG", "RF", {"depth": 12, "trees": 100}),
}


def load(work, sample):
    pdf = pd.read_csv(os.path.join(work, "cleaned.tsv"), sep="\t", quoting=csv.QUOTE_NONE,
                      engine="python", dtype={"url": str})
    if sample:
        pdf = pdf.iloc[:sample].reset_index(drop=True)
    stats = json.load(open(os.path.join(work, "prepare_stats.json")))
    return pdf, stats["outer_folds"], stats["inner_folds"]


def hashed_ngrams(urls, n, dim):
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(analyzer="char", ngram_range=(n, n), lowercase=True, n_features=dim,
                           alternate_sign=False, norm=None, dtype=np.float64)
    return hv.transform(urls).tocsr()


def feature_matrices(pdf):
    from final_experiments import sklearn_features
    return sklearn_features(pdf)


def fit_score(model, p, X, y, tr, te, seed, cores):
    est = sklearn_estimator(model, p, seed, len(tr), cores).fit(X[tr], y[tr])
    return sklearn_eval(est, X[te], y[te])


def save(df, path):
    df.to_csv(path, index=False)
    print("wrote", path, flush=True)


# ------------------------------------------------------------------ thresholds
def part_threshold(a):
    pdf, K_out, K_in = load(a.work, a.sample)
    F = feature_matrices(pdf)
    y = pdf["label"].to_numpy().astype(int)
    outer, inner = pdf["outer"].to_numpy(), pdf["inner"].to_numpy()
    rows = []
    for name, (fs, model, p) in CFG.items():
        X = F[fs]
        for o in range(K_out):
            tr = np.where(outer != o)[0]; te = np.where(outer == o)[0]
            oof = np.full(len(y), np.nan)
            for i in range(K_in):                      # out-of-fold scores inside the training part
                t1 = np.where((outer != o) & (inner != i))[0]; v1 = np.where((outer != o) & (inner == i))[0]
                _, _, s = fit_score(model, p, X, y, t1, v1, a.seed, a.cores)
                oof[v1] = s
            yt, pr, st = fit_score(model, p, X, y, tr, te, a.seed, a.cores)
            base = metrics(yt, pr, st)
            neg = oof[tr][y[tr] == 0]
            for target in (0.05, 0.01):
                thr = float(np.quantile(neg, 1 - target))
                pred = (st > thr).astype(int)
                m = metrics(yt, pred, st)
                rows.append({"config": name, "fold": o, "target_fpr": target, "threshold": thr,
                             "test_fpr": m["fpr"], "test_recall": m["recall"], "test_precision": m["precision"],
                             "default_fpr": base["fpr"], "default_recall": base["recall"],
                             "default_precision": base["precision"]})
            print(f"threshold {name} fold {o} done", flush=True)
    df = pd.DataFrame(rows)
    save(df, os.path.join(a.work, "extra_threshold.csv"))
    g = df.groupby(["config", "target_fpr"])[["test_fpr", "test_recall", "test_precision", "default_fpr", "default_recall"]]
    out = g.mean().round(4).join(g.std().round(4), rsuffix="_std")
    save(out.reset_index(), os.path.join(a.work, "extra_threshold_summary.csv"))
    print(out.to_string())


# ------------------------------------------------------------------ random vs host split
def part_random(a):
    pdf, K_out, _ = load(a.work, a.sample)
    F = feature_matrices(pdf)
    y = pdf["label"].to_numpy().astype(int)
    host = pdf["host"].fillna("").to_numpy()
    rand = np.array([int(hashlib.md5(f"{u}|rand{a.seed}".encode()).hexdigest(), 16) % K_out for u in pdf["url"]])
    schemes = {"host": pdf["outer"].to_numpy(), "random": rand}
    rows = []
    for name, (fs, model, p) in CFG.items():
        X = F[fs]
        for sch, ids in schemes.items():
            for o in range(K_out):
                tr = np.where(ids != o)[0]; te = np.where(ids == o)[0]
                yt, pr, s = fit_score(model, p, X, y, tr, te, a.seed, a.cores)
                m = metrics(yt, pr, s)
                overlap = float(np.isin(host[te], host[tr]).mean())
                m.update({"config": name, "scheme": sch, "fold": o, "test_hosts_seen_in_train": overlap})
                rows.append(m)
            print(f"random-vs-host {name} {sch} done", flush=True)
    df = pd.DataFrame(rows)
    save(df, os.path.join(a.work, "extra_randomsplit.csv"))
    cols = ["accuracy", "recall", "fpr", "auc", "test_hosts_seen_in_train"]
    g = df.groupby(["config", "scheme"])[cols]
    out = g.mean().round(4).join(g.std().round(4), rsuffix="_std")
    save(out.reset_index(), os.path.join(a.work, "extra_randomsplit_summary.csv"))
    print(out.to_string())


# ------------------------------------------------------------------ n-gram sizes
def part_ngram(a):
    pdf, K_out, _ = load(a.work, a.sample)
    y = pdf["label"].to_numpy().astype(int)
    outer = pdf["outer"].to_numpy()
    rows = []
    variants = [(n, 2 ** 14) for n in (2, 3, 4, 5)] + [(n, 2 ** 18) for n in (3, 4, 5)]
    for n, dim in variants:
        t0 = time.time()
        X = hashed_ngrams(pdf["url"], n, dim)
        t_feat = time.time() - t0
        for name in ("NG-LR", "NG-NBM"):
            _, model, p = CFG[name]
            for o in range(K_out):
                tr = np.where(outer != o)[0]; te = np.where(outer == o)[0]
                t1 = time.time()
                yt, pr, s = fit_score(model, p, X, y, tr, te, a.seed, a.cores)
                m = metrics(yt, pr, s)
                m.update({"model": name, "n": n, "hash_dim": dim, "fold": o,
                          "t_fit": round(time.time() - t1, 2), "t_features": round(t_feat, 2)})
                rows.append(m)
        print(f"ngram n={n} dim=2^{int(np.log2(dim))} done", flush=True)
    df = pd.DataFrame(rows)
    save(df, os.path.join(a.work, "extra_ngram.csv"))
    g = df.groupby(["model", "n", "hash_dim"])[["accuracy", "recall", "fpr", "auc", "t_fit"]]
    out = g.mean().round(4).join(g.std().round(4), rsuffix="_std")
    save(out.reset_index(), os.path.join(a.work, "extra_ngram_summary.csv"))
    print(out.to_string())


# ------------------------------------------------------------------ paired tests
def paired_stats(d, n_train_over_test=9.0):
    """d: per-fold differences. Returns mean, std, paired t p, Wilcoxon p, corrected resampled t p (Nadeau-Bengio)."""
    from scipy import stats
    d = np.asarray(d, float)
    k = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    if sd == 0:
        return mean, sd, 1.0 if mean == 0 else 0.0, 1.0, 1.0
    p_t = stats.ttest_rel(d, np.zeros(k)).pvalue
    try:
        p_w = stats.wilcoxon(d).pvalue
    except ValueError:
        p_w = 1.0
    t_corr = mean / np.sqrt((1.0 / k + 1.0 / n_train_over_test) * sd ** 2)
    p_c = 2 * stats.t.sf(abs(t_corr), k - 1)
    return mean, sd, p_t, p_w, p_c


def part_paired(a):
    sk = pd.read_csv(os.path.join(a.work, "nested_sklearn.csv"))
    sp = pd.read_csv(os.path.join(a.work, "nested_spark.csv"))
    sk["cfg"] = sk["feat"] + "-" + sk["model"]; sp["cfg"] = sp["feat"] + "-" + sp["model"]
    K = sk["outer_fold"].nunique()
    ratio = K - 1.0  # train/test size ratio for K folds
    rows = []
    for metric in ("auc", "accuracy"):
        for cfg in sorted(set(sk["cfg"]) & set(sp["cfg"])):
            x = sp[sp.cfg == cfg].sort_values("outer_fold")[metric].to_numpy()
            z = sk[sk.cfg == cfg].sort_values("outer_fold")[metric].to_numpy()
            m, sd, pt, pw, pc = paired_stats(x - z, ratio)
            rows.append({"comparison": "Spark - sklearn", "config": cfg, "metric": metric, "mean_diff": m, "std_diff": sd,
                         "p_paired_t": pt, "p_wilcoxon": pw, "p_corrected_t": pc})
    pairs = [("NG-LR", "NG-NBM"), ("NG-LR", "NG-RF"), ("NG-LR", "LX-RF"), ("LX-RF", "NG-RF"), ("NG-NBM", "NG-RF")]
    for fw, d in (("Spark", sp), ("sklearn", sk)):
        for c1, c2 in pairs:
            if c1 in set(d.cfg) and c2 in set(d.cfg):
                x = d[d.cfg == c1].sort_values("outer_fold")["auc"].to_numpy()
                z = d[d.cfg == c2].sort_values("outer_fold")["auc"].to_numpy()
                m, sd, pt, pw, pc = paired_stats(x - z, ratio)
                rows.append({"comparison": f"{fw}: {c1} - {c2}", "config": f"{c1} vs {c2}", "metric": "auc",
                             "mean_diff": m, "std_diff": sd, "p_paired_t": pt, "p_wilcoxon": pw, "p_corrected_t": pc})
    df = pd.DataFrame(rows)
    save(df.round(5), os.path.join(a.work, "extra_paired.csv"))
    print(df.round(4).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["threshold", "randomsplit", "ngram", "paired", "all"])
    p.add_argument("--work", default="work")
    p.add_argument("--sample", type=int, default=10000, help="same sample size as the nested CV run")
    p.add_argument("--cores", type=int, default=os.cpu_count() or 1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    parts = {"threshold": part_threshold, "randomsplit": part_random, "ngram": part_ngram, "paired": part_paired}
    for k in (parts if a.part == "all" else [a.part]):
        print("=== ", k, flush=True)
        parts[k](a)


if __name__ == "__main__":
    main()
