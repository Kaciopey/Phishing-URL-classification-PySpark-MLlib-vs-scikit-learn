#!/usr/bin/env python3
"""Final experiments for URL phishing classification: PySpark MLlib vs scikit-learn.

Sub-commands
------------
prepare   Clean the raw files (conflicts, duplicates), extract hosts and assign host-level
          outer/inner fold ids. Writes cleaned.tsv and prepare_stats.json.
nested    Nested cross-validation (default 10 outer folds x 2 inner folds, host-level) with
          hyperparameter tuning in the inner loop, for one framework (spark or sklearn).
          Writes nested_<framework>.csv with per-fold metrics, chosen parameters and runtimes.
scale     Scalability tests. Replicates the cleaned data to larger sizes and measures stage
          runtimes for both frameworks (data-size sweep and core-count sweep).
summarize Turns the result files into summary tables (CSV and LaTeX rows) and figures.

Positive class = phishing (label 1). Feature sets:
  LO = URL length only, LX = 11 lexical features, NG = hashed character 3-grams (2**14).
The same fold ids, features and hyperparameter grids are used by both frameworks.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

HOST_RE = r"^(?:[a-z][a-z0-9+.\-]*://)?(?:[^/@?#]*@)?([^/:?#]+)"
IP_RE = r"https?://(\d{1,3}\.){3}\d{1,3}([/:]|$)"
SUSP_RE = r"login|verify|secure|account|update|password"
LEX_COLS = ["url_length", "dot_count", "hyphen_count", "digit_count", "slash_count", "at_count",
            "question_count", "equals_count", "uses_https", "has_ip_address", "suspicious_word"]
HASH_FEATURES = 2 ** 14

GRIDS = {
    "LR": [{"reg": r} for r in (0.0, 0.01, 0.1)],
    "NBG": [{}],
    "NBM": [{"smooth": s} for s in (0.5, 1.0, 2.0)],
    "RF": [{"depth": d, "trees": t} for d in (8, 12) for t in (50, 100)],
}
CONFIGS = [("LO", "LR"), ("LO", "NBG"), ("LO", "RF"),
           ("LX", "LR"), ("LX", "NBG"), ("LX", "RF"),
           ("NG", "LR"), ("NG", "NBM"), ("NG", "RF")]
METRIC_COLS = ["accuracy", "precision", "recall", "f1", "fpr", "auc"]


# ----------------------------------------------------------------------------- helpers
def fold_of(host, salt, k):
    """Deterministic host-level fold id (identical for both frameworks)."""
    return int(hashlib.md5(f"{host}|{salt}".encode()).hexdigest(), 16) % k


def auc_score(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    uniq, inv = np.unique(s, return_inverse=True)
    counts = np.bincount(inv)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0
    ranks = avg_rank[inv]
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def metrics(y, pred, score):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": (tp + tn) / max(len(y), 1), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "auc": auc_score(y, score)}


def sparkify_sep(sep):
    return "\t" if sep in ("\\t", "tab") else sep


# ----------------------------------------------------------------------------- prepare
def cmd_prepare(a):
    import pandas as pd
    sep = sparkify_sep(a.sep)
    frames = []
    for p in a.data.split(","):
        if a.no_header and len(a.sep.replace("\\t", "\t")) == 1:
            # split each line on the first separators only, so URLs that contain the separator are kept
            ncol = max(int(a.label_col[2:]), int(a.url_col[2:])) + 1
            with open(p, encoding="utf-8", errors="replace") as fh:
                rows = [ln.rstrip("\r\n").split(a.sep.replace("\\t", "\t"), ncol - 1) for ln in fh]
            rows = [r for r in rows if len(r) == ncol]
            df = pd.DataFrame(rows, columns=[f"_c{i}" for i in range(ncol)], dtype=str)
        else:
            df = pd.read_csv(p, sep=sep, header=None if a.no_header else 0, dtype=str,
                             quoting=csv.QUOTE_NONE, engine="python", on_bad_lines="skip", encoding_errors="replace")
            df.columns = [f"_c{i}" for i in range(df.shape[1])] if a.no_header else df.columns
        frames.append(df[[a.label_col, a.url_col]].rename(columns={a.label_col: "raw", a.url_col: "url"}))
    df = pd.concat(frames, ignore_index=True)
    raw_rows = len(df)
    df["raw"] = df["raw"].str.strip(); df["url"] = df["url"].str.strip()
    df = df[df["url"].notna() & (df["url"].str.len() > 0)]
    phish = {v.strip() for v in a.phish_values.split(",")}
    legit = {v.strip() for v in a.legit_values.split(",")}
    df["label"] = np.where(df["raw"].isin(phish), 1, np.where(df["raw"].isin(legit), 0, -1))
    df = df[df["label"] >= 0]
    labelled = len(df)
    conflicts = df.groupby("url")["label"].nunique()
    conflict_urls = set(conflicts[conflicts > 1].index)
    df = df[~df["url"].isin(conflict_urls)].drop_duplicates("url")
    host = df["url"].str.lower().str.extract(HOST_RE, expand=False).fillna("")
    df["host"] = host
    df = df.sample(frac=1.0, random_state=a.seed).reset_index(drop=True)  # shuffle so --sample takes a random subset
    host = df["host"]
    df["outer"] = [fold_of(h, f"outer{a.seed}", a.outer_folds) for h in host]
    df["inner"] = [fold_of(h, f"inner{a.seed}", a.inner_folds) for h in host]
    os.makedirs(a.out, exist_ok=True)
    df[["url", "label", "host", "outer", "inner"]].to_csv(
        os.path.join(a.out, "cleaned.tsv"), sep="\t", index=False, quoting=csv.QUOTE_NONE, escapechar="\\")
    stats = {"raw_rows": raw_rows, "rows_with_label": labelled, "conflicting_urls_removed": len(conflict_urls),
             "rows_after_cleaning": len(df), "phishing": int((df["label"] == 1).sum()),
             "legitimate": int((df["label"] == 0).sum()), "unique_hosts": int(df["host"].nunique()),
             "mean_len_phishing": float(df.loc[df.label == 1, "url"].str.len().mean()),
             "mean_len_legitimate": float(df.loc[df.label == 0, "url"].str.len().mean()),
             "outer_folds": a.outer_folds, "inner_folds": a.inner_folds,
             "outer_fold_sizes": [int(x) for x in np.bincount(df["outer"], minlength=a.outer_folds)]}
    json.dump(stats, open(os.path.join(a.out, "prepare_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


# ----------------------------------------------------------------------------- features
def sklearn_features(pdf):
    """Returns dict LO, LX (dense float arrays) and NG (CSR) for a pandas frame with a url column."""
    import pandas as pd
    from scipy import sparse
    from sklearn.feature_extraction.text import HashingVectorizer
    url = pdf["url"]
    low = url.str.lower()
    lx = np.column_stack([
        url.str.len(), url.str.count(r"\."), url.str.count("-"), url.str.count(r"\d"), url.str.count("/"),
        url.str.count("@"), url.str.count(r"\?"), url.str.count("="),
        low.str.startswith("https://").astype(float),
        low.str.contains(IP_RE, regex=True).astype(float),
        low.str.contains(SUSP_RE, regex=True).astype(float)]).astype(np.float64)
    hv = HashingVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=True, n_features=HASH_FEATURES,
                           alternate_sign=False, norm=None, dtype=np.float64)
    ng = hv.transform(url)
    return {"LO": lx[:, :1], "LX": lx, "NG": ng.tocsr(), "ALL": sparse.hstack([ng, sparse.csr_matrix(lx)]).tocsr()}


def spark_features(df):
    from pyspark.ml.feature import HashingTF, NGram, VectorAssembler
    from pyspark.sql import functions as F
    u = F.lower(F.col("url"))

    def cnt(pattern):
        return (F.length("url") - F.length(F.regexp_replace("url", pattern, ""))).cast("double")

    df = (df.withColumn("url_length", F.length("url").cast("double"))
          .withColumn("dot_count", cnt(r"\.")).withColumn("hyphen_count", cnt("-"))
          .withColumn("digit_count", cnt(r"\d")).withColumn("slash_count", cnt("/"))
          .withColumn("at_count", cnt("@")).withColumn("question_count", cnt(r"\?"))
          .withColumn("equals_count", cnt("="))
          .withColumn("uses_https", F.when(u.startswith("https://"), 1.0).otherwise(0.0))
          .withColumn("has_ip_address", F.when(u.rlike(IP_RE), 1.0).otherwise(0.0))
          .withColumn("suspicious_word", F.when(u.rlike(SUSP_RE), 1.0).otherwise(0.0))
          .withColumn("chars", F.array_remove(F.split(u, ""), "")))
    df = NGram(n=3, inputCol="chars", outputCol="grams").transform(df)
    df = HashingTF(inputCol="grams", outputCol="f_ng", numFeatures=HASH_FEATURES).transform(df)
    df = VectorAssembler(inputCols=["url_length"], outputCol="f_lo").transform(df)
    df = VectorAssembler(inputCols=LEX_COLS, outputCol="f_lx").transform(df)
    df = VectorAssembler(inputCols=["f_ng"] + LEX_COLS, outputCol="f_all").transform(df)
    return df


def make_spark(cores, mem, appname="phish"):
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.appName(appname).master(f"local[{cores}]")
             .config("spark.driver.memory", mem)
             .config("spark.sql.shuffle.partitions", str(max(8, 2 * cores)))
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ----------------------------------------------------------------------------- models
def spark_estimator(model, p, seed):
    from pyspark.ml.classification import LogisticRegression, NaiveBayes, RandomForestClassifier
    if model == "LR":
        return LogisticRegression(maxIter=50, regParam=p["reg"], standardization=True)
    if model == "NBG":
        return NaiveBayes(modelType="gaussian")
    if model == "NBM":
        return NaiveBayes(modelType="multinomial", smoothing=p["smooth"])
    return RandomForestClassifier(numTrees=p["trees"], maxDepth=p["depth"], seed=seed)


def spark_eval(fitted, df):
    """Returns labels, 0/1 predictions and a ranking score (raw[1] - raw[0])."""
    from pyspark.ml.functions import vector_to_array
    raw = vector_to_array("rawPrediction")
    rows = (fitted.transform(df).select("label", "prediction", (raw[1] - raw[0]).alias("s")).collect())
    return (np.array([r["label"] for r in rows]), np.array([r["prediction"] for r in rows]),
            np.array([r["s"] for r in rows]))


def sklearn_estimator(model, p, seed, n_train, cores):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB, MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if model == "LR":
        # Spark minimises mean log-loss + reg/2 ||w||^2, i.e. sklearn C = 1 / (n * reg).
        C = np.inf if p["reg"] == 0.0 else 1.0 / (n_train * p["reg"])
        return make_pipeline(StandardScaler(with_mean=False), LogisticRegression(C=C, max_iter=50))
    if model == "NBG":
        return GaussianNB()
    if model == "NBM":
        return MultinomialNB(alpha=p["smooth"])
    return RandomForestClassifier(n_estimators=p["trees"], max_depth=p["depth"], max_features="sqrt",
                                  random_state=seed, n_jobs=cores)


def sklearn_eval(fitted, X, y):
    pred = fitted.predict(X)
    if hasattr(fitted, "predict_log_proba") and not hasattr(fitted, "decision_function"):
        lp = fitted.predict_log_proba(X)
        s = lp[:, 1] - lp[:, 0]
    elif hasattr(fitted, "decision_function"):
        s = fitted.decision_function(X)
    else:
        s = fitted.predict_proba(X)[:, 1]
    return y, pred, s


# ----------------------------------------------------------------------------- nested CV
def cmd_nested(a):
    cleaned = os.path.join(a.work, "cleaned.tsv")
    stats = json.load(open(os.path.join(a.work, "prepare_stats.json")))
    K_out, K_in = stats["outer_folds"], stats["inner_folds"]
    out_path = os.path.join(a.work, f"nested_{a.framework}.csv")
    rows = []
    t_start = time.time()
    configs = [c for c in CONFIGS if (not a.only or f"{c[0]}-{c[1]}" in a.only.split(","))]

    if a.framework == "spark":
        from pyspark.sql import functions as F
        spark = make_spark(a.cores, a.memory, "nested-spark")
        sdf = spark.read.csv(cleaned, sep="\t", header=True, inferSchema=False, quote="\u0000")
        sdf = (sdf.select(F.col("url"), F.col("label").cast("double").alias("label"),
                          F.col("outer").cast("int").alias("outer"), F.col("inner").cast("int").alias("inner")))
        if a.sample:
            sdf = sdf.limit(a.sample)
        sdf = spark_features(sdf).cache()
        n_all = sdf.count()
        print(f"spark rows: {n_all}", flush=True)
        colmap = {"LO": "f_lo", "LX": "f_lx", "NG": "f_ng"}
    else:
        import pandas as pd
        pdf = pd.read_csv(cleaned, sep="\t", quoting=csv.QUOTE_NONE, engine="python", dtype={"url": str})
        if a.sample:
            pdf = pdf.iloc[:a.sample]
        feats = sklearn_features(pdf)
        y_all = pdf["label"].to_numpy().astype(int)
        outer_ids, inner_ids = pdf["outer"].to_numpy(), pdf["inner"].to_numpy()

    for (fs, model) in configs:
        for o in range(K_out):
            t0 = time.time()
            best, best_auc = None, -1.0
            for p in GRIDS[model]:
                aucs = []
                for i in range(K_in):
                    if a.framework == "spark":
                        d = sdf.select("label", "outer", "inner", sdf[colmap[fs]].alias("features"))
                        tr = d.where((F.col("outer") != o) & (F.col("inner") != i))
                        va = d.where((F.col("outer") != o) & (F.col("inner") == i))
                        fitted = spark_estimator(model, p, a.seed).fit(tr)
                        y, pr, s = spark_eval(fitted, va)
                    else:
                        tr_idx = np.where((outer_ids != o) & (inner_ids != i))[0]
                        va_idx = np.where((outer_ids != o) & (inner_ids == i))[0]
                        X = feats[fs]
                        fitted = sklearn_estimator(model, p, a.seed, len(tr_idx), a.cores).fit(X[tr_idx], y_all[tr_idx])
                        y, pr, s = sklearn_eval(fitted, X[va_idx], y_all[va_idx])
                    aucs.append(auc_score(y, s))
                m_auc = float(np.mean(aucs))
                if m_auc > best_auc:
                    best, best_auc = p, m_auc
            t_tune = time.time() - t0
            t1 = time.time()
            if a.framework == "spark":
                d = sdf.select("label", "outer", "inner", sdf[colmap[fs]].alias("features"))
                tr, te = d.where(F.col("outer") != o), d.where(F.col("outer") == o)
                fitted = spark_estimator(model, best, a.seed).fit(tr)
                y, pr, s = spark_eval(fitted, te)
            else:
                tr_idx, te_idx = np.where(outer_ids != o)[0], np.where(outer_ids == o)[0]
                X = feats[fs]
                fitted = sklearn_estimator(model, best, a.seed, len(tr_idx), a.cores).fit(X[tr_idx], y_all[tr_idx])
                y, pr, s = sklearn_eval(fitted, X[te_idx], y_all[te_idx])
            t_final = time.time() - t1
            m = metrics(y, pr, s)
            m.update({"framework": a.framework, "cores": a.cores, "feat": fs, "model": model, "outer_fold": o,
                      "best_params": json.dumps(best), "inner_auc": round(best_auc, 5),
                      "n_test": len(y), "t_tune": round(t_tune, 2), "t_final": round(t_final, 2)})
            rows.append(m)
            print(f"{a.framework} {fs}-{model} fold {o}: auc={m['auc']:.4f} acc={m['accuracy']:.4f} "
                  f"best={best} tune={t_tune:.1f}s", flush=True)
            write_rows(out_path, rows)
    total = time.time() - t_start
    json.dump({"framework": a.framework, "cores": a.cores, "total_seconds": round(total, 1)},
              open(os.path.join(a.work, f"nested_{a.framework}_total.json"), "w"))
    print(f"done in {total:.0f}s -> {out_path}")
    if a.framework == "spark":
        spark.stop()


def write_rows(path, rows):
    cols = ["framework", "cores", "feat", "model", "outer_fold"] + METRIC_COLS + [
        "best_params", "inner_auc", "n_test", "t_tune", "t_final"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})


# ----------------------------------------------------------------------------- scalability
def replicate(cleaned, factor, out_path):
    """Write the cleaned URLs `factor` times; copies >0 get a unique suffix so strings are distinct."""
    import pandas as pd
    base = pd.read_csv(cleaned, sep="\t", quoting=csv.QUOTE_NONE, engine="python", dtype={"url": str})
    base = base[["url", "label"]]
    with open(out_path, "w") as fh:
        fh.write("url\tlabel\n")
        for c in range(factor):
            chunk = base.copy()
            if c:
                chunk["url"] = chunk["url"] + f"&r={c}"
            chunk.to_csv(fh, sep="\t", index=False, header=False, quoting=csv.QUOTE_NONE, escapechar="\\")


def cmd_scale_worker(a):
    """One run: one framework, one size, one core count. Prints a JSON line."""
    rec = {"framework": a.framework, "cores": a.cores, "factor": a.factor}
    t = {}
    if a.framework == "spark":
        from pyspark.sql import functions as F
        spark = make_spark(a.cores, a.memory, "scale-spark")
        t0 = time.time()
        sdf = spark.read.csv(a.file, sep="\t", header=True, quote="\u0000")
        sdf = sdf.select("url", F.col("label").cast("double").alias("label")).cache()
        rec["rows"] = sdf.count()
        t["load"] = time.time() - t0
        t0 = time.time()
        sdf = spark_features(sdf).select("label", F.col("f_all").alias("features")).cache()
        sdf.count()
        t["features"] = time.time() - t0
        train, test = sdf.randomSplit([0.8, 0.2], seed=42)
        train, test = train.cache(), test.cache()
        rec["train_rows"], rec["test_rows"] = train.count(), test.count()
        for name, model, p in (("LR", "LR", {"reg": 0.01}), ("NB", "NBM", {"smooth": 1.0}),
                               ("RF", "RF", {"depth": 10, "trees": 50})):
            t0 = time.time()
            fitted = spark_estimator(model, p, 42).fit(train)
            t[f"train_{name}"] = time.time() - t0
            t0 = time.time()
            conf = {(r["label"], r["prediction"]): r["count"] for r in
                    fitted.transform(test).groupBy("label", "prediction").count().collect()}
            t[f"predict_{name}"] = time.time() - t0
            tot = sum(conf.values())
            rec[f"acc_{name}"] = (conf.get((0.0, 0.0), 0) + conf.get((1.0, 1.0), 0)) / max(tot, 1)
        spark.stop()
    else:
        import pandas as pd
        from scipy import sparse
        t0 = time.time()
        pdf = pd.read_csv(a.file, sep="\t", quoting=csv.QUOTE_NONE, engine="python", dtype={"url": str})
        rec["rows"] = len(pdf)
        t["load"] = time.time() - t0
        t0 = time.time()
        X = sklearn_features(pdf)["ALL"]
        y = pdf["label"].to_numpy().astype(int)
        t["features"] = time.time() - t0
        rng = np.random.RandomState(42)
        perm = rng.permutation(len(y))
        cut = int(0.8 * len(y))
        tr, te = perm[:cut], perm[cut:]
        rec["train_rows"], rec["test_rows"] = len(tr), len(te)
        for name, model, p in (("LR", "LR", {"reg": 0.01}), ("NB", "NBM", {"smooth": 1.0}),
                               ("RF", "RF", {"depth": 10, "trees": 50})):
            t0 = time.time()
            fitted = sklearn_estimator(model, p, 42, len(tr), a.cores).fit(X[tr], y[tr])
            t[f"train_{name}"] = time.time() - t0
            t0 = time.time()
            pred = fitted.predict(X[te])
            t[f"predict_{name}"] = time.time() - t0
            rec[f"acc_{name}"] = float((pred == y[te]).mean())
    rec.update({k: round(v, 3) for k, v in t.items()})
    rec["total_pipeline"] = round(sum(t.values()), 3)
    print("RESULT " + json.dumps(rec))


def cmd_scale(a):
    work = a.work
    os.makedirs(os.path.join(work, "scale_data"), exist_ok=True)
    cleaned = os.path.join(work, "cleaned.tsv")
    results_path = os.path.join(work, "scale_results.jsonl")
    sizes = [int(x) for x in a.factors.split(",")]
    cores_list = [int(x) for x in a.core_list.split(",")]
    max_cores = max(cores_list)
    plan = [(fw, f, max_cores) for f in sizes for fw in a.frameworks.split(",")]          # size sweep
    core_factor = a.core_factor or sizes[-1]
    plan += [(fw, core_factor, c) for c in cores_list if c != max_cores for fw in a.frameworks.split(",")]  # core sweep
    for fw, f, c in plan:
        data_file = os.path.join(work, "scale_data", f"x{f}.tsv")
        if not os.path.exists(data_file):
            replicate(cleaned, f, data_file)
        cmd = [sys.executable, "-I", os.path.abspath(__file__), "scale-worker", "--framework", fw,
               "--factor", str(f), "--cores", str(c), "--file", data_file, "--memory", a.memory]
        print("running", fw, "factor", f, "cores", c, flush=True)
        t0 = time.time()
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
            line = [l for l in res.stdout.splitlines() if l.startswith("RESULT ")]
            if line:
                rec = json.loads(line[-1][7:])
            else:
                rec = {"framework": fw, "factor": f, "cores": c, "failed": "no result (" + res.stderr[-200:].replace("\n", " ") + ")"}
        except subprocess.TimeoutExpired:
            rec = {"framework": fw, "factor": f, "cores": c, "failed": f"timeout after {a.timeout}s"}
        rec["wall_seconds"] = round(time.time() - t0, 1)
        with open(results_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


# ----------------------------------------------------------------------------- summarize
def cmd_summarize(a):
    import pandas as pd
    work = a.work
    out = {}
    frames = []
    for fw in ("spark", "sklearn"):
        p = os.path.join(work, f"nested_{fw}.csv")
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    if frames:
        df = pd.concat(frames)
        g = df.groupby(["framework", "feat", "model"])
        mean, std = g[METRIC_COLS].mean(), g[METRIC_COLS].std()
        summ = mean.add_suffix("_mean").join(std.add_suffix("_std"))
        summ["t_tune_mean"] = g["t_tune"].mean()
        summ["t_final_mean"] = g["t_final"].mean()
        summ["t_total_sum"] = g[["t_tune", "t_final"]].sum().sum(axis=1)
        summ.to_csv(os.path.join(work, "nested_summary.csv"))
        # LaTeX rows, one table per framework
        order = {"LO": 0, "LX": 1, "NG": 2}
        names = {"LR": "LR", "NBG": "NB (Gaussian)", "NBM": "NB (Multinomial)", "RF": "RF"}
        for fw in summ.index.get_level_values(0).unique():
            lines = []
            sub = summ.loc[fw].reset_index()
            sub["o"] = sub["feat"].map(order)
            sub = sub.sort_values(["o", "model"])
            prev = None
            for _, r in sub.iterrows():
                if prev is not None and r["feat"] != prev:
                    lines.append(r"\midrule")
                prev = r["feat"]
                cells = " & ".join(f".{r[m+'_mean']*1000:03.0f}$\\pm$.{r[m+'_std']*1000:03.0f}"
                                   for m in ("precision", "recall", "fpr", "auc"))
                lines.append(f"{r['feat']} & {names[r['model']]} & {cells} \\\\")
            open(os.path.join(work, f"nested_rows_{fw}.tex"), "w").write("\n".join(lines) + "\n")
        tot = {}
        for fw in ("spark", "sklearn"):
            p = os.path.join(work, f"nested_{fw}_total.json")
            if os.path.exists(p):
                tot[fw] = json.load(open(p))
        out["nested_totals"] = tot
        print(summ.round(4).to_string())
    sp = os.path.join(work, "scale_results.jsonl")
    if os.path.exists(sp):
        recs = [json.loads(l) for l in open(sp)]
        sdf = pd.DataFrame(recs)
        sdf.to_csv(os.path.join(work, "scale_results.csv"), index=False)
        print(sdf.to_string())
        make_plots(sdf, work)
    json.dump(out, open(os.path.join(work, "summary_extra.json"), "w"), indent=1)


def make_plots(sdf, work):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "failed" in sdf.columns:
        ok = sdf[sdf["failed"].isna()]
    else:
        ok = sdf
    if ok.empty:
        return
    max_cores = ok["cores"].max()
    size = ok[ok["cores"] == max_cores]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharex=True)
    for ax, model in zip(axes, ("LR", "NB", "RF")):
        for fw, style in (("spark", "o-"), ("sklearn", "s--")):
            d = size[size["framework"] == fw].sort_values("rows")
            if len(d):
                ax.plot(d["rows"], d[f"train_{model}"], style, label=fw, ms=3)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(model, fontsize=8)
        ax.tick_params(labelsize=6); ax.set_xlabel("URLs", fontsize=7)
    axes[0].set_ylabel("training time (s)", fontsize=7)
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(work, "fig_scale_size.pdf"))
    fmax = ok["factor"].max()
    cores = ok[ok["factor"] == fmax]
    if cores["cores"].nunique() > 1:
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        for fw, style in (("spark", "o-"), ("sklearn", "s--")):
            d = cores[cores["framework"] == fw].sort_values("cores")
            if len(d) > 1:
                ax.plot(d["cores"], d["total_pipeline"], style, label=fw, ms=3)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("cores", fontsize=7); ax.set_ylabel("pipeline time (s)", fontsize=7)
        ax.tick_params(labelsize=6); ax.legend(fontsize=6, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(work, "fig_scale_cores.pdf"))


# ----------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare")
    s.add_argument("--data", required=True, help="comma separated raw files (merged)")
    s.add_argument("--sep", default="\\t")
    s.add_argument("--no-header", action="store_true")
    s.add_argument("--url-col", default="_c1")
    s.add_argument("--label-col", default="_c0")
    s.add_argument("--phish-values", default="1")
    s.add_argument("--legit-values", default="-1")
    s.add_argument("--outer-folds", type=int, default=10)
    s.add_argument("--inner-folds", type=int, default=2)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", default="work")

    s = sub.add_parser("nested")
    s.add_argument("--work", default="work")
    s.add_argument("--framework", choices=["spark", "sklearn"], required=True)
    s.add_argument("--cores", type=int, default=os.cpu_count() or 1)
    s.add_argument("--memory", default="6g")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--sample", type=int, default=0, help="use only the first N rows (quick tests)")
    s.add_argument("--only", default="", help="comma list such as NG-RF,LX-LR to run a subset")

    s = sub.add_parser("scale")
    s.add_argument("--work", default="work")
    s.add_argument("--factors", default="1,2,4,8,16,32")
    s.add_argument("--core-list", default="1,2,4,8,16")
    s.add_argument("--core-factor", type=int, default=0, help="size factor for the core sweep (default: largest)")
    s.add_argument("--frameworks", default="spark,sklearn")
    s.add_argument("--memory", default="8g")
    s.add_argument("--timeout", type=int, default=3600)

    s = sub.add_parser("scale-worker")
    s.add_argument("--framework", choices=["spark", "sklearn"], required=True)
    s.add_argument("--factor", type=int, required=True)
    s.add_argument("--cores", type=int, required=True)
    s.add_argument("--file", required=True)
    s.add_argument("--memory", default="8g")

    s = sub.add_parser("summarize")
    s.add_argument("--work", default="work")

    a = p.parse_args()
    {"prepare": cmd_prepare, "nested": cmd_nested, "scale": cmd_scale,
     "scale-worker": cmd_scale_worker, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
