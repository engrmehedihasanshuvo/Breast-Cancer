"""Revision experiments. Run: python run_all.py   (writes out/results.json and out/*.png)

Everything that is fitted (imputer, scaler, grid search, LIME feature selection) is fitted on training
data only, inside each fold. Seeds are fixed to 42.
"""
import json, itertools, sys
from common import *
from scipy import stats
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.calibration import CalibratedClassifierCV
from joblib import Parallel, delayed

OUT = Path(__file__).parent / "out"
GRIDS = {
    "AdaBoost": {"clf__n_estimators": [50, 100, 200], "clf__learning_rate": [0.1, 0.5, 1.0]},
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10, 100]},
    "SVC": {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]},
    "Random Forest": {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 5, 10], "clf__min_samples_split": [2, 5]},
    "Gradient Boosting": {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]},
    "Extra Trees": {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 5, 10], "clf__min_samples_split": [2, 5]},
    "Decision Tree": {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [None, 3, 5, 7], "clf__min_samples_split": [2, 5, 10]},
    "Gaussian NB": {"clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
}
SCORES = ["accuracy", "f1", "precision", "recall", "roc_auc"]


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1, run)
    return adj


def boot_ci(y, pred, prob, fn, n=2000, seed=SEED):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2: continue
        vals.append(fn(y[i], pred[i], prob[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def mcnemar_exact(c1, c2):
    b, c = int(np.sum(c1 & ~c2)), int(np.sum(~c1 & c2))
    return 1.0 if b + c == 0 else float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def nb_corrected_t(d, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test on paired score differences d (repeated CV)."""
    d = np.asarray(d); k = len(d)
    if d.std(ddof=1) == 0: return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), k - 1))


def run_dataset(name):
    X, y = load(name); yv = y.values
    res = {"n": len(y), "n_features": X.shape[1], "n_pos": int(yv.sum()), "n_missing": int(X.isna().sum().sum())}
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
    res["split"] = {"train": len(ytr), "test": len(yte), "test_pos": int(yte.sum())}
    cv = StratifiedKFold(10, shuffle=True, random_state=SEED)
    M = models()

    # ---- hold-out and 10-fold CV, default hyper-parameters ------------------------------------
    hold, cvr, oof, hold_pred, hold_prob = {}, {}, {}, {}, {}
    for n, m in M.items():
        p = make_pipe(m).fit(Xtr, ytr)
        pred, prob = p.predict(Xte), p.predict_proba(Xte)[:, 1]
        hold[n] = metrics(yte.values, pred, prob)
        hold[n]["acc_ci"] = boot_ci(yte.values, pred, prob, lambda a, b, c: accuracy_score(a, b))
        hold[n]["auc_ci"] = boot_ci(yte.values, pred, prob, lambda a, b, c: roc_auc_score(a, c))
        hold[n]["ece"] = ece(yte.values, prob)
        hold_pred[n], hold_prob[n] = pred, prob
        s = cross_validate(make_pipe(m), X, y, cv=cv, scoring=SCORES + ["balanced_accuracy"])
        # specificity per fold via recall of the negative class
        spec = cross_validate(make_pipe(m), X, y, cv=cv, scoring=__import__("sklearn.metrics", fromlist=["make_scorer"]).make_scorer(recall_score, pos_label=0))["test_score"]
        a = s["test_accuracy"]
        cvr[n] = {k: [float(v.mean()), float(v.std(ddof=1))] for k, v in
                  {"acc": a, "f1": s["test_f1"], "prec": s["test_precision"], "sens": s["test_recall"],
                   "spec": spec, "auc": s["test_roc_auc"]}.items()}
        cvr[n]["acc_ci"] = [float(x) for x in stats.t.interval(.95, 9, a.mean(), a.std(ddof=1) / np.sqrt(10))]
        cvr[n]["folds_acc"] = a.tolist()
        o = cross_val_predict(make_pipe(m), X, y, cv=cv, method="predict_proba")[:, 1]
        oof[n] = o
        cvr[n]["brier"] = float(brier_score_loss(yv, o)); cvr[n]["ece"] = float(ece(yv, o, 10))
    res["holdout"], res["cv"] = hold, cvr

    # ---- significance -------------------------------------------------------------------------
    F = np.array([cvr[n]["folds_acc"] for n in M]).T
    fr = stats.friedmanchisquare(*F.T)
    best = max(M, key=lambda n: cvr[n]["acc"][0]); bi = list(M).index(best)
    others = [n for n in M if n != best]
    pw = []
    for n in others:
        d = F[:, bi] - F[:, list(M).index(n)]
        pw.append(1.0 if np.allclose(d, 0) else float(stats.wilcoxon(F[:, bi], F[:, list(M).index(n)]).pvalue))
    res["stats"] = {"friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue), "best_cv": best,
                    "wilcoxon_vs_best": {n: [p, float(a)] for n, p, a in zip(others, pw, holm(pw))}}
    ada = hold_pred["AdaBoost"] == yte.values
    res["stats"]["mcnemar_holdout_vs_adaboost"] = {
        n: mcnemar_exact(ada, hold_pred[n] == yte.values) for n in M if n != "AdaBoost"}
    # repeated 10x10 CV, corrected resampled t-test, for the three leading models
    rcv = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=SEED)
    top3 = sorted(M, key=lambda n: -cvr[n]["acc"][0])[:3]
    if "AdaBoost" not in top3: top3.append("AdaBoost")
    R = {n: cross_validate(make_pipe(M[n]), X, y, cv=rcv, scoring="accuracy", n_jobs=-1)["test_score"] for n in top3}
    res["repeated_cv"] = {n: [float(R[n].mean()), float(R[n].std(ddof=1))] for n in top3}
    ntr = int(len(y) * .9); nte = len(y) - ntr
    res["stats"]["repeated_cv_corrected_t"] = {f"{a} vs {b}": nb_corrected_t(R[a] - R[b], ntr, nte)
                                               for a, b in itertools.combinations(top3, 2)}

    # ---- calibration --------------------------------------------------------------------------
    cal = CalibratedClassifierCV(make_pipe(M["AdaBoost"]), method="sigmoid", cv=5)
    o = cross_val_predict(cal, X, y, cv=cv, method="predict_proba")[:, 1]
    res["calibration_adaboost_sigmoid"] = {"brier": float(brier_score_loss(yv, o)), "ece": float(ece(yv, o, 10))}
    res["oof"] = {n: v.tolist() for n, v in oof.items() if n in ("AdaBoost", "Logistic Regression", "SVC", "Random Forest")}
    res["y"] = yv.tolist()

    # ---- grid search on the training split + nested CV for the tuned models ----------------------
    tuned, nested = {}, {}
    for n, m in M.items():
        gs = GridSearchCV(make_pipe(m), GRIDS[n], cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          scoring="accuracy", n_jobs=-1).fit(Xtr, ytr)
        pred, prob = gs.predict(Xte), gs.predict_proba(Xte)[:, 1]
        tuned[n] = {"best": {k.replace("clf__", ""): (v if not isinstance(v, (np.integer, np.floating)) else v.item())
                             for k, v in gs.best_params_.items()},
                    "inner_cv_acc": float(gs.best_score_), **metrics(yte.values, pred, prob)}
        outer = cross_val_predict(GridSearchCV(make_pipe(m), GRIDS[n], cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                               scoring="accuracy", n_jobs=-1), X, y, cv=cv)
        folds = [accuracy_score(yv[t], outer[t]) for _, t in cv.split(X, y)]
        nested[n] = [float(np.mean(folds)), float(np.std(folds, ddof=1))]
    res["tuned_holdout"], res["tuned_nested_cv"] = tuned, nested
    print(name, "done", file=sys.stderr)
    return res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    allres = {n: run_dataset(n) for n in ["WDBC", "WBCO", "BCC"]}
    json.dump(allres, open(OUT / "results.json", "w"), indent=1)
