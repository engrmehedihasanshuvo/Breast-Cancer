"""LIME top-10 selection done inside each CV fold (training rows only) + ablation + enlarged LIME figures.
Run: python lime_ablation.py   (writes out/lime.json, out/lime_samples.png)"""
import json
from common import *
from scipy import stats
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import StratifiedKFold, train_test_split
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "out"
N_LIME, N_PERT = 50, 1000   # training rows explained per fold, perturbations per explanation


def lime_importance(clf, Xtr_s, names, n_rows=N_LIME, seed=SEED):
    """Mean |LIME weight| of the malignant class over n_rows random training rows."""
    ex = LimeTabularExplainer(Xtr_s, feature_names=names, class_names=["benign", "malignant"],
                              discretize_continuous=True, random_state=seed)
    rows = np.random.default_rng(seed).choice(len(Xtr_s), min(n_rows, len(Xtr_s)), replace=False)
    imp = np.zeros(Xtr_s.shape[1])
    for r in rows:
        e = ex.explain_instance(Xtr_s[r], clf.predict_proba, num_features=Xtr_s.shape[1],
                                num_samples=N_PERT, labels=(1,))
        for i, w in e.as_map()[1]: imp[i] += abs(w)
    return imp / len(rows)


def fit_ada(X, y):
    return AdaBoostClassifier(random_state=SEED).fit(X, y)


def main():
    X, y = load("WDBC"); names = list(X.columns); yv = y.values; Xv = X.values
    cv = StratifiedKFold(10, shuffle=True, random_state=SEED)
    groups = {g: [i for i, n in enumerate(names) if n.startswith(p)] for g, p in
              [("mean", "mean "), ("error", "(?!)"), ("worst", "worst ")]}
    groups["error"] = [i for i, n in enumerate(names) if n.endswith(" error")]
    groups["mean"] = [i for i, n in enumerate(names) if n.startswith("mean ")]
    arms = {k: [] for k in ["all30", "lime10", "random10", "mean10", "error10", "worst10"]}
    f1s = {k: [] for k in arms}; sel = np.zeros(len(names)); rng = np.random.default_rng(SEED)
    for tr, va in cv.split(Xv, yv):
        sc = StandardScaler().fit(Xv[tr]); A, B = sc.transform(Xv[tr]), sc.transform(Xv[va])
        top = np.argsort(-lime_importance(fit_ada(A, yv[tr]), A, names))[:10]; sel[top] += 1
        subsets = {"all30": list(range(30)), "lime10": list(top), "mean10": groups["mean"],
                   "error10": groups["error"], "worst10": groups["worst"]}
        for k, cols in subsets.items():
            p = fit_ada(A[:, cols], yv[tr]).predict(B[:, cols])
            arms[k].append(accuracy_score(yv[va], p)); f1s[k].append(f1_score(yv[va], p))
        ra, rf = [], []
        for _ in range(10):  # ten random 10-feature subsets per fold, averaged
            c = rng.choice(30, 10, replace=False); p = fit_ada(A[:, c], yv[tr]).predict(B[:, c])
            ra.append(accuracy_score(yv[va], p)); rf.append(f1_score(yv[va], p))
        arms["random10"].append(float(np.mean(ra))); f1s["random10"].append(float(np.mean(rf)))
    out = {"ablation_adaboost": {k: {"acc": [float(np.mean(v)), float(np.std(v, ddof=1))],
                                     "f1": [float(np.mean(f1s[k])), float(np.std(f1s[k], ddof=1))]} for k, v in arms.items()}}
    d = np.array(arms["lime10"]) - np.array(arms["all30"])
    out["lime10_vs_all30"] = {"mean_diff": float(d.mean()), "wilcoxon_p": 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(arms["lime10"], arms["all30"]).pvalue),
                              "folds_better": int((d > 0).sum()), "folds_equal": int((d == 0).sum()), "folds_worse": int((d < 0).sum())}
    out["selection_frequency"] = {n: int(c) for n, c in sorted(zip(names, sel), key=lambda t: -t[1])}

    # ---- the 80/20 split used in the paper: top-10 from training rows, evaluated on the held-out rows ----
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
    sc = StandardScaler().fit(Xtr); A, B = sc.transform(Xtr), sc.transform(Xte)
    ada, lr = fit_ada(A, ytr), LogisticRegression(max_iter=1000, random_state=SEED).fit(A, ytr)
    imp_a, imp_l = lime_importance(ada, A, names), lime_importance(lr, A, names)
    ta, tl = list(np.argsort(-imp_a)[:10]), list(np.argsort(-imp_l)[:10])
    out["top10_adaboost"] = [(names[i], float(imp_a[i])) for i in ta]
    out["top10_logreg"] = [(names[i], float(imp_l[i])) for i in tl]
    out["top10_overlap"] = len(set(ta) & set(tl))
    out["holdout_top10_vs_all"] = {
        "all30": accuracy_score(yte, ada.predict(B)),
        "lime10": accuracy_score(yte, fit_ada(A[:, ta], ytr).predict(B[:, ta]))}

    # ---- enlarged local explanations: two benign and two malignant test rows ----------------------
    ex = LimeTabularExplainer(A, feature_names=names, class_names=["benign", "malignant"],
                              discretize_continuous=True, random_state=SEED)
    pick = list(np.where(yte.values == 0)[0][:2]) + list(np.where(yte.values == 1)[0][:2])
    fig, axs = plt.subplots(2, 2, figsize=(16, 11)); info = []
    for ax, r in zip(axs.ravel(), pick):
        e = ex.explain_instance(B[r], ada.predict_proba, num_features=8, num_samples=5000, labels=(1,))
        pr = ada.predict_proba(B[r:r + 1])[0, 1]; w = e.as_list(label=1)[::-1]
        ax.barh([t[0] for t in w], [t[1] for t in w], color=["#c0392b" if t[1] > 0 else "#2e6da4" for t in w])
        ax.set_title(f"Sample {r} ({'malignant' if yte.values[r] else 'benign'}), P(malignant) = {pr:.3f}", fontsize=15)
        ax.tick_params(labelsize=13); ax.axvline(0, color="k", lw=.8)
        ax.set_xlabel("LIME weight (red: malignant, blue: benign)", fontsize=13)
        info.append({"row": int(r), "true": int(yte.values[r]), "p_malignant": float(pr)})
    plt.tight_layout(); plt.savefig(OUT / "lime_samples.png", dpi=300, bbox_inches="tight"); plt.close()
    out["lime_samples"] = info

    # ---- LIME top features on the two additional datasets -----------------------------------------
    for ds in ["WBCO", "BCC"]:
        X2, y2 = load(ds); a, b, c, d2 = train_test_split(X2, y2, test_size=.2, random_state=SEED, stratify=y2)
        pre = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]).fit(a)
        A2 = pre.transform(a); m = fit_ada(A2, c)
        imp = lime_importance(m, A2, list(X2.columns))
        out[f"top_features_{ds}"] = [(X2.columns[i], float(imp[i])) for i in np.argsort(-imp)[:5]]
    json.dump(out, open(OUT / "lime.json", "w"), indent=1)


if __name__ == "__main__":
    main()
