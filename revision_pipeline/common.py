"""Shared helpers for the revision experiments (WDBC + two additional public datasets)."""
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 42
DATA = Path(__file__).parent / "data"


def models():
    """Eight classifiers, scikit-learn defaults except where the manuscript lists a value."""
    return {
        "AdaBoost": AdaBoostClassifier(random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "SVC": SVC(probability=True, random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "Extra Trees": ExtraTreesClassifier(random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Gaussian NB": GaussianNB(),
    }


def make_pipe(est):
    # The imputer is a no-op for complete data; it only matters for WBCO (16 missing values).
    # Scaler and imputer sit inside the pipeline, so they are fitted on training folds only.
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("clf", clone(est))])


def load(name):
    """Return X (DataFrame), y (1 = malignant / disease, 0 = benign / healthy)."""
    if name == "WDBC":
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer(as_frame=True)
        return d.data, (1 - d.target).astype(int)  # sklearn codes malignant as 0
    if name == "WBCO":
        cols = ["id", "Clump Thickness", "Cell Size Uniformity", "Cell Shape Uniformity",
                "Marginal Adhesion", "Epithelial Cell Size", "Bare Nuclei", "Bland Chromatin",
                "Normal Nucleoli", "Mitoses", "Class"]
        d = pd.read_csv(DATA / "breast-cancer-wisconsin.data", header=None, names=cols, na_values="?")
        return d.drop(columns=["id", "Class"]), (d["Class"] == 4).astype(int)
    if name == "BCC":  # Breast Cancer Coimbra
        d = pd.read_csv(DATA / "dataR2.csv")
        return d.drop(columns=["Classification"]), (d["Classification"] == 2).astype(int)
    raise ValueError(name)


def metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred), prec=precision_score(y, pred, zero_division=0),
                sens=recall_score(y, pred), spec=tn / (tn + fp), auc=roc_auc_score(y, prob),
                brier=brier_score_loss(y, prob), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def ece(y, prob, bins=5):
    """Expected calibration error with equal-width bins (few bins: the test set is small)."""
    y, prob = np.asarray(y), np.asarray(prob)
    idx = np.minimum((prob * bins).astype(int), bins - 1)
    return sum(abs(y[idx == b].mean() - prob[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())
