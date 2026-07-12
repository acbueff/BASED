"""Supplementary robustness for the M1-alive verdict (OUTSIDE the frozen bar; descriptive only).
Answers two red-team riders on top of the frozen visual_mean/PCA<=128 primary:
  (1) last-token pooling (decoder-facing, query-contextualized summary) — does the model's forward pass
      extract the distinction even if the mean-pooled visual tokens don't?
  (2) raw-dim (NO PCA) L2-logistic — could PCA have discarded a low-variance discriminative direction?
GroupKFold=5 by video, best-layer OOF AUC (no permutation null; the null floor is ~0.52 from the frozen run).
"""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

z = np.load("research/m1_alive_features.npz", allow_pickle=False)
g = z["groups"]
y = np.r_[np.ones(len(g)), np.zeros(len(g))].astype(int)
gg = np.r_[g, g]
CV = GroupKFold(5)


def auc_at(pos, neg, L, reducer):
    X = np.r_[pos[:, L, :], neg[:, L, :]].astype(np.float64)
    if reducer == "pca128":
        pipe = Pipeline([("sc", StandardScaler()), ("pca", PCA(128, random_state=0)),
                         ("lr", LogisticRegression(C=1.0, max_iter=2000))])
    else:
        pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=2000))])
    p = cross_val_predict(pipe, X, y, groups=gg, cv=CV, method="predict_proba", n_jobs=5)[:, 1]
    return roc_auc_score(y, p)


for pool in ("visual_mean", "last"):
    pos, neg = z[f"present_{pool}"].astype(np.float32), z[f"absent_{pool}"].astype(np.float32)
    nL = pos.shape[1]
    pca = [auc_at(pos, neg, L, "pca128") for L in range(nL)]
    stride = list(range(0, nL, 5)) + [nL - 1]
    raw = {L: auc_at(pos, neg, L, "raw") for L in stride}
    bl = int(np.argmax(pca))
    print(f"[{pool}] PCA128 best-layer AUC={max(pca):.3f} (L{bl}); "
          f"raw-dim(no PCA) AUC by layer: " + " ".join(f"L{L}:{raw[L]:.3f}" for L in stride), flush=True)
print("[done] if all <= ~0.60 -> DEAD is robust to pooling AND to the PCA bottleneck", flush=True)
