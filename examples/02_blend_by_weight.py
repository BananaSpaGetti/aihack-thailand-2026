"""Mixing two different models, and choosing how much to trust each one.

The weight is chosen on one set of rows and then checked on another set,
so the check is not flattered by the choosing.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from toy_data import make_data


def to_rank(scores):
    """Turn scores into positions from 0 to 1, so models share one scale."""
    return np.argsort(np.argsort(scores)) / (len(scores) - 1)


X, y = make_data(2000, seed=3)
X_choose, y_choose = make_data(10000, seed=4)
X_check, y_check = make_data(10000, seed=5)

trees = HistGradientBoostingClassifier(random_state=0).fit(X, y)
linear = LogisticRegression(max_iter=1000).fit(X, y)


def blend(rows, weight):
    a = to_rank(trees.predict_proba(rows)[:, 1])
    b = to_rank(linear.predict_proba(rows)[:, 1])
    return weight * a + (1 - weight) * b


weights = np.arange(0, 1.01, 0.1)
scores = [roc_auc_score(y_choose, blend(X_choose, w)) for w in weights]
best = weights[int(np.argmax(scores))]

print(f"weight chosen for the tree model: {best:.1f}")
print(f"{'':<14}{'rows used to choose':>21}{'rows used to check':>20}")
for name, w in [("trees only", 1.0), ("linear only", 0.0), ("blend", best)]:
    choose = roc_auc_score(y_choose, blend(X_choose, w))
    check = roc_auc_score(y_check, blend(X_check, w))
    print(f"{name:<14}{choose:>21.3f}{check:>20.3f}")
