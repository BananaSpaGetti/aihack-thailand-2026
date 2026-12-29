"""Try enough useless ideas and one of them will look good.

Every "idea" here is random noise added to a finished set of scores, so
none of them can really help. The best one on the first set of rows still
looks like progress, until a second set of rows is used to check it.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from toy_data import make_data

X, y = make_data(4000, seed=6)
X_first, y_first = make_data(3000, seed=7)
X_second, y_second = make_data(3000, seed=8)

model = LogisticRegression(max_iter=1000).fit(X, y)
base_first = model.decision_function(X_first)
base_second = model.decision_function(X_second)
start_first = roc_auc_score(y_first, base_first)
start_second = roc_auc_score(y_second, base_second)

rng = np.random.default_rng(0)
gains = []
for _ in range(50):
    first = base_first + 0.15 * rng.normal(size=len(y_first))
    second = base_second + 0.15 * rng.normal(size=len(y_second))
    gains.append(
        (
            roc_auc_score(y_first, first) - start_first,
            roc_auc_score(y_second, second) - start_second,
        )
    )

winner = max(gains)
print("useless ideas tried:                 50")
print(f"looked like a gain on the first set: {sum(g[0] > 0 for g in gains)}")
print(f"best idea, first set:                {winner[0]:+.4f}")
print(f"same idea, second set:               {winner[1]:+.4f}")
