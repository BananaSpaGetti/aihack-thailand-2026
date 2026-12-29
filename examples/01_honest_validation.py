"""Why a model's score on its own training rows can't be trusted.

Each model is scored three ways:
  training rows  the model has already seen the answers
  out-of-fold    every row is scored by a model that never saw that row
  unseen rows    fresh rows, standing in for the hidden final test
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from toy_data import make_data

X, y = make_data(10000, seed=1)
X_unseen, y_unseen = make_data(20000, seed=2)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

print(f"{'model':<16}{'training rows':>15}{'out-of-fold':>13}{'unseen rows':>13}")
for name, leaf in [("very cautious", 400), ("balanced", 20), ("memorises", 1)]:
    model = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=leaf, random_state=0, n_jobs=-1
    )
    oof = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
    model.fit(X, y)
    train = roc_auc_score(y, model.predict_proba(X)[:, 1])
    unseen = roc_auc_score(y_unseen, model.predict_proba(X_unseen)[:, 1])
    print(f"{name:<16}{train:>15.3f}{roc_auc_score(y, oof):>13.3f}{unseen:>13.3f}")
