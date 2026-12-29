"""A blend that quietly loses a model, and one that refuses to run.

The quiet version skips a model it can't find. It prints no error, and the
only sign that something is wrong is a slightly different score.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
y = (rng.random(5000) < 0.2).astype(int)
saved = {name: y + rng.normal(scale=1.1, size=5000) for name in ("model_a", "model_b")}
wanted = ["model_a", "model_b", "model_c"]  # model_c was saved under another name
saved["model_c_v2"] = y + rng.normal(scale=1.1, size=5000)


def quiet_blend(names):
    found = [saved[n] for n in names if n in saved]
    return np.mean(found, axis=0)


def strict_blend(names):
    missing = [n for n in names if n not in saved]
    if missing:
        raise FileNotFoundError(f"missing from the blend: {', '.join(missing)}")
    return np.mean([saved[n] for n in names], axis=0)


print(f"quiet blend, no error shown: {roc_auc_score(y, quiet_blend(wanted)):.3f}")
try:
    strict_blend(wanted)
except FileNotFoundError as error:
    print(f"strict blend stops:          {error}")
fixed = ["model_a", "model_b", "model_c_v2"]
print(f"strict blend, name fixed:    {roc_auc_score(y, strict_blend(fixed)):.3f}")
