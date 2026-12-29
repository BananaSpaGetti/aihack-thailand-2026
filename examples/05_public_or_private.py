"""Which file should you hand in: the public leaderboard's favourite, or your own tests' favourite?

Everything is made up. A team has 120 files of slightly different quality.
The public leaderboard scores them on a small set of rows, the team's own
tests use a larger set, and the private leaderboard decides the final rank.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

FILES = 120
REPEATS = 20
ROWS = {"public": 1500, "own tests": 6000, "private": 6000}


def score_all(rng, noise, n_rows):
    """Score every file on one set of made-up rows."""
    risk = rng.normal(size=n_rows)
    y = rng.random(n_rows) < 1 / (1 + np.exp(2.5 - 2.4 * risk))
    return np.array(
        [roc_auc_score(y, risk + n * rng.normal(size=n_rows)) for n in noise]
    )


results = {"public": [], "own tests": []}
for seed in range(REPEATS):
    rng = np.random.default_rng(seed)
    noise = rng.uniform(0.45, 0.6, size=FILES)
    scores = {name: score_all(rng, noise, n) for name, n in ROWS.items()}
    for name in results:
        pick = scores[name].argmax()
        place = 1 + (scores["private"] > scores["private"][pick]).sum()
        results[name].append((scores[name][pick], scores["private"][pick], place))

print(f"{'file chosen by':<16}{'score when chosen':>18}{'private score':>15}{'place out of 120':>18}")
for name, rows in results.items():
    chosen, private, place = np.mean(rows, axis=0)
    print(f"{name:<16}{chosen:>18.3f}{private:>15.3f}{place:>18.0f}")
