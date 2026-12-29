"""Made-up data for the examples. Nothing here comes from the competition."""
import numpy as np


def make_data(n_rows, seed):
    """Return 20 columns of random numbers and a yes/no answer.

    Only the first six columns matter. The rest are noise, and the answer
    itself has luck in it, so no model can be perfect.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, 20))
    signal = (
        1.4 * X[:, 0]
        - 1.1 * X[:, 1]
        + 1.2 * X[:, 2] * X[:, 3]
        + 1.1 * np.sin(2 * X[:, 4])
        + 0.8 * X[:, 5]
    )
    chance = 1 / (1 + np.exp(-(signal - 1.8)))
    y = (rng.random(n_rows) < chance).astype(int)
    return X, y
