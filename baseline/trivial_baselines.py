"""
trivial_baselines.py — Reference predictors for the CLIP2 validation set
========================================================================

Scores three simple predictors against the validation correctness scores,
as points of comparison for the Whisper baseline:

1. Mean predictor      — every item gets the mean training correctness.
2. Random predictor    — uniform random scores in [0, 100], averaged over 10 seeds.
3. Severity mean       — each item gets the mean training correctness of its
                         hearing-loss severity group.

An "oracle" severity predictor (group means computed on the validation set
itself) is also printed as an upper bound for any severity-only predictor.

Training correctness is in [0, 1] and is rescaled to [0, 100] to match the
validation file.

Usage
-----
    python trivial_baselines.py \
        --train /path/to/clip2/metadata/train_metadata.json \
        --valid /path/to/clip2/metadata/valid_metadata_evalai.json
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, help="Path to train_metadata.json")
    p.add_argument("--valid", required=True, help="Path to the validation metadata with correctness scores")
    p.add_argument("--severity-column", default="hearing_loss", help="Column holding the hearing-loss severity")
    p.add_argument("--n-seeds", type=int, default=10, help="Number of seeds for the random predictor")
    args = p.parse_args()

    train = pd.read_json(args.train)
    valid = pd.read_json(args.valid)
    y  = valid["correctness"].to_numpy()
    hl = args.severity_column

    def rmse(pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((pred - y) ** 2)))

    def pcc(pred: np.ndarray) -> float:
        return float(pearsonr(pred, y)[0])

    # 1. Mean predictor (PCC is undefined for a constant prediction)
    p_mean = np.full_like(y, train["correctness"].mean() * 100, dtype=float)
    print("Mean:", rmse(p_mean), "PCC: n/a")

    # 2. Random predictor
    r = np.array([
        (rmse(pred), pcc(pred))
        for pred in (np.random.default_rng(s).uniform(0, 100, len(y)) for s in range(args.n_seeds))
    ])
    print("Random:", r.mean(0), "±", r.std(0))

    # 3. Severity-mean predictor
    means = train.groupby(hl)["correctness"].mean()
    p_sev = valid[hl].map(means).to_numpy() * 100
    print("Severity mean:", rmse(p_sev), pcc(p_sev))

    # Oracle: group means taken from the validation set itself
    oracle = valid[hl].map(valid.groupby(hl)["correctness"].mean()).to_numpy()
    print("Oracle severity:", rmse(oracle), pcc(oracle))


if __name__ == "__main__":
    main()
