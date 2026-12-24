"""Writes the results of Python XGBoost that the Racket tests compare with.

nix run .#python-fixtures    (from the repository root)
"""

import json
import math
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xgboost as xgb

REPOSITORY = Path(__file__).resolve().parents[2]
PINS = REPOSITORY / "scripts" / "release" / "pins.rktd"
FIXTURES = REPOSITORY / "xgboost" / "tests" / "python"

TRAIN_ROWS = 240
EVAL_ROWS = 80
COLUMNS = 5
# Few enough that each bin of a node has rows: an empty one ties two splits.
LEVELS = np.arange(-4, 5) / 4
WEIGHTS = np.arange(1, 7) / 2
FOLDS = 4
ROUNDS = 12
ROUND_LIMIT = 200
PATIENCE = 5
NOISE = 1e-6
NOISE_TRIALS = 5
WIDTH = 100


@dataclass(frozen=True)
class Case:
    name: str
    seed: int
    params: dict
    label: object
    missing: float = 0.0
    weighted: bool = False


def regression_label(x, rng):
    signal = 3 * np.sin(2 * x[:, 0]) + x[:, 1] * x[:, 2] + 0.5 * x[:, 3]
    return np.round(signal + rng.normal(0, 0.5, len(x)), 3)


def binary_label(x, rng):
    signal = 1.5 * x[:, 0] - x[:, 1] * x[:, 2]
    return (signal + rng.normal(0, 1.0, len(x)) > 0.4).astype(int)


def class_label(x, rng):
    scores = np.stack([x[:, 0], x[:, 1] * x[:, 2], 0.6 - x[:, 3]], axis=1)
    return np.argmax(scores + rng.normal(0, 0.4, scores.shape), axis=1)


CASES = [
    Case(
        name="regression",
        seed=2,
        params={
            "objective": "reg:squarederror",
            "eval_metric": ["mae", "rmse"],
            "eta": 0.3,
            "max_depth": 2,
            # Between two row counts: a node on the limit is kept or dropped by rounding.
            "min_child_weight": 5.5,
        },
        label=regression_label,
        missing=0.1,
    ),
    Case(
        name="binary",
        seed=0,
        params={
            "objective": "binary:logistic",
            "eval_metric": ["logloss", "auc"],
            "eta": 0.4,
            "max_depth": 2,
            "min_child_weight": 2,
        },
        label=binary_label,
        missing=0.1,
        weighted=True,
    ),
    Case(
        name="multiclass-softprob",
        seed=0,
        params={
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": ["merror", "mlogloss"],
            "eta": 0.4,
            "max_depth": 2,
            "min_child_weight": 3,
        },
        label=class_label,
    ),
    Case(
        name="multiclass-softmax",
        seed=17,
        params={
            "objective": "multi:softmax",
            "num_class": 3,
            "eval_metric": ["mlogloss", "merror"],
            "eta": 0.4,
            "max_depth": 2,
            "min_child_weight": 3,
        },
        label=class_label,
    ),
]


class Unsuitable(Exception):
    """A seed whose data makes a poor fixture."""


def pinned_version():
    return re.search(r'\(version "([^"]+)"\)', PINS.read_text()).group(1)


def draw(case, rng, rows):
    x = rng.choice(LEVELS, (rows, COLUMNS))
    y = case.label(x, rng)
    x[rng.random(x.shape) < case.missing] = np.nan
    return x, y, rng.choice(WEIGHTS, rows) if case.weighted else None


def matrix(x, y, weight):
    return xgb.DMatrix(
        x.astype(np.float32), label=y.astype(np.float32), weight=weight, nthread=1
    )


def draw_folds(rng):
    everything = np.arange(TRAIN_ROWS)
    tests = np.array_split(rng.permutation(everything), FOLDS)
    return [(np.setdiff1d(everything, test), np.sort(test)) for test in tests]


def splits(booster):
    def shape(node):
        if "leaf" in node:
            return "leaf"
        return (
            node["split"],
            node["split_condition"],
            node["yes"],
            node["missing"],
            [shape(child) for child in node["children"]],
        )

    return [shape(json.loads(tree)) for tree in booster.get_dump(dump_format="json")]


def refuse_fragile(params, x, y, weight, stopped_rounds, rng):
    """Another platform rounds differently; it must still choose the same splits."""
    rounds = max(ROUNDS, stopped_rounds)
    weight = np.ones(len(x)) if weight is None else weight
    expected = splits(xgb.train(params, matrix(x, y, weight), rounds))
    for _ in range(NOISE_TRIALS):
        noisy = weight * (1 + NOISE * rng.normal(0, 1, len(x)))
        if splits(xgb.train(params, matrix(x, y, noisy), rounds)) != expected:
            raise Unsuitable("rounding changes a split")


def history(evals_result):
    return [
        [name, metric, *scores]
        for name, metrics in evals_result.items()
        for metric, scores in metrics.items()
    ]


def cv_scores(results):
    return [[key, *map(float, values)] for key, values in results.items()]


def data(name, x, y, weight):
    weights = [] if weight is None else [("weights", *weight.tolist())]
    return (name, ("labels", *y.tolist()), *weights, ("rows", *x.tolist()))


def generate(case, version):
    rng = np.random.default_rng(case.seed)
    x, y, weight = draw(case, rng, TRAIN_ROWS)
    eval_x, eval_y, eval_weight = draw(case, rng, EVAL_ROWS)
    folds = draw_folds(rng)
    params = {**case.params, "nthread": 1, "seed": 0}
    dtrain, deval = matrix(x, y, weight), matrix(eval_x, eval_y, eval_weight)
    evals = [(dtrain, "train"), (deval, "eval")]

    scores = {}
    booster = xgb.train(params, dtrain, ROUNDS, evals=evals, evals_result=scores, verbose_eval=False)

    stopped_scores = {}
    stopped = xgb.train(
        params,
        dtrain,
        ROUND_LIMIT,
        evals=evals,
        early_stopping_rounds=PATIENCE,
        evals_result=stopped_scores,
        verbose_eval=False,
    )
    best = stopped.best_iteration
    if not 0 < best < ROUND_LIMIT - PATIENCE:
        raise Unsuitable(f"early stopping has nothing to find; best round {best}")

    def cross_validate(rounds, patience=None):
        return xgb.cv(
            params,
            dtrain,
            rounds,
            folds=folds,
            early_stopping_rounds=patience,
            as_pandas=False,
            verbose_eval=False,
        )

    cv, stopped_cv = cross_validate(ROUNDS), cross_validate(ROUND_LIMIT, PATIENCE)
    stopped_cv_rounds = len(next(iter(stopped_cv.values())))
    if not 1 < stopped_cv_rounds < ROUND_LIMIT - PATIENCE:
        raise Unsuitable(f"cv stops at round {stopped_cv_rounds}")

    refuse_fragile(params, x, y, weight, stopped.num_boosted_rounds(), rng)
    for train, _ in folds:
        fold_weight = None if weight is None else weight[train]
        refuse_fragile(params, x[train], y[train], fold_weight, stopped_cv_rounds + PATIENCE, rng)

    return [
        ("case", case.name),
        ("xgboost", version),
        (
            "params",
            *(
                [key, value]
                for key, values in params.items()
                for value in (values if isinstance(values, list) else [values])
            ),
        ),
        data("train", x, y, weight),
        data("eval", eval_x, eval_y, eval_weight),
        (
            "training",
            ("rounds", ROUNDS),
            ("history", *history(scores)),
            (
                "predictions",
                ("train", *booster.predict(dtrain).tolist()),
                ("eval", *booster.predict(deval).tolist()),
            ),
        ),
        (
            "early-stopping",
            ("rounds", ROUND_LIMIT),
            ("patience", PATIENCE),
            ("history", *history(stopped_scores)),
            ("best-iteration", best),
            ("best-score", float(stopped.best_score)),
            (
                "predictions",
                (
                    "eval-best-iteration",
                    *stopped.predict(deval, iteration_range=(0, best + 1)).tolist(),
                ),
                ("eval-all-rounds", *stopped.predict(deval).tolist()),
            ),
        ),
        (
            "cv",
            ("folds", *([("train", *a.tolist()), ("test", *b.tolist())] for a, b in folds)),
            ("rounds", ROUNDS),
            ("scores", *cv_scores(cv)),
            (
                "early-stopping",
                ("rounds", ROUND_LIMIT),
                ("patience", PATIENCE),
                ("scores", *cv_scores(stopped_cv)),
            ),
        ),
    ]


def atom(value):
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, float) and not math.isfinite(value):
        return "+nan.0" if math.isnan(value) else f"{'+' if value > 0 else '-'}inf.0"
    return repr(value)


def write(value, indent=0):
    """An S-expression; a tuple is a field, whose first element is a symbol."""
    if not isinstance(value, (list, tuple)):
        return atom(value)
    items = [write(item, indent + 1) for item in value]
    if isinstance(value, tuple):
        items[0] = value[0]
    line = f"({' '.join(items)})"
    if "\n" not in line and indent + len(line) <= WIDTH:
        return line
    margin = " " * (indent + 1)
    if any(isinstance(item, (list, tuple)) for item in value):
        return f"({f'{chr(10)}{margin}'.join(items)})"
    filled = textwrap.fill(
        " ".join(items),
        WIDTH - 1,
        initial_indent=margin,
        subsequent_indent=margin,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return f"({filled.lstrip()})"


def main():
    version = pinned_version()
    if xgb.__version__ != version:
        sys.exit(f"Python XGBoost is {xgb.__version__}; {PINS} has {version}")
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURES
    directory.mkdir(parents=True, exist_ok=True)
    stale = {file.stem for file in directory.glob("*.rktd")} - {case.name for case in CASES}
    if stale:
        sys.exit(f"{directory}: no case is named {', '.join(sorted(stale))}; delete the files")
    for case in CASES:
        try:
            fixture = generate(case, version)
        except Unsuitable as problem:
            sys.exit(f"{case.name}: {problem}; use another seed")
        file = directory / f"{case.name}.rktd"
        file.write_text(write(fixture) + "\n")
        print(f"{file}: {file.stat().st_size} bytes")


if __name__ == "__main__":
    main()
