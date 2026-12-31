"""Writes the results of Python XGBoost that the Racket tests compare with.

nix run .#python-fixtures    (from the repository root)
"""

import json
import math
import re
import sys
import textwrap
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.figure import Figure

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
PRINT_PERIOD = 5
EARLIER_ROUNDS = 6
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
    extras: tuple = ()


def regression_label(x, rng):
    signal = 3 * np.sin(2 * x[:, 0]) + x[:, 1] * x[:, 2] + 0.5 * x[:, 3]
    return np.round(signal + rng.normal(0, 0.5, len(x)), 3)


def positive_label(x, rng):
    return np.round(np.exp(regression_label(x, rng) / 3), 3)


def binary_label(x, rng):
    signal = 1.5 * x[:, 0] - x[:, 1] * x[:, 2]
    return (signal + rng.normal(0, 1.0, len(x)) > 0.4).astype(int)


def class_label(x, rng):
    scores = np.stack([x[:, 0], x[:, 1] * x[:, 2], 0.6 - x[:, 3]], axis=1)
    return np.argmax(scores + rng.normal(0, 0.4, scores.shape), axis=1)


def two_labels(x, rng):
    return np.stack([binary_label(x, rng), binary_label(-x, rng)], axis=1)


def two_targets(x, rng):
    return np.stack([regression_label(x, rng), regression_label(x[:, ::-1], rng)], axis=1)


def two_positive_targets(x, rng):
    return np.round(np.exp(two_targets(x, rng) / 3), 3)


TWO_TARGETS = {
    "objective": "reg:squarederror",
    "eval_metric": ["mae", "rmse"],
    "eta": 0.3,
    "max_depth": 2,
    "min_child_weight": 5.5,
}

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
        extras=(
            "custom-metric",
            "cv-custom-metric",
            "cv-sampled",
            "learning-rates",
            "continued-sampled",
        ),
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
        extras=("custom-metric", "custom-objective"),
    ),
    Case(
        name="multiclass-softprob",
        seed=2,
        params={
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": ["merror", "mlogloss"],
            "eta": 0.4,
            "max_depth": 2,
            "min_child_weight": 3,
        },
        label=class_label,
        extras=("dart-objective",),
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
    Case(
        name="expectiles",
        seed=0,
        params={
            "objective": "reg:expectileerror",
            "expectile_alpha": "[0.1, 0.5, 0.9]",
            "eta": 0.3,
            "max_depth": 2,
            "min_child_weight": 5.5,
        },
        label=regression_label,
        weighted=True,
    ),
    Case(
        name="normal",
        seed=0,
        params={
            "objective": "reg:normal",
            "eta": 0.3,
            "max_depth": 2,
            "min_child_weight": 5.5,
        },
        label=regression_label,
    ),
    Case(
        name="squaredlog1p",
        seed=0,
        params={
            "objective": "reg:squaredlog1perror",
            "eval_metric": ["mae", "rmsle"],
            "eta": 0.3,
            "max_depth": 2,
            "min_child_weight": 5.5,
        },
        label=positive_label,
    ),
    Case(
        name="squaredlog1p-two-targets",
        seed=0,
        params={
            "objective": "reg:squaredlog1perror",
            "eval_metric": ["mae", "rmsle"],
            "eta": 0.3,
            "max_depth": 2,
            "min_child_weight": 5.5,
        },
        label=two_positive_targets,
    ),
    Case(
        name="two-targets",
        seed=5,
        params=TWO_TARGETS,
        label=two_targets,
        missing=0.1,
        weighted=True,
        extras=("custom-metric", "custom-squared-error"),
    ),
    Case(
        name="two-targets-one-tree",
        seed=0,
        params={**TWO_TARGETS, "multi_strategy": "multi_output_tree"},
        label=two_targets,
    ),
    Case(
        name="two-labels",
        seed=1,
        params={
            "objective": "binary:logistic",
            "eval_metric": ["logloss", "auc"],
            "eta": 0.4,
            "max_depth": 2,
            "min_child_weight": 2,
        },
        label=two_labels,
    ),
]


PREDICTION_TRAIN_ROWS = 60
PREDICTION_ROWS = 5
PREDICTION_COLUMNS = 4
PREDICTION_ROUNDS = 5
RANGES = [(0, 2), (2, 4), (2, 0)]
OUTPUTS = {
    "value": {},
    "margin": {"output_margin": True},
    "contribs": {"pred_contribs": True},
    "approx-contribs": {"pred_contribs": True, "approx_contribs": True},
    "interactions": {"pred_interactions": True},
    "leaf": {"pred_leaf": True},
}


@dataclass(frozen=True)
class PredictionCase:
    name: str
    params: dict
    label: object = regression_label
    rounds: int = PREDICTION_ROUNDS
    outputs: tuple = tuple(OUTPUTS)
    weighted: bool = False
    seed: int = 0


SQUARED_ERROR = {"objective": "reg:squarederror"}

PREDICTION_CASES = [
    PredictionCase("regression", SQUARED_ERROR),
    PredictionCase("binary", {"objective": "binary:logistic"}, binary_label),
    PredictionCase("softmax", {"objective": "multi:softmax", "num_class": 3}, class_label),
    PredictionCase("softprob", {"objective": "multi:softprob", "num_class": 3}, class_label),
    PredictionCase("two-labels", {"objective": "binary:logistic"}, two_labels),
    # With weights, as rounding would choose between splits of equal gain.
    PredictionCase(
        "two-quantiles",
        {"objective": "reg:quantileerror", "quantile_alpha": "[0.25, 0.75]"},
        weighted=True,
    ),
    PredictionCase(
        "expectiles",
        {"objective": "reg:expectileerror", "expectile_alpha": "[0.25, 0.75]"},
        weighted=True,
    ),
    PredictionCase("normal", {"objective": "reg:normal"}),
    PredictionCase("squaredlog1p", {"objective": "reg:squaredlog1perror"}, positive_label),
    # At this rate every tree is dropped, whatever the platform's random numbers are.
    PredictionCase("dart", {**SQUARED_ERROR, "booster": "dart", "rate_drop": 1}),
    PredictionCase("forest", {**SQUARED_ERROR, "num_parallel_tree": 4}),
    PredictionCase("one-tree", SQUARED_ERROR, rounds=1),
    PredictionCase(
        "multi-output-tree",
        {**SQUARED_ERROR, "multi_strategy": "multi_output_tree"},
        two_targets,
        outputs=("value", "margin", "contribs", "interactions", "leaf"),
    ),
]


CATEGORICAL_TRAIN_ROWS = 150
CATEGORICAL_ROWS = 12
CATEGORICAL_ROUNDS = 6

# In the order of pandas, which is that of code points.
COLORS = ["", "10", "9", "Zinc", "blue", "red", "é"]
SHAPES = ["cone", "cube", "ring"]
ZIPS = [-5, 10, 20, 100]
SIZES = ["tiny", "small", "medium", "large", "huge"]


@dataclass(frozen=True)
class CategoricalCase:
    name: str
    params: dict
    # By column, its values, or None for numbers.
    columns: dict
    missing: float = 0.0
    seed: int = 0


CATEGORICAL_CASES = [
    CategoricalCase(
        "mixed",
        SQUARED_ERROR,
        {"color": COLORS, "size": None, "shape": SHAPES, "zip": ZIPS},
        missing=0.1,
    ),
    # Fewer categories than the limit are split one by one, others into two sets.
    CategoricalCase(
        "onehot", {**SQUARED_ERROR, "max_cat_to_onehot": 5}, {"color": COLORS, "shape": SHAPES}
    ),
]


QUANTILE_TRAIN_ROWS = 200
QUANTILE_ROWS = 40
QUANTILE_ROUNDS = 6
# More values than bins, so the cuts lie between them.
FINE_LEVELS = np.arange(-64, 65) / 32


@dataclass(frozen=True)
class QuantileCase:
    name: str
    seed: int
    params: dict
    label: object
    missing: float = 0.0
    weighted: bool = False
    ranking: bool = False
    # Whether the first column is of text.
    text: bool = False


def quantile_grade(x, rng):
    return np.digitize(2 * x[:, 0] + rng.normal(0, 0.5, len(x)), [-1, 0.5, 2])


QUANTILE_CASES = [
    QuantileCase(
        "weighted",
        seed=19,
        params={**SQUARED_ERROR, "max_bin": 16},
        label=regression_label,
        missing=0.1,
        weighted=True,
    ),
    QuantileCase(
        "binary",
        seed=1,
        params={"objective": "binary:logistic", "max_bin": 64},
        label=binary_label,
        missing=0.1,
    ),
    QuantileCase(
        "categorical",
        seed=15,
        params={**SQUARED_ERROR, "max_bin": 16},
        label=regression_label,
        missing=0.1,
        text=True,
    ),
    QuantileCase(
        "ranking",
        seed=0,
        params={"objective": "rank:ndcg", "eval_metric": "ndcg@5", "max_bin": 16},
        label=quantile_grade,
        weighted=True,
        ranking=True,
    ),
]


NAN, INFINITY = math.nan, math.inf

# metric, maximize (None: by the name), patience, min_delta, scores
STOPPING = [
    ("rmse", None, 2, 0, [3.0, 2.0, 1.0, 1.5, 1.25, 0.5]),
    ("rmse", None, 3, 0, [3.0, 2.0, 2.5, 2.25, 1.0, 1.5]),
    ("rmse", None, 2, 0, [1.0, 1.0, 1.0, 0.5]),
    ("rmse", True, 2, 0, [1.0, 2.0, 1.5, 1.0, 3.0]),
    ("auc", False, 1, 0, [0.5, 0.25, 0.75, 0.125]),
    ("rmse", None, 2, 0, [NAN, 1.0, 0.5, 0.25]),
    ("rmse", None, 2, 0, [2.0, NAN, 1.0, NAN, NAN, 0.5]),
    ("rmse", None, 2, 0, [INFINITY, INFINITY, 1.0, 2.0, INFINITY, 0.5]),
    ("auc", None, 2, 0, [-INFINITY, 0.5, INFINITY, INFINITY, 1.0, 2.0]),
    ("rmse", None, 2, 0.25, [1.0, 0.875, 0.75, 0.5]),
    ("rmse", None, 2, 0.25, [1.0, 0.75, 0.5, 0.375, 0.25, 0.0]),
    ("auc", None, 1, 0.1, [0.5, 0.75, 0.8, 0.95]),
    ("auc", None, 1, 0, [0.5, 0.75, 0.625]),
    ("aucpr", None, 1, 0, [0.5, 0.75, 0.625]),
    ("pre@2", None, 1, 0, [0.5, 0.75, 0.625]),
    ("map@3-", None, 1, 0, [0.5, 0.75, 0.625]),
    ("ndcg@5", None, 1, 0, [0.5, 0.75, 0.625]),
    ("mape", None, 1, 0, [0.5, 0.75, 0.625]),
    ("precision", None, 1, 0, [0.5, 0.75, 0.625]),
    ("accuracy", None, 1, 0, [0.5, 0.75, 0.625]),
    ("AUC", None, 1, 0, [0.5, 0.75, 0.625]),
    ("my-auc", None, 1, 0, [0.5, 0.75, 0.625]),
    ("ams@0.15", None, 1, 0, [0.5, 0.75, 0.625]),
    ("interval-regression-accuracy", None, 1, 0, [0.5, 0.75, 0.625]),
    ("expectile", None, 1, 0, [0.75, 0.5, 0.625]),
    ("normal-nloglik", None, 1, 0, [0.75, 0.5, 0.625]),
    ("rmsle", None, 1, 0, [0.75, 0.5, 0.625]),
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


def ranking_matrix(x, y, sizes, weight=None):
    data = matrix(x, y, None)
    data.set_group(sizes)
    if weight is not None:
        data.set_weight(weight)
    return data


def draw_folds(rng, rows=TRAIN_ROWS):
    everything = np.arange(rows)
    tests = np.array_split(rng.permutation(everything), FOLDS)
    return [(np.setdiff1d(everything, test), np.sort(test)) for test in tests]


def splits(booster):
    """The feature, condition, default and children of each inner node, and its categories."""
    learner = json.loads(booster.save_raw("json"))["learner"]
    model = learner["gradient_booster"]
    model = model.get("gbtree", model)["model"]
    fields = ["split_indices", "split_conditions", "default_left", "left_children", "right_children"]
    return [
        (
            [node for node in zip(*(tree[field] for field in fields)) if node[3] != -1],
            [tree[field] for field in ("categories", "categories_nodes", "categories_sizes")],
        )
        for tree in model["trees"]
    ]


def refuse_fragile(
    params, x, y, weight, stopped_rounds, rng, earlier_rounds=0, make=matrix, sizes=None, **options
):
    """Another platform rounds differently; it must still choose the same splits."""
    rounds = max(ROUNDS, stopped_rounds)
    weight = np.ones(len(x) if sizes is None else len(sizes)) if weight is None else weight

    def train(weight):
        data = make(x, y, weight) if sizes is None else ranking_matrix(x, y, sizes, weight)
        earlier = xgb.train(params, data, earlier_rounds) if earlier_rounds else None
        return splits(xgb.train(params, data, rounds, xgb_model=earlier, **options))

    expected = train(weight)
    for _ in range(NOISE_TRIALS):
        if train(weight * (1 + NOISE * rng.normal(0, 1, len(weight)))) != expected:
            raise Unsuitable("rounding changes a split")


def history(evals_result):
    return [
        [name, metric, *scores]
        for name, metrics in evals_result.items()
        for metric, scores in metrics.items()
    ]


def folds_field(folds):
    return ("folds", *([("train", *a.tolist()), ("test", *b.tolist())] for a, b in folds))


def cv_scores(results):
    return [[key, *map(float, values)] for key, values in results.items()]


def param_field(params):
    return (
        "params",
        *(
            [key, value]
            for key, values in params.items()
            for value in (values if isinstance(values, list) else [values])
        ),
    )


def data(name, x, y, weight):
    weights = [] if weight is None else [("weights", *weight.tolist())]
    return (name, ("labels", *y.tolist()), *weights, ("rows", *x.tolist()))


def stopping(metric, maximize, patience, min_delta, scores):
    """The rounds run, the best iteration and the best score."""
    data = xgb.DMatrix(np.zeros((1, 1)))
    model = xgb.Booster(cache=[data])
    callback = xgb.callback.EarlyStopping(rounds=patience, maximize=maximize, min_delta=min_delta)
    model = callback.before_training(model)
    for i in range(len(scores)):
        if callback.after_iteration(model, i, {"valid": {metric: scores[: i + 1]}}):
            break
    return i + 1, model.best_iteration, model.best_score


def generate_stopping(version):
    return [
        ("xgboost", version),
        ("sequences", *([*case, *stopping(*case)] for case in STOPPING)),
    ]


RANKING_SEED = 0
RANKING_QUERIES = 41
QUERY_ROWS = (3, 12)
RANKING_PARAMS = {
    "objective": "rank:ndcg",
    "eval_metric": ["ndcg@5"],
    "eta": 0.3,
    "max_depth": 2,
    "nthread": 1,
    "seed": 0,
}


def generate_saved_model(version):
    """A model that holds the categories of its pandas columns, as those from 3.1 do."""
    frame = pd.DataFrame(
        {
            "color": pd.Categorical(["red", "green", "blue", None] * 4),
            "size": [float(i * 7 % 16) for i in range(16)],
        }
    )
    labels = [float(i * 5 % 11) for i in range(16)]
    params = {"max_depth": 2, "min_child_weight": 0, "lambda": 0, "nthread": 1}
    data = xgb.DMatrix(frame, label=labels, enable_categorical=True, nthread=1)
    booster = xgb.train(params, data, 2)
    codes = [NAN if code < 0 else float(code) for code in frame["color"].cat.codes]
    return [
        ("xgboost", version),
        ("rows", *[list(row) for row in zip(codes, frame["size"])]),
        ("labels", *labels),
        ("predictions", *booster.predict(data).tolist()),
        ("model", booster.save_raw("json").decode()),
    ]


def generate_ranking(version):
    rng = np.random.default_rng(RANKING_SEED)
    sizes = rng.integers(*QUERY_ROWS, RANKING_QUERIES, endpoint=True)
    x = rng.choice(LEVELS, (sizes.sum(), COLUMNS))
    signal = 2 * x[:, 0] + x[:, 1] * x[:, 2] + rng.normal(0, 0.5, len(x))
    y = np.digitize(signal, [-1, 0.5, 2])
    data = ranking_matrix(x, y, sizes)

    def cross_validate(rounds, patience=None):
        return xgb.cv(
            RANKING_PARAMS,
            data,
            rounds,
            nfold=FOLDS,
            shuffle=False,
            early_stopping_rounds=patience,
            as_pandas=False,
        )

    scores, stopped = cross_validate(ROUNDS), cross_validate(ROUND_LIMIT, PATIENCE)
    stopped_rounds = len(next(iter(stopped.values())))
    if not 1 < stopped_rounds < ROUND_LIMIT - PATIENCE:
        raise Unsuitable(f"cv stops at round {stopped_rounds}")
    query = np.repeat(np.arange(RANKING_QUERIES), sizes)
    for test in np.array_split(np.arange(RANKING_QUERIES), FOLDS):
        rows = ~np.isin(query, test)
        train_sizes = np.delete(sizes, test)
        rounds = stopped_rounds + PATIENCE
        refuse_fragile(RANKING_PARAMS, x[rows], y[rows], None, rounds, rng, sizes=train_sizes)
    return [
        ("xgboost", version),
        param_field(RANKING_PARAMS),
        ("sizes", *sizes.tolist()),
        ("labels", *y.tolist()),
        ("rows", *x.tolist()),
        ("folds", FOLDS),
        ("rounds", ROUNDS),
        ("scores", *cv_scores(scores)),
        (
            "early-stopping",
            ("rounds", ROUND_LIMIT),
            ("patience", PATIENCE),
            ("scores", *cv_scores(stopped)),
        ),
    ]


@dataclass(frozen=True)
class Problem:
    params: dict
    dtrain: xgb.DMatrix
    deval: xgb.DMatrix
    folds: list

    def train(self, rounds, **options):
        """The model and its scores."""
        scores = {}
        evals = [(self.dtrain, "train"), (self.deval, "eval")]
        model = xgb.train(
            self.params,
            self.dtrain,
            rounds,
            evals=evals,
            evals_result=scores,
            verbose_eval=False,
            **options,
        )
        return model, scores


class Recorder:
    """A custom metric, with its scores before Python rounds them to six decimals."""

    def __init__(self, problem, metric):
        self.metric = metric
        self.names = {id(problem.dtrain): "train", id(problem.deval): "eval"}
        self.scores = {}

    def __call__(self, predictions, data):
        result = self.metric(predictions.astype(np.float64), data.get_label())
        for name, score in result:
            self.scores.setdefault((self.names[id(data)], name), []).append(score)
        return result

    def exact(self, scores):
        return [
            [name, metric, *self.scores.get((name, metric), rounded)]
            for name, metric, *rounded in history(scores)
        ]


def errors(predictions, labels):
    error = np.abs(predictions - labels)
    return [("brier", float(np.mean(error**2))), ("worst", float(np.max(error)))]


def custom_metric(problem):
    recorder = Recorder(problem, errors)
    model, scores = problem.train(
        ROUND_LIMIT, custom_metric=recorder, early_stopping_rounds=PATIENCE
    )
    recorded = recorder.exact(scores)
    *_, (name, metric, *deciding) = recorded
    best = min(range(len(deciding)), key=deciding.__getitem__)
    if best != model.best_iteration or best >= ROUND_LIMIT - PATIENCE:
        raise Unsuitable(f"{name}-{metric} is best in round {best} before it is rounded")
    return (
        "custom-metric",
        ("rounds", ROUND_LIMIT),
        ("patience", PATIENCE),
        ("history", *recorded),
        ("best-iteration", best),
        ("best-score", deciding[best]),
    )


def cv_custom_metric(problem):
    recorded = []

    def metric(predictions, data):
        result = errors(predictions.astype(np.float64), data.get_label())
        recorded.append(result)
        return result

    scores = xgb.cv(
        problem.params,
        problem.dtrain,
        ROUND_LIMIT,
        folds=problem.folds,
        custom_metric=metric,
        early_stopping_rounds=PATIENCE,
        as_pandas=False,
    )
    # By round, fold, set and metric, before Python rounds them.
    exact = np.array([[score for _, score in result] for result in recorded])
    exact = exact.reshape(-1, len(problem.folds), 2, 2)
    kept = len(scores["test-worst-mean"])
    best = int(np.argmin(exact[:, :, 1, 1].mean(axis=1)))
    if kept != best + 1 or best >= ROUND_LIMIT - PATIENCE:
        raise Unsuitable(f"the worst error is least in round {best} before it is rounded")
    for i, name in enumerate(["train", "test"]):
        for j, (metric_name, _) in enumerate(recorded[0]):
            by_fold = exact[:kept, :, i, j]
            scores[f"{name}-{metric_name}-mean"] = by_fold.mean(axis=1)
            scores[f"{name}-{metric_name}-std"] = by_fold.std(axis=1)
    return (
        "cv-custom-metric",
        ("rounds", ROUND_LIMIT),
        ("patience", PATIENCE),
        ("scores", *cv_scores(scores)),
    )


def logistic(margins, data):
    probability = 1 / (1 + np.exp(-margins.astype(np.float64)))
    weight = data.get_weight().astype(np.float64)
    return (probability - data.get_label()) * weight, probability * (1 - probability) * weight


def squared_error(margins, data):
    weight = data.get_weight().astype(np.float64)[:, np.newaxis]
    error = margins.astype(np.float64) - data.get_label()
    return error * weight, np.ones_like(error) * weight


def margin_range(margins, _labels):
    return [("lowest", float(np.min(margins))), ("highest", float(np.max(margins)))]


def custom_objective(problem, objective=logistic):
    recorder = Recorder(problem, margin_range)
    model, scores = problem.train(ROUNDS, custom_metric=recorder, obj=objective)
    return (
        "custom-objective",
        ("rounds", ROUNDS),
        ("history", *recorder.exact(scores)),
        ("predictions", ("eval", *model.predict(problem.deval).tolist())),
    )


def softmax(margins, data):
    exponentials = np.exp(margins.astype(np.float64))
    probability = exponentials / exponentials.sum(axis=1, keepdims=True)
    truth = np.eye(margins.shape[1])[data.get_label().astype(int)]
    return probability - truth, 2 * probability * (1 - probability)


# With `one_drop`, the C++ library of macOS draws another tree.
DART = {"booster": "dart", "rate_drop": 0.4}


def dart_objective(problem):
    dart = replace(problem, params={**problem.params, **DART})
    model, scores = dart.train(ROUNDS, obj=softmax)
    return (
        "dart-objective",
        param_field(DART),
        ("rounds", ROUNDS),
        ("history", *history(scores)),
        ("predictions", ("eval", *model.predict(problem.deval).tolist())),
    )


def scheduler(rates):
    return xgb.callback.LearningRateScheduler(rates)


RATES = [round(0.8 - 0.05 * i, 2) for i in range(ROUNDS)]


def learning_rates(problem):
    model, scores = problem.train(ROUNDS, callbacks=[scheduler(RATES)])
    return (
        "learning-rates",
        ("rates", *RATES),
        ("history", *history(scores)),
        ("predictions", ("eval", *model.predict(problem.deval).tolist())),
    )


def continued(problem):
    earlier, _ = problem.train(EARLIER_ROUNDS)
    model, scores = problem.train(ROUND_LIMIT, early_stopping_rounds=PATIENCE, xgb_model=earlier)
    return model, (
        "continued",
        ("earlier-rounds", EARLIER_ROUNDS),
        ("rounds", ROUND_LIMIT),
        ("patience", PATIENCE),
        ("history", *history(scores)),
        ("best-iteration", model.best_iteration),
        ("best-score", float(model.best_score)),
        ("predictions", ("eval", *model.predict(problem.deval).tolist())),
    )


# The rows of a round are drawn by its number.
SAMPLED = {"subsample": 0.5, "seed_per_iteration": True}


def continued_sampled(problem):
    _, (_, *fields) = continued(replace(problem, params={**problem.params, **SAMPLED}))
    return "continued-sampled", param_field(SAMPLED), *fields


class KeepSplits(xgb.callback.TrainingCallback):
    def after_training(self, model):
        self.splits = [splits(fold.bst) for fold in model.cvfolds]
        return model


# The folds draw rows in turn from the one generator of XGBoost.
CV_SAMPLED = {"subsample": 0.5}


def cv_sampled(problem):
    params = {**problem.params, **CV_SAMPLED}

    def cross_validate(data):
        kept = KeepSplits()
        scores = xgb.cv(
            params, data, ROUNDS, folds=problem.folds, callbacks=[kept], as_pandas=False
        )
        return scores, kept.splits

    scores, expected = cross_validate(problem.dtrain)
    rng = np.random.default_rng(0)
    for _ in range(NOISE_TRIALS):
        noisy = problem.dtrain.slice(range(TRAIN_ROWS))
        noisy.set_weight(1 + NOISE * rng.normal(0, 1, TRAIN_ROWS))
        if cross_validate(noisy)[1] != expected:
            raise Unsuitable("rounding changes a split of a sampled fold")
    return (
        "cv-sampled",
        param_field(CV_SAMPLED),
        ("rounds", ROUNDS),
        ("scores", *cv_scores(scores)),
    )


# How to make it, and the parameters and options with which no split may be fragile.
EXTRAS = {
    "custom-metric": (custom_metric, {}, {}),
    "cv-custom-metric": (cv_custom_metric, {}, {}),
    "custom-objective": (custom_objective, {}, {"obj": logistic}),
    "custom-squared-error": (
        partial(custom_objective, objective=squared_error),
        {},
        {"obj": squared_error},
    ),
    "dart-objective": (dart_objective, DART, {"obj": softmax}),
    "cv-sampled": (cv_sampled, {}, {}),
    "learning-rates": (learning_rates, {}, {"callbacks": [scheduler(RATES)]}),
    "continued-sampled": (continued_sampled, SAMPLED, {"earlier_rounds": EARLIER_ROUNDS}),
}


def generate(case, version):
    rng = np.random.default_rng(case.seed)
    x, y, weight = draw(case, rng, TRAIN_ROWS)
    eval_x, eval_y, eval_weight = draw(case, rng, EVAL_ROWS)
    folds = draw_folds(rng)
    params = {**case.params, "nthread": 1, "seed": 0}
    dtrain, deval = matrix(x, y, weight), matrix(eval_x, eval_y, eval_weight)
    evals = [(dtrain, "train"), (deval, "eval")]

    scores, printed = {}, []
    monitor = xgb.callback.EvaluationMonitor(period=PRINT_PERIOD, logger=printed.append)
    booster = xgb.train(
        params,
        dtrain,
        ROUNDS,
        evals=evals,
        evals_result=scores,
        verbose_eval=False,
        callbacks=[monitor],
    )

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

    problem = Problem(params, dtrain, deval, folds)
    continued_model, continued_field = continued(problem)
    refuse_fragile(params, x, y, weight, continued_model.num_boosted_rounds(), rng)
    extras = []
    for extra in case.extras:
        make, more_params, options = EXTRAS[extra]
        extras.append(make(problem))
        if more_params or options:
            refuse_fragile({**params, **more_params}, x, y, weight, ROUNDS, rng, **options)

    return [
        ("case", case.name),
        ("xgboost", version),
        param_field(params),
        data("train", x, y, weight),
        data("eval", eval_x, eval_y, eval_weight),
        (
            "training",
            ("rounds", ROUNDS),
            ("history", *history(scores)),
            ("printed", PRINT_PERIOD, *(line.removesuffix("\n") for line in printed)),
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
            ("attributes", *([key, value] for key, value in sorted(stopped.attributes().items()))),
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
            folds_field(folds),
            ("rounds", ROUNDS),
            ("scores", *cv_scores(cv)),
            (
                "early-stopping",
                ("rounds", ROUND_LIMIT),
                ("patience", PATIENCE),
                ("scores", *cv_scores(stopped_cv)),
            ),
        ),
        continued_field,
        *extras,
    ]


def shaped(name, values):
    return (name, list(values.shape), values.ravel().tolist())


def generate_prediction(case, version):
    rng = np.random.default_rng(case.seed)
    x = rng.choice(LEVELS, (PREDICTION_TRAIN_ROWS, PREDICTION_COLUMNS))
    y = case.label(x, rng)
    weight = np.round(rng.uniform(0.5, 3, len(x)), 3) if case.weighted else None
    rows = rng.choice(LEVELS, (PREDICTION_ROWS, PREDICTION_COLUMNS))
    params = {
        "max_depth": 2,
        "min_child_weight": 3.5,
        **case.params,
        "nthread": 1,
        "seed": 0,
    }
    dtrain, drows = matrix(x, y, weight), matrix(rows, np.zeros(len(rows)), None)
    booster = xgb.train(params, dtrain, case.rounds)
    refuse_fragile(params, x, y, weight, case.rounds, rng)

    def predict(data, output, rounds=(0, 0)):
        return booster.predict(data, iteration_range=rounds, **OUTPUTS[output])

    def values_and_margins(data, rounds=(0, 0)):
        return [shaped(output, predict(data, output, rounds)) for output in ("value", "margin")]

    margin = np.round(rng.normal(0, 1, predict(drows, "margin").shape), 3).astype(np.float32)
    with_margin = matrix(rows, np.zeros(len(rows)), None)
    with_margin.set_base_margin(margin)
    in_place = booster.inplace_predict(rows, base_margin=margin, predict_type="margin")
    np.testing.assert_array_equal(in_place, predict(with_margin, "margin"))

    return [
        ("case", case.name),
        ("xgboost", version),
        ("params", *([key, value] for key, value in params.items())),
        ("rounds", case.rounds),
        data("train", x, y, weight),
        ("rows", *rows.tolist()),
        ("outputs", *(shaped(output, predict(drows, output)) for output in case.outputs)),
        (
            "ranges",
            *(
                [begin, end, *values_and_margins(drows, (begin, end))]
                for begin, end in RANGES
                if max(begin, end) < case.rounds
            ),
        ),
        ("margins", margin.ravel().tolist(), *values_and_margins(with_margin)),
    ]


def categorical_frame(values, categories):
    """The columns as pandas has them; a value that is not a category becomes missing."""
    return pd.DataFrame(
        {
            name: pd.Categorical(cells, categories=categories[name])
            if name in categories
            else cells
            for name, cells in values.items()
        }
    )


def categorical_matrix(frame, y, weight):
    return xgb.DMatrix(frame, label=y, weight=weight, enable_categorical=True, nthread=1)


def generate_categorical(case, version):
    rng = np.random.default_rng(case.seed)

    def draw_cells(values, rows):
        cells = rng.choice(LEVELS, rows) if values is None else rng.choice(len(values), rows)
        cells = [float(cell) if values is None else values[cell] for cell in cells]
        return [NAN if gone else cell for cell, gone in zip(cells, rng.random(rows) < case.missing)]

    def draw_columns(rows):
        return {name: draw_cells(values, rows) for name, values in case.columns.items()}

    def predict(columns):
        return booster.predict(categorical_matrix(categorical_frame(columns, categories), None, None))

    train = draw_columns(CATEGORICAL_TRAIN_ROWS)
    # What pandas finds in the data, without being told.
    categories = {
        name: pd.Series(train[name], dtype=None if name != "zip" else "Int64")
        .astype("category")
        .cat.categories.tolist()
        for name, values in case.columns.items()
        if values is not None
    }
    effects = {
        name: dict(zip(names, np.round(rng.normal(0, 2, len(names)), 2)))
        for name, names in categories.items()
    }
    signal = sum(
        np.array([effects[name].get(cell, 0) if name in effects else cell for cell in cells])
        for name, cells in train.items()
    )
    y = np.round(np.nan_to_num(signal) + rng.normal(0, 0.5, CATEGORICAL_TRAIN_ROWS), 3)
    params = {"max_depth": 3, "min_child_weight": 3.5, **case.params, "nthread": 1, "seed": 0}
    frame = categorical_frame(train, categories)
    booster = xgb.train(params, categorical_matrix(frame, y, None), CATEGORICAL_ROUNDS)
    refuse_fragile(params, frame, y, None, CATEGORICAL_ROUNDS, rng, make=categorical_matrix)

    test = draw_columns(CATEGORICAL_ROWS)
    unseen = {**test, "color": ["mauve", *test["color"][1:-1], "Red"]}

    # The categories are those of all rows, also in a fold that does not have them all.
    folds = draw_folds(rng, CATEGORICAL_TRAIN_ROWS)
    cv = xgb.cv(
        params,
        categorical_matrix(frame, y, None),
        CATEGORICAL_ROUNDS,
        folds=folds,
        as_pandas=False,
        verbose_eval=False,
    )
    for rows, _ in folds:
        refuse_fragile(
            params, frame.iloc[rows], y[rows], None, CATEGORICAL_ROUNDS, rng, make=categorical_matrix
        )

    def cells(columns):
        return ([name, *values] for name, values in columns.items())

    return [
        ("case", case.name),
        ("xgboost", version),
        param_field(params),
        ("rounds", CATEGORICAL_ROUNDS),
        ("labels", *y.tolist()),
        ("train", *cells(train)),
        ("categories", *cells(categories)),
        ("test", *cells(test)),
        ("predictions", *predict(test).tolist()),
        ("unseen", *cells(unseen)),
        ("unseen-as-missing", *predict(unseen).tolist()),
        ("cv", folds_field(folds), ("scores", *cv_scores(cv))),
    ]


def quantile_matrix(x, y, weight, max_bin, sizes=None, ref=None):
    return xgb.QuantileDMatrix(
        x,
        label=y,
        weight=weight,
        group=sizes,
        ref=ref,
        max_bin=max_bin,
        enable_categorical=True,
        nthread=1,
    )


def generate_quantile(case, version):
    rng = np.random.default_rng(case.seed)
    max_bin = case.params["max_bin"]

    def draw_set(rows):
        x = rng.choice(FINE_LEVELS, (rows, COLUMNS))
        y = case.label(x, rng)
        x[rng.random(x.shape) < case.missing] = np.nan
        sizes = [rows // 10] * 10 if case.ranking else None
        weight = rng.choice(WEIGHTS, len(sizes or x)) if case.weighted else None
        return x, y, weight, sizes

    def columns(x):
        """The text says in which fifth of the range the number is."""
        numbers = {f"x{i}": x[:, i].tolist() for i in range(COLUMNS)}
        fifths = [NAN if np.isnan(cell) else SIZES[int((cell + 2) / 0.81)] for cell in x[:, 0]]
        return {**numbers, "x0": fifths}

    def features(x):
        return categorical_frame(columns(x), {"x0": sorted(SIZES)}) if case.text else x

    def field(name, x, y, weight, sizes):
        if not case.text:
            return (*data(name, x, y, weight), *([("sizes", *sizes)] if sizes else []))
        cells = [[name, *values] for name, values in columns(x).items()]
        return (name, ("labels", *y.tolist()), ("columns", *cells))

    train, test = draw_set(QUANTILE_TRAIN_ROWS), draw_set(QUANTILE_ROWS)
    x, y, weight, sizes = train
    dtrain = quantile_matrix(features(x), y, weight, max_bin, sizes)
    x_test, y_test, weight_test, sizes_test = test
    deval = quantile_matrix(features(x_test), y_test, weight_test, max_bin, sizes_test, dtrain)
    params = {"max_depth": 3, "min_child_weight": 3.5, **case.params, "nthread": 1, "seed": 0}
    make = partial(quantile_matrix, max_bin=max_bin, sizes=sizes)
    refuse_fragile(params, features(x), y, weight, QUANTILE_ROUNDS, rng, make=make)
    scores = {}
    booster = xgb.train(
        params,
        dtrain,
        QUANTILE_ROUNDS,
        evals=[(dtrain, "train"), (deval, "eval")],
        evals_result=scores,
        verbose_eval=False,
    )
    starts, cuts = dtrain.get_quantile_cut()
    return [
        ("case", case.name),
        ("xgboost", version),
        param_field(params),
        ("rounds", QUANTILE_ROUNDS),
        field("train", *train),
        field("eval", *test),
        ("cuts", ("starts", *starts.tolist()), ("values", *cuts.tolist())),
        ("scores", *history(scores)),
        (
            "predictions",
            ("train", *booster.predict(dtrain).tolist()),
            ("eval", *booster.predict(deval).tolist()),
        ),
    ]


TREE_ROWS = 200
TREE_ROUNDS = 3


def level_rows(label):
    """Draws rows without names, with missing values."""

    def draw_rows(rng):
        x = rng.choice(LEVELS, (TREE_ROWS, PREDICTION_COLUMNS))
        y = label(x, rng)
        x[rng.random(x.shape) < 0.1] = np.nan
        return matrix(x, y, None)

    return draw_rows


def mixed_columns(rng):
    """Draws a column of each kind that a split can be on, with missing values."""
    count = rng.integers(-20, 20, TREE_ROWS)
    size = np.round(rng.normal(size=TREE_ROWS), 3)
    cut = rng.choice(["Fair", "Good", "Ideal", "Rare"], TREE_ROWS)
    sold, new = rng.random((2, TREE_ROWS)) < 0.5
    frame = pd.DataFrame(
        {
            "count": pd.array(count, dtype="Int64"),
            "size": size,
            "cut": pd.Categorical(cut),
            "sold": pd.array(sold, dtype="boolean"),
            "new": pd.array(new, dtype="boolean"),
        }
    )
    y = 0.2 * count + 2 * size + 3 * np.isin(cut, ["Good", "Rare"]) + 2 * sold - 2 * new
    frame = frame.mask(rng.random(frame.shape) < 0.1)
    # The rows without "sold" are like the sold ones, and those without "new" like the old ones.
    y[frame["sold"].isna() & ~sold] += 2
    y[frame["new"].isna() & new] += 2
    return categorical_matrix(frame, np.round(y, 3), None)


def integer_columns(rng):
    x = rng.integers(-3, 4, (TREE_ROWS, 2))
    y = np.where(x[:, 0] < 0, -4, 1) + x[:, 1] / 4 + rng.normal(0, 0.5, TREE_ROWS)
    return xgb.DMatrix(pd.DataFrame(x, columns=["a", "b"]), label=np.round(y, 3), nthread=1)


def refuse_unmixed(booster, table):
    """Each column must have a split, and the flags must send missing values two ways."""
    splits = table[table["Feature"] != "Leaf"]
    if set(splits["Feature"]) != set(booster.feature_names):
        raise Unsuitable("a column has no split")
    if not any(cell is not None and len(cell) > 1 for cell in splits["Category"]):
        raise Unsuitable("no split is on several categories")
    flags = splits[splits["Feature"].isin(["sold", "new"])]
    if len({yes < no for yes, no in zip(flags["Yes"], flags["No"])}) < 2:
        raise Unsuitable("the missing flags go one way")


def refuse_unpruned(booster, table):
    """A tree must keep deleted nodes, and a split must be between -1 and 0."""
    trees = json.loads(booster.save_raw("json"))["learner"]["gradient_booster"]["model"]["trees"]
    if not any(int(tree["tree_param"]["num_deleted"]) for tree in trees):
        raise Unsuitable("no node is deleted")
    if not any(-1 < split < 0 for tree in trees for split in tree["split_conditions"][:1]):
        raise Unsuitable("no root splits between -1 and 0")


@dataclass(frozen=True)
class TreeCase:
    name: str
    params: dict
    draw: object = level_rows(regression_label)
    refuse: object = lambda booster, table: None
    seed: int = 0


TREE_CASES = [
    TreeCase(
        "mixed",
        {**SQUARED_ERROR, "max_depth": 4, "max_cat_to_onehot": 1},
        mixed_columns,
        refuse_unmixed,
    ),
    TreeCase(
        "softprob-forest",
        {"objective": "multi:softprob", "num_class": 3, "num_parallel_tree": 2, "subsample": 0.7},
        level_rows(class_label),
    ),
    TreeCase("dart", {**SQUARED_ERROR, "booster": "dart", "rate_drop": 0.5, "one_drop": 1}),
    TreeCase(
        "multi-output-tree",
        {**SQUARED_ERROR, "multi_strategy": "multi_output_tree"},
        level_rows(two_targets),
    ),
    TreeCase(
        "two-labels-forest",
        {"objective": "binary:logistic", "num_parallel_tree": 2, "subsample": 0.7},
        level_rows(two_labels),
    ),
    TreeCase("expectiles", {"objective": "reg:expectileerror", "expectile_alpha": "[0.25, 0.75]"}),
    TreeCase("normal", {"objective": "reg:normal"}),
    TreeCase("unnamed", SQUARED_ERROR),
    TreeCase(
        "pruned",
        {**SQUARED_ERROR, "tree_method": "exact", "gamma": 20},
        integer_columns,
        refuse_unpruned,
    ),
]


def table_cell(cell):
    """Null is #f."""
    if isinstance(cell, list):
        return cell
    if pd.isna(cell):
        return False
    return cell.item() if isinstance(cell, np.generic) else cell


def generate_trees(case, version):
    """A model, and the table that Python makes of its trees."""
    dtrain = case.draw(np.random.default_rng(case.seed))
    params = {"max_depth": 3, **case.params, "nthread": 1, "seed": 0}
    booster = xgb.train(params, dtrain, TREE_ROUNDS)
    table = booster.trees_to_dataframe()
    case.refuse(booster, table)
    return [
        ("case", case.name),
        ("xgboost", version),
        ("model", booster.save_raw("json").decode()),
        ("columns", *table.columns),
        ("table", *([table_cell(cell) for cell in row] for row in zip(*map(table.get, table)))),
    ]


@dataclass(frozen=True)
class EstimatorCase:
    name: str
    estimator: type
    params: dict
    label: object
    seed: int = 0
    missing: float = 0.0
    weighted: bool = False
    eval_sets: int = 1
    keeps_model: bool = False
    # How the fit is told the queries of the rows: "qid" or "group".
    queries: str | None = None


def grade_label(x, rng):
    signal = 2 * x[:, 0] + x[:, 1] * x[:, 2] + rng.normal(0, 0.5, len(x))
    return np.digitize(np.nan_to_num(signal), [-1, 0.5, 2])


# No column is sampled: the standard library draws them, and each platform's in its own way.
ESTIMATOR_CASES = [
    EstimatorCase(
        name="regressor",
        estimator=xgb.XGBRegressor,
        params={"n_estimators": 12, "max_depth": 2, "min_child_weight": 5.5},
        label=regression_label,
        seed=1,
        missing=0.1,
        weighted=True,
    ),
    EstimatorCase(
        name="regressor-stopping",
        estimator=xgb.XGBRegressor,
        params={
            "n_estimators": 200,
            "learning_rate": 0.4,
            "max_depth": 2,
            "min_child_weight": 5.5,
            "early_stopping_rounds": 5,
        },
        label=regression_label,
        weighted=True,
        eval_sets=2,
    ),
    EstimatorCase(
        name="regressor-sampled",
        estimator=xgb.XGBRegressor,
        params={
            "n_estimators": 12,
            "learning_rate": 0.4,
            "max_depth": 2,
            "min_child_weight": 5.5,
            "subsample": 0.5,
            "random_state": 7,
        },
        label=regression_label,
    ),
    EstimatorCase(
        name="regressor-linear",
        estimator=xgb.XGBRegressor,
        params={
            "n_estimators": 200,
            "booster": "gblinear",
            "early_stopping_rounds": 2,
        },
        label=regression_label,
    ),
    # At this rate every tree is dropped, whatever the platform's random numbers are.
    EstimatorCase(
        name="regressor-dart",
        estimator=xgb.XGBRegressor,
        params={
            "n_estimators": 12,
            "max_depth": 2,
            "min_child_weight": 5.5,
            "booster": "dart",
            "rate_drop": 1,
        },
        label=regression_label,
    ),
    EstimatorCase(
        name="regressor-expectiles",
        estimator=xgb.XGBRegressor,
        params={
            "objective": "reg:expectileerror",
            "expectile_alpha": "[0.1, 0.5, 0.9]",
            "n_estimators": 12,
            "max_depth": 2,
            "min_child_weight": 5.5,
        },
        label=regression_label,
        weighted=True,
    ),
    EstimatorCase(
        name="regressor-normal",
        estimator=xgb.XGBRegressor,
        params={
            "objective": "reg:normal",
            "n_estimators": 12,
            "max_depth": 2,
            "min_child_weight": 5.5,
        },
        label=regression_label,
    ),
    EstimatorCase(
        name="regressor-two-targets",
        estimator=xgb.XGBRegressor,
        params={
            "n_estimators": 200,
            "learning_rate": 0.4,
            "max_depth": 2,
            "min_child_weight": 5.5,
            "early_stopping_rounds": 5,
        },
        label=two_targets,
        weighted=True,
        eval_sets=2,
    ),
    EstimatorCase(
        name="regressor-one-tree",
        estimator=xgb.XGBRegressor,
        params={
            "n_estimators": 12,
            "max_depth": 2,
            "min_child_weight": 5.5,
            "multi_strategy": "multi_output_tree",
        },
        label=two_targets,
        missing=0.1,
    ),
    EstimatorCase(
        name="regressor-linear-two-targets",
        estimator=xgb.XGBRegressor,
        params={
            "n_estimators": 20,
            "learning_rate": 1.0,
            "booster": "gblinear",
            "updater": "coord_descent",
        },
        label=two_targets,
    ),
    EstimatorCase(
        name="classifier-linear",
        estimator=xgb.XGBClassifier,
        params={
            "n_estimators": 20,
            "learning_rate": 1.0,
            "booster": "gblinear",
            "updater": "coord_descent",
        },
        label=class_label,
        seed=8,
    ),
    EstimatorCase(
        name="classifier-binary",
        estimator=xgb.XGBClassifier,
        params={
            "n_estimators": 12,
            "max_depth": 2,
            "min_child_weight": 2,
            "scale_pos_weight": 1.5,
            "missing": -999.0,
        },
        label=binary_label,
        missing=0.1,
        keeps_model=True,
    ),
    EstimatorCase(
        name="classifier-two-labels",
        estimator=xgb.XGBClassifier,
        params={
            "n_estimators": 12,
            "max_depth": 2,
            "min_child_weight": 2,
            "scale_pos_weight": 1.5,
        },
        label=two_labels,
        keeps_model=True,
    ),
    EstimatorCase(
        name="classifier-multiclass",
        estimator=xgb.XGBClassifier,
        params={
            "n_estimators": 200,
            "learning_rate": 0.4,
            "max_depth": 2,
            "min_child_weight": 3,
            "gamma": 0.1,
            "reg_alpha": 0.05,
            "reg_lambda": 2.0,
            "eval_metric": ["merror", "mlogloss"],
            "early_stopping_rounds": 5,
        },
        label=class_label,
    ),
    EstimatorCase(
        name="ranker-ndcg",
        estimator=xgb.XGBRanker,
        params={
            "n_estimators": 200,
            "learning_rate": 0.1,
            "max_depth": 2,
            "min_child_weight": 0.5,
            "early_stopping_rounds": 5,
        },
        label=grade_label,
        seed=2,
        queries="qid",
    ),
    EstimatorCase(
        name="ranker-map",
        estimator=xgb.XGBRanker,
        params={
            "objective": "rank:map",
            "n_estimators": 8,
            "max_depth": 2,
            "min_child_weight": 0.5,
        },
        label=binary_label,
        queries="group",
        eval_sets=2,
    ),
    EstimatorCase(
        name="ranker-pairwise",
        estimator=xgb.XGBRanker,
        params={
            "objective": "rank:pairwise",
            "n_estimators": 8,
            "max_depth": 2,
            "min_child_weight": 0.5,
            "eval_metric": ["ndcg@3", "ndcg"],
        },
        label=grade_label,
        missing=0.1,
        weighted=True,
        queries="qid",
    ),
    EstimatorCase(
        name="forest-regressor",
        estimator=xgb.XGBRFRegressor,
        params={
            "n_estimators": 12,
            "max_depth": 2,
            "min_child_weight": 5.5,
            "colsample_bynode": 1.0,
        },
        label=regression_label,
    ),
    EstimatorCase(
        name="forest-binary",
        estimator=xgb.XGBRFClassifier,
        params={
            "n_estimators": 12,
            "max_depth": 2,
            "min_child_weight": 2,
            "colsample_bynode": 1.0,
        },
        label=binary_label,
        weighted=True,
    ),
    EstimatorCase(
        name="forest-multiclass",
        estimator=xgb.XGBRFClassifier,
        params={
            "n_estimators": 8,
            "max_depth": 2,
            "min_child_weight": 3,
            "colsample_bynode": 1.0,
            "random_state": 7,
        },
        label=class_label,
        seed=1,
    ),
]


def fit_recorded(model, x, y, **options):
    """Fits, and returns the parameters and the rounds that the class gives to `train`."""
    train, calls = xgb.sklearn.train, []

    def recording(params, dtrain, num_boost_round, **others):
        calls.append(
            ({key: value for key, value in params.items() if value is not None}, num_boost_round)
        )
        return train(params, dtrain, num_boost_round, **others)

    with mock.patch.object(xgb.sklearn, "train", recording):
        model.fit(x, y, verbose=False, **options)
    [(sent, rounds)] = calls
    return sent, rounds


def refuse_cancelling(booster):
    """The importances are divided by the sum of the weights, which must not be only rounding."""
    weights = np.array([*booster.get_score(importance_type="weight").values()])
    if abs(weights.sum()) < 0.1 * np.abs(weights).sum():
        raise Unsuitable("the weights cancel")


def draw_queries(case, rng, rows):
    """The sizes of the queries of the rows, and the weights of the queries."""
    if case.queries is None:
        return None, None
    sizes = []
    while sum(sizes) < rows:
        sizes.append(min(int(rng.integers(*QUERY_ROWS, endpoint=True)), rows - sum(sizes)))
    weights = rng.choice([0.5, 1.0, 2.0], len(sizes)) if case.weighted else None
    return sizes, weights


def query_values(case, sizes):
    if case.queries == "group":
        return sizes
    return np.repeat(np.arange(len(sizes)), sizes)


def generate_estimator(case, version):
    rng = np.random.default_rng(case.seed)
    params = {**case.params, "n_jobs": 1}
    marker = params.get("missing", np.nan)

    def draw_marked(rows):
        x, y, weight = draw(case, rng, rows)
        sizes, query_weight = draw_queries(case, rng, rows)
        if sizes is not None:
            weight = query_weight
        return np.where(np.isnan(x), marker, x), y, weight, sizes

    x, y, weight, sizes = draw_marked(TRAIN_ROWS)
    evals = {f"validation_{i}": draw_marked(EVAL_ROWS) for i in range(case.eval_sets)}
    model = case.estimator(**params)
    queries = {}
    if case.queries is not None:
        queries = {
            case.queries: query_values(case, sizes),
            f"eval_{case.queries}": [query_values(case, s) for *_, s in evals.values()],
        }
    sent, rounds = fit_recorded(
        model,
        x,
        y,
        sample_weight=weight,
        eval_set=[(x, y) for x, y, _, _ in evals.values()],
        sample_weight_eval_set=[w for _, _, w, _ in evals.values()] if case.weighted else None,
        **queries,
    )
    booster = model.get_booster()

    best = []
    if "early_stopping_rounds" in params:
        if not 0 < model.best_iteration < rounds - params["early_stopping_rounds"]:
            raise Unsuitable(f"early stopping has nothing to find; best round {model.best_iteration}")
        best = [("best-iteration", model.best_iteration)]
    # The weights of gblinear follow smoothly from the data: it chooses no split.
    if params.get("booster") == "gblinear":
        refuse_cancelling(booster)
    else:
        without_marker = np.where(x == marker, np.nan, x)
        rounds_run = booster.num_boosted_rounds()
        refuse_fragile(sent, without_marker, y, weight, rounds_run, rng, sizes=sizes)

    def outputs(name, predict):
        sets = {"train": x, **{name: rows for name, (rows, *_) in evals.items()}}
        return (name, *((set_name, *predict(rows).tolist()) for set_name, rows in sets.items()))

    def estimator_data(name, x, y, weight, sizes):
        queries = [] if sizes is None else [(case.queries, *map(int, query_values(case, sizes)))]
        return (*data(name, x, y, weight), *queries)

    classifies = isinstance(model, xgb.XGBClassifier)
    return [
        ("case", case.name),
        ("xgboost", version),
        ("estimator", case.estimator.__name__),
        param_field(params),
        ("sent", *param_field(sent)[1:]),
        ("rounds", rounds),
        estimator_data("train", x, y, weight, sizes),
        ("evals", *(estimator_data(name, *drawn) for name, drawn in evals.items())),
        outputs("predictions", model.predict),
        *([outputs("probabilities", model.predict_proba)] if classifies else []),
        ("history", *history(model.evals_result())),
        *best,
        ("importances", *model.feature_importances_.tolist()),
        *([("model", booster.save_raw("json").decode())] if case.keeps_model else []),
    ]


def generate_estimator_defaults(version):
    """What the classes give to `train` when they are given nothing."""
    x = np.arange(12.0).reshape(6, 2)
    fits = [
        ("regressor", xgb.XGBRegressor, [0, 1, 2, 3, 4, 5]),
        ("classifier-binary", xgb.XGBClassifier, [0, 1, 0, 1, 0, 1]),
        ("classifier-multiclass", xgb.XGBClassifier, [0, 1, 2, 0, 1, 2]),
        (
            "classifier-two-labels",
            xgb.XGBClassifier,
            [[0, 1], [1, 0], [0, 0], [1, 1], [0, 1], [1, 0]],
        ),
        (
            "regressor-two-targets",
            xgb.XGBRegressor,
            [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]],
        ),
        ("ranker", xgb.XGBRanker, [0, 1, 2, 0, 1, 2]),
        ("forest-regressor", xgb.XGBRFRegressor, [0, 1, 2, 3, 4, 5]),
        ("forest-binary", xgb.XGBRFClassifier, [0, 1, 0, 1, 0, 1]),
        ("forest-multiclass", xgb.XGBRFClassifier, [0, 1, 2, 0, 1, 2]),
    ]
    results = [("xgboost", version)]
    for name, estimator, labels in fits:
        queries = {"group": [3, 3]} if estimator is xgb.XGBRanker else {}
        sent, rounds = fit_recorded(estimator(), x, np.array(labels), **queries)
        results.append(
            (name, ("labels", *labels), ("sent", *param_field(sent)[1:]), ("rounds", rounds))
        )
    return results


def generate_importance(version):
    """The features and bars of Python's `plot_importance`, from the bottom."""
    names = ["age", "bmi", "glucose", "dose", "height", "income", "weight"]
    rng = np.random.default_rng(2)
    x = np.round(rng.normal(size=(TREE_ROWS, len(names))), 2)
    y = 3 * x[:, 1] - 2 * x[:, 4] + x[:, 0] * x[:, 6] + rng.normal(size=TREE_ROWS)
    dtrain = xgb.DMatrix(x, label=np.round(y, 2), feature_names=names, nthread=1)
    booster = xgb.train({"max_depth": 3, "nthread": 1, "seed": 0}, dtrain, 2 * TREE_ROUNDS)
    weights = sorted(booster.get_score().values())
    if weights[-3] != weights[-4]:
        raise Unsuitable("the third and the fourth feature have different weights")

    def plot(importance_type, limit):
        axes = xgb.plot_importance(
            booster,
            ax=Figure().subplots(),
            importance_type=importance_type,
            max_num_features=limit,
        )
        return [
            importance_type,
            limit or False,
            [label.get_text() for label in axes.get_yticklabels()],
            [float(bar.get_width()) for bar in axes.patches],
        ]

    types = ["weight", "gain", "cover", "total_gain", "total_cover"]
    return [
        ("xgboost", version),
        ("model", booster.save_raw("json").decode()),
        ("plots", *(plot(kind, limit) for kind in types for limit in [None, 3])),
    ]


def generate_multi_label(version):
    """A classifier of two labels for each row, which each have a probability of their own."""
    rng = np.random.default_rng(0)
    x = rng.choice(LEVELS, (PREDICTION_TRAIN_ROWS, PREDICTION_COLUMNS))
    model = xgb.XGBClassifier(n_estimators=2, max_depth=2, n_jobs=1).fit(x, two_labels(x, rng))
    rows = rng.choice(LEVELS, (PREDICTION_ROWS, PREDICTION_COLUMNS))
    return [
        ("xgboost", version),
        ("rows", *rows.tolist()),
        ("predictions", *model.predict(rows).tolist()),
        ("probabilities", *model.predict_proba(rows).tolist()),
        ("model", model.get_booster().save_raw("json").decode()),
    ]


def atom(value):
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "#t" if value else "#f"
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
    fixtures = Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURES

    def save(file, fixture):
        file.write_text(write(fixture) + "\n")
        print(f"{file}: {file.stat().st_size} bytes")

    for directory, cases, make in [
        (fixtures, CASES, generate),
        (fixtures / "predictions", PREDICTION_CASES, generate_prediction),
        (fixtures / "categorical", CATEGORICAL_CASES, generate_categorical),
        (fixtures / "quantile", QUANTILE_CASES, generate_quantile),
        (fixtures / "estimators", ESTIMATOR_CASES, generate_estimator),
        (fixtures / "trees", TREE_CASES, generate_trees),
    ]:
        directory.mkdir(parents=True, exist_ok=True)
        stale = {file.stem for file in directory.glob("*.rktd")} - {case.name for case in cases}
        if stale:
            sys.exit(f"{directory}: no case is named {', '.join(sorted(stale))}; delete the files")
        for case in cases:
            try:
                fixture = make(case, version)
            except Unsuitable as problem:
                sys.exit(f"{directory / case.name}: {problem}; use another seed")
            save(directory / f"{case.name}.rktd", fixture)
    other = fixtures / "other"
    other.mkdir(exist_ok=True)
    save(other / "stopping.rktd", generate_stopping(version))
    save(other / "estimator-defaults.rktd", generate_estimator_defaults(version))
    save(other / "multi-label.rktd", generate_multi_label(version))
    save(other / "categorical-model.rktd", generate_saved_model(version))
    for name, make in [("ranking", generate_ranking), ("importance", generate_importance)]:
        try:
            fixture = make(version)
        except Unsuitable as problem:
            sys.exit(f"{other / name}: {problem}; use another seed")
        save(other / f"{name}.rktd", fixture)


if __name__ == "__main__":
    main()
