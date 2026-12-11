"""Framework-free core of the API (issues #7 and #8): load models, check levels, predict, explain.

api.py is a thin FastAPI layer on top, so this logic is testable without a web server.
Both models see the same one-row frame the training code used, through the same
functions (clean_features, prepare): the API must not have its own copy of the cleaning.
"""
import math
import os
from pathlib import Path

import joblib
import pandas as pd

from motorfreq.data import CAPS, FEATURES
from motorfreq.explain import contributions
from motorfreq.gbm import predict_gbm


class UnknownLevelError(ValueError):
    """A categorical value the models were not trained on."""

    def __init__(self, field: str, value: str, allowed: list):
        super().__init__(f'unknown {field}: {value!r}')
        self.field, self.value, self.allowed = field, value, allowed


def load_models(model_dir=None) -> dict:
    """Load both pickles once. MODEL_DIR (env) or ./models. Fails loudly if a file is missing."""
    folder = Path(model_dir or os.getenv('MODEL_DIR', 'models'))
    paths = {'glm': folder / 'glm.joblib', 'bundle': folder / 'lgbm.joblib'}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f'model files not found: {missing} (set MODEL_DIR)')
    bundle = joblib.load(paths['bundle'])
    return {'glm': joblib.load(paths['glm']), 'bundle': bundle, 'levels': bundle['levels']}


def check_levels(raw: dict, levels: dict) -> None:
    """Reject unseen categories. The GLM would silently map them to the base level and
    LightGBM to 'missing', and the two would then disagree for the wrong reason."""
    for col, allowed in levels.items():
        if raw[col] not in allowed:
            raise UnknownLevelError(col, raw[col], list(allowed))


def to_frame(raw: dict) -> pd.DataFrame:
    return pd.DataFrame([raw])[FEATURES]  # FEATURES order: LightGBM stores category order


def capped_fields(raw: dict) -> list:
    return [c for c, cap in CAPS.items() if raw[c] > cap]


def predict(models: dict, raw: dict) -> dict:
    """Frequencies per policy-year from both models, and expected claims for the exposure."""
    check_levels(raw, models['levels'])
    x = to_frame(raw)
    gbm = float(predict_gbm(models['bundle'], x)[0])
    glm = float(models['glm'].predict(x)[0])
    exposure = float(raw.get('Exposure', 1.0))
    return {
        'gbm_frequency': gbm,
        'glm_frequency': glm,
        'expected_claims_gbm': gbm * exposure,
        'expected_claims_glm': glm * exposure,
        'capped_fields': capped_fields(raw),
    }


def explain(models: dict, raw: dict) -> dict:
    """TreeSHAP contributions for the LightGBM frequency, one policy.

    Contributions are in LOG space. bias + sum(contributions) = log(frequency).
    exp(contribution) is a multiplicative effect against the model's expected value
    (bias_log), NOT against a base level. It is not comparable with GLM base-level
    relativities. bias_frequency = exp(bias_log) is the model's expected value,
    not the portfolio frequency.
    """
    check_levels(raw, models['levels'])
    x = to_frame(raw)
    contrib, bias = contributions(models['bundle'], x)
    row = contrib.iloc[0]
    bias_log = float(bias[0])
    return {
        'frequency': math.exp(bias_log + float(row.sum())),
        'bias_log': bias_log,
        'bias_frequency': math.exp(bias_log),
        'contributions_log': {f: float(row[f]) for f in FEATURES},
        'relativities': {f: math.exp(float(row[f])) for f in FEATURES},
        'capped_fields': capped_fields(raw),
    }
