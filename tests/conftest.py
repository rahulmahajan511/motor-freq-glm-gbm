"""Offline fixtures: a synthetic portfolio, the real fit code, pickles in a temp dir.

No OpenML download, no models/ folder. LEVELS are copied from the saved LightGBM
bundle (models/lgbm.joblib, Day 18). If you refit on different data, update them here.
"""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from motorfreq import service
from motorfreq.api import app
from motorfreq.data import FEATURES
from motorfreq.features import build_glm, choose_bases
from motorfreq.gbm import fit_gbm, predict_gbm

LEVELS = {
    'Area': ['A', 'B', 'C', 'D', 'E', 'F'],
    'VehBrand': ['B1', 'B10', 'B11', 'B12', 'B13', 'B14', 'B2', 'B3', 'B4', 'B5', 'B6'],
    'VehGas': ['Diesel', 'Regular'],
    'Region': ['R11', 'R21', 'R22', 'R23', 'R24', 'R25', 'R26', 'R31', 'R41', 'R42', 'R43',
               'R52', 'R53', 'R54', 'R72', 'R73', 'R74', 'R82', 'R83', 'R91', 'R93', 'R94'],
}
N_TRAIN, N_VALID = 7_000, 1_500


def make_portfolio(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(index=range(n))
    for c, levels in LEVELS.items():
        vals = rng.choice(levels, n)
        vals[:len(levels)] = levels  # every level sits in the first N_TRAIN rows
        df[c] = vals
    df['VehPower'] = rng.integers(4, 16, n)
    df['VehAge'] = rng.integers(0, 26, n)
    df['DrivAge'] = rng.integers(18, 81, n)
    df['BonusMalus'] = rng.integers(50, 151, n)
    df['Density'] = rng.integers(1, 30_001, n)
    df['Exposure'] = rng.uniform(0.1, 1.0, n)
    rate = 0.08 * np.exp(0.01 * (df['BonusMalus'] - 100) - 0.01 * (df['DrivAge'] - 45))
    df['ClaimNb'] = np.minimum(rng.poisson(rate * df['Exposure']), 4).astype(float)
    df['Freq'] = df['ClaimNb'] / df['Exposure']
    return df


@pytest.fixture(scope='session')
def model_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp('models')
    df = make_portfolio(10_000, seed=42)
    train = df.iloc[:N_TRAIN]
    valid = df.iloc[N_TRAIN:N_TRAIN + N_VALID]

    bundle = fit_gbm(train, valid)
    # Guard: fail here, with a clear message, if the trees learned nothing.
    assert predict_gbm(bundle, valid).std() > 0, 'LightGBM predictions are constant'

    glm = build_glm(choose_bases(train))
    glm.fit(train[FEATURES], train['Freq'], glm__sample_weight=train['Exposure'])

    joblib.dump(bundle, folder / 'lgbm.joblib')
    joblib.dump(glm, folder / 'glm.joblib')
    return folder


@pytest.fixture(scope='session')
def models(model_dir):
    """Loaded through the same loader the API uses."""
    return service.load_models(model_dir)


@pytest.fixture(scope='session')
def client(model_dir):
    """TestClient with the lifespan running, so models load from the temp dir."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('MODEL_DIR', str(model_dir))
        with TestClient(app) as c:
            yield c


@pytest.fixture(scope='session')
def levels():
    """The category levels the fixture models were trained on."""
    return LEVELS


@pytest.fixture(scope='session')
def make_df():
    """The synthetic portfolio builder, for tests that need their own rows."""
    return make_portfolio