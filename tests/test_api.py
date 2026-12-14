"""API tests (issues #7, #8; Day 18 list). Offline: models are fitted in conftest.py."""
import math

import pytest

from motorfreq import service
from motorfreq.data import CAT_COLS, FEATURES, NUM_COLS
from motorfreq.gbm import predict_gbm

EXAMPLE = {'Area': 'D', 'VehBrand': 'B12', 'VehGas': 'Regular', 'Region': 'R82',
           'VehPower': 6, 'VehAge': 3, 'DrivAge': 35, 'BonusMalus': 60, 'Density': 1500}


def _policies(df):
    out = []
    for _, r in df.iterrows():
        p = {c: str(r[c]) for c in CAT_COLS}
        p.update({c: int(r[c]) for c in NUM_COLS})
        p['Exposure'] = float(r['Exposure'])
        out.append(p)
    return out


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json() == {'status': 'ok', 'models_loaded': True}


def test_predict_returns_both_models(client):
    r = client.post('/predict', json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {'gbm_frequency', 'glm_frequency', 'expected_claims_gbm',
                         'expected_claims_glm', 'capped_fields'}
    assert body['gbm_frequency'] > 0 and body['glm_frequency'] > 0
    assert body['expected_claims_gbm'] == pytest.approx(body['gbm_frequency'])  # Exposure defaults to 1.0


def test_explain_identity_and_cross_check(client, models):
    r = client.post('/explain', json=EXAMPLE)
    assert r.status_code == 200
    b = r.json()
    assert set(b['contributions_log']) == set(FEATURES)
    total = b['bias_log'] + sum(b['contributions_log'].values())
    assert b['frequency'] == pytest.approx(math.exp(total), rel=1e-9)
    for f in FEATURES:
        assert b['relativities'][f] == pytest.approx(
            math.exp(b['contributions_log'][f]), rel=1e-9)
    # two code paths, one model: explain must agree with predict
    assert b['frequency'] == pytest.approx(
        service.predict(models, EXAMPLE)['gbm_frequency'], rel=1e-9)


def test_single_row_equals_batch(models, make_df):
    df = make_df(50, seed=7)
    batch_gbm = predict_gbm(models['bundle'], df[FEATURES])
    batch_glm = models['glm'].predict(df[FEATURES])
    for i, p in enumerate(_policies(df)):
        single = service.predict(models, p)
        assert single['gbm_frequency'] == pytest.approx(batch_gbm[i], rel=1e-9)
        assert single['glm_frequency'] == pytest.approx(batch_glm[i], rel=1e-9)


def test_unseen_brand_is_422_on_both_endpoints(client, levels):
    for path in ('/predict', '/explain'):
        r = client.post(path, json=dict(EXAMPLE, VehBrand='ZZZ'))
        assert r.status_code == 422, path
        d = r.json()['detail']
        assert d['field'] == 'VehBrand' and d['value'] == 'ZZZ'
        assert set(d['allowed']) == set(levels['VehBrand'])


def test_drivage_95_is_capped_not_rejected(client):
    r = client.post('/predict', json=dict(EXAMPLE, DrivAge=95))
    assert r.status_code == 200
    assert r.json()['capped_fields'] == ['DrivAge']


@pytest.mark.parametrize('patch', [
    {'DrivAge': 17},     # below ge=18
    {'Exposure': 0},     # gt=0
    {'Exposure': 1.5},   # le=1
    {'Foo': 1},          # extra='forbid'
])
def test_invalid_input_is_422(client, patch):
    assert client.post('/predict', json=dict(EXAMPLE, **patch)).status_code == 422


def test_missing_field_is_422(client):
    body = {k: v for k, v in EXAMPLE.items() if k != 'BonusMalus'}
    assert client.post('/predict', json=body).status_code == 422


def test_missing_model_files_fail_loudly(tmp_path):
    with pytest.raises(FileNotFoundError, match='model files not found'):
        service.load_models(tmp_path)