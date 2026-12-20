# Motor Frequency Model: GLM vs GBM, served as an API

A claim-frequency model for motor insurance, built two ways: a Poisson GLM (the pricing team's baseline) and a LightGBM gradient-boosting model. Both are compared on the same held-out data and served through a FastAPI service.

The GBM ranks risks better than the GLM on held-out data. It is also more overfit, and its calibration varies by risk decile. Both points are covered below.

## Important: two kinds of relativity

- `reports/glm_relativities.csv` holds GLM relativities: exp(coefficient) per level, with each factor's GLM base level set to 1.000. These can be compared with a rating-plan base level. Each row has an approximate 95% interval, and levels with fewer than 100 training claims are flagged `thin` because their estimates are noisy.
- The API's `relativities` field holds LightGBM TreeSHAP contributions: exp(contribution) against the model's expected value (`bias_frequency`). These are GBM relativities, not GLM base-level relativities, so do not compare them with a rating-plan base level.

## Results (test set)

| Model | Gini | Deviance | A/E |
|---|---|---|---|
| GLM | 0.2799 | 0.5978 | 1.0094 |
| GBM | 0.3323 | 0.5784 | 1.0097 |

The Gini lead of GBM over GLM is +0.0525, with a 95% bootstrap interval of [+0.0437, +0.0611] (200 resamples). The deviance difference is −0.0194, with a 95% interval of [−0.0217, −0.0175].

The test set was used once, to produce these numbers. It must not be used again for tuning or model selection.

## Known issues

**Overfitting.** The GBM training Gini is 0.4128 and its validation Gini is 0.3266, a gap of 0.086. That is above the 0.08 limit set in the project rules. The GLM gap is 0.027. The GBM still wins on test, but the gap is a known weakness, not a settled result.

**Calibration by decile.** On test data, the GLM's actual-to-predicted frequency spread from the lowest to the highest decile is 5.6x (0.046 to 0.259 actual frequency). For the GBM, actual frequency exceeds predicted in deciles 1, 2, 5 and 9 (A/E of 1.11, 1.06, 1.10 and 1.03). It over-predicts in deciles 3, 6, 7 and 8. It is within 1% of predicted in deciles 4 and 10.

**Data split.** Training has 474,608 rows, validation 67,802 and test 135,603 (678,013 in total). The training claim rate, from the `null_rate_train` field in `reports/metrics.json`, is 10.03%.

## Running and testing

Install the runtime dependencies with `pip install -r requirements.txt`. For tests and lint, install `requirements-dev.txt`, then run `python -m ruff check .` and `python -m pytest -q`.

CI (GitHub Actions) runs lint and the 20 offline tests on Ubuntu with Python 3.11. The tests use a small synthetic portfolio and do not load the trained models or the OpenML data. The model-based checks are manual.

## Container

The Dockerfile and `docker-compose.yml` were tested on Windows only. No other platform has been tested. Docker is not part of CI yet.

## Repository layout

- `src/motorfreq/`: data loading, features, GLM, GBM, metrics, relativities, explanations and the FastAPI service (`api.py`, `service.py`).
- `tests/`: pytest suite and fixtures.
- `reports/`: metrics, lift tables, relativities and plots. `metrics.json` is the source of the numbers above.
- `models/`: trained artifacts. Not tracked in git.
