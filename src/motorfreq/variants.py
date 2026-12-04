"""GLM variants vs the baseline GLM, scored on VALID only (issue #6, Day 14).

Variant A: baseline + 0/1 indicators for BonusMalus values whose TRAIN A/E is far
from 1 (stripe scan). Variant B: baseline with single-year DrivAge bands below 25.
Both are refit on train, scored on valid, and compared with a paired bootstrap
(variant minus baseline, models fixed). Never touches test, never saves a model.
Run: python -m motorfreq.variants [--boot 300]
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from glum import GeneralizedLinearRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from motorfreq.data import FEATURES, clean_features, get_splits
from motorfreq.explain import REPORTS, load_bundle
from motorfreq.features import GLM_CATS, GLM_NUMS, _band, add_features
from motorfreq.gbm import GLM_PATH, predict_gbm
from motorfreq.metrics import evaluate, gini, poisson_deviance

# Flag rule, fixed BEFORE the first run. Do not tune it after seeing the output.
MIN_CLAIMS = 30     # a BM value needs this many train claims to be judged at all
MIN_Z = 4.0         # |ln(A/E)| * sqrt(claims): about 4 standard errors
MIN_LOG_AE = 0.10   # and a miss of at least ~10%, so huge cells (BM 50) need a real gap
MAX_FLAGS = 15      # cap, keeps the top |z|
# Same cuts as the baseline from 30 up; single years 20-24, then 25-26, 27-29.
DRIVAGE_CUTS_B = [20, 21, 22, 23, 24, 25, 27, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]


def scan_stripes(train: pd.DataFrame, pred) -> tuple:
    """Baseline GLM A/E by BonusMalus value on TRAIN. Returns (table, flagged, capped)."""
    expo = train['Exposure'].to_numpy(float)
    d = pd.DataFrame({'bm': train['BonusMalus'].to_numpy(float),
                      'claims': train['ClaimNb'].to_numpy(float),
                      'exp_claims': np.asarray(pred, dtype=float) * expo})
    g = d.groupby('bm').sum()
    g['ae'] = g['claims'] / g['exp_claims']
    g['log_ae'] = np.log(g['ae'].where(g['claims'] > 0))
    g['z'] = g['log_ae'] * np.sqrt(g['claims'])
    g['flag'] = ((g['claims'] >= MIN_CLAIMS) & (g['z'].abs() >= MIN_Z)
                 & (g['log_ae'].abs() >= MIN_LOG_AE))
    flagged = g.index[g['flag']]
    capped = len(flagged) > MAX_FLAGS
    if capped:
        flagged = g.loc[flagged, 'z'].abs().sort_values(ascending=False).index[:MAX_FLAGS]
    return g, sorted(int(v) for v in flagged), capped


def feature_fn(drivage_cuts, bm_flags):
    def fn(df: pd.DataFrame) -> pd.DataFrame:
        out = add_features(df)  # baseline banding and logs first
        if drivage_cuts is not None:
            out['DrivAgeBand'] = _band(out['DrivAge'], drivage_cuts)
        for v in bm_flags:
            out[f'BM_{v}'] = (out['BonusMalus'] == v).astype(float)
        return out
    return fn


def fit_variant(train: pd.DataFrame, drivage_cuts=None, bm_flags=()):
    """Same pipeline and fit as glm.py; only the feature step differs."""
    fn = feature_fn(drivage_cuts, list(bm_flags))
    f = fn(clean_features(train))
    bases = {c: f.groupby(c)['Exposure'].sum().idxmax() for c in GLM_CATS}  # as choose_bases
    onehot = OneHotEncoder(drop=[bases[c] for c in GLM_CATS], handle_unknown='ignore')
    nums = GLM_NUMS + [f'BM_{v}' for v in bm_flags]
    pre = ColumnTransformer([('cat', onehot, GLM_CATS), ('num', 'passthrough', nums)])
    model = Pipeline([
        ('clean', FunctionTransformer(clean_features)),
        ('feat', FunctionTransformer(fn)),
        ('pre', pre),
        ('glm', GeneralizedLinearRegressor(family='poisson', link='log', alpha=0)),
    ])
    model.fit(train[FEATURES], train['Freq'], glm__sample_weight=train['Exposure'])
    return model


def relativities(model, prefix: str) -> dict:
    """exp(coef) for every design column whose name starts with prefix."""
    names = list(model.named_steps['pre'].get_feature_names_out())
    coef = np.asarray(model.named_steps['glm'].coef_, dtype=float)
    return {n[len(prefix):]: float(np.exp(c)) for n, c in zip(names, coef) if n.startswith(prefix)}


def summ(a) -> dict:
    a = np.asarray(a, dtype=float)
    return {'mean': float(a.mean()), 'lo95': float(np.percentile(a, 2.5)),
            'hi95': float(np.percentile(a, 97.5))}


def boot_gap(part: pd.DataFrame, preds: dict, n_boot: int, seed: int = 42) -> dict:
    """Paired bootstrap over policies, same resamples for every model.

    preds needs 'glm' and 'gbm' plus any variants. For each non-glm model:
    metric minus GLM, and the share of the GBM-GLM gap it closes."""
    claims = part['ClaimNb'].to_numpy(float)
    expo = part['Exposure'].to_numpy(float)
    y = claims / expo
    rng = np.random.default_rng(seed)
    n = len(claims)
    dev = {m: [] for m in preds}
    gi = {m: [] for m in preds}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        for m, p in preds.items():
            dev[m].append(poisson_deviance(y[i], p[i], expo[i]))
            gi[m].append(gini(claims[i], p[i], expo[i]))
    dev = {m: np.asarray(v) for m, v in dev.items()}
    gi = {m: np.asarray(v) for m, v in gi.items()}
    out = {}
    for m in preds:
        if m == 'glm':
            continue
        out[m] = {'dev_diff': summ(dev[m] - dev['glm']), 'gini_diff': summ(gi[m] - gi['glm']),
                  'dev_gap_closed': summ((dev['glm'] - dev[m]) / (dev['glm'] - dev['gbm'])),
                  'gini_gap_closed': summ((gi[m] - gi['glm']) / (gi['gbm'] - gi['glm']))}
    return out


def _summary() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=300, help='bootstrap resamples')
    args = ap.parse_args()

    train, valid, _ = get_splits()  # test is never touched here
    if not GLM_PATH.exists():
        raise FileNotFoundError(f'{GLM_PATH} not found. variants.py never overwrites it.')
    glm = joblib.load(GLM_PATH)
    bundle = load_bundle()
    null = float(train['ClaimNb'].sum() / train['Exposure'].sum())

    # 1. stripe scan on TRAIN with the saved baseline
    table, flagged, capped = scan_stripes(train, glm.predict(train[FEATURES]))
    shown = table[table['claims'] >= MIN_CLAIMS].copy()
    shown = shown.reindex(shown['z'].abs().sort_values(ascending=False).index)
    print(f'stripe scan, TRAIN, {len(shown)} BM values with >= {MIN_CLAIMS} claims; '
          f'rule |z| >= {MIN_Z}, |ln A/E| >= {MIN_LOG_AE}. Top 12 by |z|:')
    print(shown[['claims', 'ae', 'z', 'flag']].head(12).to_string(
        float_format=lambda v: f'{v:,.3f}'))
    print('flagged BM values:', flagged, '(capped)' if capped else '')
    if not flagged:
        raise ValueError('no BM value flagged: variant A would equal the baseline. Stop.')

    # 2. refit baseline with this builder: must reproduce the saved GLM
    base2 = fit_variant(train)
    p_saved, p_base2 = glm.predict(valid[FEATURES]), base2.predict(valid[FEATURES])
    rel = float(np.max(np.abs(p_base2 / p_saved - 1.0)))
    print(f'refit baseline vs saved GLM on valid: max |ratio - 1| = {rel:.2e}')
    if rel > 1e-4:
        raise ValueError('builder does not reproduce the saved GLM: do not trust the variants')

    # 3. variants
    mod_a = fit_variant(train, bm_flags=flagged)
    mod_b = fit_variant(train, drivage_cuts=DRIVAGE_CUTS_B)
    dbl = {k: relativities(m, 'num__LogBM')[''] ** np.log(2.0)
           for k, m in (('baseline', base2), ('A', mod_a))}
    print('variant A, exp(coef) of the BM indicators:',
          {k: round(v, 3) for k, v in relativities(mod_a, 'num__BM_').items()})
    print(f"LogBM relativity per doubling: baseline {dbl['baseline']:.3f}, A {dbl['A']:.3f}")
    f_b = feature_fn(DRIVAGE_CUTS_B, [])(clean_features(train))
    young = f_b.loc[f_b['DrivAge'] < 30].groupby('DrivAgeBand')[['Exposure', 'ClaimNb']].sum()
    young = young.loc[sorted(young.index, key=lambda s: -1 if s.startswith('<') else int(s.split('-')[0]))]
    rb = relativities(mod_b, 'cat__DrivAgeBand_')
    young['relativity'] = [rb.get(k, np.nan) for k in young.index]
    print('variant B, bands below 30 (train claims, exp(coef) vs base 50-54):')
    print(young.to_string(float_format=lambda v: f'{v:,.3f}'))

    # 4. valid metrics
    preds = {'glm': p_saved, 'A': mod_a.predict(valid[FEATURES]),
             'B': mod_b.predict(valid[FEATURES]), 'gbm': predict_gbm(bundle, valid)}
    metrics = {m: evaluate(valid['ClaimNb'], valid['Exposure'], p, null_rate=null)
               for m, p in preds.items()}
    print('valid metrics (null rate = train rate):')
    for m, r in metrics.items():
        print(f"  {m:<4} dev {r['dev']:.4f}  gain {100 * r['gain']:.2f}%  "
              f"A/E {r['ae']:.4f}  Gini {r['gini']:.4f}")
    g = metrics['glm']
    b = metrics['gbm']
    for m in ('A', 'B'):
        r = metrics[m]
        print(f"  {m}: closes {100 * (g['dev'] - r['dev']) / (g['dev'] - b['dev']):.1f}% of the "
              f"dev gap, {100 * (r['gini'] - g['gini']) / (b['gini'] - g['gini']):.1f}% of the "
              f'Gini gap (point estimates)')

    # 5. paired bootstrap on valid
    print(f'bootstrap valid ({args.boot} resamples), mean [95% CI], models fixed:')
    boot = boot_gap(valid, preds, args.boot)
    for m, res in boot.items():
        label = 'GBM minus GLM' if m == 'gbm' else f'{m} minus baseline'
        print(f'  {label}')
        for k, s in res.items():
            if m == 'gbm' and 'closed' in k:
                continue
            print(f"    {k:<16} {s['mean']:+.4f} [{s['lo95']:+.4f}, {s['hi95']:+.4f}]")

    # 6. save (never models)
    REPORTS.mkdir(exist_ok=True)
    keep = table[table['claims'] >= MIN_CLAIMS][['claims', 'ae', 'z', 'flag']]
    keep.to_csv(REPORTS / 'bm_stripes_train.csv', float_format='%.4f', encoding='ascii')
    out = {'flagged_bm': flagged, 'rule': {'min_claims': MIN_CLAIMS, 'min_z': MIN_Z,
                                           'min_log_ae': MIN_LOG_AE, 'max_flags': MAX_FLAGS},
           'drivage_cuts_b': DRIVAGE_CUTS_B, 'n_boot': args.boot, 'valid_metrics': metrics,
           'bootstrap_valid': boot}
    (REPORTS / 'glm_variants.json').write_text(
        json.dumps(out, indent=2, allow_nan=False), encoding='ascii')
    print('wrote reports\\bm_stripes_train.csv and reports\\glm_variants.json')


if __name__ == '__main__':
    _summary()
