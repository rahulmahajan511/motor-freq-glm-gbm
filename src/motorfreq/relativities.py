"""GLM relativity table + BonusMalus diagnostic (issue #6, Day 13).

Writes reports/glm_relativities.csv: exp(coef) per level (base = 1.000), train
exposure and claims per level, an approximate 95% interval, and for VehBrand /
VehGas / Region the GBM's mean level effect on valid next to it. Then prints
what separates the GBM from the GLM on those three features, and A/E by
BonusMalus cell on valid. Never refits, never touches test.
Run: python -m motorfreq.relativities
"""
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, hstack

from motorfreq.data import FEATURES, clean_features, get_splits
from motorfreq.dependence import COMPARE, GLM_GROUPS, centre, glm_effects, wsd
from motorfreq.explain import REPORTS, contributions, load_bundle
from motorfreq.features import GLM_CATS, add_features
from motorfreq.gbm import GLM_PATH, predict_gbm

THIN_CLAIMS = 100  # fewer train claims than this -> relativity is noisy (SE >~ 10%)
GBM_COMPARE = ['VehBrand', 'VehGas', 'Region']  # categoricals in both models
# (label, lo, hi), inclusive. 50 is the reference; 57/62/78 are the scatter stripes.
BM_CELLS = [('50', 50, 50), ('57', 57, 57), ('62', 62, 62), ('78', 78, 78),
            ('90-99', 90, 99), ('100', 100, 100), ('101-119', 101, 119),
            ('120+', 120, np.inf)]


def design(glm, df: pd.DataFrame):
    """Fitted design matrix (sparse, float) of the GLM pipeline, without the glm step."""
    x = glm[:-1].transform(df[FEATURES])
    return csr_matrix(x, dtype=float)


def model_covariance(x, y, mu, w):
    """Model-based covariance of (intercept, coefs) for a Poisson / log-link fit.

    y = frequency, mu = fitted frequency, w = exposure. Expected information is
    X' diag(w * mu) X (expected claims per row = w * mu). Assumes dispersion 1,
    so it UNDERSTATES the error if claims are overdispersed. Also returns the
    score X'(w * (y - mu)): about 0 at a converged fit, so it checks x, mu, w."""
    n = x.shape[0]
    xi = hstack([csr_matrix(np.ones((n, 1))), x], format='csr')  # intercept first
    info = (xi.T @ (diags(w * mu) @ xi)).toarray()
    score = xi.T @ (w * (y - mu))
    return np.linalg.inv(info), np.asarray(score).ravel()


def relativity_table(glm, train: pd.DataFrame):
    """One row per GLM level. Returns (table, bases, score) with score from model_covariance."""
    pre = glm.named_steps['pre']
    enc = pre.named_transformers_['cat']
    bases = {c: str(cats[i]) for c, cats, i in zip(GLM_CATS, enc.categories_, enc.drop_idx_)}
    names = list(pre.get_feature_names_out())
    idx = {n: i for i, n in enumerate(names)}

    g = glm.named_steps['glm']
    coef = np.asarray(g.coef_, dtype=float)
    mu = glm.predict(train[FEATURES])
    cov, score = model_covariance(design(glm, train), train['Freq'].to_numpy(float),
                                  mu, train['Exposure'].to_numpy(float))
    se_all = np.sqrt(np.diag(cov))[1:]  # drop intercept

    f = add_features(clean_features(train))
    rows = []
    for group, feat in GLM_GROUPS.items():
        if group in GLM_CATS:
            st = f.groupby(group).agg(exposure=('Exposure', 'sum'), claims=('ClaimNb', 'sum'))
            levels = [str(v) for v in enc.categories_[GLM_CATS.index(group)]]
            for lv in levels:
                is_base = lv == bases[group]
                if is_base:
                    c = s = np.nan
                else:
                    j = idx[f'cat__{group}_{lv}']
                    c, s = coef[j], se_all[j]
                rows.append((feat, group, lv, is_base, c, s, 1.0, st.loc[lv, 'exposure'],
                             st.loc[lv, 'claims']))
        else:  # log-numeric: report the effect of DOUBLING the variable
            j = idx[f'num__{group}']
            rows.append((feat, group, 'per doubling', False, coef[j], se_all[j], np.log(2.0),
                         np.nan, np.nan))
    t = pd.DataFrame(rows, columns=['feature', 'group', 'level', 'is_base', 'coef', 'se',
                                    'scale', 'exposure_train', 'claims_train'])
    k = t['scale'].where(~t['is_base'], 0.0)  # base level: scale 0 -> relativity 1
    t['relativity'] = np.exp(k * t['coef'].fillna(0.0))
    t['rel_lo'] = np.where(t['is_base'], np.nan, np.exp(k * (t['coef'] - 1.96 * t['se'])))
    t['rel_hi'] = np.where(t['is_base'], np.nan, np.exp(k * (t['coef'] + 1.96 * t['se'])))
    t['thin'] = (t['claims_train'] < THIN_CLAIMS) & ~t['is_base']
    t['expo_pct_train'] = 100 * t['exposure_train'] / t.groupby('group')['exposure_train'].transform('sum')
    return t.drop(columns='scale'), bases, score


def gbm_level_table(contrib: pd.DataFrame, valid: pd.DataFrame, feat: str, base: str):
    """GBM level effect on valid, relative to the GLM's base level.

    gbm_rel = exp(mean log contribution of the level - same for the base), exposure-
    weighted, so it is comparable with exp(coef). gbm_sd_within = spread of the GBM
    contribution INSIDE a level (caused by other features: interactions)."""
    w = valid['Exposure']
    d = pd.DataFrame({'lv': valid[feat].astype(str), 'w': w, 'c': contrib[feat],
                      'claims': valid['ClaimNb']})
    grp = d.groupby('lv')
    mean = (d['c'] * d['w']).groupby(d['lv']).sum() / grp['w'].sum()
    dev2 = ((d['c'] - d['lv'].map(mean)) ** 2 * d['w']).groupby(d['lv']).sum()
    return pd.DataFrame({
        'gbm_rel_valid': np.exp(mean - mean[base]),
        'gbm_sd_within': np.sqrt(dev2 / grp['w'].sum()),
        'exposure_valid': grp['w'].sum(),
        'claims_valid': grp['claims'].sum(),
    })


def wcorr(a, b, w) -> float:
    a, b, w = (np.asarray(v, dtype=float) for v in (a, b, w))
    da, db = a - np.average(a, weights=w), b - np.average(b, weights=w)
    return float(np.average(da * db, weights=w)
                 / np.sqrt(np.average(da ** 2, weights=w) * np.average(db ** 2, weights=w)))


def between_share(diff: pd.Series, w: pd.Series, key: pd.Series) -> float:
    """Share of the squared row-level GBM-GLM gap that is a gap between LEVEL MEANS.
    The rest is spread inside levels (GLM is constant there, so it is GBM interaction)."""
    cw = (diff * w).groupby(key).transform('sum')
    ww = w.groupby(key).transform('sum')
    return float(wsd(cw / ww, w) ** 2 / wsd(diff, w) ** 2)


def bm_diagnostic(valid: pd.DataFrame, p_glm, p_gbm) -> pd.DataFrame:
    bm = valid['BonusMalus'].to_numpy(float)
    claims = valid['ClaimNb'].to_numpy(float)
    expo = valid['Exposure'].to_numpy(float)
    rows = {}
    for label, lo, hi in BM_CELLS:
        m = (bm >= lo) & (bm <= hi)
        c, e = claims[m].sum(), expo[m].sum()
        pg, pb = (p_glm * expo)[m].sum(), (p_gbm * expo)[m].sum()
        ae_glm, ae_gbm = c / pg, c / pb
        rows[label] = {
            'policies': int(m.sum()), 'exposure': e, 'claims': c, 'actual_freq': c / e,
            'ae_glm': ae_glm, 'ae_gbm': ae_gbm, 'se_ae': 1 / np.sqrt(c) if c > 0 else np.nan,
            'z_glm': np.log(ae_glm) * np.sqrt(c) if c > 0 else np.nan,
            'z_gbm': np.log(ae_gbm) * np.sqrt(c) if c > 0 else np.nan,
        }
    return pd.DataFrame(rows).T


def _summary() -> None:
    train, valid, _ = get_splits()  # test is never touched here
    if not GLM_PATH.exists():
        raise FileNotFoundError(f'{GLM_PATH} not found. relativities.py never refits.')
    glm = joblib.load(GLM_PATH)
    bundle = load_bundle()
    w = valid['Exposure']

    t, bases, score = relativity_table(glm, train)
    print(f"score check: max |X'(w(y-mu))| = {np.abs(score).max():.3g} claims-units "
          f"(train claims {train['ClaimNb'].sum():,.0f}); ~0-100 fine, >1,000 = bug")
    print('bases:', bases)

    contrib, _ = contributions(bundle, valid)
    gbm_parts = []
    for f in GBM_COMPARE:
        gt = gbm_level_table(contrib, valid, f, bases[f]).reset_index()
        gt.insert(0, 'group', f)
        gbm_parts.append(gt.rename(columns={'lv': 'level'}))
    t = t.merge(pd.concat(gbm_parts), on=['group', 'level'], how='left')
    t['gbm_minus_glm_log'] = np.log(t['gbm_rel_valid']) - np.log(t['relativity'])

    REPORTS.mkdir(exist_ok=True)
    t.drop(columns=['group']).to_csv(REPORTS / 'glm_relativities.csv', index=False,
                                     float_format='%.4f', encoding='ascii')
    print(f'wrote reports\\glm_relativities.csv  ({len(t)} rows, '
          f'{int(t["thin"].sum())} thin levels, claims < {THIN_CLAIMS})')

    show = ['level', 'relativity', 'rel_lo', 'rel_hi', 'expo_pct_train', 'claims_train', 'thin']
    for feat in ['DrivAge', 'VehAge', 'VehPower', 'VehGas', 'Density', 'BonusMalus']:
        print(f'--- {feat} ---')
        print(t.loc[t['feature'] == feat, show].to_string(
            index=False, float_format=lambda v: f'{v:,.3f}'))
    print('--- thin levels (train claims < 100) ---')
    print(t.loc[t['thin'], ['feature', 'level', 'relativity', 'rel_lo', 'rel_hi',
                            'claims_train']].to_string(index=False,
                                                       float_format=lambda v: f'{v:,.3f}'))

    cmp_cols = ['level', 'relativity', 'gbm_rel_valid', 'gbm_minus_glm_log',
                'gbm_sd_within', 'exposure_valid', 'claims_valid']
    for f in GBM_COMPARE:
        print(f'--- {f}: GLM exp(coef) (train) vs GBM mean level effect (valid) ---')
        s = t.loc[t['feature'] == f, cmp_cols].sort_values('exposure_valid', ascending=False)
        print(s.to_string(index=False, float_format=lambda v: f'{v:,.3f}'))

    eff_glm, _ = glm_effects(glm, valid)
    g_gbm, g_glm = centre(contrib[COMPARE], w), centre(eff_glm, w)
    print('row-level weighted corr(GBM, GLM) per feature, and share of the squared gap '
          'that is level-mean gap (rest = GBM spread inside levels):')
    for f in COMPARE:
        extra = ''
        if f in GBM_COMPARE:
            extra = f'  between-level share {between_share(g_gbm[f] - g_glm[f], w, valid[f].astype(str)):.2f}'
        print(f'  {f:<11} corr {wcorr(g_gbm[f], g_glm[f], w):+.3f}{extra}')

    print('BonusMalus cells on valid (z = ln(A/E) * sqrt(claims); |z| < 2 = noise):')
    d = bm_diagnostic(valid, glm.predict(valid[FEATURES]), predict_gbm(bundle, valid))
    print(d.to_string(float_format=lambda v: f'{v:,.3f}'))


if __name__ == '__main__':
    _summary()
