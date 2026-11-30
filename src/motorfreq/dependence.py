"""GLM vs GBM log effects per feature on valid, centred on the same rows (issue #6).

Both models are additive in log space: the GLM exactly (coefficients), the GBM
through TreeSHAP (explain.contributions). So each feature has one log relativity
per policy. Each feature is centred by its exposure-weighted mean on the SAME
valid rows, because the constant is arbitrary (it sits in the intercept / bias)
and uncentred curves would be offset.
Run: python -m motorfreq.dependence
"""
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import issparse

from motorfreq.data import FEATURES, get_splits
from motorfreq.explain import REPORTS, contributions, load_bundle
from motorfreq.gbm import GLM_PATH

# GLM design-matrix group -> original feature. Area is not in the GLM.
GLM_GROUPS = {
    'DrivAgeBand': 'DrivAge',
    'VehAgeBand': 'VehAge',
    'VehPowerCat': 'VehPower',
    'VehBrand': 'VehBrand',
    'VehGas': 'VehGas',
    'Region': 'Region',
    'LogDensity': 'Density',
    'LogBM': 'BonusMalus',
}
COMPARE = [c for c in FEATURES if c != 'Area']
TOP3 = ['BonusMalus', 'DrivAge', 'VehAge']
# [lo, hi) bins: 50 | 51-54 | 55-59 | 60-69 | 70-79 | 80-89 | 90-99 | 100-119 | 120+
BM_EDGES = [-np.inf, 51, 55, 60, 70, 80, 90, 100, 120, np.inf]


def glm_effects(glm, df: pd.DataFrame):
    """Per-row GLM log effect of each feature (base level = 0).

    Returns (DataFrame in COMPARE order, intercept). Built from the fitted design
    matrix and coefficients, so _summary can check it against glm.predict."""
    x = glm[:-1].transform(df[FEATURES])
    x = x.toarray() if issparse(x) else np.asarray(x, dtype=float)
    names = list(glm.named_steps['pre'].get_feature_names_out())
    coef = np.asarray(glm.named_steps['glm'].coef_, dtype=float)
    out, used = {}, 0
    for group, feat in GLM_GROUPS.items():
        cols = [i for i, n in enumerate(names)
                if n.startswith(f'cat__{group}_') or n == f'num__{group}']
        out[feat] = x[:, cols] @ coef[cols]
        used += len(cols)
    if used != len(coef):
        raise ValueError(f'{used} design columns grouped, GLM has {len(coef)}')
    eff = pd.DataFrame(out, index=df.index)[COMPARE]
    return eff, float(glm.named_steps['glm'].intercept_)


def centre(eff: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    """Subtract each column's exposure-weighted mean (same rows for both models)."""
    mean = np.average(eff.to_numpy(), axis=0, weights=w.to_numpy())
    return eff - mean


def wsd(s, w) -> float:
    """Exposure-weighted RMS about zero (inputs are already centred)."""
    a = np.asarray(s, dtype=float)
    return float(np.sqrt(np.average(np.square(a), weights=np.asarray(w, dtype=float))))


def bin_key(feat: str, x: pd.Series) -> pd.Series:
    if feat == 'BonusMalus':
        return pd.cut(x, bins=BM_EDGES, right=False)
    return x  # VehAge, DrivAge: one point per integer value


def binned_means(x: pd.Series, cols: dict, w: pd.Series, key: pd.Series) -> pd.DataFrame:
    """Exposure-weighted mean of x and of each column in cols, per bin."""
    d = pd.DataFrame({'x': x * w, 'w': w, **{k: v * w for k, v in cols.items()}})
    g = d.groupby(key, observed=True).sum()
    out = g.drop(columns='w').div(g['w'], axis=0)
    out['exposure'] = g['w']
    return out


def within_bin_sd(c: pd.Series, w: pd.Series, key: pd.Series) -> float:
    """Exposure-weighted SD of c around its own bin mean. For the GBM this is
    the spread caused by OTHER features (interactions); the GLM has none."""
    cw = (c * w).groupby(key, observed=True).transform('sum')
    ww = w.groupby(key, observed=True).transform('sum')
    return wsd(c - cw / ww, w)


def plot_scatter(valid: pd.DataFrame, c_gbm: pd.DataFrame, tables: dict, path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    idx = valid.sample(n=5000, random_state=42).index
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, f in zip(axes, TOP3):
        ax.scatter(valid.loc[idx, f], c_gbm.loc[idx, f], s=3, alpha=0.15,
                   color='#6baed6')
        t = tables[f]
        ax.plot(t['x'], t['gbm'], '-o', color='#d94801', ms=3,
                label='exposure-weighted bin mean')
        ax.axhline(0, color='grey', lw=0.5)
        ax.set_title(f'{f}: GBM log effect per policy (5,000 valid rows)')
        ax.set_xlabel(f)
    axes[0].set_ylabel('log effect, centred on valid')
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_overlay(tables: dict, path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, f in zip(axes, TOP3):
        t = tables[f]
        ax.plot(t['x'], t['gbm'], '-o', color='#d94801', ms=3, label='GBM (TreeSHAP)')
        ax.plot(t['x'], t['glm'], '--s', color='#08519c', ms=3, label='GLM')
        thin = t['exposure'] < 0.005 * t['exposure'].sum()
        if thin.any():
            ax.plot(t.loc[thin, 'x'], t.loc[thin, 'gbm'], 'kx', ms=7,
                    label='thin bin (<0.5% exposure)')
        ax.axhline(0, color='grey', lw=0.5)
        ax.set_title(f'{f}: GLM vs GBM, both centred on valid')
        ax.set_xlabel(f)
    axes[0].set_ylabel('log effect, centred on valid')
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _show(t: pd.DataFrame, rows=None) -> None:
    s = t.assign(**{'expo_%': 100 * t['exposure'] / t['exposure'].sum()})
    s = s.drop(columns='exposure')
    if rows is not None:
        s = s.reindex(rows)
    print(s.to_string(float_format=lambda v: f'{v:,.3f}'))


def _summary() -> None:
    _, valid, _ = get_splits()  # test is never touched here
    if not GLM_PATH.exists():
        raise FileNotFoundError(f'{GLM_PATH} not found. dependence.py never refits.')
    glm = joblib.load(GLM_PATH)
    bundle = load_bundle()
    w = valid['Exposure']

    eff_glm, icpt = glm_effects(glm, valid)
    recon = np.exp(eff_glm.sum(axis=1).to_numpy() + icpt)
    diff = np.abs(recon - glm.predict(valid[FEATURES])).max()
    print(f'GLM additivity: max |exp(sum + intercept) - predict| = {diff:.2e}')
    print('GLM intercept:', round(icpt, 4), ' features compared:', COMPARE)

    contrib, _ = contributions(bundle, valid)
    g_gbm = centre(contrib[COMPARE], w)
    g_glm = centre(eff_glm, w)

    stats = pd.DataFrame({
        f: {'sd_gbm': wsd(g_gbm[f], w), 'sd_glm': wsd(g_glm[f], w),
            'rms_diff': wsd(g_gbm[f] - g_glm[f], w)}
        for f in COMPARE
    }).T
    stats['diff/sd_gbm'] = stats['rms_diff'] / stats['sd_gbm']
    print('centred log effects, exposure-weighted (valid):')
    print(stats.round(3).to_string())

    tables, keys = {}, {}
    for f in TOP3:
        keys[f] = bin_key(f, valid[f])
        tables[f] = binned_means(valid[f], {'gbm': g_gbm[f], 'glm': g_glm[f]}, w, keys[f])

    print('within-bin SD of GBM effect (interaction spread; GLM = 0 by construction):')
    for f in TOP3:
        print(f'  {f:<11}{within_bin_sd(g_gbm[f], w, keys[f]):.3f}')

    print('BonusMalus bins (x = weighted mean BM):')
    _show(tables['BonusMalus'])
    print('DrivAge, selected ages:')
    _show(tables['DrivAge'], [18.0, 19.0, 20.0, 21.0, 22.0, 25.0, 30.0, 40.0, 50.0,
                              60.0, 70.0, 80.0, 90.0])
    print('VehAge, ages 0-5 and 20:')
    _show(tables['VehAge'], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 20.0])
    va = tables['VehAge']
    print(f"VehAge step (first age minus second, ages {va['x'].iloc[0]:.0f} and "
          f"{va['x'].iloc[1]:.0f}): GBM {va['gbm'].iloc[0] - va['gbm'].iloc[1]:+.3f}"
          f"  GLM {va['glm'].iloc[0] - va['glm'].iloc[1]:+.3f}")

    REPORTS.mkdir(exist_ok=True)
    plot_scatter(valid, g_gbm, tables, REPORTS / 'dependence_gbm.png')
    plot_overlay(tables, REPORTS / 'glm_vs_gbm_effects.png')
    print('wrote reports\\dependence_gbm.png and reports\\glm_vs_gbm_effects.png')


if __name__ == '__main__':
    _summary()
