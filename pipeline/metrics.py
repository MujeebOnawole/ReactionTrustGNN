"""Reliability metrics, calibration, and bootstrap intervals without torch."""
from itertools import combinations

import numpy as np
import pandas as pd

from pipeline.common import write_json

AGREEMENT_THRESHOLD = .70
SIGN_EPSILON_PP = 1e-6
STD_GRID = (.5, 1., 1.5, 2., 3., 4., 5., 7.5, 10.)


def pairwise_sign_agreement(contributions, masks, epsilon=SIGN_EPSILON_PP):
    """[models, reactions, slots] -> [reactions]. No prediction/label sign used.

    Pool model-pair/component comparisons over present slots. Two effectively
    zero contributions are uninformative and excluded; zero vs nonzero is a
    disagreement. No informative comparisons -> NaN, hence not high agreement.
    """
    a = np.asarray(contributions)
    masks = np.asarray(masks, dtype=bool)
    if a.ndim != 3 or masks.shape != a.shape[1:] or a.shape[0] < 2:
        raise ValueError('Expected >=2 models and a [reactions, slots] mask')
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite contributions')
    signs = np.where(np.abs(a) <= epsilon, 0, np.sign(a))
    num = np.zeros(a.shape[1], dtype=float)
    den = num.copy()
    for i, j in combinations(range(a.shape[0]), 2):
        valid = masks & ((signs[i] != 0) | (signs[j] != 0))
        den += valid.sum(axis=1)
        num += ((signs[i] == signs[j]) & valid).sum(axis=1)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def calibrate_std(df, target_hit_rate=.90, min_count=20):
    """Prespecified grid: largest coverage attaining empirical 90% hit@5pp.

    Calibration ONLY, pooled yields; no statistical coverage guarantee is
    claimed. If no candidate qualifies, the calibrated gate selects no rows.
    The fixed 2pp comparator is always reported separately.
    """
    err = np.abs(df.true_yield.to_numpy() - df.pred_yield.to_numpy())
    rows = []
    for t in STD_GRID:
        mask = df.ensemble_std.to_numpy() < t
        n = int(mask.sum())
        hit = float((err[mask] <= 5).mean()) if n else None
        rows.append({'std_threshold_pp': t, 'n': n, 'hit_rate_5pp': hit,
                     'eligible': n >= min_count and hit >= target_hit_rate if n else False})
    eligible = [r for r in rows if r['eligible']]
    chosen = max(eligible, key=lambda r: (r['n'], -r['std_threshold_pp'])) if eligible else None
    return {'std_threshold_pp': chosen['std_threshold_pp'] if chosen else 0.,
            'available': chosen is not None, 'target_hit_rate_5pp': target_hit_rate,
            'minimum_selected': min_count, 'agreement_threshold': AGREEMENT_THRESHOLD,
            'sign_epsilon_pp': SIGN_EPSILON_PP, 'grid': rows,
            'note': 'Empirical calibration only; no guarantee under distribution shift.'}


def point_metrics(y, pred, selected):
    y, pred, selected = np.asarray(y), np.asarray(pred), np.asarray(selected, dtype=bool)
    if len(y) == 0:
        return {'n': 0, 'n_selected': 0}
    err = np.abs(y - pred)
    rest = ~selected
    denom = np.sum((y - y.mean()) ** 2)
    result = {'n': len(y), 'n_selected': int(selected.sum()), 'coverage': float(selected.mean()),
              'mae': float(err.mean()), 'rmse': float(np.sqrt(np.mean(err ** 2))),
              'r2': float(1 - np.sum(err ** 2) / denom) if denom else None,
              'selected_mae': float(err[selected].mean()) if selected.any() else None,
              'rest_mae': float(err[rest].mean()) if rest.any() else None}
    for t in (5, 10, 20):
        hit = err <= t
        overall = float(hit.mean())
        good = float(hit[selected].mean()) if selected.any() else None
        bad = float(hit[rest].mean()) if rest.any() else None
        result.update({f'hit_{t}pp': overall, f'selected_hit_{t}pp': good,
                       f'rest_hit_{t}pp': bad,
                       f'ef_overall_{t}pp': good / overall if good is not None and overall else None,
                       f'ef_rest_{t}pp': good / bad if good is not None and bad else None})
    return result


def with_intervals(df, selected, bootstrap=1000, seed=42):
    y, pred = df.true_yield.to_numpy(), df.pred_yield.to_numpy()
    selected = np.asarray(selected, dtype=bool)
    result = point_metrics(y, pred, selected)
    if not len(df) or not bootstrap:
        return result
    # Cluster-resample chemical combinations for new experiments; old caches
    # lack this identity, so their intervals are explicitly row-bootstrap only.
    groups = df.group_id.astype(str).to_numpy() if 'group_id' in df else np.arange(len(df))
    _, inverse = np.unique(groups, return_inverse=True)
    group_rows = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    result['bootstrap_unit'] = 'chemical_component_combination' if 'group_id' in df else 'reaction_row'
    result['n_bootstrap_units'] = len(group_rows)
    rng = np.random.default_rng(seed)
    keys = ('mae', 'rmse', 'r2', 'coverage', 'selected_mae', 'selected_hit_5pp', 'ef_overall_5pp', 'ef_rest_5pp')
    samples = {k: [] for k in keys}
    for _ in range(bootstrap):
        idx = np.concatenate([group_rows[i] for i in rng.integers(len(group_rows), size=len(group_rows))])
        point = point_metrics(y[idx], pred[idx], selected[idx])
        for k in keys:
            value = point.get(k)
            if value is not None and np.isfinite(value):
                samples[k].append(value)
    result['ci95'] = {k: {'low': float(np.percentile(v, 2.5)), 'high': float(np.percentile(v, 97.5)),
                           'valid_replicates': len(v), 'requested_replicates': bootstrap}
                      if v else None for k, v in samples.items()}
    return result


def reliability_report(df, calibration, out_dir, bootstrap=1000):
    """Report common subsets, axis ablation, and a matched-coverage control."""
    out_dir.mkdir(parents=True, exist_ok=True)
    threshold = calibration['std_threshold_pp']
    agreement = df.pairwise_agreement.to_numpy() >= AGREEMENT_THRESHOLD
    consensus = df.ensemble_std.to_numpy() < threshold
    combined = consensus & agreement
    matched = np.zeros(len(df), dtype=bool)
    order = np.argsort(df.ensemble_std.to_numpy(), kind='stable')
    matched[order[:int(combined.sum())]] = True
    flags = {'consensus_calibrated': consensus, 'attribution_only': agreement,
             'consensus_plus_attribution': combined,
             'consensus_fixed_2pp': df.ensemble_std.to_numpy() < 2.,
             'consensus_plus_attribution_fixed_2pp': (df.ensemble_std.to_numpy() < 2.) & agreement}
    for suffix in ('reaction', 'catalyst'):
        col = 'in_ad_' + suffix
        if col in df:
            ad = df[col].to_numpy(dtype=bool)
            flags.update({f'ad_{suffix}': ad, f'consensus_plus_ad_{suffix}': consensus & ad,
                          f'attribution_plus_ad_{suffix}': agreement & ad,
                          f'all_three_{suffix}': combined & ad})
    subsets = {'all': np.ones(len(df), bool)}
    for c in sorted(df.reaction_class.unique()):
        subsets[c] = df.reaction_class.to_numpy() == c
    if 'is_ood' in df:
        subsets['in_domain'] = ~df.is_ood.to_numpy(dtype=bool)
        subsets['out_of_domain'] = df.is_ood.to_numpy(dtype=bool)
    rows, detail = [], {}
    for subset, base in subsets.items():
        strata = {'pooled': base, 'nonzero': base & (df.true_yield.to_numpy() != 0),
                  'zero': base & (df.true_yield.to_numpy() == 0)}
        if 'is_alkene' in df:
            for alkene in (False, True):
                strata['nonzero_' + ('alkene' if alkene else 'nonalkene')] = (
                    strata['nonzero'] & (df.is_alkene.to_numpy(dtype=bool) == alkene))
        for stratum, mask in strata.items():
            if not mask.any():
                continue
            sub = df.loc[mask]
            local_flags = {k: v[mask] for k, v in flags.items()}
            # Match coverage WITHIN the reported subset, rather than globally.
            local_match = np.zeros(len(sub), bool)
            local_order = np.argsort(sub.ensemble_std.to_numpy(), kind='stable')
            local_match[local_order[:int(combined[mask].sum())]] = True
            local_flags['consensus_matched_to_combined'] = local_match
            for axis, flag in local_flags.items():
                # Intervals on main comparisons; other ablations are point estimates.
                reps = bootstrap if axis in ('consensus_calibrated', 'consensus_plus_attribution',
                                             'consensus_matched_to_combined') else 0
                value = with_intervals(sub, flag, reps)
                key = f'{subset}/{stratum}/{axis}'
                detail[key] = value
                rows.append({'subset': subset, 'stratum': stratum, 'axis': axis,
                             **{k: v for k, v in value.items() if k != 'ci95'}})
    pd.DataFrame(rows).to_csv(out_dir / 'reliability.csv', index=False)
    write_json(out_dir / 'reliability_intervals.json', detail)
    scored = df.copy()
    scored['high_consensus'] = consensus
    scored['high_attribution_agreement'] = agreement
    scored['scenario'] = np.where(consensus, np.where(agreement, 'A', 'B'), np.where(agreement, 'C', 'D'))
    scored.to_csv(out_dir / 'predictions.csv', index=False)
    scenario_rows = []
    for (rc, scenario), sub in scored.groupby(['reaction_class', 'scenario']):
        for scope, s in [('pooled', sub), ('nonzero', sub[sub.true_yield != 0]), ('zero', sub[sub.true_yield == 0])]:
            if len(s):
                scenario_rows.append({'reaction_class': rc, 'scenario': scenario, 'stratum': scope,
                                      **point_metrics(s.true_yield, s.pred_yield, np.ones(len(s), bool))})
    pd.DataFrame(scenario_rows).to_csv(out_dir / 'scenarios.csv', index=False)
