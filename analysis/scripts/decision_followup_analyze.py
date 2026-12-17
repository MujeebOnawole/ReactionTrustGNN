"""Audit existing predictions without training, model deserialization or new policies."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from manuscript.revision_stable_31191556.data import ROOT, datasets, input_hashes
from manuscript.revision_stable_31191556.analyze_decisions import (
    attach_heuristic, pairs_for_test, boot_mean, boot_ratio)
from manuscript.revision_20261031.decision_data import digest
from reports.analyze_revision_results import selector_pair

WORK = Path(__file__).parent
OUT = ROOT / 'reports/decision_followup_20261101'
ACCEPTED = ROOT / 'reports/stable_analysis_31191556/decisions'
CB = ROOT / 'reports/catboost_analysis_31199324'


def interval_ratio(numerator, denominator, clusters):
    """Fixed-selection group bootstrap; deliberately no calibration guarantee."""
    n = np.asarray(numerator, float); d = np.asarray(denominator, float)
    _, ids = np.unique(np.asarray(clusters), return_inverse=True)
    g = ids.max() + 1
    w = np.random.default_rng(42).multinomial(g, np.ones(g)/g, size=5000)
    ns = w @ np.bincount(ids, weights=n, minlength=g)
    ds = w @ np.bincount(ids, weights=d, minlength=g)
    samples = np.divide(ns, ds, out=np.full_like(ns, np.nan), where=ds > 0)
    valid = samples[np.isfinite(samples)]
    lo, hi = np.quantile(valid, [.025, .975])
    return dict(estimate=float(n.sum()/d.sum()), low=float(lo), high=float(hi),
                lower_95_one_sided=float(np.quantile(valid, .05)),
                groups=int(g), valid_bootstrap_draws=len(valid))


def main():
    OUT.mkdir(exist_ok=True)
    overlaps=[]; sizes=[]; pair_detail=[]; pair_summary=[]; by_transform=[]
    bins=[]; magnitude=[]; calibration=[]; noise=[]; curves=[]; exclusion=[]
    expected=pd.read_csv(ACCEPTED/'matched_pairs.csv')
    raw_frames={cl:pd.read_csv(ROOT/'data/raw'/f'{cl}.csv') for cl in ['buchwald','ullmann','hetero_hydrogenation','homo_hydrogenation']}
    policies=json.loads((ACCEPTED/'CALIBRATED_POLICIES.json').read_text())
    protocol=dict(scope='Exploratory post-inspection analysis of existing corrected fits; no new training or calibration policies.',
        budgets=[1,3,5], oracle='min(budget, number of productive candidates) per eligible held-out library',
        enrichment='pooled selected precision / exact random pooled precision on identical eligible libraries',
        recall='total productive hits / total productive candidates in eligible libraries, including zero-positive libraries in the population',
        overlap='exact hashed library-ID and transformation intersections, with both unique-library and candidate weighting',
        direction_prior='Existing training-only class-smoothed joint catalyst/co-ligand productive success rate; prediction is score(j)-score(i). Ties give no directional prediction; full-set accuracy counts ties as unsuccessful, and non-tied accuracy/coverage are separate.',
        calibration='5000 fixed-selection group-bootstrap intervals and one-sided fifth percentiles; post-selection descriptive diagnostics, no uniform or conformal coverage claim',
        precision_recall='all distinct test candidate setups, tied predictions entered as one threshold block, no per-library budget restriction',
        magnitude='prespecified predicted-yield bins and >5 pp subset; fixed calibrated gate versus low predicted yield at identical selected counts within subset',
        bootstrap='5000 draws, seed 42; encoded combinations for row error, transformations for candidates and pair directions; fitted weights/policies held fixed')
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for e, raw, data, _ in datasets():
        train=data['train'][0]; test,a,rows,rowa=data['test']
        attach_heuristic(train,[test])
        libraries=test[['library','transformation']].drop_duplicates()
        seen=set(train.library); seen_t=set(train.transformation)
        counts=test.groupby('library').size()
        for budget in [1,3,5]:
            eligible=set(counts[counts>=budget].index)
            q=libraries[libraries.library.isin(eligible)]
            c=test[test.library.isin(eligible)]
            overlaps.append(dict(evaluation=e,budget=budget,train_libraries=train.library.nunique(),
                test_libraries=len(q),shared_libraries=int(q.library.isin(seen).sum()),
                shared_library_pct=100*q.library.isin(seen).mean(),
                shared_candidate_pct=100*c.library.isin(seen).mean(),
                unique_transformations=q.transformation.nunique(),
                seen_transformations=q[q.transformation.isin(seen_t)].transformation.nunique(),
                candidate_transformations_seen_pct=100*c.transformation.isin(seen_t).mean(),
                encoded_groups_seen=int(c.group_id.isin(set(train.group_id)).sum())))
            sizes.append(dict(evaluation=e,budget=budget,libraries=len(q),
                median_test_library_size=float(counts.loc[list(eligible)].median()),
                median_budget_fraction=float((budget/counts.loc[list(eligible)]).median()),
                minimum_size=int(counts.loc[list(eligible)].min()),maximum_size=int(counts.loc[list(eligible)].max())))
        matched=pairs_for_test(test,a,raw).sort_values(['i','j','slot']).reset_index(drop=True)
        old=expected[expected.evaluation==e].sort_values(['i','j','slot']).reset_index(drop=True)
        assert matched[['i','j','slot']].equals(old[['i','j','slot']])
        for col in ['observed_delta','predicted_delta','component_delta','prediction_correct','component_correct']:
            np.testing.assert_allclose(matched[col],old[col],atol=1e-6)
        for _,p in matched.iterrows():
            i,j,slot=int(p.i),int(p.j),int(p.slot)
            left,right=test.iloc[i],test.iloc[j]
            # Reconstruct from raw source rows, separately from candidate means and saved pair deltas.
            yi=np.mean([raw[r]['raw_y'] for r in left.row_ids.split(';')])
            yj=np.mean([raw[r]['raw_y'] for r in right.row_ids.split(';')])
            dp=float(a['predictions_pp'][:,j].mean()-a['predictions_pp'][:,i].mean())
            dc=float(a['contributions_pp'][:,j,slot].mean()-a['contributions_pp'][:,i,slot].mean())
            np.testing.assert_allclose([yj-yi,dp,dc],[p.observed_delta,p.predicted_delta,p.component_delta],atol=1e-5)
            assert (np.sign(dp)==np.sign(yj-yi))==(np.sign(-dp)==np.sign(yi-yj))
            assert (np.sign(dc)==np.sign(yj-yi))==(np.sign(-dc)==np.sign(yi-yj))
            meta_i,meta_j=raw[left.row_id],raw[right.row_id]
            assert meta_i['conditions']==meta_j['conditions']
            for component in ['Catalyst_1','Catalyst_2','Reagent_1','Reagent_2']:
                assert (meta_i['identities'][component]==meta_j['identities'][component]) == (component!=p.component)
            prior=float(right.catalyst_score-left.catalyst_score)
            ri=left.row_id.split(':');rj=right.row_id.split(':')
            source=raw_frames[ri[0]]
            rawi,rawj=source.iloc[int(ri[1])],source.iloc[int(rj[1])]
            item=p.to_dict();item.update(evaluation=e,left_row_ids=left.row_ids,right_row_ids=right.row_ids,
                left_yield=yi,right_yield=yj,left_pred=float(left.pred_yield),right_pred=float(right.pred_yield),
                prior_delta=prior,prior_non_tied=abs(prior)>1e-12,
                prior_correct=float(abs(prior)>1e-12 and np.sign(prior)==np.sign(yj-yi)),
                direction_reversal_invariant=True,raw_yields_reproduced=True,
                left_catalyst_1=str(rawi.get('Catalyst_1_Short_Hand','')),
                right_catalyst_1=str(rawj.get('Catalyst_1_Short_Hand','')),
                left_catalyst_2=str(rawi.get('Catalyst_2_Short_Hand','')),
                right_catalyst_2=str(rawj.get('Catalyst_2_Short_Hand','')),
                left_raw_ligand_missing=bool(pd.isna(rawi.get('ligand'))),
                right_raw_ligand_missing=bool(pd.isna(rawj.get('ligand'))),
                left_changed_smiles=a['slot_smiles'][i,slot],right_changed_smiles=a['slot_smiles'][j,slot])
            pair_detail.append(item)
        pairs=pd.DataFrame([r for r in pair_detail if r['evaluation']==e])
        for label,q in [('all',pairs)]+list(pairs.groupby('component')):
            non_tied=q[q.prior_non_tied]
            leave=[q[q.transformation!=t] for t in q.transformation.unique()]
            leave=[f for f in leave if len(f)]
            lo,hi=boot_mean(q.prior_correct,q.transformation)
            pair_summary.append(dict(evaluation=e,component=label,n=len(q),transformations=q.transformation.nunique(),
                total_accuracy=float(q.prediction_correct.mean()),slot_accuracy=float(q.component_correct.mean()),
                prior_accuracy=float(q.prior_correct.mean()),prior_low=lo,prior_high=hi,
                prior_non_tied_n=len(non_tied),prior_coverage=float(len(non_tied)/len(q)),
                prior_non_tied_accuracy=float(non_tied.prior_correct.mean()) if len(non_tied) else np.nan,
                leave_one_transformation_total_min=min(f.prediction_correct.mean() for f in leave) if leave else np.nan,
                leave_one_transformation_total_max=max(f.prediction_correct.mean() for f in leave) if leave else np.nan,
                leave_one_transformation_slot_min=min(f.component_correct.mean() for f in leave) if leave else np.nan,
                leave_one_transformation_slot_max=max(f.component_correct.mean() for f in leave) if leave else np.nan))
        for (component,transformation),q in pairs.groupby(['component','transformation']):
            by_transform.append(dict(evaluation=e,component=component,transformation=transformation,n=len(q),
                prediction_correct=int(q.prediction_correct.sum()),slot_correct=int(q.component_correct.sum()),
                prior_correct=int(q.prior_correct.sum()),same_direction_fraction=float((np.sign(q.predicted_delta)==np.sign(q.observed_delta)).mean())))
        err=abs(rows.true_yield-rows.pred_yield)
        edges=[-np.inf,0,5,20,50,np.inf]
        for low,high in zip(edges[:-1],edges[1:]):
            q=rows[(rows.pred_yield>low)&(rows.pred_yield<=high)]
            bins.append(dict(evaluation=e,lower=low,upper=high,n=len(q),groups=q.group_id.nunique(),
                zero_pct=100*q.true_yield.eq(0).mean(),mean_error=abs(q.true_yield-q.pred_yield).mean(),
                rho=float(spearmanr(q.ensemble_std,abs(q.true_yield-q.pred_yield)).statistic) if len(q)>2 else np.nan))
        for label,q in [('all',rows),('predicted_above_5',rows[rows.pred_yield>5])]:
            q=q.reset_index(drop=True);selected=(q.ensemble_std<q.std_threshold_pp)
            n=int(selected.sum());low=np.zeros(len(q),bool)
            low[np.argsort(q.pred_yield.to_numpy(),kind='stable')[:n]]=True
            comparison=selector_pair(q,selected,low,5000,'Spread minus low yield') if n else None
            magnitude.append(dict(evaluation=e,population=label,n=len(q),selected=n,
                rho=float(spearmanr(q.ensemble_std,abs(q.true_yield-q.pred_yield)).statistic),
                spread_mae=abs(q.true_yield-q.pred_yield)[selected].mean(),
                low_yield_mae=abs(q.true_yield-q.pred_yield)[low].mean(),
                delta=comparison['mae']['delta'] if comparison else np.nan,
                low=comparison['mae']['low'] if comparison else np.nan,
                high=comparison['mae']['high'] if comparison else np.nan))
        for role in ['calibration','test']:
            cf,_,rf,_=data[role]
            selected=(rf.ensemble_std<rf.std_threshold_pp).to_numpy()
            x=interval_ratio(((abs(rf.true_yield-rf.pred_yield)<=5)&selected),selected,rf.group_id)
            calibration.append(dict(evaluation=e,role=role,criterion='error_hit5',target=.9,
                selected=int(selected.sum()),cutoff=float(rf.std_threshold_pp.iloc[0]),**x))
            theta=next(p['productive_threshold'] for p in policies if p['evaluation']==e)
            chosen=(cf.pred_yield>=theta).to_numpy()
            x=interval_ratio((cf.true_yield.ge(50)&chosen),chosen,cf.transformation)
            calibration.append(dict(evaluation=e,role=role,criterion='productive_precision',target=.8,
                selected=int(chosen.sum()),cutoff=theta,**x))
        y=rows.true_yield.to_numpy();pred=rowa['predictions_pp'].astype(float)
        maes=np.abs(pred-y).mean(1)
        loo=np.array([abs(np.delete(pred,k,axis=0).mean(0)-y).mean() for k in range(5)])
        noise.append(dict(evaluation=e,ensemble_mae=float(abs(pred.mean(0)-y).mean()),member_mae_min=maes.min(),member_mae_max=maes.max(),leave_one_member_out_mae_min=loo.min(),leave_one_member_out_mae_max=loo.max()))
        # Threshold curve groups equal predictions so tied candidates never receive arbitrary order.
        positives=int(test.true_yield.ge(50).sum())
        grouped=test.assign(productive=test.true_yield.ge(50)).groupby('pred_yield').agg(n=('candidate_id','size'),hits=('productive','sum')).sort_index(ascending=False)
        selected=grouped.n.cumsum();hits=grouped.hits.cumsum()
        for threshold,n,h in zip(grouped.index,selected,hits):
            curves.append(dict(evaluation=e,threshold=threshold,selected=int(n),hits=int(h),
                precision=h/n,recall=h/positives,coverage=n/len(test),total_candidates=len(test),total_productive=positives))
        removed=test.pred_yield<=5;lost=int((removed & test.true_yield.ge(50)).sum())
        exclusion.append(dict(evaluation=e,total_candidates=len(test),removed=int(removed.sum()),removed_pct=100*removed.mean(),
            total_productive=positives,productive_lost=lost,productive_lost_pct=100*lost/positives,
            productive_retained_pct=100*(positives-lost)/positives,
            maximum_discarded_yield=float(test.loc[removed,'true_yield'].max())))
        print('Audited evaluation',e,'pairs',len(pairs),'library overlap',overlaps[-1]['shared_library_pct'],flush=True)
    # Recover small-budget denominators, exact oracle ceilings and paired gains for every predictor.
    library=pd.read_csv(CB/'library_outcomes.csv')
    scale=[]
    for (e,k,model),q in library.query("budget in [1,3,5] and policy=='yield'").groupby(['evaluation','budget','model']):
        random=library.query('evaluation==@e and budget==@k and model==@model and policy=="random"').set_index('library').loc[q.library]
        rh=random.productive_hits.to_numpy();hits=q.productive_hits.to_numpy()
        oracle=np.minimum(k,q.n_productive.to_numpy())
        lo,hi=boot_mean(hits-rh,q.transformation)
        scale.append(dict(evaluation=e,budget=k,model=model,libraries=len(q),transformations=q.transformation.nunique(),
            hits=float(hits.mean()),random_hits=float(rh.mean()),oracle_hits=float(oracle.mean()),
            gain=float((hits-rh).mean()),gain_low=lo,gain_high=hi,
            precision_pct=100*hits.sum()/(k*len(q)),random_precision_pct=100*rh.sum()/(k*len(q)),
            enrichment=hits.sum()/rh.sum(),productive_recall_pct=100*hits.sum()/q.n_productive.sum(),
            random_recall_pct=100*rh.sum()/q.n_productive.sum(),
            fraction_oracle_pct=100*hits.sum()/oracle.sum(),total_productive=int(q.n_productive.sum()),
            median_test_library_size=float(q.n_candidates.median()),median_budget_fraction=float((k/q.n_candidates).median())))
    tables=dict(library_overlap=overlaps,library_sizes=sizes,screening_scale=scale,
        matched_pair_audit=pair_detail,matched_pair_prior=pair_summary,pair_by_transformation=by_transform,
        spread_within_yield_bins=bins,magnitude_above5=magnitude,calibration_uncertainty=calibration,
        fitted_member_sensitivity=noise,precision_recall=curves,deprioritisation=exclusion)
    for name,records in tables.items(): pd.DataFrame(records).to_csv(OUT/(name+'.csv'),index=False)
    detail=pd.DataFrame(pair_detail)
    detail['raw_ligand_structures_on_both_sides']=~(detail.left_raw_ligand_missing|detail.right_raw_ligand_missing)
    completeness=detail.groupby(['evaluation','component','raw_ligand_structures_on_both_sides']).agg(
        pairs=('i','size'),transformations=('transformation','nunique'),
        total_correct=('prediction_correct','sum'),slot_correct=('component_correct','sum')).reset_index()
    completeness.to_csv(OUT/'pair_input_completeness.csv',index=False)
    audit=dict(inputs=input_hashes(),analysis_sha256=digest(Path(__file__)),
        accepted_pairs_reproduced=len(pair_detail),pair_raw_yields_and_reversal_checks_passed=True,
        prior_uses_training_outcomes_only=True,all_encoded_test_groups_unseen=True,
        policies_and_fitted_predictions_unchanged=True,protocol=protocol)
    (OUT/'AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(pd.DataFrame(scale).query("model=='GNN'").round(3).to_string(index=False))
    print(pd.DataFrame(pair_summary).round(3).to_string(index=False))


if __name__=='__main__':main()
