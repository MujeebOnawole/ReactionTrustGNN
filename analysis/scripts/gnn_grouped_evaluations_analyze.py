"""Recalculate predictive, reliability, component and representation summaries."""
import io
import json
from zipfile import ZipFile
from manuscript.revision_stable_31191556.data import materials

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from manuscript.revision_stable_31191556.data import ROOT, OUT, ARCHIVE, SPLITS, root, read_csv, read_json, prefix
from manuscript.revision_20261031.analyze_explanations import load, agreement_by_slot, LABELS, CLASSES
from manuscript.revision_20261031.clipping_sensitivity import summary as clipping_summary
from revision.robustness.collect import selector_comparison, strata
from revision.metrics import point_metrics
from reports.analyze_robustness_results import paired_zero_comparison
from reports.analyze_revision_results import (metrics, pair_model, selector_pair,
    grouped_draws, sum_groups, ratio, ci)


def main():
    assert json.loads((OUT / 'AUDIT.json').read_text())['normally_completed_fits'] == 20
    performance, reliability, zeros, calibration, scenarios = [], [], [], [], []
    components, yields, productive, magnitude, clipping = [], [], [], [], []
    common_rows, paired_models, comparisons, paired_nonzero = [], [], [], []
    frames, full_frames = {}, {}
    with materials(ARCHIVE.name) as z, materials('reactiontrust_results_31164733.zip') as base:
        legacy = read_csv(base, 'output/revision_v1/legacy_cached_v1/ood_test_raw_predictions.csv')
        legacy['row_id'] = [f'{cl}:{i}' for cl in ['hetero_hydrogenation','homo_hydrogenation'] for i in range(len(pd.read_csv(ROOT/'data/raw'/f'{cl}.csv')))]
        for e, seed in enumerate(SPLITS, 1):
            directory = root(seed)
            df, arrays, _, manifest = load(z, directory, 'test')
            frames[e] = df
            full_frames[e] = read_csv(z, directory+'analysis/test/predictions.csv')
            train, _, _, _ = load(z, directory, 'train')
            cal, _, _, _ = load(z, directory, 'calibration')
            settings = read_json(z, directory+'calibration.json')
            cutoff = settings['std_threshold_pp']
            cal_selected = cal.ensemble_std < cutoff
            test_selected = df.ensemble_std < cutoff
            calibration.append(dict(evaluation=e, split_seed=seed, threshold_pp=cutoff,
                calibration_n=int(cal_selected.sum()), calibration_hit5_pct=100*float((abs(cal.true_yield-cal.pred_yield)[cal_selected]<=5).mean()),
                test_n=int(test_selected.sum()), test_consensus_hit5_pct=100*float((abs(df.true_yield-df.pred_yield)[test_selected]<=5).mean())))
            constants = {'always_zero':0., 'train_mean':train.true_yield.mean(), 'train_median':train.true_yield.median()}
            for subset, stratum, rows in strata(df):
                for model in ['GNN']+list(constants):
                    pred = rows.pred_yield if model=='GNN' else np.full(len(rows), constants[model])
                    values = point_metrics(rows.true_yield, pred, np.zeros(len(rows),bool))
                    performance.append(dict(evaluation=e,split_seed=seed,subset=subset,stratum=stratum,model=model,**{k:values[k] for k in ['n','mae','rmse','r2','hit_5pp']}))
                for policy,t in [('calibrated',cutoff),('fixed_2pp',2.)]:
                    reliability.append(dict(evaluation=e,split_seed=seed,subset=subset,stratum=stratum,policy=policy,**selector_comparison(rows,t,5000)))
            for selector, q in [('all', np.ones(len(df),bool)), ('consensus', test_selected), ('combined',test_selected & (df.pairwise_agreement>=.7))]:
                for stratum, select in [('pooled',q),('nonzero',q & (df.true_yield!=0))]:
                    rows=df[select].reset_index(drop=True)
                    zeros.append(dict(evaluation=e,split_seed=seed,selector=selector,stratum=stratum,**paired_zero_comparison(rows,5000)))
            agree = df.pairwise_agreement.to_numpy() >= .7
            flags = np.where(test_selected,np.where(agree,'A','B'),np.where(agree,'C','D'))
            for scenario in 'ABCD':
                q=df[flags==scenario]; nz=q[q.true_yield!=0]
                scenarios.append(dict(evaluation=e,scenario=scenario,n=len(q),coverage_pct=100*len(q)/len(df),mae=float(abs(q.true_yield-q.pred_yield).mean()),nonzero_n=len(nz),nonzero_mae=float(abs(nz.true_yield-nz.pred_yield).mean())))
            n=int(test_selected.sum()); scores=df.pred_yield.to_numpy(); low=np.zeros(len(df),bool);low[np.argsort(scores,kind='stable')[:n]]=True
            compare=selector_pair(df,test_selected,low,5000,'Consensus minus lowest predicted yield')
            magnitude.append(dict(evaluation=e,n=n,spread_minus_low_pred_mae=compare['mae']['delta'],ci_low=compare['mae']['low'],ci_high=compare['mae']['high'],hit5_delta=compare['hit5_percentage_points']['delta'],hit5_ci_low=compare['hit5_percentage_points']['low'],hit5_ci_high=compare['hit5_percentage_points']['high']))
            clipping+=clipping_summary(df,f'GNN Evaluation {e}',cutoff)
            c=arrays['contributions_pp'].astype(float);mask=arrays['slot_mask']>.5;cm=c.mean(0);ag,inf=agreement_by_slot(c,mask);y=df.true_yield.to_numpy()
            for cl in ['all']+CLASSES:
                select=np.ones(len(df),bool) if cl=='all' else df.reaction_class.eq(cl).to_numpy()
                for j,label in enumerate(LABELS):
                    q=select&mask[:,j];n=int(q.sum());v=cm[q,j];s=ag[q,j];valid=np.isfinite(s)
                    components.append(dict(evaluation=e,variant='five_members',reaction_class=cl,component=label,n_present=n,mean_contribution_pp=float(v.mean()) if n else np.nan,mean_absolute_contribution_pp=float(abs(v).mean()) if n else np.nan,mean_pairwise_agreement=float(np.nanmean(s)) if valid.any() else np.nan,unanimous_sign_fraction=float((s[valid]==1).mean()) if valid.any() else np.nan,member_mean_min=float(c[:,q,j].mean(1).min()) if n else np.nan,member_mean_max=float(c[:,q,j].mean(1).max()) if n else np.nan))
                    for label_y,yy in [('zero',y==0),('above_zero_below_50',(y>0)&(y<50)),('at_least_50',y>=50)]:
                        chosen=q&yy;n_y=int(chosen.sum())
                        yields.append(dict(evaluation=e,variant='five_members',reaction_class=cl,component=label,yield_stratum=label_y,n_present=n_y,mean_contribution_pp=float(cm[chosen,j].mean()) if n_y else np.nan,mean_pairwise_agreement=float(np.nanmean(ag[chosen,j])) if n_y else np.nan))
            for name,q in [('Predicted yield >=50',df.pred_yield>=50),('Predicted yield >=50 and consensus',(df.pred_yield>=50)&test_selected),('Predicted yield >=50 and Scenario A',(df.pred_yield>=50)&test_selected&agree)]:
                tp=int((q&(y>=50)).sum());n=int(q.sum())
                productive.append(dict(evaluation=e,policy=name,n_selected=n,true_yield_at_least_50=tp,total_true_yield_at_least_50=int((y>=50).sum()),precision=tp/n if n else np.nan,recall=tp/int((y>=50).sum()),mae=float(abs(df.pred_yield[q]-y[q]).mean()) if n else np.nan))
            if e==1:
                hydro=df[df.reaction_class.str.contains('hydrogenation')]
                old=legacy.set_index('row_id').loc[hydro.row_id].reset_index()
                np.testing.assert_allclose(old.true_yield,hydro.true_yield)
                hydro.to_csv(OUT/'common_hydrogenation_corrected.csv',index=False)
                old.to_csv(OUT/'common_hydrogenation_coupling.csv',index=False)
                for label,f in [('GNN, original coupling',old),('GNN, all classes',hydro)]:
                    for stratum,q in [('pooled',f),('nonzero',f[f.true_yield!=0])]:common_rows.append(dict(model=label,stratum=stratum,**metrics(q)))
                for variant in ['molecular_inputs','recorded_metadata']:
                    cat=read_csv(base,f'output/revision_v1/catboost/all_classes/{variant}/test_raw_predictions.csv')
                    assert cat.row_id.tolist()==df.row_id.tolist()
                    for stratum,q in [('pooled',cat),('nonzero',cat[cat.true_yield!=0])]:comparisons.append(dict(model='CatBoost '+variant,stratum=stratum,**metrics(q)))
                    paired_models.append(pair_model(df,cat,5000,'Corrected GNN minus CatBoost '+variant))
                    nzmask=df.true_yield!=0
                    paired_nonzero.append(pair_model(df[nzmask].reset_index(drop=True),cat[nzmask].reset_index(drop=True),5000,'Corrected GNN minus CatBoost '+variant))
                    clipping+=clipping_summary(cat,'CatBoost '+variant,0)
                for stratum,q in [('pooled',df),('nonzero',df[df.true_yield!=0])]:comparisons.append(dict(model='GNN',stratum=stratum,**metrics(q)))
        # Reuse independently verified identity mappings only because dataset hashes and input rows are unchanged.
        examples=pd.read_csv(ROOT/'reports/explanation_analysis_20261031/verified_material_examples.csv')
        df=frames[1]; c=np.load(io.BytesIO(z.read(prefix(z)+root(SPLITS[0])+'test_member_outputs.npz')),allow_pickle=False)
        score,_=agreement_by_slot(c['contributions_pp'],c['slot_mask']>.5)
        for i,row in examples.iterrows():
            j=int(np.flatnonzero(df.row_id.eq(row.row_id).to_numpy())[0]);assert j==row.test_idx
            examples.loc[i,'predicted_yield']=df.pred_yield.iloc[j]
            examples.loc[i,'catalyst_contribution_pp']=c['contributions_pp'][:,j,0].mean()
            examples.loc[i,'catalyst_sign_agreement']=score[j,0]
        examples.to_csv(OUT/'verified_material_examples.csv',index=False)
        assert np.isclose(examples.predicted_yield.iloc[0],examples.predicted_yield.iloc[1])
        clipping+=clipping_summary(legacy,'Coupling GNN OOD',5)
        # Applicability distance uses the corrected Evaluation 1's own fitted reference.
        ad=[]
        original_ad=read_csv(base,'output/revision_v1/legacy_cached_v1/analysis/ood_test/predictions.csv')
        for label,frame in [('GNN, all classes',full_frames[1]),('GNN, original coupling',original_ad)]:
            for mode in ['reaction','catalyst']:
                for stratum,q in [('pooled',frame),('nonzero',frame[frame.true_yield!=0])]:
                    col='ad_distance_'+mode;missing=int((~np.isfinite(q[col])).sum());q=q[np.isfinite(q[col])]
                    x=q[col].to_numpy();y=abs(q.true_yield-q.pred_yield).to_numpy();ids,w=grouped_draws(q.group_id,5000)
                    n=sum_groups(np.ones(len(q)),ids,w);sx=sum_groups(x,ids,w);sy=sum_groups(y,ids,w)
                    cov=sum_groups(x*y,ids,w)-sx*sy/n
                    denominator=(sum_groups(x*x,ids,w)-sx*sx/n)*(sum_groups(y*y,ids,w)-sy*sy/n)
                    interval=ci(ratio(cov,np.sqrt(np.maximum(denominator,0))))
                    ad.append(dict(model=label,embedding=mode,stratum=stratum,n_valid=len(q),n_missing=missing,pearson_r=np.corrcoef(x,y)[0,1],spearman_r=spearmanr(x,y).statistic,pearson_ci_low=interval['low'],pearson_ci_high=interval['high'],inside_ad=int(q['in_ad_'+mode].sum())))
    tables=dict(performance_by_split=performance,reliability_by_split=reliability,selected_zero_baseline=zeros,calibration_transfer=calibration,scenarios=scenarios,component_summary=components,component_by_yield=yields,productive_selection=productive,magnitude_intervals=magnitude,clipping_sensitivity=clipping,common_hydrogenation_test=common_rows,paired_model_comparisons=paired_models,paired_model_nonzero=paired_nonzero,model_comparison=comparisons,ad_summary=ad)
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    print(pd.DataFrame(calibration).round(3).to_string(index=False))
    print(pd.DataFrame(productive).round(3).to_string(index=False))
    print(pd.DataFrame(zeros).query("selector=='consensus'").round(3).to_string(index=False))


if __name__=='__main__':main()
