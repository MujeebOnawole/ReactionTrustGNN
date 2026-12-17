"""Matched predictive and library-budget comparisons using frozen analysis rules."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import json

import numpy as np
import pandas as pd

from manuscript.revision_catboost_31199324.data import *
from manuscript.revision_stable_31191556.data import datasets,root as gnn_root
from manuscript.revision_20261031.decision_data import candidate_frame
from manuscript.revision_stable_31191556 import analyze_decisions as decision
from manuscript.revision_20261031.clipping_sensitivity import summary as clip_summary
from revision.metrics import pairwise_sign_agreement
from revision.robustness.collect import selector_comparison,strata
from reports.analyze_revision_results import metrics,pair_model,selector_pair
from reports.analyze_robustness_results import paired_zero_comparison


def main():
    assert json.loads((OUT/'AUDIT.json').read_text())['completed_tasks']==8
    plan=dict(schema='reactiontrust-tuned-catboost-comparison-v1',inputs=input_hashes(),
        scope='Eight validation-tuned ensembles compared with fixed corrected GNN results. Prior test inspection remains a limitation.',
        decisions=decision.PROTOCOL,policy_fitting='Each architecture/variant fits the same existing policy grids on its own calibration predictions only; no new policy or budget selected from this return.',
        bootstrap='5000 paired component-group resamples for predictive comparisons; 5000 transformation-group resamples for within-library productive recovery; conditional on fitted models and selected parameters.')
    path=OUT/'ANALYSIS_PROTOCOL.json'
    if path.exists():
        previous=json.loads(path.read_text())
        assert {k:v for k,v in previous.items() if k!='inputs'}=={k:v for k,v in plan.items() if k!='inputs'}
        if previous['inputs']!=plan['inputs']:
            assert 'unpacked_material_manifest' in plan['inputs'],'Unexpected input-archive change'
            (OUT/'REPRODUCTION_TRANSPORT.json').write_text(json.dumps(dict(original_archive_hashes=previous['inputs'],current_transport=plan['inputs']),indent=2)+'\n')
    else:path.write_text(json.dumps(plan,indent=2)+'\n')
    performance=[];paired=[];calibrations=[];reliability=[];zeros=[];productive=[];clipping=[];common=[];parameters=[];magnitudes=[]
    old=ROOT/'reports/stable_analysis_31191556/decisions'
    gnn_libraries=pd.read_csv(old/'library_outcomes.csv');gnn_libraries=gnn_libraries[~gnn_libraries.policy.str.startswith('CatBoost')].copy();gnn_libraries['model']='GNN'
    library_frames=[gnn_libraries]
    gnn_summary=pd.read_csv(old/'budget_summary.csv');gnn_summary=gnn_summary[~gnn_summary.policy.str.startswith('CatBoost')].copy();gnn_summary['model']='GNN'
    summaries=[gnn_summary]
    old_common=pd.read_csv(ROOT/'reports/stable_analysis_31191556/common_hydrogenation_test.csv')
    old_common['model']=old_common.model.replace({'GNN, all classes':'GNN','GNN, original coupling':'Coupling GNN'})
    common+=old_common.to_dict('records')
    with materials(ARCHIVE.name) as z:
        for e,raw,data,original in datasets():
            seed=SPLITS[e-1];gnn=data['test'][2];train=data['train'][0]
            frames={'GNN':gnn}
            for subset,stratum,q in strata(gnn):performance.append(dict(evaluation=e,model='GNN',subset=subset,stratum=stratum,**metrics(q)))
            for variant in VARIANTS:
                label=LABELS[variant];test,ta=load(z,seed,variant,'test');cal,ca=load(z,seed,variant,'calibration')
                frames[label]=test
                settings=read_json(z,root(seed,variant)+'calibration.json');cutoff=settings['std_threshold_pp']
                cal_sel=cal.ensemble_std<cutoff;test_sel=test.ensemble_std<cutoff
                calibrations.append(dict(evaluation=e,model=label,available=settings['available'],cutoff=cutoff,calibration_n=int(cal_sel.sum()),calibration_hit5_pct=100*float((abs(cal.true_yield-cal.pred_yield)[cal_sel]<=5).mean()) if cal_sel.any() else np.nan,test_n=int(test_sel.sum()),test_hit5_pct=100*float((abs(test.true_yield-test.pred_yield)[test_sel]<=5).mean()) if test_sel.any() else np.nan,attribution_pass_pct=100*float((test.pairwise_agreement>=.7).mean())))
                for subset,stratum,q in strata(test):performance.append(dict(evaluation=e,model=label,subset=subset,stratum=stratum,**metrics(q)))
                for stratum,q in [('pooled',test),('nonzero',test[test.true_yield!=0])]:
                    q=q.reset_index(drop=True);g=gnn if stratum=='pooled' else gnn[gnn.true_yield!=0]
                    paired.append(dict(evaluation=e,stratum=stratum,**pair_model(g.reset_index(drop=True),q,5000,'GNN minus '+label)))
                    for policy,threshold in [('calibrated',cutoff),('fixed_2pp',2.)]:reliability.append(dict(evaluation=e,model=label,stratum=stratum,policy=policy,**selector_comparison(q,threshold,5000)))
                    chosen=q[q.ensemble_std<cutoff]
                    if len(chosen):zeros.append(dict(evaluation=e,model=label,stratum=stratum,**paired_zero_comparison(chosen.reset_index(drop=True),5000)))
                # Magnitude control on exactly the same count selected by this model's calibration gate.
                n=int(test_sel.sum())
                if n:
                    low=np.zeros(len(test),bool);low[np.argsort(test.pred_yield,kind='stable')[:n]]=True
                    m=selector_pair(test,test_sel,low,5000,'Spread minus low predicted yield')
                    magnitudes.append(dict(evaluation=e,model=label,n=n,mae_delta=m['mae']['delta'],mae_low=m['mae']['low'],mae_high=m['mae']['high']))
                for name,q in [('Predicted yield >=50',test.pred_yield>=50),('Predicted yield >=50 and consensus',(test.pred_yield>=50)&test_sel),('Predicted yield >=50 and Scenario A',(test.pred_yield>=50)&test_sel&(test.pairwise_agreement>=.7))]:
                    tp=int((q&(test.true_yield>=50)).sum());nn=int(q.sum());positive=int((test.true_yield>=50).sum())
                    productive.append(dict(evaluation=e,model=label,policy=name,n_selected=nn,n_productive=tp,precision=tp/nn if nn else np.nan,recall=tp/positive,mae=float(abs(test.true_yield[q]-test.pred_yield[q]).mean()) if nn else np.nan))
                clipping+=clip_summary(test,label+' Evaluation '+str(e),cutoff)
                if e==1:
                    hydro=test[test.reaction_class.str.contains('hydrogenation')]
                    for stratum,q in [('pooled',hydro),('nonzero',hydro[hydro.true_yield!=0])]:common.append(dict(model=label,stratum=stratum,**metrics(q)))
                candidates={}
                for role,f,a in [('calibration',cal,ca),('test',test,ta)]:
                    c,b=candidate_frame(f,a,raw)
                    expected=data[role][0]
                    assert c.candidate_id.tolist()==expected.candidate_id.tolist()
                    assert np.allclose(c.true_yield,expected.true_yield)
                    c['pairwise_agreement']=pairwise_sign_agreement(b['contributions_pp'],b['slot_mask'])
                    c['productive_vote']=(b['predictions_pp']>=50).mean(0)
                    c['std_threshold_pp']=cutoff;candidates[role]=c
                decision.attach_heuristic(train,list(candidates.values()))
                fitted=decision.fit_policies(candidates['calibration']);parameters.append(dict(evaluation=e,model=label,**fitted))
                outcomes=[]
                for k in decision.PROTOCOL['budgets']:
                    for policy in ['random','yield','ucb','lcb','vote','consensus','scenario_A','catalyst','productive_calibrated']:
                        q=decision.evaluate_libraries(candidates['test'],policy,k,fitted.get(policy,0),fitted['productive_threshold'])
                        if len(q):q['evaluation']=e;q['model']=label;outcomes.append(q)
                local=pd.concat(outcomes,ignore_index=True);library_frames.append(local)
                summary=decision.summarize_budget(local);summary['model']=label;summaries.append(summary)
                print('Analyzed',e,label,'MAE',round(float(abs(test.true_yield-test.pred_yield).mean()),3),flush=True)
            for stratum in ['pooled','nonzero']:
                a=frames['CatBoost metadata'];b=frames['CatBoost molecular']
                if stratum=='nonzero':a=a[a.true_yield!=0];b=b[b.true_yield!=0]
                paired.append(dict(evaluation=e,stratum=stratum,**pair_model(a.reset_index(drop=True),b.reset_index(drop=True),5000,'CatBoost metadata minus CatBoost molecular')))
    libraries=pd.concat(library_frames,ignore_index=True);summary=pd.concat(summaries,ignore_index=True);differences=[];own=[]
    for (e,k),g in libraries.groupby(['evaluation','budget']):
        reference=g[(g.model=='GNN')&(g.policy=='yield')].set_index('library')
        for (model,policy),q in g.groupby(['model','policy']):
            q=q.set_index('library').loc[reference.index];assert np.array_equal(q.n_candidates,reference.n_candidates)
            delta=q.productive_hits-reference.productive_hits;lo,hi=decision.boot_mean(delta,reference.transformation)
            differences.append(dict(evaluation=e,budget=k,model=model,policy=policy,delta_vs_gnn_yield=float(delta.mean()),ci_low=lo,ci_high=hi))
            self_ref=g[(g.model==model)&(g.policy=='yield')].set_index('library').loc[q.index]
            delta=q.productive_hits-self_ref.productive_hits;lo,hi=decision.boot_mean(delta,q.transformation)
            own.append(dict(evaluation=e,budget=k,model=model,policy=policy,delta_vs_own_yield=float(delta.mean()),ci_low=lo,ci_high=hi))
    tables=dict(performance=performance,paired_model_comparisons=paired,calibration_transfer=calibrations,reliability=reliability,selected_zero_baseline=zeros,productive_selection=productive,clipping_sensitivity=clipping,common_hydrogenation_test=common,library_outcomes=libraries,budget_summary=summary,budget_paired_vs_gnn=differences,budget_paired_vs_own=own,magnitude_controls=magnitudes)
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    (OUT/'CALIBRATED_POLICIES.json').write_text(json.dumps(parameters,indent=2)+'\n')
    print(summary.query("budget==5 and policy in ['yield','consensus','scenario_A','productive_calibrated']")[['evaluation','model','policy','productive_hits','precision_pct','budget_fill']].round(3).to_string(index=False))


if __name__=='__main__':main()
