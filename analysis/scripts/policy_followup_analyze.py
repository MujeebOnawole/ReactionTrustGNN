"""Use accepted predictions; fit diagnostics and calibration-only policy rules."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t
from manuscript.revision_stable_31191556.data import ROOT,datasets,SPLITS
from manuscript.revision_catboost_31199324.data import ARCHIVE,VARIANTS,LABELS,load,materials,input_hashes
from manuscript.revision_20261031.decision_data import candidate_frame,digest
from manuscript.revision_stable_31191556.analyze_decisions import attach_heuristic,boot_mean,boot_ratio

WORK=Path(__file__).parent
OUT=ROOT/'reports/policy_followup_20261101'
SPREAD_GRID=[.5,1,1.5,2,3,4,5,7.5,10]
YIELD_GRID=list(range(0,101,10))
MINIMUM=100


def grouped_samples(success,selected,groups):
    """Same cluster draws across all cutoffs; candidate threshold search uses calibration only."""
    _,ids=np.unique(np.asarray(groups),return_inverse=True);g=ids.max()+1
    w=np.random.default_rng(42).multinomial(g,np.ones(g)/g,size=5000)
    s=np.asarray(selected,float);h=np.asarray(success,float)*s
    den=w@np.bincount(ids,weights=s,minlength=g)
    num=w@np.bincount(ids,weights=h,minlength=g)
    values=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
    values=values[np.isfinite(values)]
    return dict(n=int(s.sum()),selected_groups=int(np.unique(np.asarray(groups)[s>0]).size),
        estimate=float(h.sum()/s.sum()) if s.sum() else np.nan,
        lower=float(np.quantile(values,.05)) if len(values) else np.nan,
        low=float(np.quantile(values,.025)) if len(values) else np.nan,
        high=float(np.quantile(values,.975)) if len(values) else np.nan,
        valid_draws=len(values))


def calibrate(frame,criterion):
    """Always ignores test data. At least 100 cases plus cluster-bootstrap fifth percentile."""
    if criterion=='error':
        grid=SPREAD_GRID;success=abs(frame.true_yield-frame.pred_yield)<=5
        groups=frame.group_id;target=.9
    else:
        grid=YIELD_GRID;success=frame.true_yield>=50;groups=frame.transformation;target=.8
    records=[]
    for cutoff in grid:
        selected=frame.ensemble_std<cutoff if criterion=='error' else frame.pred_yield>=cutoff
        r=grouped_samples(success,selected,groups)
        r.update(cutoff=cutoff,eligible=r['n']>=MINIMUM and np.isfinite(r['lower']) and r['lower']>=target)
        records.append(r)
    eligible=[r for r in records if r['eligible']]
    chosen=max(eligible,key=lambda r:(r['n'],-r['cutoff']))['cutoff'] if eligible else None
    return chosen,records


def removal_curve(frame,score):
    q=frame.assign(score=np.asarray(score,float),productive=frame.true_yield.ge(50))
    g=q.groupby('score').agg(removed=('candidate_id','size'),lost=('productive','sum')).sort_index()
    g['removed']=g.removed.cumsum();g['lost']=g.lost.cumsum()
    g['removed_pct']=100*g.removed/len(q);g['lost_pct']=100*g.lost/q.productive.sum()
    return g.reset_index().to_dict('records')


def matched_weights(scores,n):
    """Expected random choice within the boundary score tie, without looking at yields."""
    scores=np.asarray(scores);w=np.zeros(len(scores))
    if n==0:return w
    cutoff=np.sort(scores)[n-1];w[scores<cutoff]=1
    ties=scores==cutoff;w[ties]=(n-w.sum())/ties.sum()
    assert np.isclose(w.sum(),n) and (w>=0).all() and (w<=1).all()
    return w


def regress(frame,raw,e):
    q=frame[frame.pred_yield>5].copy()
    q['yield_bin']=pd.cut(q.pred_yield,[5,20,50,np.inf],include_lowest=False)
    q['absolute_error']=abs(q.true_yield-q.pred_yield)
    q['transformation']=[raw[r]['transformation'] for r in q.row_id]
    outputs=[]
    for adjusted in [False,True]:
        x=pd.get_dummies(q.yield_bin.astype(str),prefix='bin',drop_first=True,dtype=float)
        if adjusted:
            x=pd.concat([x,pd.get_dummies(q.reaction_class,prefix='class',drop_first=True,dtype=float)],axis=1)
            x['pred_yield']=q.pred_yield
        x=sm.add_constant(x,has_constant='add')
        base=sm.OLS(q.absolute_error,x).fit()
        x['ensemble_std']=q.ensemble_std
        fit=sm.OLS(q.absolute_error,x).fit()
        for cluster in ['group_id','transformation']:
            robust=fit.get_robustcov_results(cov_type='cluster',groups=q[cluster],use_correction=True,df_correction=True,use_t=True)
            j=x.columns.get_loc('ensemble_std');ci=robust.conf_int()[j]
            # Independently reconstruct the finite-sample cluster sandwich.
            xx=x.to_numpy(float);res=np.asarray(fit.resid);_,ids=np.unique(q[cluster],return_inverse=True)
            ng=ids.max()+1;score=np.zeros((ng,xx.shape[1]));np.add.at(score,ids,xx*res[:,None])
            bread=np.linalg.pinv(xx.T@xx)
            cov=bread@(score.T@score)@bread*ng/(ng-1)*(len(q)-1)/(len(q)-xx.shape[1])
            np.testing.assert_allclose(cov,robust.cov_params(),rtol=1e-6,atol=1e-7)
            assert robust.df_resid_inference==ng-1
            outputs.append(dict(evaluation=e,adjustment='bins_plus_yield_and_class' if adjusted else 'yield_bins',
                cluster=cluster,n=len(q),groups=ng,spread_coefficient=robust.params[j],se=robust.bse[j],
                low=ci[0],high=ci[1],p_value=robust.pvalues[j],
                partial_r2=(base.ssr-fit.ssr)/base.ssr,full_r2=fit.rsquared,baseline_r2=base.rsquared))
    return outputs


def selected_outcomes(candidates,criterion,cutoff):
    selected=np.zeros(len(candidates),bool) if cutoff is None else (
        (candidates.ensemble_std<cutoff).to_numpy() if criterion=='error' else (candidates.pred_yield>=cutoff).to_numpy())
    per=[]
    for library,q in candidates.groupby('library'):
        if len(q)<5:continue
        eligible=q.loc[selected[q.index]].sort_values(['pred_yield','candidate_id'],ascending=[False,True]).head(5)
        per.append(dict(library=library,transformation=q.transformation.iloc[0],n_selected=len(eligible),
            hits=int(eligible.true_yield.ge(50).sum())))
    per=pd.DataFrame(per);n=per.n_selected.sum();h=per.hits.sum()
    return dict(libraries=len(per),hits_per_library=float(per.hits.mean()),budget_used_pct=100*n/(5*len(per)),
        selected=int(n),productive_precision_pct=100*h/n if n else np.nan)


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(scope='Exploratory extension on previously inspected tests; all fitted predictors remain fixed.',
        exclusion='Remove all distinct candidates with ensemble predicted yield <= threshold. The 5% reference was an exploratory near-zero-yield choice in the initial decision follow-up, not a calibrated optimum, assay noise estimate or prospective safety threshold.',
        sweep='Every distinct score threshold, including complete score ties. Plot removed fraction against productive fraction lost. No optimal test threshold chosen.',
        matched_removal='Compare GNN <=5% with each CatBoost and training catalyst-prior ranking at exactly the same expected removed count. Boundary ties are removed fractionally, giving the random tie-selection expectation.',
        conservative_rule=dict(minimum_selected=MINIMUM,bootstrap_draws=5000,seed=42,lower_quantile=.05,
            target_error_hit5=.9,target_productive_precision=.8,spread_grid=SPREAD_GRID,yield_grid=YIELD_GRID,
            selection='Maximum calibration selected count satisfying minimum and lower-bound target; ties smaller cutoff. No qualifying threshold returns no candidates.',
            scope='Explicitly a new exploratory calibration-only policy, not a distribution-free or simultaneous confidence guarantee. Historical point-target gates remain diagnostic comparators.'),
        regression='Absolute error ~ ensemble spread + fixed predicted-yield-bin indicators on every test row predicted above 5%; sensitivity adds continuous yield and reaction class. Cluster covariance finite-sample corrected, t intervals with G-1 df, encoded combination primary; transformation sensitivity.',
        methods_sources=['https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html','https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_cluster.html'])
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
    curves=[];matched=[];fixed=[];regression=[];grids=[];transfer=[];budget=[];choices=[];exports=[]
    with materials(ARCHIVE.name) as archive:
        for e,raw,data,_ in datasets():
            train=data['train'][0];test=data['test'][0].copy();cal=data['calibration'][0].copy()
            attach_heuristic(train,[test,cal])
            candidates={'GNN':{'test':test,'calibration':cal}}
            rows={'GNN':{role:data[role][2] for role in ['test','calibration']}}
            regression+=regress(rows['GNN']['test'],raw,e)
            for variant in VARIANTS:
                label=LABELS[variant];candidates[label]={};rows[label]={}
                for role in ['calibration','test']:
                    f,a=load(archive,SPLITS[e-1],variant,role)
                    c,_=candidate_frame(f,a,raw)
                    assert c.candidate_id.tolist()==data[role][0].candidate_id.tolist()
                    candidates[label][role]=c;rows[label][role]=f
            for label,parts in candidates.items():
                f=parts['test'];score=f.pred_yield
                for item in removal_curve(f,score):curves.append(dict(evaluation=e,model=label,**item))
                q=f.pred_yield<=5
                fixed.append(dict(evaluation=e,model=label,n=len(f),removed=int(q.sum()),removed_pct=100*q.mean(),
                    productive_lost=int((q&f.true_yield.ge(50)).sum()),lost_pct=100*(q&f.true_yield.ge(50)).sum()/f.true_yield.ge(50).sum()))
                for criterion in ['error','productive']:
                    calibration=rows[label]['calibration'] if criterion=='error' else parts['calibration']
                    cutoff,grid=calibrate(calibration,criterion)
                    choices.append(dict(evaluation=e,model=label,criterion=criterion,cutoff=cutoff,available=cutoff is not None))
                    grids+=[dict(evaluation=e,model=label,criterion=criterion,**r) for r in grid]
                    for role in ['calibration','test']:
                        f=rows[label][role] if criterion=='error' else parts[role]
                        selected=np.zeros(len(f),bool) if cutoff is None else (f.ensemble_std<cutoff if criterion=='error' else f.pred_yield>=cutoff)
                        success=abs(f.true_yield-f.pred_yield)<=5 if criterion=='error' else f.true_yield>=50
                        groups=f.group_id if criterion=='error' else f.transformation
                        transfer.append(dict(evaluation=e,model=label,criterion=criterion,role=role,cutoff=cutoff,**grouped_samples(success,selected,groups)))
                    budget.append(dict(evaluation=e,model=label,criterion=criterion,cutoff=cutoff,**selected_outcomes(parts['test'],criterion,cutoff)))
                exports.append(parts['test'].assign(evaluation=e,model=label).to_dict('records'))
            for item in removal_curve(test,test.catalyst_score):curves.append(dict(evaluation=e,model='Catalyst prior',**item))
            n=int(test.pred_yield.le(5).sum());positive=test.true_yield.ge(50).to_numpy(float)
            for label,score in [('GNN',test.pred_yield),('CatBoost molecular',candidates['CatBoost molecular']['test'].pred_yield),('CatBoost metadata',candidates['CatBoost metadata']['test'].pred_yield),('Catalyst prior',test.catalyst_score)]:
                w=matched_weights(score,n);lost=w*positive
                lo,hi=boot_ratio(lost,positive,test.transformation)
                ref=test.pred_yield.le(5).to_numpy(float)*positive
                dlo,dhi=boot_ratio(lost-ref,positive,test.transformation)
                matched.append(dict(evaluation=e,model=label,removed=n,removed_pct=100*n/len(test),
                    productive_lost_expected=float(lost.sum()),lost_pct=100*lost.sum()/positive.sum(),
                    low=100*lo,high=100*hi,excess_loss_vs_gnn_pct=100*(lost-ref).sum()/positive.sum(),
                    delta_low=100*dlo,delta_high=100*dhi))
            print('Completed exclusion/calibration/regression',e,flush=True)
    for name,records in dict(removal_curves=curves,matched_removal=matched,fixed5_controls=fixed,
        spread_regression=regression,conservative_grid=grids,conservative_transfer=transfer,
        conservative_budget=budget,conservative_choices=choices,candidate_predictions=[r for part in exports for r in part]).items():
        pd.DataFrame(records).to_csv(OUT/(name+'.csv'),index=False)
    (OUT/'AUDIT.json').write_text(json.dumps(dict(inputs=input_hashes(),source_sha256=digest(Path(__file__)),
        native_models_deserialized=False,paired_candidates_aligned=True,cluster_sandwich_independently_reproduced=True,
        policy_selection_uses_calibration_only=True,test_threshold_optimization=False,protocol=protocol),indent=2)+'\n')
    print(pd.DataFrame(regression).query("adjustment=='yield_bins' and cluster=='group_id'").round(4).to_string(index=False))
    print(pd.DataFrame(choices).to_string(index=False))
    print(pd.DataFrame(matched).round(3).to_string(index=False))


if __name__=='__main__':main()
