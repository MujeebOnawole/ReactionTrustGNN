"""Exploratory decision controls. Policies specified in PROTOCOL before evaluation.
Current held-out outcomes have been inspected in earlier work; no claim of a
new independent confirmatory test or prospective chemical validation is made.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import io,json,math
from pathlib import Path
from scipy.special import gammaln
from scipy.stats import spearmanr
import numpy as np
import pandas as pd
from manuscript.revision_20261031.decision_data import digest,key,candidate_frame
from manuscript.revision_stable_31191556.data import ROOT,DECISIONS as OUT,datasets,input_hashes
from manuscript.revision_20261031.analyze_explanations import agreement_by_slot
from revision.metrics import pairwise_sign_agreement

PROTOCOL=dict(schema='reactiontrust-decision-stable-logvariance-v1',scope='Exploratory policies developed after earlier test inspection; applied to twenty completed corrected fits on unchanged partitions.',library='class + SCREEN_ID + canonical three reactants + product; distinct recorded setups, replicate labels/outputs averaged',bootstrap_unit='class + canonical reactants + product, retaining all screen libraries in a sampled transformation',budgets=[1,3,5,10,20,50],primary_budget=5,eligibility='library has at least requested budget candidates; fixed for all policies',lambda_grid=[0,.25,.5,1.,2.],lambda_selection='maximize mean productive hits at budget 5 among calibration libraries with >=5 candidates; ties prefer smallest lambda',productive_thresholds=list(range(0,101,10)),productive_target_precision=.8,productive_minimum_calibration_count=20,hard_gates='spread cutoff recalibrated by unchanged empirical grid separately for each corrected ensemble; 0.70 sign agreement; gate first, yield rank second, no backfill',heuristic='training-only catalyst success-rate Beta smoothing with strength 5 and class-specific training prior; unseen catalysts use class prior',uncertainty='5000 paired transformation-cluster bootstrap resamples; fixed policies; no retraining/calibration uncertainty',matched_pairs='same held-out library, all recorded equivalents/conditions/measurement wavelength and all component identities fixed except ONE Catalyst_1/Catalyst_2/Reagent_1/Reagent_2 identity; complete temp,time,solvent; changed slot present on both sides; encoded changes required',pair_primary='absolute recorded-yield difference >=5 pp; descriptive threshold, not an assay-noise estimate',null='200 independent member/reaction permutations of present slot contributions, preserving sums/masks/magnitudes; no claim of chemical exchangeability',attribution_thresholds=[.5,.6,.7,.8,.9],random_seed=42)


def boot_mean(values,clusters,bootstrap=5000):
    values=np.asarray(values,float);clusters=np.asarray(clusters);unique,ids=np.unique(clusters,return_inverse=True);g=len(unique)
    if not g:return (np.nan,np.nan)
    weights=np.random.default_rng(42).multinomial(g,np.ones(g)/g,size=bootstrap)
    count=np.bincount(ids,minlength=g);total=np.bincount(ids,weights=values,minlength=g)
    samples=(weights@total)/(weights@count)
    return tuple(np.quantile(samples,[.025,.975]))


def boot_ratio(numerator,denominator,clusters,bootstrap=5000):
    unique,ids=np.unique(np.asarray(clusters),return_inverse=True);g=len(unique)
    w=np.random.default_rng(42).multinomial(g,np.ones(g)/g,size=bootstrap)
    n=w@np.bincount(ids,weights=np.asarray(numerator,float),minlength=g);d=w@np.bincount(ids,weights=np.asarray(denominator,float),minlength=g)
    values=np.divide(n,d,out=np.full_like(n,np.nan),where=d>0);values=values[np.isfinite(values)]
    return tuple(np.quantile(values,[.025,.975])) if len(values) else (np.nan,np.nan)


def choose(df,policy,k,lam=0,threshold=None):
    # Labels are never accessed here.
    p=df.pred_yield.to_numpy();s=df.ensemble_std.to_numpy();a=df.pairwise_agreement.to_numpy();vote=df.productive_vote.to_numpy()
    eligible=np.ones(len(df),bool)
    score={'yield':p,'ucb':p+lam*s,'lcb':p-lam*s,'vote':vote,'catalyst':df.catalyst_score.to_numpy()}.get(policy,p)
    if policy=='consensus':eligible=s<df.std_threshold_pp.to_numpy()
    elif policy=='scenario_A':eligible=(s<df.std_threshold_pp.to_numpy())&(a>=.7)
    elif policy=='productive_calibrated':eligible=p>=threshold if threshold is not None else np.zeros(len(df),bool)
    indices=np.flatnonzero(eligible)
    # Input rows are ordered by hashed recorded setup. Predicted yield breaks vote ties only.
    order=np.lexsort((df.candidate_id.to_numpy()[indices],-p[indices] if policy=='vote' else np.zeros(len(indices)),-score[indices]))
    return indices[order[:k]]


def random_max(y,k):
    y=np.sort(np.asarray(y,float));n=len(y)
    i=np.arange(k-1,n);logprob=gammaln(i+1)-gammaln(k)-gammaln(i-k+2)-(gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1))
    prob=np.exp(logprob);assert np.isclose(prob.sum(),1)
    return float((prob*y[k-1:]).sum())


def evaluate_libraries(df,policy,k,lam=0,threshold=None):
    rows=[]
    for library,g in df.groupby('library',sort=True):
        if len(g)<k:continue
        if policy=='random':
            n=k;hits=k*float((g.true_yield>=50).mean());best=random_max(g.true_yield,k)
        else:
            picked=choose(g,policy,k,lam,threshold);q=g.iloc[picked];n=len(q);hits=int((q.true_yield>=50).sum());best=float(q.true_yield.max()) if n else 0.
        rows.append(dict(library=library,transformation=g.transformation.iloc[0],reaction_class=g.reaction_class.iloc[0],budget=k,n_candidates=len(g),n_productive=int((g.true_yield>=50).sum()),policy=policy,n_selected=n,productive_hits=hits,best_recorded_yield=best,budget_fill=n/k,precision=hits/n if n else np.nan,productive_recall=hits/int((g.true_yield>=50).sum()) if (g.true_yield>=50).any() else np.nan))
    return pd.DataFrame(rows)


def attach_heuristic(train,other):
    priors=train.groupby('reaction_class').true_yield.apply(lambda v:float((v>=50).mean())).to_dict()
    h=train.assign(success=train.true_yield>=50).groupby(['reaction_class','catalyst_key']).success.agg(['sum','count'])
    scores={(cl,cat):(r['sum']+5*priors[cl])/(r['count']+5) for (cl,cat),r in h.iterrows()}
    for df in other:
        df['catalyst_score']=[scores.get((r.reaction_class,r.catalyst_key),priors[r.reaction_class]) for _,r in df.iterrows()]


def fit_policies(cal):
    params={}
    for policy in ['ucb','lcb']:
        outcomes=[]
        for lam in PROTOCOL['lambda_grid']:
            q=evaluate_libraries(cal,policy,5,lam);score=q.productive_hits.mean() if len(q) else -np.inf;outcomes.append((float(score),lam))
        params[policy]=max(outcomes,key=lambda x:(x[0],-x[1]))[1]
        params[policy+'_grid']=outcomes
    grid=[]
    for threshold in PROTOCOL['productive_thresholds']:
        q=cal[cal.pred_yield>=threshold];n=len(q);precision=float((q.true_yield>=50).mean()) if n else None
        grid.append(dict(threshold=threshold,n=n,precision=precision,eligible=n>=20 and precision>=.8 if n else False))
    eligible=[r for r in grid if r['eligible']]
    params['productive_threshold']=max(eligible,key=lambda r:(r['n'],-r['threshold']))['threshold'] if eligible else None
    params['productive_grid']=grid;return params


def summarize_budget(frame):
    rows=[]
    for (e,k,policy),g in frame.groupby(['evaluation','budget','policy'],sort=True):
        item=dict(evaluation=e,budget=k,policy=policy,n_libraries=len(g),n_transformations=g.transformation.nunique(),total_selected=g.n_selected.sum())
        for name in ['productive_hits','best_recorded_yield','budget_fill']:
            low,high=boot_mean(g[name],g.transformation);item.update({name:float(g[name].mean()),name+'_ci_low':low,name+'_ci_high':high})
        item['precision_pct']=100*float(g.productive_hits.sum()/g.n_selected.sum()) if g.n_selected.sum() else np.nan
        low,high=boot_ratio(g.productive_hits,g.n_selected,g.transformation)
        item['precision_pct_ci_low']=100*low;item['precision_pct_ci_high']=100*high
        rows.append(item)
    return pd.DataFrame(rows)


def pairs_for_test(df,a,raw):
    pairs={};identities=['Catalyst_1','Catalyst_2','Reagent_1','Reagent_2'];slotids=[0,0,4,5]
    for changed,slot in zip(identities,slotids):
        groups={}
        for i,r in df.iterrows():
            m=raw[r.row_id]
            if not m['main_conditions_complete'] or not a['slot_mask'][i,slot]:continue
            # Missing dose for a present changed component prevents a fully controlled comparison.
            if m['conditions'].get(changed+'_eq')=='<missing>':continue
            signature=key([m['library'],m['conditions'],{k:m['identities'][k] for k in identities if k!=changed}])
            groups.setdefault(signature,[]).append(i)
        from itertools import combinations
        for indices in groups.values():
            for i,j in combinations(indices,2):
                if raw[df.iloc[i].row_id]['identities'][changed]==raw[df.iloc[j].row_id]['identities'][changed]:continue
                if a['slot_smiles'][i,slot]==a['slot_smiles'][j,slot]:continue
                assert np.array_equal(a['slot_mask'][i],a['slot_mask'][j])
                if any(a['slot_smiles'][i,k]!=a['slot_smiles'][j,k] for k in range(6) if k!=slot):continue
                ci=a['contributions_pp'][:,j,:]-a['contributions_pp'][:,i,:]
                dy=float(df.true_yield.iloc[j]-df.true_yield.iloc[i]);dp=a['predictions_pp'][:,j]-a['predictions_pp'][:,i];dc=ci[:,slot]
                assert np.allclose(ci.sum(1),dp,atol=5e-4)
                if abs(dy)<5:continue
                signs=np.sign(dc);nonzero=np.abs(dc)>1e-6;agreement=max((dc>1e-6).mean(),(dc < -1e-6).mean())
                pairs[(i,j,slot)]=dict(i=i,j=j,component=changed,slot=slot,transformation=df.transformation.iloc[i],library=df.library.iloc[i],observed_delta=dy,predicted_delta=float(dp.mean()),component_delta=float(dc.mean()),prediction_correct=float(np.sign(dp.mean())==np.sign(dy)),component_correct=float(np.sign(dc.mean())==np.sign(dy)),component_direction_agreement=float(agreement),prediction_direction_agreement=float(max((dp>1e-6).mean(),(dp < -1e-6).mean())),changed_slot_absolute_share=float(abs(ci.mean(0)[slot])/np.abs(ci.mean(0)).sum()) if np.abs(ci.mean(0)).sum()>0 else np.nan)
    return pd.DataFrame(pairs.values())


def permute_components(c,mask,rng):
    ranks=rng.random(c.shape);ranks=np.where(mask[None]>.5,ranks,2+ranks)
    order=np.argsort(ranks,axis=2);present_order=np.argsort(~(mask>.5),axis=1,kind='stable')
    random_values=np.take_along_axis(c,order,axis=2);out=np.zeros_like(c)
    np.put_along_axis(out,np.broadcast_to(present_order,c.shape),random_values,axis=2)
    assert np.allclose(out.sum(2),c.sum(2),atol=1e-4)
    assert np.all(out[:,mask<.5]==0)
    return out


def main():
    OUT.mkdir(parents=True,exist_ok=True);protocol=OUT/'PROTOCOL.json'
    if protocol.exists():assert json.loads(protocol.read_text())==PROTOCOL,'Analysis rules changed; use a separately named output branch'
    else:protocol.write_text(json.dumps(PROTOCOL,indent=2)+'\n')
    budget=[];params=[];pairs=[];nullrows=[];sweeps=[];contexts=[];magnitude=[];pair_summary=[];binrows=[];overlap=[];productive_transfer=[]
    for e,raw,data,z1 in datasets():
        train,_,_,_=data['train'];cal,_,_,_=data['calibration'];test,a,rowtest,rowarrays=data['test']
        attach_heuristic(train,[train,cal,test]);parameters=fit_policies(cal);params.append(dict(evaluation=e,**parameters))
        theta=parameters['productive_threshold']
        for role,f in [('calibration',cal),('test',test)]:
            selected=f[f.pred_yield>=theta] if theta is not None else f.iloc[:0]
            productive_transfer.append(dict(evaluation=e,partition=role,threshold=theta,n_selected=len(selected),precision=float((selected.true_yield>=50).mean()) if len(selected) else np.nan,recall=float((selected.true_yield>=50).sum()/(f.true_yield>=50).sum())))
        for role,(f,b,original,_) in data.items():
            contexts.append(dict(evaluation=e,partition=role,n_raw_rows=len(original),n_distinct_candidates=len(f),n_libraries=f.library.nunique(),n_transformations=f.transformation.nunique(),n_libraries_at_least_5=int((f.groupby('library').size()>=5).sum()),recorded_productive_prevalence=float((f.true_yield>=50).mean())))
        overlap.append(dict(evaluation=e,test_products_seen_training_pct=100*float(test.product_key.isin(set(train.product_key)).mean()),test_transformations_seen_training_pct=100*float(test.transformation.isin(set(train.transformation)).mean()),test_encoded_groups_seen_training=int(test.group_id.isin(set(train.group_id)).sum())))
        for k in PROTOCOL['budgets']:
            for policy in ['random','yield','ucb','lcb','vote','consensus','scenario_A','catalyst','productive_calibrated']:
                q=evaluate_libraries(test,policy,k,parameters.get(policy,0),parameters['productive_threshold']);q['evaluation']=e
                if len(q):budget.append(q)
        # Existing CatBoost controls are evaluated only where matching outputs exist (Evaluation 1).
        if e==1:
            top=z1.namelist()[0].split('/')[0]+'/'
            for variant in ['molecular_inputs','recorded_metadata']:
                base=top+f'output/revision_v1/catboost/all_classes/{variant}/'
                cf=pd.read_csv(io.BytesIO(z1.read(base+'test_raw_predictions.csv')));ca=dict(np.load(io.BytesIO(z1.read(base+'test_member_outputs.npz')),allow_pickle=False))
                # TreeSHAP groups include missingness; all eight groups are represented.
                ca['slot_mask']=np.ones((len(cf),ca['contributions_pp'].shape[2]),dtype=float)
                cframe,cb=candidate_frame(cf,ca,raw);assert cframe.candidate_id.tolist()==test.candidate_id.tolist()
                for name in ['pairwise_agreement','productive_vote','catalyst_score']:cframe[name]=test[name].values
                for k in PROTOCOL['budgets']:
                    q=evaluate_libraries(cframe,'yield',k);q['policy']='CatBoost_'+variant;q['evaluation']=e
                    if len(q):budget.append(q)
        # Magnitude controls preserve the original reaction-row population and calibration gate.
        d=rowtest;err=np.abs(d.true_yield-d.pred_yield).values;cons=d.ensemble_std.values<d.std_threshold_pp.values;n=cons.sum()
        for name,score in [('spread',d.ensemble_std.values),('low_yield',d.pred_yield.values),('near_zero',np.abs(d.pred_yield.values))]:
            sel=np.zeros(len(d),bool);sel[np.argsort(score,kind='stable')[:n]]=True
            magnitude.append(dict(evaluation=e,selector=name,n=int(n),mae=float(err[sel].mean()),hit5_pct=100*float((err[sel]<=5).mean()),rho_spread_yield=float(spearmanr(d.ensemble_std,d.pred_yield).statistic)))
        for low,high in [(-np.inf,0),(0,5),(5,20),(20,50),(50,np.inf)]:
            q=(d.pred_yield.values>=low)&(d.pred_yield.values<high)
            if q.sum()>=5:binrows.append(dict(evaluation=e,lower=low,upper=high,n=int(q.sum()),rho_spread_error=float(spearmanr(d.ensemble_std.values[q],err[q]).statistic)))
        for threshold in PROTOCOL['attribution_thresholds']:
            agree=d.pairwise_agreement.values>=threshold;combo=cons&agree;matched=np.zeros(len(d),bool);matched[np.argsort(d.ensemble_std.values,kind='stable')[:combo.sum()]]=True
            sweeps.append(dict(evaluation=e,agreement_threshold=threshold,n_combined=int(combo.sum()),n_swapped_each_way=int((combo&~matched).sum()),combined_mae=float(err[combo].mean()) if combo.any() else np.nan,matched_consensus_mae=float(err[matched].mean()) if matched.any() else np.nan,delta_mae=float(err[combo].mean()-err[matched].mean()) if combo.any() else np.nan,n_C=int((~cons&agree).sum()),mae_C=float(err[~cons&agree].mean()) if (~cons&agree).any() else np.nan,n_D=int((~cons&~agree).sum()),mae_D=float(err[~cons&~agree].mean()) if (~cons&~agree).any() else np.nan))
        matched=pairs_for_test(test,a,raw)
        if len(matched):
            matched['evaluation']=e;pairs.append(matched)
            delta=matched.component_correct-matched.prediction_correct;low,high=boot_mean(delta,matched.transformation)
            pair_summary.append(dict(evaluation=e,n_pairs=len(matched),n_libraries=matched.library.nunique(),n_transformations=matched.transformation.nunique(),prediction_accuracy=float(matched.prediction_correct.mean()),component_accuracy=float(matched.component_correct.mean()),difference=float(delta.mean()),ci_low=low,ci_high=high,high_component_agreement_pairs=int((matched.component_direction_agreement>=.8).sum()),high_component_agreement_accuracy=float(matched.loc[matched.component_direction_agreement>=.8,'component_correct'].mean()),mean_changed_slot_absolute_share=float(matched.changed_slot_absolute_share.mean())))
        rng=np.random.default_rng(42);observed=pairwise_sign_agreement(a['contributions_pp'],a['slot_mask']);null_scores=[];null_acc=[]
        for rep in range(200):
            perm=permute_components(a['contributions_pp'],a['slot_mask'],rng);score=pairwise_sign_agreement(perm,a['slot_mask']);null_scores.append(float(np.nanmean(score)))
            if len(matched):
                delta=perm[:,matched.j.to_numpy(),matched.slot.to_numpy()]-perm[:,matched.i.to_numpy(),matched.slot.to_numpy()]
                null_acc.append(float((np.sign(delta.mean(0))==np.sign(matched.observed_delta)).mean()))
        nullrows.append(dict(evaluation=e,observed_mean_agreement=float(np.nanmean(observed)),null_mean_agreement=float(np.mean(null_scores)),null_agreement_low=float(np.quantile(null_scores,.025)),null_agreement_high=float(np.quantile(null_scores,.975)),observed_component_pair_accuracy=float(matched.component_correct.mean()) if len(matched) else np.nan,null_component_pair_accuracy=float(np.mean(null_acc)) if null_acc else np.nan,null_pair_accuracy_low=float(np.quantile(null_acc,.025)) if null_acc else np.nan,null_pair_accuracy_high=float(np.quantile(null_acc,.975)) if null_acc else np.nan))
        print('Completed evaluation',e,'libraries',test.library.nunique(),'matched pairs',len(matched),flush=True)
    b=pd.concat(budget,ignore_index=True);summary=summarize_budget(b)
    differences=[]
    for (e,k),g in b.groupby(['evaluation','budget']):
        baseline=g[g.policy=='yield'].set_index('library')
        for policy,q in g.groupby('policy'):
            q=q.set_index('library').loc[baseline.index];delta=q.productive_hits-baseline.productive_hits;lo,hi=boot_mean(delta,baseline.transformation)
            differences.append(dict(evaluation=e,budget=k,policy=policy,delta_hits_vs_yield=float(delta.mean()),ci_low=lo,ci_high=hi))
    tables=dict(library_outcomes=b,budget_summary=summary,budget_paired_differences=pd.DataFrame(differences),library_composition=pd.DataFrame(contexts),magnitude_control=pd.DataFrame(magnitude),spread_within_yield_bins=pd.DataFrame(binrows),attribution_sweep=pd.DataFrame(sweeps),attribution_null=pd.DataFrame(nullrows),matched_pairs=pd.concat(pairs,ignore_index=True) if pairs else pd.DataFrame(),matched_pair_summary=pd.DataFrame(pair_summary),training_overlap=pd.DataFrame(overlap),productive_calibration_transfer=pd.DataFrame(productive_transfer))
    for name,df in tables.items():df.to_csv(OUT/(name+'.csv'),index=False)
    (OUT/'CALIBRATED_POLICIES.json').write_text(json.dumps(params,indent=2)+'\n')
    (OUT/'AUDIT.json').write_text(json.dumps(dict(protocol=PROTOCOL,source_sha256=digest(Path(__file__)),inputs=input_hashes(),checks=['catalog raw/source hashes','row/yield identities','member prediction/additive reconstruction','candidate alignment across CatBoost controls','whole encoded groups isolated from training','fixed library eligibility across policies','permutations preserve predictions and masks','pairwise sum of component changes reconstructs predicted change'],scope='Twenty normally completed corrected fits; unchanged grouped data. Policies remain exploratory and no prospective or causal validation is claimed.'),indent=2)+'\n')
    print(summary.query('budget==5')[['evaluation','policy','n_libraries','productive_hits','budget_fill']].round(3).to_string(index=False));print(pd.DataFrame(pair_summary).round(3).to_string(index=False));print(pd.DataFrame(nullrows).round(3).to_string(index=False))
if __name__=='__main__':main()
