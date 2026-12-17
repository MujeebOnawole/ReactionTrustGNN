"""Exploratory held-out component audit; reads only non-pickled returned arrays.
Run from project root with python3 -m manuscript.revision_20261031.analyze_explanations.
No training, calibration, threshold selection, or source/checkpoint changes.
"""
from pathlib import Path
from zipfile import ZipFile
import hashlib, io, json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/explanation_analysis_20261031'
SLOTS=['catalyst_ligand','reactant_1','reactant_2','reactant_3','reagent_1','reagent_2']
LABELS=['Catalyst/ligand','Reactant 1','Reactant 2','Reactant 3','Reagent 1','Reagent 2']
CLASSES=['buchwald','ullmann','hetero_hydrogenation','homo_hydrogenation']
RECOVERED={71343:'seed3042_best.pt',71344:'seed4042_best.pt',71345:'seed1042_best.pt'}

def load(z,root,part):
    top=z.namelist()[0].split('/')[0]+'/'
    def read(name):return z.read(top+root+name)
    df=pd.read_csv(io.BytesIO(read(part+'_raw_predictions.csv')))
    a=dict(np.load(io.BytesIO(read(part+'_member_outputs.npz')),allow_pickle=False))
    manifest=json.loads(read(part+'_inference_manifest.json'));data=json.loads(read('dataset_manifest.json'))
    assert manifest['row_ids']==df.row_id.tolist()
    assert all(np.isfinite(v).all() for v in a.values())
    assert np.allclose(a['predictions_pp'].mean(0),df.pred_yield,atol=5e-4)
    assert np.allclose(a['contributions_pp'].sum(2)+data['preprocessing']['yield_stats']['mean'],a['predictions_pp'],atol=5e-4)
    return df,a,manifest,data

def agreement_by_slot(c,mask):
    s=np.where(np.abs(c)<=1e-6,0,np.sign(c));agree=np.zeros(mask.shape);informative=np.zeros(mask.shape)
    for i in range(len(c)):
        for j in range(i+1,len(c)):
            valid=mask & ((s[i]!=0)|(s[j]!=0));informative+=valid;agree+=valid & (s[i]==s[j])
    return np.divide(agree,informative,out=np.full_like(agree,np.nan),where=informative>0),informative

def main():
    OUT.mkdir(exist_ok=True)
    tables=[];yieldtables=[];productive=[];audits=[];rows=[]
    paths=[ROOT/'output/reactiontrust_results_31164733.zip',ROOT/'output/reactiontrust_robustness_recovered_31182829.zip']
    with ZipFile(paths[0]) as z1, ZipFile(paths[1]) as z2:
        for evaluation,seed in enumerate(range(71342,71346),1):
            z=z1 if evaluation==1 else z2
            root='output/revision_v1/all_classes/' if evaluation==1 else f'output/revision_robustness_recovered_v1/split_{seed}/all_classes/'
            df,a,m,d=load(z,root,'test');mask=a['slot_mask']>.5
            top=z.namelist()[0].split('/')[0]+'/'
            sm=pd.read_csv(io.BytesIO(z.read(top+root+'test_component_smiles.csv')),keep_default_na=False)
            assert df.idx.tolist()==sm.idx.tolist() and df.reaction_class.tolist()==sm.reaction_class.tolist()
            assert np.array_equal(mask,sm[SLOTS].ne('').values)
            y=df.true_yield.to_numpy();ag,inf=agreement_by_slot(a['contributions_pp'],mask)
            assert np.allclose(np.nansum(ag*inf,axis=1)/inf.sum(1),df.pairwise_agreement,atol=1e-6)
            for variant in ['five_members']+(['four_normal_members'] if evaluation>1 else []):
                members=list(range(5)) if variant=='five_members' else [i for i,n in enumerate(m['member_order']) if n!=RECOVERED[seed]]
                c=a['contributions_pp'][members].astype(np.float64);cm=c.mean(0);ag,inf=agreement_by_slot(c,mask)
                for cl in ['all']+CLASSES:
                    select=np.ones(len(df),bool) if cl=='all' else df.reaction_class.eq(cl).values
                    for slot,label in enumerate(LABELS):
                        q=select & mask[:,slot];n=int(q.sum());v=cm[q,slot];score=ag[q,slot];valid=np.isfinite(score)
                        item=dict(evaluation=evaluation,split_seed=seed,variant=variant,reaction_class=cl,component=label,n_present=n,n_groups=int(df.loc[q,'group_id'].nunique()),n_informative=int(valid.sum()))
                        item.update(mean_contribution_pp=float(v.mean()) if n else np.nan,mean_absolute_contribution_pp=float(np.abs(v).mean()) if n else np.nan,positive_fraction=float((v>1e-6).mean()) if n else np.nan,mean_pairwise_agreement=float(np.nanmean(score)) if valid.any() else np.nan,unanimous_sign_fraction=float((score[valid]==1).mean()) if valid.any() else np.nan,member_mean_min=float(c[:,q,slot].mean(1).min()) if n else np.nan,member_mean_max=float(c[:,q,slot].mean(1).max()) if n else np.nan)
                        tables.append(item)
                    for yl,yy in [('zero',y==0),('above_zero_below_50',(y>0)&(y<50)),('at_least_50',y>=50)]:
                        for slot,label in enumerate(LABELS):
                            q=select & yy & mask[:,slot];n=int(q.sum())
                            yieldtables.append(dict(evaluation=evaluation,variant=variant,reaction_class=cl,yield_stratum=yl,component=label,n_present=n,n_groups=int(df.loc[q,'group_id'].nunique()),mean_contribution_pp=float(cm[q,slot].mean()) if n else np.nan,mean_pairwise_agreement=float(np.nanmean(ag[q,slot])) if n else np.nan))
                if variant=='five_members':
                    for i in range(len(df)):
                        for slot,label in enumerate(LABELS):
                            if mask[i,slot]:rows.append(dict(evaluation=evaluation,row_id=df.row_id.iloc[i],group_id=df.group_id.iloc[i],reaction_class=df.reaction_class.iloc[i],true_yield=y[i],component=label,mean_contribution_pp=cm[i,slot],pairwise_agreement=ag[i,slot]))
            pred=df.pred_yield.to_numpy();cons=df.ensemble_std.to_numpy()<3;attr=df.pairwise_agreement.to_numpy()>=.7
            for name,q in [('Predicted yield >=50',pred>=50),('Predicted yield >=50 and consensus',(pred>=50)&cons),('Predicted yield >=50 and Scenario A',(pred>=50)&cons&attr)]:
                n=int(q.sum());tp=int((q&(y>=50)).sum());total=int((y>=50).sum())
                productive.append(dict(evaluation=evaluation,policy=name,n_selected=n,true_yield_at_least_50=tp,total_true_yield_at_least_50=total,precision=tp/n if n else np.nan,recall=tp/total,mae=float(np.abs(pred[q]-y[q]).mean()) if n else np.nan))
            for part in ['train','validation','calibration','test']:
                f,b,im,dm=load(z,root,part)
                audits.append(dict(evaluation=evaluation,partition=part,n=len(f),all_arrays_finite=True,max_variance_pp2=float(b['variances_pp2'].max()),min_variance_pp2=float(b['variances_pp2'].min()),max_absolute_contribution_pp=float(np.abs(b['contributions_pp']).max()),max_prediction_pp=float(b['predictions_pp'].max()),min_prediction_pp=float(b['predictions_pp'].min()),max_additive_residual_pp=float(np.abs(b['contributions_pp'].sum(2)+dm['preprocessing']['yield_stats']['mean']-b['predictions_pp']).max())))
    for name,data in [('component_summary',tables),('component_by_yield',yieldtables),('component_rows',rows),('productive_selection',productive),('numeric_inference_audit',audits)]:pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False)
    # Controlled arithmetic probes, not reconstruction of an actual failed minibatch.
    import torch
    from loss import hybrid_loss
    probes=[]
    for label,lv,mk in [('finite_control',0.,1.),('present_slot_overflow',90.,1.),('absent_slot_overflow',90.,0.)]:
        l=torch.tensor([[lv]],dtype=torch.float32);mask=torch.tensor([[mk]],dtype=torch.float32)
        v=(torch.exp(l)*mask).sum(1).clamp(min=1e-8);loss=hybrid_loss(torch.tensor([0.]),v,torch.tensor([1.]))
        probes.append(dict(probe=label,slot_logvariance=lv,slot_mask=mk,variance=str(v.item()),hybrid_loss=str(loss.item()),loss_finite=bool(torch.isfinite(loss).all())))
    pd.DataFrame(probes).to_csv(OUT/'arithmetic_probes.csv',index=False)
    audit=dict(inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},analysis='Exploratory held-out component-type summaries; no chemical identity joins to legacy tensors; no threshold tuning.',checks=['row alignment','slot-mask/SMILES presence equality','finite arrays','additive reconstruction','pairwise agreement replay'],training_failure_cause='Not established. Failed-epoch progress states and batches are absent from returned archives. Controlled float32 probes demonstrate a possible failure path only.',bootstrap='No new significance tests; four overlapping evaluation summaries reported separately.')
    (OUT/'AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(pd.DataFrame(tables).query("variant=='five_members' and reaction_class=='all'").round(3).to_string(index=False))
    print(pd.DataFrame(productive).round(3).to_string(index=False));print(pd.DataFrame(probes).to_string(index=False));print('Audit',len(audits),'finite member-array sets')
if __name__=='__main__':main()
