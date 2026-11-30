"""Tuned CatBoost controls on the same grouped splits as the GNN (CPU only).

    python -m pipeline.train_gnn prepare            # builds the shared datasets
    python -m pipeline.train_catboost prepare
    python -m pipeline.train_catboost run --task 0  # tasks 0-7 (split x variant)
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from pipeline.common import ROOT,SEEDS,digest,require_manifest,write_json
from pipeline.catboost_common import (OUT,GNN,SPLITS,VARIANTS,GRID,FIXED,TUNING_SEED,
    PATIENCE,FP_SIZE,accepted_dataset,best_trial,directory,protocol,runtime,verify)
from pipeline.catboost_features import feature_frame,FEATURE_GROUPS
from pipeline.tabular import grouped_shap
from pipeline.metrics import pairwise_sign_agreement,calibrate_std


def load_dataset(path,expected):
    import torch
    if digest(path)!=expected:raise RuntimeError('Dataset bytes changed before deserialization')
    torch.set_num_threads(1)
    data=torch.load(path,map_location='cpu',weights_only=False)
    seen=[]
    for role in ['train','validation','calibration','test']:
        rows=data['splits'][role]
        assert [r['row_id'] for r in rows]==data['manifest']['row_ids'][role]
        groups={r['group_id'] for r in rows}
        assert all(not (groups&prior) for prior in seen),'Group crosses roles'
        seen.append(groups)
        assert all(np.isfinite(r['y']) and 0<=r['y']<=100 for r in rows)
    return data


def raw_files():
    from config import HITEA_FILES
    return {cl:pd.read_csv(ROOT/'data/raw'/name) for cl,name in HITEA_FILES.items()}


def pools_for_fit(records,raw,variant):
    from catboost import Pool
    frames={};schema=None
    for role in ['train','validation']:
        frame,cat,groups=feature_frame(records[role],raw,variant)
        current=dict(features=frame.columns.tolist(),categorical=cat,groups=groups)
        if schema is None:schema=current
        assert schema==current
        frames[role]=Pool(frame,label=[r['y'] for r in records[role]],cat_features=cat)
    return frames,schema


def fitted_model(params,seed,threads,train,validation):
    from catboost import CatBoostRegressor
    model=CatBoostRegressor(**FIXED,**params,random_seed=seed,thread_count=threads,
                           allow_writing_files=False)
    model.fit(train,eval_set=validation,use_best_model=True,
              early_stopping_rounds=PATIENCE,verbose=False)
    return model


def tune(pools,target,threads):
    target.mkdir(exist_ok=True)
    y=np.asarray(pools['validation'].get_label(),float)
    trials=[]
    for index,params in enumerate(GRID):
        path=target/f'candidate_{index:02d}.json'
        if path.exists():
            item=json.loads(path.read_text())
            assert item['parameters']==params and item['candidate']==index and item['seed']==TUNING_SEED
        else:
            start=time.monotonic()
            model=fitted_model(params,TUNING_SEED,threads,pools['train'],pools['validation'])
            predicted=np.asarray(model.predict(pools['validation']))
            if not np.isfinite(predicted).all():raise RuntimeError('Nonfinite tuning predictions')
            item=dict(candidate=index,parameters=params,seed=TUNING_SEED,
                      validation_mae=float(np.abs(y-predicted).mean()),
                      best_iteration=int(model.get_best_iteration()),
                      elapsed_seconds=time.monotonic()-start)
            write_json(path,item)
        trials.append(item)
        print(f'Tuning {index+1}/{len(GRID)} validation_MAE={item["validation_mae"]:.4f} '
              f'best_iteration={item["best_iteration"]} seconds={item["elapsed_seconds"]:.1f}',flush=True)
    winner=best_trial(trials)
    require_manifest(target.parent/'SELECTION.json',dict(
        winner=winner,selection_metric='validation_mae',candidate_count=len(GRID),
        tuning_seed=TUNING_SEED,calibration_test_outcomes_used=False))
    return winner['parameters']


def fit_members(params,pools,target,threads):
    from catboost import CatBoostRegressor
    target.mkdir(exist_ok=True)
    models=[]
    for seed in SEEDS:
        path=target/f'seed{seed}.cbm';done=target/f'seed{seed}.json'
        if done.exists():
            summary=json.loads(done.read_text())
            assert summary['parameters']==params and summary['seed']==seed and summary['sha256']==digest(path)
            model=CatBoostRegressor();model.load_model(str(path))
        else:
            start=time.monotonic();model=fitted_model(params,seed,threads,pools['train'],pools['validation'])
            value=float(np.abs(np.asarray(model.predict(pools['validation']))-np.asarray(pools['validation'].get_label())).mean())
            if not np.isfinite(value):raise RuntimeError('Nonfinite final validation error')
            temp=path.with_suffix('.tmp.cbm');model.save_model(str(temp));os.replace(temp,path)
            summary=dict(seed=seed,parameters=params,sha256=digest(path),
                         validation_mae=value,best_iteration=int(model.get_best_iteration()),
                         elapsed_seconds=time.monotonic()-start)
            write_json(done,summary)
        models.append(model)
        print(f'Final member {seed} validation_MAE={summary["validation_mae"]:.4f} '
              f'best_iteration={summary["best_iteration"]}',flush=True)
    return models


def infer(models,records,raw,variant,schema,target,role,member_seeds=SEEDS):
    from catboost import Pool
    assert len(models)==len(member_seeds)
    marker=target/f'{role}_inference_complete.json'
    csv=target/f'{role}_raw_predictions.csv';npz=target/f'{role}_member_outputs.npz'
    if marker.exists():
        assert json.loads(marker.read_text())==dict(csv_sha256=digest(csv),npz_sha256=digest(npz))
        return
    frame,categorical,groups=feature_frame(records,raw,variant)
    assert schema==dict(features=frame.columns.tolist(),categorical=categorical,groups=groups)
    # No calibration/test labels are supplied to CatBoost Pools.
    pool=Pool(frame,cat_features=categorical)
    predictions=[];contributions=[];baselines=[]
    explain=role in ['calibration','test']
    for model in models:
        if explain:
            pp=[];cc=[];bb=[]
            for start in range(0,len(records),128):
                chunk=pool.slice(list(range(start,min(start+128,len(records)))))
                p,c,b=grouped_shap(model,chunk,groups,schema['features'])
                pp.append(p);cc.append(c);bb.append(b)
            predictions.append(np.concatenate(pp));contributions.append(np.concatenate(cc));baselines.append(np.concatenate(bb))
        else:predictions.append(np.asarray(model.predict(pool)))
    p=np.stack(predictions)
    if not np.isfinite(p).all():raise RuntimeError('Nonfinite member predictions')
    result=pd.DataFrame(dict(idx=np.arange(len(records)),row_id=[r['row_id'] for r in records],
        group_id=[r['group_id'] for r in records],reaction_class=[r['reaction_class'] for r in records],
        true_yield=[r['y'] for r in records],pred_yield=p.mean(0),ensemble_std=p.std(0),
        is_alkene=[r['is_alkene'] for r in records],is_ood=[r['is_ood'] for r in records]))
    arrays=dict(predictions_pp=p)
    if explain:
        c=np.stack(contributions);base=np.stack(baselines)
        mask=np.ones(c.shape[1:],bool)
        if not (np.isfinite(c).all() and np.isfinite(base).all() and np.allclose(c.sum(2)+base,p,atol=1e-5,rtol=1e-6)):
            raise RuntimeError('Grouped SHAP reconstruction failed')
        result['pairwise_agreement']=pairwise_sign_agreement(c,mask)
        arrays.update(contributions_pp=c,baseline_pp=base,slot_mask=mask,
                      feature_groups=np.array(FEATURE_GROUPS))
    result.to_csv(csv,index=False);np.savez_compressed(npz,**arrays)
    write_json(target/f'{role}_inference_manifest.json',dict(
        row_ids=result.row_id.tolist(),member_order=[f'seed{s}.cbm' for s in member_seeds],
        grouped_shap_present=explain,feature_group_names=list(FEATURE_GROUPS) if explain else [],
        prediction_units='UV-area yield percentage points; primary outputs unclipped'))
    write_json(marker,dict(csv_sha256=digest(csv),npz_sha256=digest(npz)))
    print('Exported',role,len(records),'rows; grouped SHAP',explain,flush=True)


def prepare(out):
    plan=protocol();out.mkdir(parents=True,exist_ok=True)
    require_manifest(out/'PROTOCOL.json',plan)
    for split in SPLITS:
        path,expected=accepted_dataset(split);load_dataset(path,expected)
    write_json(out/'PREPARED.json',dict(protocol_sha256=digest(out/'PROTOCOL.json')))
    print('Prepared 8 CPU tasks, 12 validation-only candidates per task, 5 final members per task.',flush=True)


def run(out,task,threads):
    verify(out)
    from pipeline.catboost_common import task_identity
    split,variant=task_identity(task);target=directory(out,task);target.mkdir(parents=True,exist_ok=True)
    if (target/'COMPLETE.json').exists():
        saved=json.loads((target/'COMPLETE.json').read_text())
        for name,h in saved['artifact_hashes'].items():assert digest(target/name)==h,name
        print('Task already complete with matching hashes:',task);return
    path,expected=accepted_dataset(split);data=load_dataset(path,expected);records=data['splits'];raw=raw_files()
    require_manifest(target/'manifest.json',dict(task=task,split_seed=split,variant=variant,
        protocol_sha256=digest(out/'PROTOCOL.json'),dataset_sha256=expected,threads=threads))
    pools,schema=pools_for_fit(records,raw,variant)
    write_json(target/'feature_schema.json',dict(**schema,fingerprint_bits=FP_SIZE,
        excluded=['outcomes','selectivity','class labels','screen/reaction/compound identifiers','UV analysis wavelength'],
        support='Only explicit recorded name tokens; stated percentage is not dosage, measured surface structure or metal dispersion.'))
    params=tune(pools,target/'tuning',threads)
    models=fit_members(params,pools,target/'models',threads)
    del pools
    for role in ['train','validation','calibration','test']:infer(models,records[role],raw,variant,schema,target,role)
    from pipeline.inference import analyze_directory,constant_baselines
    analyze_directory(target,'calibration',['test'],1000)
    constant_baselines(target,records,'train',['test'])
    files=[p for p in target.rglob('*') if p.is_file() and p.name!='COMPLETE.json' and not p.name.endswith('.tmp')]
    write_json(target/'COMPLETE.json',dict(task=task,split_seed=split,variant=variant,
        final_members=len(models),tuning_candidates=len(GRID),parameters=params,
        dataset_sha256=expected,protocol_sha256=digest(out/'PROTOCOL.json'),
        artifact_hashes={str(p.relative_to(target)):digest(p) for p in sorted(files)}))
    print('COMPLETE',task,split,variant,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--task',type=int);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    if a.command=='prepare':prepare(a.out)
    else:run(a.out,a.task,a.threads)


if __name__=='__main__':main()
