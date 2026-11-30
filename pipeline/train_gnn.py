"""Grouped GNN evaluations: four component-combination splits, five members each.

    python -m pipeline.train_gnn prepare
    python -m pipeline.train_gnn train --task 0      # tasks 0-19 (split x member)
    python -m pipeline.train_gnn evaluate --task 0   # tasks 0-3 (split)
"""
import argparse, math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline.common import ROOT, SEEDS, grouped_partitions, write_json
from pipeline.stable_numerics import StableReactionTrustGNN, stable_loss

OUT = ROOT / 'runs' / 'gnn'
SPLITS = (71342, 71343, 71344, 71345)   # Evaluations 1-4


def install():
    """Patch only this worker process, with changed schema/source provenance."""
    import pipeline.train as core
    import pipeline.inference as inference
    base_configuration=core.configuration
    def configuration(dataset,epochs):
        cfg=base_configuration(dataset,epochs);cfg['variance_arithmetic']='masked logsumexp; logaddexp epsilon; no objective/architecture clipping';return cfg
    def construct(cfg,device):
        hp=cfg['hp']
        return StableReactionTrustGNN(node_feature_dim=cfg['node_feature_dim'],hidden_dim=hp['hidden_dim'],num_conv_layers=hp['num_conv_layers'],num_edge_types=cfg['num_edge_types'],dropout=hp['dropout'],n_scalar_feats=cfg['n_scalar_feats'],predict_hidden_feats=cfg['predict_hidden_feats']).to(device)
    core.configuration=configuration;core.construct=construct;core.total_loss=stable_loss;core.SCHEMA='reactiontrust-stable-logvariance-v1'
    @torch.no_grad()
    def predict_members(models,records,stats,device):
        predictions=[[] for _ in models];contributions=[[] for _ in models];logvars=[[] for _ in models];masks=[]
        for batch in inference.loader(records):
            slots,mask,product,scalars,_=inference.move(batch,device);masks.append(mask.cpu().numpy())
            for i,m in enumerate(models):
                m.eval();p,l,c=m(slots,mask,product,scalars)
                predictions[i].append(p.cpu().numpy()*stats['std']+stats['mean']);contributions[i].append(c.cpu().numpy()*stats['std']);logvars[i].append(l.double().cpu().numpy()+2*math.log(stats['std']))
        pred=np.stack([np.concatenate(v) for v in predictions]);c=np.stack([np.concatenate(v) for v in contributions]);lv=np.stack([np.concatenate(v) for v in logvars]);mask=np.concatenate(masks)
        if not all(np.isfinite(v).all() for v in (pred,c,lv)):raise RuntimeError('Nonfinite inference arrays')
        # Float64 variance is an export diagnostic; the selector still uses spread of member means.
        with np.errstate(over='raise'):var=np.exp(lv)
        assert np.allclose(c.sum(2)+stats['mean'],pred,atol=5e-4,rtol=1e-5)
        from pipeline.metrics import pairwise_sign_agreement
        frame=pd.DataFrame(dict(idx=np.arange(len(records)),row_id=[r['row_id'] for r in records],group_id=[r['group_id'] for r in records],reaction_class=[r['reaction_class'] for r in records],true_yield=[r['y'] for r in records],pred_yield=pred.mean(0),ensemble_std=pred.std(0),aleatoric_std=np.sqrt(var).mean(0),pairwise_agreement=pairwise_sign_agreement(c,mask),is_alkene=[r['is_alkene'] for r in records],catalyst_present=mask[:,0].astype(bool)))
        if 'is_ood' in records[0]:frame['is_ood']=[r['is_ood'] for r in records]
        return frame,dict(predictions_pp=pred,contributions_pp=c,variances_pp2=var,log_variances_pp2=lv,slot_mask=mask)
    inference.predict_members=predict_members
    return core


def prepare(out):
    """Build the graph catalog once, then fit preprocessing inside each split."""
    from pipeline.data import build_catalog, prepare_experiment, catalog_provenance
    records, metadata = build_catalog(out)
    for seed in SPLITS:
        directory = out / f'split_{seed}'
        frame = metadata.copy()
        frame['partition'] = grouped_partitions(frame, seed=seed)
        (directory / 'data').mkdir(parents=True, exist_ok=True)
        write_json(directory / 'data/catalog_manifest.json', catalog_provenance(ROOT / 'data/raw'))
        frame.to_csv(directory / 'data/partition_manifest.csv', index=False)
        prepare_experiment(directory, 'all_classes', records, frame)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['prepare', 'train', 'evaluate'])
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--max-epochs', type=int, default=300)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command == 'prepare':
        prepare(args.out)
        return
    index = args.task // 5 if args.command == 'train' else args.task
    if index not in range(4) or (args.command == 'train' and args.task not in range(20)):
        raise ValueError('Invalid task number')
    directory = args.out / f'split_{SPLITS[index]}' / 'all_classes'
    core = install()
    device = torch.device(args.device)
    if args.command == 'train':
        core.train_seed(directory, directory / 'dataset.pt', SEEDS[args.task % 5], device, args.max_epochs)
    else:
        core.evaluate_new(directory.parent, 'all_classes', device, 1000)


if __name__ == '__main__':
    main()
