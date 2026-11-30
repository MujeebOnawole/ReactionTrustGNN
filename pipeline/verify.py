"""Check that this repository reproduces the released splits and GNN predictions.

    python -m pipeline.verify            # builds graphs, then runs CPU inference

Rebuilds the graphs from data/raw, compares each rebuilt split with data/splits,
loads the released weights and compares test-set predictions with results/gnn.
No model is trained.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline.common import ROOT
from pipeline.train_gnn import SPLITS, install, prepare


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=ROOT / 'runs' / 'verify')
    p.add_argument('--tolerance', type=float, default=0.01, help='yield percentage points')
    args = p.parse_args()
    torch.set_num_threads(1)
    prepare(args.out)
    core = install()
    import pipeline.inference as inference
    failures = 0
    for evaluation, seed in enumerate(SPLITS, 1):
        directory = args.out / f'split_{seed}'
        built = pd.read_csv(directory / 'data/partition_manifest.csv')
        released = pd.read_csv(ROOT / f'data/splits/evaluation_{evaluation}.csv')
        same_split = all(built[c].equals(released[c]) for c in ('row_id', 'group_id', 'partition'))
        data = torch.load(directory / 'all_classes/dataset.pt', map_location='cpu', weights_only=False)
        models = []
        for path in sorted((ROOT / f'models/gnn/evaluation_{evaluation}').glob('seed*.pt')):
            saved = torch.load(path, map_location='cpu', weights_only=False)
            model = core.construct(saved['configuration'], torch.device('cpu'))
            model.load_state_dict(saved['model_state_dict'])
            models.append(model)
        assert len(models) == 5
        frame, _ = inference.predict_members(models, data['splits']['test'],
                                             data['manifest']['preprocessing']['yield_stats'], torch.device('cpu'))
        reference = pd.read_csv(ROOT / f'results/gnn/evaluation_{evaluation}/test_predictions.csv')
        same_rows = frame.row_id.tolist() == reference.row_id.tolist()
        difference = float(np.abs(frame.pred_yield - reference.pred_yield).max()) if same_rows else float('inf')
        mae = float(np.abs(frame.pred_yield - frame.true_yield).mean())
        ok = same_split and same_rows and difference <= args.tolerance
        failures += not ok
        print(f'Evaluation {evaluation}: split identical={same_split}  test rows identical={same_rows}  '
              f'max prediction difference={difference:.6f}  MAE={mae:.2f}  {"PASS" if ok else "FAIL"}', flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
