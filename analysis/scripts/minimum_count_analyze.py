"""Re-select existing calibration grids; thresholds never use test performance."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
WORK=Path(__file__).parent
OUT=ROOT/'reports/minimum_sensitivity_20261101'
PREVIOUS=ROOT/'reports/policy_followup_20261101'
MINIMUMS=(30,50,100)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    grid=pd.read_csv(PREVIOUS/'conservative_grid.csv',float_precision='round_trip')
    grid=grid[grid.criterion=='productive'].copy()
    test=pd.read_csv(PREVIOUS/'candidate_predictions.csv',float_precision='round_trip')
    records=[];decisions=[];reference=[]
    for (e,model),q in grid.groupby(['evaluation','model'],sort=True):
        # Bounds and all candidate counts are unchanged from the previously audited grid.
        for minimum in MINIMUMS:
            eligible=q[(q.n>=minimum)&(q.lower>=.8)]
            chosen=eligible.sort_values(['n','cutoff'],ascending=[False,True]).head(1)
            available=len(chosen)==1
            r=chosen.iloc[0] if available else None
            f=test[(test.evaluation==e)&(test.model==model)]
            selected=f.pred_yield>=r.cutoff if available else np.zeros(len(f),bool)
            n=int(np.sum(selected));hits=int((selected&f.true_yield.ge(50)).sum())
            records.append(dict(evaluation=int(e),model=model,minimum=minimum,available=available,
                cutoff=float(r.cutoff) if available else np.nan,calibration_n=int(r.n) if available else 0,
                calibration_precision=float(r.estimate) if available else np.nan,
                calibration_lower=float(r.lower) if available else np.nan,
                calibration_groups=int(r.selected_groups) if available else 0,
                test_n=n,test_productive=hits,test_precision=hits/n if n else np.nan,
                test_recall=hits/int(f.true_yield.ge(50).sum())))
            for _,g in q.iterrows():
                decisions.append(dict(evaluation=int(e),model=model,minimum=minimum,cutoff=float(g.cutoff),
                    n=int(g.n),lower=float(g.lower),count_pass=bool(g.n>=minimum),
                    lower_pass=bool(g.lower>=.8),eligible=bool(g.n>=minimum and g.lower>=.8)))
        point=q[(q.n>=20)&(q.estimate>=.8)].sort_values(['n','cutoff'],ascending=[False,True]).head(1)
        if len(point):
            p=point.iloc[0];reference.append(dict(evaluation=int(e),model=model,cutoff=p.cutoff,
                calibration_n=int(p.n),calibration_precision=p.estimate,calibration_lower=p.lower))
    result=pd.DataFrame(records)
    result.to_csv(OUT/'minimum_sensitivity.csv',index=False)
    pd.DataFrame(decisions).to_csv(OUT/'grid_eligibility.csv',index=False)
    pd.DataFrame(reference).to_csv(OUT/'point_target_reference.csv',index=False)
    summary=result.groupby('minimum').agg(eligible_cases=('available','sum'),evaluated_cases=('available','size')).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    protocol=dict(scope='Post hoc sensitivity; no independent validation or replacement operating rule.',
        inputs={str(p.relative_to(ROOT)):sha(p) for p in [PREVIOUS/'conservative_grid.csv',PREVIOUS/'candidate_predictions.csv']},
        minimums=list(MINIMUMS),fixed_lower_target=.8,fixed_bootstrap_quantile=.05,
        fixed_yield_grid=list(range(0,101,10)),bootstrap_draws=5000,
        selection='Greatest calibration selected count satisfying minimum and existing lower bound; ties smaller cutoff. No test labels enter selection.',
        test_reporting='All passing distinct test candidates before library budget truncation; undefined precision for empty sets.',
        provenance='The 100-case minimum and lower-bound policy were introduced after prior test inspection. The 30/50 minima are further post hoc sensitivity checks requested during review. No preferred minimum is chosen using test outcomes.')
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (OUT/'AUDIT.json').write_text(json.dumps(dict(source_sha256=sha(__file__),protocol=protocol,
        fitted_predictions_unchanged=True,bootstrap_bounds_reused_without_refitting=True,
        test_outcomes_used_for_threshold_selection=False,eligible_cases=summary.to_dict('records')),indent=2)+'\n')
    assert summary.eligible_cases.tolist()==[4,2,0]
    assert result[result.model=='GNN'].available.eq(False).all()
    assert pd.DataFrame(reference).query("model=='GNN'").calibration_n.tolist()==[95,98,31,73]
    print(summary.to_string(index=False))
    print(result[result.available].round(4).to_string(index=False))


if __name__=='__main__':main()
