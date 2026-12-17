"""Top-k success and catalyst-family patterns (exploratory, 2026-11-15).
Inputs are existing result files only. No model is trained or refitted.
Run from reaction_trust_gnn/ :  python reports/topk_catalyst_20261115/analysis.py
"""
import re, json, numpy as np, pandas as pd
from scipy.stats import hypergeom
M="manuscript/LOT/machine_readable_revision/"; OUT="reports/topk_catalyst_20261115/"
SEED=20261115; NB=5000; rng=np.random.default_rng(SEED)   # one shared stream
MODELS=['GNN','CatBoost molecular','CatBoost metadata']

# ---------- A. top-k success: P(at least one productive candidate among k chosen) ----------
lo=pd.read_csv(M+"cb2_library_outcomes.csv")
y=lo[(lo.policy=='yield')&(lo.budget.isin([1,3,5]))&(lo.n_productive>=1)].copy()
y['succ']=(y.productive_hits>=1).astype(float)
n,K,N=y.n_candidates.values,y.budget.values,y.n_productive.values
y['rand']=1-hypergeom.pmf(0,n,N,K)            # exact P(>=1 productive) for random choice
rows=[]
for (ev,k,m),d in y.groupby(['evaluation','budget','model']):
    tr=d.transformation.values; ut=np.unique(tr); idx={t:np.where(tr==t)[0] for t in ut}
    diff=(d.succ-d.rand).values; sv=d.succ.values; rv=d.rand.values
    bs=[]; 
    for _ in range(NB):
        pick=rng.choice(len(ut),len(ut)); ii=np.concatenate([idx[ut[j]] for j in pick])
        bs.append(diff[ii].mean())
    lo_,hi_=np.percentile(bs,[2.5,97.5])
    rows.append(dict(evaluation=ev,budget=k,model=m,libraries_with_productive=len(d),
        success_pct=100*sv.mean(),random_pct=100*rv.mean(),gain_pp=100*diff.mean(),ci_low=100*lo_,ci_high=100*hi_,
        transformations=len(ut)))
A=pd.DataFrame(rows); A.to_csv(OUT+"topk_success.csv",index=False)
# libraries without any productive candidate (cannot succeed), for context
ctx=lo[(lo.policy=='yield')&(lo.model=='GNN')&(lo.budget.isin([1,3,5]))].groupby(['evaluation','budget']).agg(
    eligible=('library','size'),with_productive=('n_productive',lambda s:(s>=1).sum())).reset_index()
ctx.to_csv(OUT+"topk_library_context.csv",index=False)

# ---------- B. per reaction class (library outcomes, budget five) ----------
c=lo[(lo.model=='GNN')&(lo.budget==5)&(lo.policy.isin(['yield','random']))]
B=c.pivot_table(index=['evaluation','reaction_class'],columns='policy',values='productive_hits',aggfunc='mean')
B['libraries']=c[c.policy=='yield'].groupby(['evaluation','reaction_class']).size()
B['productive_per_library']=c[c.policy=='yield'].groupby(['evaluation','reaction_class']).n_productive.mean()
B=B.rename(columns={'yield':'gnn_hits','random':'random_hits'}).reset_index(); B['gain']=B.gnn_hits-B.random_hits
B.to_csv(OUT+"class_budget5.csv",index=False)

# ---------- C. catalyst families ----------
p=pd.read_csv(M+"policy_candidate_predictions.csv"); p=p[p.model=='GNN'].copy()
raw={k:pd.read_csv(f"data/raw/{k}.csv",low_memory=False) for k in ['buchwald','ullmann','hetero_hydrogenation','homo_hydrogenation']}
def first(r): c_,i=r.split(';')[0].split(':'); return c_,int(i)
rc,ri=zip(*p.row_ids.map(first)); assert all(a==b for a,b in zip(rc,p.reaction_class))
p['cat']=[raw[a].iloc[b]['catalyst'] for a,b in zip(rc,ri)]
METALS=['Pd','Pt','Rh','Ru','Ir','Ni','Cu','Zn','Mn','Fe','Co']
def family(s):
    if not isinstance(s,str) or not s.strip(): return 'Unresolved'
    if re.search(r'RUCY',s): return 'Ru'
    if re.search(r'^\dG |alladacycle',s): return 'Pd'     # Buchwald palladacycle precatalysts (2G, 3G, 4G) and named palladacycles
    for m in METALS:
        if re.search(m,s): return m
    return 'Unresolved'
p['family']=p.cat.map(family)
p[['reaction_class','cat','family']].drop_duplicates().sort_values(['reaction_class','family']).to_csv(OUT+"catalyst_family_mapping.csv",index=False)
p['prod']=(p.true_yield>=50).astype(float); p['err']=(p.pred_yield-p.true_yield).abs()
def selected_share(d,k=5):
    """expected selection indicator per candidate; boundary ties share places equally"""
    d=d.sort_values('pred_yield',ascending=False,kind='mergesort'); sc=d.pred_yield.values; sel=np.zeros(len(d))
    thr=sc[k-1]; sel[sc>thr]=1; tie=sc==thr; sel[tie]=(k-(sc>thr).sum())/tie.sum(); d=d.copy(); d['sel']=sel; return d
parts=[selected_share(d) for _,d in p.groupby(['evaluation','library']) if len(d)>=5]
s5=pd.concat(parts)
s5['sel_prod']=s5.sel*s5['prod']
rows=[]
for (ev,cl,fa),d in p.groupby(['evaluation','reaction_class','family']):
    e=s5[(s5.evaluation==ev)&(s5.reaction_class==cl)&(s5.family==fa)]
    rem=d[d.pred_yield<=5]
    rows.append(dict(evaluation=ev,reaction_class=cl,family=fa,candidates=len(d),productive_pct=100*d['prod'].mean(),
       mae=d.err.mean(),eligible_candidates=len(e),selected_expected=e.sel.sum(),
       selected_precision_pct=100*e.sel_prod.sum()/e.sel.sum() if e.sel.sum()>0 else np.nan,
       productive_in_eligible=e['prod'].sum(),productive_recovered=e.sel_prod.sum(),
       removed_pct=100*len(rem)/len(d),productive_lost=rem['prod'].sum(),productive_total=d['prod'].sum()))
C=pd.DataFrame(rows); C.to_csv(OUT+"catalyst_family_by_evaluation.csv",index=False)
# summary across the four overlapping tests (descriptive means, with range of the per-test values)
g=C.groupby(['reaction_class','family'])
S=g.agg(tests=('evaluation','nunique'),candidates=('candidates','mean'),productive_pct=('productive_pct','mean'),
   mae=('mae','mean'),mae_min=('mae','min'),mae_max=('mae','max'),eligible=('eligible_candidates','mean'),
   sel=('selected_expected','mean'),prod_elig=('productive_in_eligible','mean'),prod_rec=('productive_recovered','mean'),
   removed_pct=('removed_pct','mean'),lost=('productive_lost','mean'),prod_total=('productive_total','mean')).reset_index()
S['recovery_pct']=100*S.prod_rec/S.prod_elig; S['selected_precision_pct']=100*S.prod_rec/S.sel
S=S[S.candidates>=20].sort_values(['reaction_class','candidates'],ascending=[True,False]); S.to_csv(OUT+"catalyst_family_summary.csv",index=False)
json.dump(dict(seed=SEED,bootstrap=NB,productive='recorded yield >=50',metals=METALS,
  note='top-k from published library outcomes; family selection shares use fractional boundary ties and match published library means within 0.01'),open(OUT+"PROTOCOL.json",'w'),indent=1)
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(A.round(1).to_string()); print(ctx.to_string()); print(B.round(2).to_string()); print(S.round(1).to_string())
