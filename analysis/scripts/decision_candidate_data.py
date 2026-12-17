"""Audited candidate libraries from recorded inputs and returned member arrays."""
from pathlib import Path
from zipfile import ZipFile
from functools import lru_cache
import io,json,hashlib
from contextlib import contextmanager
import numpy as np
import pandas as pd
from rdkit import Chem
from manuscript.revision_20261031.analyze_explanations import load,SLOTS
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/decision_revision_20261031'
CLASSES=['buchwald','ullmann','hetero_hydrogenation','homo_hydrogenation']

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()
def val(x):
    if pd.isna(x):return '<missing>'
    return str(x).strip()
@lru_cache(None)
def canon(x):
    if x=='<missing>':return x
    with Chem.rdBase.BlockLogs():
        m=Chem.MolFromSmiles(x,sanitize=False)
        if m is None:return x
        try:
            Chem.SanitizeMol(m,sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL^Chem.SanitizeFlags.SANITIZE_PROPERTIES)
            Chem.AssignStereochemistry(m,cleanIt=True,force=True)
            return Chem.MolToSmiles(m,isomericSmiles=True)
        except Exception:return x

class FlatMaterials:
    """Read provided unpacked artefacts when the original collector ZIPs are absent."""
    def namelist(self):return ['local/']
    def read(self,name):
        assert name.startswith('local/')
        return (ROOT/name[len('local/'):]).read_bytes()

@contextmanager
def materials(name):
    path=ROOT/'output'/name
    if path.exists():
        with ZipFile(path) as archive:yield archive
    else:yield FlatMaterials()

def input_hashes():
    paths=[ROOT/'output/reactiontrust_results_31164733.zip',ROOT/'output/reactiontrust_robustness_recovered_31182829.zip']
    if all(p.exists() for p in paths):return {p.name:digest(p) for p in paths}
    return {'unpacked_material_manifest':digest(ROOT/'MATERIALS_MANIFEST.json')}

def raw_catalog():
    result={}
    for cl in CLASSES:
        d=pd.read_csv(ROOT/'data/raw'/f'{cl}.csv')
        for i,r in d.iterrows():
            # Scientific task identity contains no outcome. Experimental IDs do not enter ranking.
            substrate=[canon(val(r.get(k))) for k in ['Reactant_1_SMILES','reactant_2_SMILES','reactant_3_SMILES']]
            product=canon(val(r.get('PRODUCT_STRUCTURE')))
            transform=key([cl,substrate,product]);library=key([transform,val(r.get('SCREEN_ID'))])
            identities={}
            for prefix in ['Catalyst_1','Catalyst_2','Reagent_1','Reagent_2']:
                cols=[k for k in d.columns if k.lower().startswith(prefix.lower()+'_') and not k.endswith('_eq')]
                identities[prefix]=key({k:canon(val(r[k])) if 'smiles' in k.lower() else val(r[k]) for k in cols})
            condition_columns=[k for k in d.columns if k.endswith('_eq')]+['Solvent_1_Name','Reaction_T','Reaction_Time_hrs','Product_UV_Analysis_Wavelength_nm']
            conditions={k:val(r.get(k)) for k in condition_columns}
            # Retain all recorded component identities and equivalents when deduplicating.
            identity_columns=[k for k in d.columns if any(k.lower().startswith(p.lower()+'_') for p in ['Catalyst_1','Catalyst_2','Reagent_1','Reagent_2','Reactant_1','Reactant_2','Reactant_3'])]
            setup=key([library,{k:val(r.get(k)) for k in identity_columns},conditions])
            catalyst=key([cl,identities['Catalyst_1'],identities['Catalyst_2']])
            result[f'{cl}:{i}']=dict(library=library,transformation=transform,product_key=key([cl,product]),setup=setup,catalyst_key=catalyst,identities=identities,conditions=conditions,main_conditions_complete=all(val(r.get(k))!='<missing>' for k in ['Solvent_1_Name','Reaction_T','Reaction_Time_hrs']),raw_y=float(r['Product_Yield_PCT_Area_UV']) if pd.notna(r['Product_Yield_PCT_Area_UV']) else None)
    return result


def candidate_frame(frame,arrays,raw,smiles=None):
    rows=[];pred=[];contrib=[];masks=[];slot_smiles=[]
    groups={}
    for i,r in frame.iterrows():
        meta=raw[r.row_id];assert np.isclose(r.true_yield,meta['raw_y'])
        groups.setdefault((meta['setup'],r.group_id),[]).append(i)
    for (setup,group),indices in sorted(groups.items()):
        i=indices[0];r=frame.iloc[i];meta=raw[r.row_id]
        assert all(np.array_equal(arrays['slot_mask'][i],arrays['slot_mask'][j]) for j in indices)
        member=arrays['predictions_pp'][:,indices].astype(float).mean(1)
        c=arrays['contributions_pp'][:,indices,:].astype(float).mean(1)
        rows.append(dict(candidate_id=key([setup,group]),row_id=r.row_id,row_ids=';'.join(frame.iloc[indices].row_id),reaction_class=r.reaction_class,group_id=group,library=meta['library'],transformation=meta['transformation'],product_key=meta['product_key'],catalyst_key=meta['catalyst_key'],true_yield=float(frame.iloc[indices].true_yield.mean()),pred_yield=member.mean(),ensemble_std=member.std(ddof=0),n_recorded_replicates=len(indices),main_conditions_complete=meta['main_conditions_complete']))
        pred.append(member);contrib.append(c);masks.append(arrays['slot_mask'][i])
        if smiles is not None:slot_smiles.append([canon(val(smiles.iloc[i][slot])) for slot in SLOTS])
    return pd.DataFrame(rows),dict(predictions_pp=np.stack(pred,axis=1),contributions_pp=np.stack(contrib,axis=1),slot_mask=np.stack(masks),slot_smiles=np.array(slot_smiles) if smiles is not None else None)


def datasets():
    raw=raw_catalog()
    with materials('reactiontrust_results_31164733.zip') as z1,materials('reactiontrust_robustness_recovered_31182829.zip') as z2:
        for e,seed in enumerate(range(71342,71346),1):
            z=z1 if e==1 else z2;root='output/revision_v1/all_classes/' if e==1 else f'output/revision_robustness_recovered_v1/split_{seed}/all_classes/'
            top=z.namelist()[0].split('/')[0]+'/'
            catalog=json.loads(z.read(top+('output/revision_v1/data/catalog_manifest.json' if e==1 else f'output/revision_robustness_recovered_v1/split_{seed}/data/catalog_manifest.json')))
            for filename,h in catalog['files'].items():assert digest(ROOT/filename)==h,filename
            data={}
            for role in ['train','calibration','test']:
                df,a,m,manifest=load(z,root,role)
                sm=pd.read_csv(io.BytesIO(z.read(top+root+role+'_component_smiles.csv')),keep_default_na=False)
                assert df.idx.tolist()==sm.idx.tolist() and df.reaction_class.tolist()==sm.reaction_class.tolist()
                c,b=candidate_frame(df,a,raw,sm)
                from revision.metrics import pairwise_sign_agreement
                c['pairwise_agreement']=pairwise_sign_agreement(b['contributions_pp'],b['slot_mask'])
                c['productive_vote']=(b['predictions_pp']>=50).mean(0)
                data[role]=(c,b,df,a)
            yield e,raw,data,z1
