"""Fixed 2048-bit featurization, with optional recorded metadata; no labels/IDs."""
import numpy as np
import pandas as pd

from pipeline.tabular import fingerprint, support_and_percent, EQ_COLUMNS, NAME_COLUMNS, FEATURE_GROUPS
from pipeline.catboost_common import FP_SIZE


def feature_frame(records, raw, variant):
    from config import COMPONENT_SLOTS, COL_PRODUCT
    values, groups, categorical = {}, {}, []
    for j, slot in enumerate(COMPONENT_SLOTS+['product']):
        array = np.zeros((len(records),FP_SIZE),dtype=np.uint8)
        presence = np.zeros(len(records),dtype=np.float32)
        for i,record in enumerate(records):
            cl, row = record['row_id'].rsplit(':',1)
            present = j==6 or float(record['slot_mask'][j])>.5
            presence[i] = float(present)
            if present:
                smiles = raw[cl].iloc[int(row)][COL_PRODUCT] if j==6 else record['slot_smiles'][slot]
                array[i] = fingerprint(smiles,size=FP_SIZE)
        for bit in range(FP_SIZE):
            name=f'{slot}_fp_{bit}'
            values[name],groups[name]=array[:,bit],j
        name=slot+'_present'
        values[name],groups[name]=presence,j
    scalars=np.stack([np.asarray(r['scalars']) for r in records])
    for j in range(scalars.shape[1]):
        name=f'condition_{j}'
        values[name],groups[name]=scalars[:,j],7
    if variant=='recorded_metadata':
        rows=[raw[r['row_id'].rsplit(':',1)[0]].iloc[int(r['row_id'].rsplit(':',1)[1])] for r in records]
        for col,group in EQ_COLUMNS.items():
            values[col]=[pd.to_numeric(r.get(col),errors='coerce') for r in rows]
            groups[col]=group
        for col,group in NAME_COLUMNS.items():
            values[col]=[str(r[col]).strip() if isinstance(r.get(col),str) and r[col].strip() else '__missing__' for r in rows]
            categorical.append(col);groups[col]=group
        tokens=[support_and_percent(r.get('Catalyst_1_Short_Hand')) for r in rows]
        values['explicit_support']=[x[0] for x in tokens]
        values['stated_catalyst_percent']=[x[1] for x in tokens]
        groups['explicit_support']=groups['stated_catalyst_percent']=0
        categorical.append('explicit_support')
    elif variant!='molecular_inputs':
        raise ValueError(variant)
    frame=pd.DataFrame(values)
    assert frame.columns.tolist()==list(groups)
    assert not any(x in frame.columns for x in ['row_id','reaction_class','SCREEN_ID','Product_Yield_PCT_Area_UV','Product_UV_Analysis_Wavelength_nm'])
    return frame,categorical,groups
