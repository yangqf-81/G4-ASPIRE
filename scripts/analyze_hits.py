from pathlib import Path
import pandas as pd
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator

root=Path(__file__).resolve().parents[1]
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)

def fingerprint(s):
    return gen.GetFingerprint(Chem.MolFromSmiles(s))

def analyze_hits():
    refs=pd.read_csv(root/'analysis/g4ldb_reference.csv')
    fps=list(refs.smiles.map(fingerprint))
    hits=[]
    for t in ['kras','rna']:
        d=pd.read_csv(root/f'screening/{t}_hts_results.csv',float_precision='round_trip')
        if t=='kras':
            first=d.primary_response>.25
            for col in ['paired_g4_response','counter_response','selectivity_ratio','counter_screen_hit']:
                if not d[col].notna().equals(first):
                    raise ValueError(f'Unexpected counter-screen coverage for {col}')
            ratio = d.paired_g4_response / d.counter_response.abs()
            if not ((ratio[first] - d.selectivity_ratio[first]).abs() < 1e-9).all():
                raise ValueError('Paired responses disagree with the reported selectivity ratio')
            final = first & (ratio > 2.5)
            assert first.equals(d.primary_hit)
            assert (final==d.counter_screen_hit.eq(True)).all()
            print(t,d.assign(primary=first,retained=final).groupby('screening_group')[['primary','retained']].sum())
        else:
            if d.hit.dtype != bool or d.summary_R.isna().any():
                raise ValueError('Expected Boolean hit labels and complete summary responses.')
            final=d.hit
            print(t,d.groupby('screening_group')['hit'].sum())
        for row in d[final].itertuples():
            sims=DataStructs.BulkTanimotoSimilarity(fingerprint(row.smiles),fps)
            top=max(sims)
            hits.append([t,row.compound_id,top,1-top,refs.id.iloc[sims.index(top)]])
    return pd.DataFrame(hits,columns=['task','compound_id','max_similarity','novelty','nearest_id'])

if __name__=='__main__':
    print(analyze_hits().to_string(index=False))

