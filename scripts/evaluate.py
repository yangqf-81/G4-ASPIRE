"""Score SMILES or a CSV file, or evaluate a trained ensemble."""
import argparse
from sklearn.metrics import (roc_auc_score,average_precision_score,accuracy_score,
    precision_score,recall_score,f1_score,matthews_corrcoef,balanced_accuracy_score)
from core import *

EVALUATION = {
    "kras_g4": [
        "kras_g4",
        "test"
    ],
    "kras_g4_gnn": [
        "kras_g4",
        "valid"
    ],
    "kras_g4_n2v": [
        "kras_g4",
        "valid"
    ],
    "kras_g4_pretrained": [
        "kras_g4",
        "test"
    ],
    "kras_g4_scratch": [
        "kras_g4",
        "test"
    ],
    "pan_g4_gnn": [
        "pan_g4",
        "test"
    ],
    "pan_g4_joint": [
        "pan_g4",
        "test"
    ],
    "pan_g4_n2v": [
        "pan_g4",
        "test"
    ],
    "rna_g4": [
        "rna_g4",
        "test"
    ],
    "rna_g4_gnn": [
        "rna_g4",
        "test"
    ],
    "rna_g4_pretrained": [
        "rna_g4",
        "test"
    ]
}

def metrics(y, out):
    results=dict(AUROC=roc_auc_score(y,out.score), AP=average_precision_score(y,out.score))
    if 'prediction' in out:
        for name,metric in [('F1',f1_score),('accuracy',accuracy_score),('precision',precision_score),
                            ('recall',recall_score),('MCC',matthews_corrcoef),('balanced_accuracy',balanced_accuracy_score)]:
            results[name]=metric(y,out.prediction)
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=models)
    inp=parser.add_mutually_exclusive_group()
    inp.add_argument('--csv',type=Path)
    inp.add_argument('--smiles')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    name=args.model
    if args.csv:
        chunks=pd.read_csv(args.csv,chunksize=256)
    elif args.smiles:
        chunks=[pd.DataFrame({'smiles':[args.smiles]})]
    else:
        task, split = EVALUATION[name]
        chunks=[pd.read_csv(root/'datasets'/(task+'.csv')).query('split==@split')]
    for i,d in enumerate(chunks):
        out=predict(d.smiles,name,args.device)
        result=d.reset_index(drop=True).join(out)
        if args.output:
            result.to_csv(args.output,index=False,mode='a' if i else 'x',header=i==0)
        elif args.csv or args.smiles:
            print(result.to_csv(index=False,header=i==0),end='')
        if 'label' in d and not args.csv:
            print(metrics(d.label,out))

