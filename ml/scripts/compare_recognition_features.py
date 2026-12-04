from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]

def representations(X):
    yield 'baseline', X.reshape(len(X), -1)
    for name, pose, masks in [('weighted', .25, .25), ('hands_only', 0., .25)]:
        a = X.copy(); a[:,:,84:96] *= pose; a[:,:,96:] *= masks
        yield name, a.reshape(len(X), -1)
    blocks = []
    for start in (0,42):
        h = X[:,:,start:start+42].reshape(len(X),32,21,2)
        relative = h - h[:,:,0:1]
        scale = np.linalg.norm(relative[:,:,9],axis=-1)
        valid = scale > 1e-5
        shape = np.divide(relative, scale[:,:,None,None], out=np.zeros_like(relative), where=valid[:,:,None,None])
        wrist = h[:,:,0].copy()
        motion = np.diff(wrist,axis=1) * (valid[:,1:] & valid[:,:-1])[:,:,None]
        blocks.extend([shape.reshape(len(X),-1), wrist.reshape(len(X),-1), motion.reshape(len(X),-1)])
    yield 'handshape_motion', np.concatenate(blocks,axis=1)

def evaluate(X,y,groups,names):
    rows=[]
    for name,F in representations(X):
        pred=np.full(len(y),-1)
        for tr,te in LeaveOneGroupOut().split(F,y,groups):
            assert not set(groups[tr]) & set(groups[te])
            d=np.linalg.norm(F[te,None,:]-F[None,tr,:],axis=2)
            pred[te]=y[tr[d.argmin(axis=1)]]
        row={'model':name,'correct':int((pred==y).sum()),'accuracy':100*(pred==y).mean(),'balanced_accuracy':100*balanced_accuracy_score(y,pred)}
        for i,label in enumerate(names): row[str(label)]=100*(pred[y==i]==i).mean()
        rows.append(row)
    return pd.DataFrame(rows)

if __name__=='__main__':
    with np.load(ROOT/'data/training/cuein_dataset.npz',allow_pickle=False) as d:
        X,y,groups,names=[d[k] for k in ('X','y','signer_ids','class_names')]
    assert X.shape[1:]==(32,106) and np.isfinite(X).all()
    report=evaluate(X,y,groups,names)
    out=ROOT/'ml/evaluation/feature_experiments'; out.mkdir(parents=True,exist_ok=True)
    report.to_csv(out/'comparison.csv',index=False)
    print('\nRECOGNITION FEATURE COMPARISON (percent)\n'+report.round(2).to_string(index=False))
    print('\nExploratory evaluation only. Existing model unchanged.')