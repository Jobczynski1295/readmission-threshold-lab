import sys, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, accuracy_score
from sklearn.dummy import DummyClassifier
import joblib
root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(sys.argv[1]) as z:
    d=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('diabetic_data.csv'))))
f=['time_in_hospital','num_lab_procedures','num_procedures','num_medications','number_outpatient','number_emergency','number_inpatient','number_diagnoses']
x=d[f]; y=(d.readmitted=='<30').astype(int); g=d.patient_nbr
tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=2026).split(x,y,g))
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=2027).split(x.iloc[rest],y.iloc[rest],g.iloc[rest])); va,te=rest[a],rest[b]
assert not(set(g.iloc[tr])&set(g.iloc[te]) or set(g.iloc[tr])&set(g.iloc[va]) or set(g.iloc[va])&set(g.iloc[te]))
# Fixed architecture and epochs; validation is reported, never used to tune on test.
m=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(16,8),activation='relu',solver='adam',max_iter=80,random_state=2026))
m.fit(x.iloc[tr],y.iloc[tr]); base=DummyClassifier(strategy='most_frequent').fit(x.iloc[tr],y.iloc[tr]); p=m.predict_proba(x.iloc[te])[:,1]; yt=y.iloc[te].to_numpy(); pv=m.predict_proba(x.iloc[va])[:,1]
def metrics(prob):
    pred=prob>=.5; tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel(); return dict(accuracy=float(accuracy_score(yt,pred)),auc=float(roc_auc_score(yt,prob)),ap=float(average_precision_score(yt,prob)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
# Select a false negative near the median positive score, not an extreme cherry-picked case.
ix=np.where((yt==1)&(p<.5))[0]; i=ix[np.argmin(abs(p[ix]-np.median(p[ix])))];
# Publish only binned aggregate counts, exactly sufficient for integer-percent thresholds.
bins=np.minimum(100,np.floor(p*100).astype(int)); counts=[[int(((bins==k)&(yt==v)).sum()) for v in [0,1]] for k in range(101)]
r=dict(total=len(d),patients=int(g.nunique()),positive=int(y.sum()),features=f,splits={k:dict(encounters=len(j),patients=int(g.iloc[j].nunique()),positive=int(y.iloc[j].sum())) for k,j in [('train',tr),('validation',va),('test',te)]},model=metrics(p),baseline=metrics(base.predict_proba(x.iloc[te])[:,1]),validation_auc=float(roc_auc_score(y.iloc[va],pv)),iterations=int(m[-1].n_iter_),counts=counts,mistake=dict(score=float(p[i]),inputs={k:int(x.iloc[te[i]][k]) for k in f},actual=1))
(root/'docs/results.js').write_text('window.RESULTS = '+json.dumps(r)+';\n'); (root/'model/metrics.json').write_text(json.dumps({k:v for k,v in r.items() if k!='counts'},indent=2)); joblib.dump(m,root/'model/network.joblib'); print(json.dumps({k:v for k,v in r.items() if k!='counts'},indent=2))
