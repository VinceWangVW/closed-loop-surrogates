"""Independently price released P1 feedbacks. No surrogate, predicted floor, target label or database required."""
import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
for var in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np

VALUES={
    'phi':'9bc4b1fcc6f48c6e8ab67a59818bcfd22a4bb2fe3741300125f1f89d012e18fb',
    'gamma':'c2d8cb873853e43ca75320be114be849d878af8f866951ec67899027a6a4272b',
    'Q':'4578535680e140e93d87b5c134b877d081fd13db156bd1a22d8bb724b33f1e63',
    'R':'629de27e693026a56a7f2a889a0dba3e35066e81762cf4ad388ec5cf7e3d04a6',
    'k_old':'c1199b80b5129883ccc120d918207bf82c5eb0f774a0ff363b939ce8447f8e42',
    'evaluation_initial':'2d1fc25b5e1c6eabc1d17f94ee12614d23e7cbd2a2b42f28985f919f3d589950'
}
def check(v,message):
    if not v:raise ValueError(message)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,obj):
    # Exclusive creation preserves completed independently issued data.
    with p.open('x') as f:json.dump(obj,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
def dt(s):
    t=datetime.fromisoformat(s);check(t.tzinfo is not None,'time zone missing');return t
def signature(arr,numerical=False):
    arr=np.array(arr,dtype='<f8',order='C',copy=True)
    if numerical:arr[arr==0]=0.
    return hashlib.sha256(str((arr.shape,arr.dtype.str)).encode()+arr.tobytes()).hexdigest()
def load_assets(path):
    if path.is_dir():
        raw={k:np.load(path/(k+'.npy'),allow_pickle=False) for k in VALUES}
    elif path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as doc:raw={k:doc[k] for k in VALUES}
    elif path.suffix.lower()=='.json':raw=read(path)
    else:raise ValueError('Physics must be a named NPZ, JSON object, or folder of named NPY arrays.')
    assets={}
    for k,h in VALUES.items():
        arr=np.array(raw[k],dtype='<f8',order='C',copy=True)
        check(np.isfinite(arr).all() and signature(arr,True)==h,'physical quantity differs: '+k)
        arr[arr==0]=0.;assets[k]=arr
    return assets
def load_gains(path):
    if path.suffix.lower()=='.csv':
        with path.open(newline='') as f:
            rows=list(csv.DictReader(f))
        for r in rows:
            r['gain']=json.loads(r['gain']) if r.get('gain') else None
            flag=r.get('deployed_old_fallback','').lower()
            check(flag in ('0','1','true','false',''),'ambiguous fallback')
            r['deployed_old_fallback']=flag in ('1','true')
        return rows
    raw=read(path)
    return raw['records'] if isinstance(raw,dict) else raw
def old_tail(a):
    old=a['k_old'];f=a['phi']+a['gamma']@old
    p=a['Q']+old.T@a['R']@old
    for _ in range(28):
        p=p+f.T@p@f;f=f@f
        if np.max(abs(f))<1e-15:return (p+p.T)*.5
    raise ValueError('fixed old tail did not converge')
def price(row,a,tail):
    u,m=row['unit'],row['method'];k=row.get('gain');flag=row.get('deployed_old_fallback',False)
    check(type(flag) is bool,'protected fallback ambiguous')
    if k is None and not flag:return None
    k=a['k_old'] if k is None else np.asarray(k,dtype=np.float64)
    check(k.shape==(3,64) and np.isfinite(k).all(),'invalid actual protected gain')
    check(not flag or np.array_equal(k,a['k_old']),'gain differs from indicated deployed old fallback')
    x0=a['evaluation_initial'];x=x0.copy();n=len(x);total=np.zeros(n)
    bad=np.zeros(n,dtype=int);cross=np.zeros(n,dtype=int)
    lim=10*np.linalg.norm(x0,axis=1);A=a['phi'].diagonal();B=a['gamma'];Q=a['Q'];R=a['R']
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        for t in range(50):
            act=x@k.T;stage=np.sum((x@Q)*x,axis=1)+np.sum((act@R)*act,axis=1)
            y=x*A+act@B.T;finite=np.isfinite(y).all(1)&np.isfinite(act).all(1)&np.isfinite(stage)
            cross[(cross==0)&finite&(np.linalg.norm(y,axis=1)>lim)]=t+1
            bad[(bad==0)&~finite]=t+1
            total+=stage;x=y
        costs=total+np.sum((x@tail)*x,axis=1)
        alive=np.flatnonzero((bad==0)&(cross==0))
        for t in range(50,400):
            if not len(alive):break
            z=x[alive];act=z@k.T;new=z*A+act@B.T
            stage=np.sum((z@Q)*z,axis=1)+np.sum((act@R)*act,axis=1)
            good=np.isfinite(new).all(1)&np.isfinite(act).all(1)&np.isfinite(stage)
            exceeded=good&(np.linalg.norm(new,axis=1)>lim[alive])
            cross[alive[exceeded]]=t+1;bad[alive[~good]]=t+1
            x[alive]=new;alive=alive[good&~exceeded]
    finite=np.isfinite(costs);mean=float(costs.mean()) if finite.all() else None
    if mean is not None and not np.isfinite(mean):mean=None
    return dict(unit=u,method=m,bank=signature(x0),gain_sha256=signature(k),fallback=flag,
                per_initial_J=[float(v) if ok else None for v,ok in zip(costs,finite)],
                per_initial_first_bad=bad.tolist(),per_initial_first_cross=cross.tolist(),
                J=mean,guard=bool(bad.any() or cross.any() or not finite.all() or mean is None))
def work(assets_file,gains_file,output,forecast,forecast_sha,authorization,authorization_sha):
    check(sha(forecast)==forecast_sha and sha(authorization)==authorization_sha,'externally supplied release digest differs')
    f=read(forecast);r=read(authorization)
    check(r.get('forecast_sha256')==forecast_sha,'release must refer to the actual forecast')
    ts=r.get('issued_utc',r.get('opened_utc'));f_ts=f.get('issued_utc',f.get('utc'))
    check(dt(f_ts)<dt(ts)<=datetime.now(timezone.utc),'release must follow issuance and already be effective')
    a=load_assets(assets_file);p=old_tail(a);rows=load_gains(gains_file)
    output.mkdir(parents=True,exist_ok=True)
    check(not any(output.iterdir()),'choose an empty delivery folder')
    records=output/'records';records.mkdir()
    proofs={};seen=set();absent=[]
    for row in rows:
        u,m=row['unit'],row['method'];check(isinstance(u,str) and u and m in ('LR','DPC'),'unknown policy')
        filename=u.replace('/','__')+'__'+m+'.json'
        check(Path(filename).name==filename and filename not in seen,'duplicate/ambiguous policy file')
        seen.add(filename);v=price(row,a,p)
        if v is None:absent.append([u,m]);continue
        dest=records/filename;save(dest,v);proofs[filename]=sha(dest)
    save(output/'independent_run.json',dict(utc=datetime.now(timezone.utc).isoformat(),policies=len(proofs),planned_rows_present=len(rows),unavailable_deployed_gains=absent,
         method_file_sha256=sha(Path(__file__)),gains_artifact_sha256=sha(gains_file),forecast_sha256=forecast_sha,truth_authorization_sha256=authorization_sha,
         physical_values=VALUES,prices_and_guards=proofs))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ['physics','gains','output','forecast','truth_authorization']:parser.add_argument(n,type=Path)
    parser.add_argument('forecast_sha256');parser.add_argument('truth_authorization_sha256')
    a=parser.parse_args();work(a.physics,a.gains,a.output,a.forecast,a.forecast_sha256,a.truth_authorization,a.truth_authorization_sha256)
