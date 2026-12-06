"""Frozen W2 numerical primitives used for E11 fixed-gain repricing."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
import torch

from pde_control.e10.models import as_numpy_step
from pde_control.e10.platforms.evaluation import _checked_step

H = 50


def pin(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def clean(obj):
    if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple,np.ndarray)):return [clean(v) for v in obj]
    if isinstance(obj,(np.bool_,bool)):return bool(obj)
    if isinstance(obj,(np.floating,float)):return float(obj) if np.isfinite(obj) else None
    if isinstance(obj,np.integer):return int(obj)
    return obj

def stage(x,k,plant):
    a=x@k.T
    return np.mean(((x@plant.Q)*x).sum(-1)+((a@plant.R)*a).sum(-1))

def quad(x,m):
    return np.mean(np.sum((x@m)*x,axis=-1))

def trace(initial,k,model,plant):
    x=initial.copy()
    path=[x];cost=0.
    for _ in range(H):
        cost+=stage(x,k,plant)
        x=model(x,x@k.T)
        if not np.isfinite(x).all() or not np.isfinite(cost):
            return None,None,len(path)
        path.append(x)
    return path,cost,None

def matrices(p,k):
    L=p.phi+p.gamma@k
    L0=p.phi+p.gamma@p.k_old
    stage0=p.Q+p.k_old.T@p.R@p.k_old
    end=solve_discrete_lyapunov(L0.T,stage0)
    out=[end];g=p.Q+k.T@p.R@k
    for _ in range(H):
        m=g+L.T@out[-1]@L
        out.append((m+m.T)/2)
    return out[::-1]

def linears(plant,k,xk,x0,pk,p0,model):
    finite=[];taylor=[];res=[]
    truth=plant.true_step
    for t in range(H):
        x,z=xk[t],x0[t];old=plant.k_old
        y=truth(x,x@k.T);y0=truth(z,z@old.T)
        h=model(x,x@old.T)-truth(x,x@old.T)
        h0=x0[t+1]-y0;e=xk[t+1]-y;d=e-h
        P,P0=pk[t+1],p0[t+1]
        w=2*(y@P);w0=2*(y0@P0)
        dot=lambda a,b: np.mean(np.sum(a*b,axis=1))
        at=dot(w,d);bt=dot(w,h-h0);ct=dot(w-w0,h0);qt=quad(e,P)-quad(h0,P0)
        taylor.append([at,bt,ct,qt])
        ad=at+quad(d,P);bh=(dot(w,h)+quad(h,P));b0=(dot(w,h0)+quad(h0,P))
        bz=(dot(w0,h0)+quad(h0,P0));mixed=2*dot(d@P,h)
        finite.append([ad,bh-b0,b0-bz,mixed])
        res.append([float(np.abs(d).max()),float(np.abs(h).max()),float(np.abs(h0).max())])
    return dict(finite=np.asarray(finite),taylor=np.asarray(taylor),query_max=np.max(res,axis=0))

def sum_price(comps,jmk,jm0,jfk,jf0):
    dm=jmk-jm0;df=jfk-jf0;D=dm-df;out={}
    for name,series in comps.items():
        if name=='query_max':
            out['query_max_d_hk_h0']=series
            continue
        vector=series.sum(axis=0)
        signed=dict(zip(('A','Bx','Bw','Q'),vector))
        scale=1+abs(dm)+abs(df)+np.abs(vector).sum()
        out[name]=dict(raw=signed,normalized={k:v/jf0 for k,v in signed.items()},per_time=series,
                       scaled_closure=abs(D-sum(vector))/scale)
    out.update(J_M_K=jmk,J_M_old=jm0,J_F_K=jfk,J_F_old=jf0,delta_M=dm,delta_F=df,D=D,D_over_Jold=D/jf0)
    flags=[d['scaled_closure']<=1e-8 and np.isfinite(d['per_time']).all() for d in out.values() if isinstance(d,dict)]
    out['status']='complete' if all(flags) else 'closure_or_nonfinite_failure'
    return out

def model_functions(plant,net,rd):
    native=as_numpy_step(net,batch_size=64)
    old=plant.k_old;checked,_=_checked_step(plant)
    sealed=rd['sealed_response']
    khat=np.asarray(sealed['estimated_old_gain']) if sealed is not None else None
    G=np.asarray(sealed['G']) if sealed is not None else None
    base=plant.differentiable(device='cpu',dtype=torch.float64)
    def physical(x,u):
        with torch.no_grad():
            return base(torch.from_numpy(np.ascontiguousarray(x)),torch.from_numpy(np.ascontiguousarray(u))).numpy()
    def corrected(x,u):
        a=x@khat.T
        return native(x,a)+(u-a)@G.T
    def response_eval(x,u):
        old_u=x@old.T
        return native(x,old_u)+(checked(x,u)-checked(x,old_u))
    def response_base(x,u):
        old_u=x@old.T
        return native(x,old_u)+(physical(x,u)-physical(x,old_u))
    def state_base(x,u):
        old_u=x@old.T
        return physical(x,old_u)+(native(x,u)-native(x,old_u))
    return dict(native=native,corrected=corrected if G is not None else None,
                exact_response=response_eval,B_response=response_base,B_state=state_base),khat

def gain_matrix(design,old):
    if design.get('gain') is None:
        status=design.get('status')
        if status not in ('scientific_failure','e10x_abstained'):raise ValueError(status)
        return old,True
    k=np.asarray(design['gain'],dtype=float)
    assert k.shape==old.shape and np.isfinite(k).all()
    return k,False

def save(target,result):
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(clean(result),sort_keys=True,allow_nan=False)+'\n')
    os.replace(tmp,target)

