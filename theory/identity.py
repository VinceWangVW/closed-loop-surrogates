"""Independent verification of the paired telescope and its sharp local modulus."""
import os
for variable in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
EPS = np.finfo(float).eps
def quad(x, q):
    return np.einsum("bi,bi->b", x @ q, x)

def rows_dot(x,y):
    return np.einsum("bi,bi->b", x, y)

def value_matrices(a,b,q,r,gain,horizon):
    transition = a + b @ gain
    stage = q + gain.T @ r @ gain
    reverse = [5*q]
    for _ in range(horizon):
        reverse.append(stage + transition.T @ reverse[-1] @ transition)
    return list(reversed(reverse))

def price(a,b,q,r,gain,x0,horizon,model_error=None):
    x = x0.copy()
    result = np.zeros(len(x))
    for _ in range(horizon):
        u = x @ gain.T
        result += quad(x,q) + quad(u,r)
        nxt = x @ a.T + u @ b.T
        if model_error is not None:
            nxt += model_error(x,u)
        x = nxt
    return result + quad(x,5*q)

def verify_one(a,b,q,r,k0,k,x0,horizon,hfun,err):
    matrices = [value_matrices(a,b,q,r,g,horizon) for g in (k,k0)]
    def defect(x,u):
        return hfun(x) + (u - x @ k0.T) @ err.T
    costs = [price(a,b,q,r,g,x0,horizon,e) for e in (defect,None) for g in (k,k0)]
    paired_direct = (costs[0] - costs[1]) - (costs[2] - costs[3])
    xs = [x0.copy(), x0.copy()]
    reference = [np.zeros(len(x0)), np.zeros(len(x0))]
    terms = np.zeros((3,len(x0)))
    for time in range(horizon):
        defects,anchors,weights,quadratics = [],[],[],[]
        for index,gain in enumerate((k,k0)):
            x=xs[index]
            truth=x@a.T + (x@gain.T)@b.T
            anchor=hfun(x); e=defect(x,x@gain.T); p=matrices[index][time+1]
            w=2*(truth@p); y=quad(e,p)
            reference[index] += rows_dot(w,e) + y
            defects.append(e); anchors.append(anchor); weights.append(w); quadratics.append(y)
            xs[index]=truth+e
        terms[0] += rows_dot(weights[0], defects[0]-anchors[0])
        terms[1] += rows_dot(weights[0],anchors[0]-anchors[1]) + rows_dot(weights[0]-weights[1],anchors[1])
        terms[2] += quadratics[0]-quadratics[1]
    err_pair = abs(paired_direct-terms.sum(axis=0))
    denom = np.maximum(1.,np.sum(np.abs(costs),axis=0)+np.sum(np.abs(terms),axis=0))
    err_policy=np.array([abs(costs[j]-costs[j+2]-reference[j])/
        np.maximum(1.,abs(costs[j])+abs(costs[j+2])+abs(reference[j])) for j in range(2)])
    return err_pair,denom,err_policy,paired_direct,terms

def full_linear(f):
    a,b,q,r,k0,bank = (f[name] for name in ("phi","gamma","Q","R","k_old","evaluation_initial"))
    rng=np.random.default_rng(24681357)
    records=[]
    for i in range(1024):
        horizon=50 if i%64==0 else int(rng.integers(2,14))
        k=k0+rng.normal(size=k0.shape)*rng.uniform(.2,3.0)
        err=rng.normal(size=b.shape)*rng.uniform(.02,.4)*np.linalg.norm(b)/np.sqrt(b.size)
        # Smooth rank-four graph error, with a random offset and length scale.
        directions=rng.normal(size=(64,4))
        mixing=rng.normal(size=(4,64))*.0007
        offset=rng.normal(size=(1,64))*.0002
        def hfun(x): return np.tanh(x@directions)@mixing+offset
        x0=bank[rng.choice(len(bank),4,replace=False)]
        abs_err,denom,fixed,gap,terms=verify_one(a,b,q,r,k0,k,x0,horizon,hfun,err)
        j=int(np.argmax(abs_err/denom)); m=int(np.argmax(abs_err))
        records.append(dict(draw=i,horizon=horizon,starts=len(x0),scaled_max=float((abs_err/denom)[j]),
              residual_at_scaled_max=abs_err[j],denominator_at_scaled_max=denom[j],
              absolute_max=abs_err[m],denominator_at_absolute_max=denom[m],
              fixed_policy_scaled_max=float(np.max(fixed)),mean_gap=gap.mean(),
              mean_response=terms[0].mean(),mean_anchor=terms[1].mean(),mean_quadratic=terms[2].mean()))
    # Coincident policies, exact model, and exact action response are separate controls.
    x0=bank[:5]; k=k0*.88; err=b*.3
    nulls={}
    for name,g,h,e in [("K=K0",k0,lambda x:.003*np.sin(x),err),("M=F",k,lambda x:np.zeros_like(x),np.zeros_like(b)),
                      ("G=B",k,lambda x:.003*np.sin(x),np.zeros_like(b))]:
        ae,de,fx,gap,terms=verify_one(a,b,q,r,k0,g,x0,8,h,e)
        nulls[name]=dict(max_abs_gap=float(np.max(abs(gap))),max_abs_response_term=float(np.max(abs(terms[0]))),
                         residual_max=float(np.max(ae/de)))
    write_csv("p1_draws.csv",records)
    worst=max(records,key=lambda d:d["scaled_max"]); worstabs=max(records,key=lambda d:d["absolute_max"])
    val=dict(draws=len(records),starts_per_draw=4,state_dim=64,seed=24681357,
        horizon_range=[min(d["horizon"] for d in records),max(d["horizon"] for d in records)],
        max_scaled_error=worst["scaled_max"],absolute_at_scaled_max=worst["residual_at_scaled_max"],
        denominator_at_scaled_max=worst["denominator_at_scaled_max"],max_absolute_error=worstabs["absolute_max"],
        denominator_at_max_absolute=worstabs["denominator_at_absolute_max"],
        max_fixed_policy_scaled=max(d["fixed_policy_scaled_max"] for d in records),threshold=100*EPS,nulls=nulls)
    val["pass"]=bool(val["max_scaled_error"]<=100*EPS and val["max_fixed_policy_scaled"]<=100*EPS)
    return val

def write_csv(name,rows):
    with (HERE/name).open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

