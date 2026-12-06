"""Fit the two preannounced observational confidence sets without loading physical endpoints."""
import argparse
import hashlib
import json
import os
import time
from decimal import Context, Decimal as D, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
HI, LO = Context(prec=44,rounding=ROUND_CEILING), Context(prec=44,rounding=ROUND_FLOOR)
U = F(1,2**53)
TINY = F(1,2**1074)
G = F(1,2**44)
V0 = F(1,2**1040)


def dec(x, ctx=HI):
    x=F(x)
    return ctx.divide(D(x.numerator),D(x.denominator))


def sqrtup(x):
    return HI.next_plus(HI.sqrt(x))


def sqrtdown(x):
    return LO.next_minus(LO.sqrt(x))


def ratio_up(x):
    f = float(x)
    return f if F(f) >= x else float(np.nextafter(f, np.inf))


def rounded_gram(z):
    n,p = z.shape
    top=[F(float(v)) for v in np.abs(z).max(axis=0)]
    H=z.T @ z
    gamma=(2*n+4)*U/(1-(2*n+4)*U)
    raw=[[F(float(H[i,j])) for j in range(p)] for i in range(p)]
    assert all(raw[i][j]==raw[j][i] for i in range(p) for j in range(p))
    # Absolute error for a rounded n-term dot product, then Gershgorin.
    rad=[sum(gamma*n*x*y+8*n*TINY for y in top) for x in top]
    return raw,rad,top


def shift(g,rad,sign,scale=F(1)):
    return [[(v+(sign*rad[i] if i==j else 0))*scale for j,v in enumerate(row)]
            for i,row in enumerate(g)]


def determinant_pd(a):
    a=[r.copy() for r in a]
    det=F(1)
    for i in range(len(a)):
        p=a[i][i]
        if p<=0:
            return F(0)
        det*=p
        for j in range(i+1,len(a)):
            for k in range(i+1,len(a)):
                a[j][k]-=a[j][i]*a[i][k]/p
    return det


def inverse(a):
    n=len(a)
    w=[row+[F(i==j) for j in range(n)] for i,row in enumerate(a)]
    for i in range(n):
        p=w[i][i]
        if p<=0:
            raise ArithmeticError("observation Gram lower bound not positive")
        w[i]=[v/p for v in w[i]]
        for j in range(n):
            if j!=i:
                q=w[j][i]
                w[j]=[x-q*y for x,y in zip(w[j],w[i])]
    return [row[n:] for row in w]


def combo(a,b,sa=1,sb=1):
    return [[sa*x+sb*y for x,y in zip(r,s)]for r,s in zip(a,b)]


def build(z0,z,y,family_count=48):
    n,p=z.shape; nt=len(z0)
    magnitude=np.maximum(np.max(np.abs(z),axis=0),np.max(np.abs(z0),axis=0))
    if np.min(magnitude)<=0: raise ArithmeticError("zero regressor")
    scale=np.ldexp(np.ones(p),-np.frexp(magnitude)[1])
    z,z0=z*scale,z0*scale
    vg,ve,zmax=rounded_gram(z); wg,we,_=rounded_gram(z0)
    vlo=shift(vg,ve,-1); vhi=shift(vg,ve,1)
    wlo=shift(wg,we,-1,F(n,16*nt)); whi=shift(wg,we,1,F(n,16*nt))
    dw=determinant_pd(wlo)
    if (not dw) or not determinant_pd(vlo): raise ArithmeticError("rank not certified")
    H=inverse(vlo)
    # A floating trial multiple is accepted only by an exact positive pivot test.
    lam=float(eigh(np.asarray(whi,dtype=float),np.asarray(vlo,dtype=float),eigvals_only=True)[-1])
    upper=F(float(np.nextafter(max(lam,1e-280)*(1+2**-32),np.inf)))
    for _ in range(12):
        if determinant_pd(combo(vlo,whi,upper,-1)): break
        upper*=F(1025,1024)
    else: raise ArithmeticError("spectral multiplier not certified")
    det_ratio=determinant_pd(combo(wlo,vhi))/dw
    if det_ratio<1: raise ArithmeticError("determinant bound")
    logdet=HI.next_plus(HI.ln(dec(det_ratio)))
    ct=np.linalg.lstsq(z,y,rcond=None)[0]
    zs=[F(float(v))for v in ct]; yh=F(float(np.max(np.abs(y))))
    signal=sum(o*abs(b) for o,b in zip(zmax,zs))+yh
    e=y-z@ct; emax=F(float(np.max(np.abs(e))))
    dot_gamma=(2*p+7)*U/(1-(2*p+7)*U)
    re=dot_gamma*signal + (4*p+12)*TINY
    n_gamma=(2*n+4)*U/(1-(2*n+4)*U)
    dot_y=F(float(e@e))
    re_norm=HI.multiply(sqrtup(D(n)),dec(re))
    R=HI.add(sqrtup(dec(dot_y+n_gamma*n*emax**2+8*n*TINY)),re_norm)
    gz=z.T@e
    gzabs=[abs(F(float(gz[i])))+n_gamma*n*zmax[i]*emax+8*n*TINY+n*zmax[i]*re for i in range(p)]
    q0=sqrtup(dec(sum(gzabs[i]*abs(H[i][j])*gzabs[j] for i in range(p)for j in range(p))))
    d0=HI.multiply(sqrtup(D(n)),dec(G*signal+V0))
    d1=HI.multiply(sqrtup(D(n)),HI.multiply(dec(G),sum_upper([HI.multiply(dec(zmax[i]),sqrtup(dec(H[i][i]))) for i in range(p)])))
    radii={}
    for label,families in [("family",max(48,family_count)),("cluster",1)]:
        inv_delta=2*20*67*families
        ell=HI.next_plus(HI.ln(D(inv_delta)))
        b2=HI.multiply(dec(1+upper),HI.add(logdet,HI.multiply(D(2),ell)))
        q=LO.subtract(D(n),HI.multiply(D(2),sqrtup(HI.multiply(D(n),ell))))
        if q<=b2:raise ArithmeticError("unidentified scale")
        c=HI.divide(sqrtup(b2),sqrtdown(LO.subtract(q,b2)))
        h=HI.add(D(1),c)
        den=LO.subtract(D(1),HI.multiply(h,d1))
        if den<=0:raise ArithmeticError("unbounded rounding residual")
        radius=HI.divide(sum_upper([q0,HI.multiply(c,R),HI.multiply(h,d0)]),den)
        radii[label]=ratio_up(F(radius))
    scales=[F(float(s))for s in scale]
    Hphys=[[h*scales[i]*scales[j]for j,h in enumerate(row)] for i,row in enumerate(H)]
    # Round H outward in Loewner order so any direction may be queried later.
    cov=np.asarray(Hphys,dtype=float)
    for i in range(p):
        loss=sum(abs(F(float(cov[i,j]))-Hphys[i][j]) for j in range(p))
        cov[i,i]=ratio_up(F(float(cov[i,i]))+loss)
    center=[float(s*c) for s,c in zip(scales,zs)]
    assert all(F(v)==s*c for v,s,c in zip(center,scales,zs))
    return {"center":center,"inverse_gram_upper":cov.tolist(),"radii":radii,
            "validation_rows":n,"train_rows":nt,"right_norm_upper":float(R),
            "projection_correction_upper":float(q0)}


def sum_upper(xs):
    return __import__("functools").reduce(HI.add,xs,D(0))


def datasets(root,record):
    data={}
    for k in ("train","validation"):
        row=record["sets"][k]
        p=root/row["path"]
        with p.open("rb") as f:
            h=hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()
        if h!=row["sha256"]: raise ValueError("source changed")
        with np.load(p,allow_pickle=False) as z:
            data[k]=tuple(z[x] for x in ("q","a","y"))
        if not all(np.isfinite(v).all() for v in data[k]): raise ValueError("nonfinite observation")
    return data["train"],data["validation"]


def one(key,record,root):
    if key.startswith("LOG0/"):return {"key":key,"status":"D0_zero","rows":[]}
    (xt,ut,_),(x,u,y)=datasets(root,record)
    rows=[]
    try:
        for i in range(64):
            rows.append(build(np.column_stack([xt[:,i],ut]),np.column_stack([x[:,i],u]),y[:,i]))
        for j in range(3):rows.append(build(xt[:,:3],x[:,:3],u[:,j]))
    except (ArithmeticError,np.linalg.LinAlgError,OverflowError) as exc:
        return {"key":key,"status":"unbounded","reason":str(exc),"failed_row":len(rows),"rows":rows}
    return {"key":key,"status":"bounded","rows":rows}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("tier",choices=["EP3","EP4","LOG0","LOG2","LOG3","LOG4"])
    ap.add_argument("--seed",type=int); ap.add_argument("--inputs",type=Path,default=BASE/"inputs")
    ap.add_argument("--output",type=Path,default=HERE/"ellipsoids")
    args=ap.parse_args(); index=json.loads((HERE/"source_inventory.json").read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    for seed in range(8) if args.seed is None else [args.seed]:
        key=f"{args.tier}/{seed:02}"; file=args.output/(key.replace('/','-')+".json")
        t=time.perf_counter(); result=one(key,index["bundles"][key],args.inputs)
        result["source_bundle_sha256"]=index["bundles"][key]["bundle_sha256"]
        content=json.dumps(result,sort_keys=True,allow_nan=False)+"\n"
        if file.exists() and file.read_text()!=content:raise ValueError("existing fit differs")
        if not file.exists():file.write_text(content)
        print(key,result["status"],len(result['rows']),round(time.perf_counter()-t,3),flush=True)


if __name__=="__main__":
    main()
