"""Block-triangular implementation of the frozen power, guard and price bounds."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy import linalg

P,N=8,64
ROUND=2.0**-42       # dominates gamma_(2*67+20) and all local scalar operations
SMALL=1e-280
COST=float(2e-5)
TAU=1.01
# Each array is 64 by 9. First eight columns are the full low-column map,
# and the last column stores the diagonal of the invariant high block.

def pad_up(a):
    a=np.maximum(a,0.)
    return a*(1.+ROUND)+SMALL


def plus(a,b):
    return pad_up(a+b)


def cmul(a,b):
    out=np.empty((N,P+1))
    out[:,:P]=a[:,:P]@b[:P,:P]
    out[P:,:P]+=a[P:,P,None]*b[P:,:P]
    out[:,P]=a[:,P]*b[:,P]
    out[:P,P]=0.
    return out


def posprod(a,b):
    r=pad_up(cmul(a,b));r[:P,P]=0.
    return r


def identity():
    a=np.zeros((N,P+1));a[:P,:P]=np.eye(P);a[P:,P]=1.;return a


def dense(a):
    x=np.zeros((N,N));x[:,:P]=a[:,:P];ii=np.arange(P,N);x[ii,ii]=a[ii,P]
    return x


def symmetric_top(a):
    """Certified eigen bracket via a full orthonormal-basis residual."""
    a=(a+a.T)*.5
    if not np.isfinite(a).all() or np.max(np.abs(a))>1e270:return (-np.inf,np.inf)
    vals,vec=np.linalg.eigh(a)
    eye=np.eye(len(a)); av=np.abs(vec)
    orth=pad_up(np.abs(vec.T@vec-eye)+ROUND*(av.T@av+eye))
    e2=pad_up(np.linalg.norm(orth,ord='fro'))
    if e2>=1:return (-np.inf,np.inf)
    residual=pad_up(np.abs(a@vec-vec*vals)+ROUND*(np.abs(a)@av+av*np.abs(vals)))
    err=pad_up(np.linalg.norm(residual,ord='fro')/np.sqrt(1-e2))
    return (float(vals[-1]-err-ROUND*abs(vals[-1])-SMALL),float(vals[-1]+err+ROUND*abs(vals[-1])+SMALL))


def dense_norm_upper(a):
    # Scale first to avoid overflow in the squared Gram, preserve a rigorous operator bound.
    s=float(np.max(np.abs(a)))
    if s==0:return 0.
    if not np.isfinite(s):return np.inf
    _,e=np.frexp(s); sc=float(np.ldexp(1.,int(e)-1))
    b=a/sc
    if not np.isfinite(b).all():return np.inf
    gram=b.T@b
    absgram=pad_up(np.abs(b).T@np.abs(b))
    # Numerical roundoff in the eigenvalues of the formed Gram must be added.
    hi=symmetric_top(gram)[1]+ROUND*np.max(np.sum(absgram,axis=1))+SMALL
    return float(pad_up(sc*np.sqrt(max(hi,0.))))


def cheap_norm_upper(z):
    # max column sum times max row sum dominates the squared operator norm.
    a=np.abs(z)
    s1=max(np.sum(a[:,:P],axis=0).max(),a[P:,P].max())
    si=np.max(np.sum(a,axis=1))
    return float(pad_up(np.sqrt(s1)*np.sqrt(si)))


def closed(rows,level,gain):
    old=gain is None
    co=np.array([r['center'] for r in rows[:64]])
    cov=np.array([r['inverse_gram_upper'] for r in rows[:64]])
    radii=np.array([r['radii'][level] for r in rows[:64]])
    k=np.zeros((3,P));dk=np.zeros_like(k)
    if old:
        k[:,:3]=[r['center']for r in rows[64:]]
        dk[:,:3]=[pad_up(r['radii'][level]*np.sqrt(np.diag(np.array(r['inverse_gram_upper']))))for r in rows[64:]]
    else:
        if np.any(gain[:,P:]!=0.):raise ValueError("candidate support exceeds eight")
        k=gain[:,:P].copy()
    f=np.zeros((N,P+1))
    f[:,:P]=co[:,1:]@k
    f[np.arange(P),np.arange(P)]+=co[:P,0]
    f[P:,P]=co[P:,0]
    u=np.zeros_like(f)
    sb=pad_up(np.abs(co[:,1:])+radii[:,None]*np.sqrt(np.diagonal(cov,axis1=1,axis2=2)[:,1:]))
    # Make PSD-cancellation containment explicit for one quadratic form per column.
    for j in range(P):
        v=np.zeros((N,4));v[j,0]=1.;v[:,1:]=k[:,j]
        s=np.einsum("ij,ijk,ik->i",v,cov,v)
        sa=np.einsum("ij,ijk,ik->i",np.abs(v),np.abs(cov),np.abs(v))
        cf=np.abs(co[:,1:])@np.abs(k[:,j]);cf[j]+=abs(co[j,0])
        u[:,j]=pad_up(radii*np.sqrt(pad_up(s+ROUND*sa))+sb@dk[:,j]+ROUND*cf)
    u[P:,P]=pad_up(radii[P:]*np.sqrt(cov[P:,0,0]))
    return f,u,k,dk


def powers(f,u):
    n=[identity(),f];e=[np.zeros_like(f),u];m=[identity(),plus(abs(f),u)]
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        for t in range(2,401):
            j=t//2; k=t-j
            nt=cmul(n[j],n[k]); nt_abs=abs(nt)
            if not np.isfinite(nt).all():break
            et=np.full_like(f,np.inf);mt=np.full_like(f,np.inf)
            for a,b in dict.fromkeys([(j,k),(1,t-1),(t-1,1)]):
                prod=nt if (a,b)==(j,k) else cmul(n[a],n[b])
                nominal_round=pad_up(abs(prod-nt)+ROUND*(posprod(abs(n[a]),abs(n[b]))+abs(prod)+nt_abs))
                error=pad_up(posprod(abs(n[a]),e[b])+posprod(e[a],abs(n[b]))+posprod(e[a],e[b])+nominal_round)
                et=np.fmin(et,error)
                mt=np.fmin(mt,posprod(m[a],m[b]))
            mt=np.fmin(mt,plus(nt_abs,et))
            et[:P,P]=0;mt[:P,P]=0
            if not np.isfinite(et).all() or not np.isfinite(mt).all():break
            n.append(nt);e.append(et);m.append(mt)
    return np.asarray(n),np.asarray(e),np.asarray(m)


def stage(n,e,m,k,dk):
    h=n[:,:P]; Hh=n[P:,P]; hh=e[P:,P]; ar=k@h[:P]
    hr=e[:,:P]; ah=np.abs(h); abr=np.abs(ar)
    ka=np.abs(k)@np.abs(h[:P]); rr=pad_up(np.abs(k)@hr[:P]+dk@m[:P,:P]+ROUND*ka)
    S=h.T@h+COST*(ar.T@ar); T=h[P:].T*Hh
    Bs=pad_up(ah.T@hr+hr.T@ah+hr.T@hr+COST*(abr.T@rr+rr.T@abr+rr.T@rr)+ROUND*(ah.T@ah+COST*(abr.T@abr)))
    Bt=pad_up(ah[P:].T*hh+hr[P:].T*np.abs(Hh)+hr[P:].T*hh+ROUND*np.abs(T))
    return S,T,Bs,Bt


def parts(p,k,dk):
    n,e,m=p
    if len(n)<51:return None
    sl=np.zeros((P,P));sh=np.zeros((P,N-P));bl=sl.copy();bh=sh.copy()
    with np.errstate(over='ignore',invalid='ignore'):
        for t in range(50):
            a,b,c,d=stage(n[t],e[t],m[t],k,dk)
            bl=pad_up(bl+c+ROUND*(abs(sl)+abs(a)));bh=pad_up(bh+d+ROUND*(abs(sh)+abs(b)))
            sl+=a;sh+=b
        if any(not np.isfinite(z).all() for z in [sl,sh,bl,bh]):return None
    return sl,sh,bl,bh


def old_tail(p,k,dk):
    n,e,m=p; choices={}
    stage_bounds=[]
    for idx in range(min(64,len(m))):
        z=dense(m[idx]);u=np.zeros((3,N));u[:,:P]=np.abs(k)+dk
        bound=np.concatenate((z,pad_up(np.sqrt(COST)*(u@z))))
        stage_bounds.append(dense_norm_upper(bound))
    for L in [1,2,4,8,16,32,64]:
        if L>=len(m):continue
        s=dense_norm_upper(dense(m[L]))
        if s<1.:
            den=(1.-s*s)-ROUND*(1+s*s)-SMALL
            if den>0:
                choices[L]=float(pad_up(sum(x*x for x in stage_bounds[:L])/den))
    return min(choices.values(),default=np.inf),choices


def guard(p):
    n,e,m=p; upper=[]; first=None
    for t in range(1,len(m)):
        b=cheap_norm_upper(m[t])
        if b>10. and first is None:
            b=dense_norm_upper(dense(m[t]))
        upper.append(b)
        if b>10. and first is None:first=t
    if len(m)<401 and first is None:first=len(m)
    return first is None,first,max(upper,default=np.inf)


def pricing(candidate,old,pold,pc,po,tau):
    if candidate is None or old is None or not np.isfinite(pold):return None
    sc,tc,ec,gc=candidate;so,to,eo,go=old
    s=sc-tau*so;t=tc-tau*to
    e=pad_up(ec+tau*eo+ROUND*(abs(sc)+tau*abs(so)))
    g=pad_up(gc+tau*go+ROUND*(abs(tc)+tau*abs(to)))
    with np.errstate(over='ignore',invalid='ignore'):
        norms=[]
        for p in (pc,po):
            m=p[2][50]
            norms.append((pad_up(np.linalg.norm(m[:,:P],axis=0)),m[P:,P]))
        (lc,hc),(lo,ho)=norms
        e=pad_up(e+pold*(np.outer(lc,lc)+tau*np.outer(lo,lo)))
        g=pad_up(g+pold*(np.outer(lc,hc)+tau*np.outer(lo,ho)))
    if not all(np.isfinite(z).all() for z in (s,t,e,g)):return None
    return s,t,e,g


def schur(parts):
    if parts is None:return np.inf
    s,t,e,g=parts
    with np.errstate(over='ignore',invalid='ignore'):
        b=s+(t@t.T)/(.01)
        err=pad_up(ROUND*(np.abs(s)+np.abs(t)@np.abs(t).T/.01))
        if not np.isfinite(b).all():return np.inf
        l=symmetric_top(b)[1]+dense_norm_upper(err)
        nt=dense_norm_upper(t); ng=dense_norm_upper(g); ne=dense_norm_upper(e)
        gap=(2*nt+ng)*ng/.01
        return float(l+ne+gap+ROUND*(abs(l)+ne+gap)+SMALL)
