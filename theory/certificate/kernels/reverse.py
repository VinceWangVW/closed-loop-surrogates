"""Verify a price/guard counterexample at the displayed parameter center, when one exists."""
from blind import HERE,GAINS,clean,sha
from power import *
import argparse, json, time
from functools import lru_cache

def center(rows,k):
    a=np.array([r['center']for r in rows[:64]])
    f=np.diag(a[:,0])+a[:,1:]@k
    er=pad_up(ROUND*(np.diag(np.abs(a[:,0]))+np.abs(a[:,1:])@np.abs(k)))
    # Active terms only; zeros on the remaining high-state columns are exact.
    er[:,P:]=0.
    return f,er


def center_lyap(rows,kg):
    f,er=center(rows,kg)
    H=np.eye(N)+COST*(kg.T@kg)
    pm=linalg.solve_discrete_lyapunov(f.T,H,method='bilinear');pm=(pm+pm.T)*.5
    af,ap,ak=abs(f),abs(pm),abs(kg)
    raw=H+f.T@(pm@f)-pm
    d=pad_up(abs(raw)+er.T@ap@af+af.T@ap@er+er.T@ap@er+
             ROUND*(np.eye(N)+COST*(ak.T@ak)+af.T@ap@af+ap))
    eps=float(pad_up(np.max(np.sum(d,axis=1))))
    lo=-symmetric_top(-pm)[1]
    if not(eps<1 and lo>0):return None
    return pm,eps


def nominal_powers(f,ef):
    @lru_cache(maxsize=None)
    def calc(t):
        if t==0:return np.eye(N),np.zeros((N,N))
        if t==1:return f,ef
        j=t//2;l,r=calc(j);u,v=calc(t-j)
        n=l@u
        e=pad_up(abs(l)@v+r@abs(u)+r@v+ROUND*(abs(l)@abs(u)))
        return n,e
    return calc


def state(power,x):
    n,e=power
    v=n@x
    r=pad_up(e@np.abs(x)+ROUND*(abs(n)@abs(x)))
    return v,r


def quadratic(p,x,e):
    ap=np.abs(p);ax=np.abs(x)
    c=float(x@(p@x))
    err=float(pad_up(2*ax@(ap@e)+e@(ap@e)+ROUND*(ax@(ap@ax))))
    return c-err-ROUND*abs(c)-SMALL,c+err+ROUND*abs(c)+SMALL


def lower_square(x,e):
    a=np.maximum(abs(x)-e-ROUND*(abs(x)+e)-SMALL,0.)
    return max(0.,float((a@a)*(1.-ROUND)-SMALL))


def guard_witness(powfn,pc):
    xnorm=1.;best=0.; direction=None
    for t in range(1,len(pc)):
        a=pc[t]
        if cheap_norm_upper(a)<=10.:continue
        n=dense(a)
        # Search directions cheaply; every proposed violation is checked on a bounded exact power.
        if np.max(abs(n))>1e200:break
        _,s,v=linalg.svd(n,full_matrices=False)
        if s[0]<=10.:continue
        x=v[0].copy(); q,e=state(powfn(t),x)
        margin=lower_square(q,e)-100.*(x@x)*(1.+ROUND)-SMALL
        if margin>0:return {'t':t,'direction':x.tolist(),'squared_margin_lower':float(margin*(1.-ROUND))}
    return None


def price_witness(powfn,k,p,eps,pc):
    if len(pc)<51:return None
    pcs=[dense(a) for a in pc[:51]]
    H=np.eye(N)+COST*(k.T@k)
    with np.errstate(over='ignore',invalid='ignore'):
        dr=sum(n.T@(H@n)for n in pcs[:50])+pcs[50].T@(p@pcs[50])-TAU*p
    if not np.isfinite(dr).all():return None
    _,v=linalg.eigh((dr+dr.T)*.5,subset_by_index=[N-1,N-1]);x=v[:,0]
    old=quadratic(p,x,np.zeros_like(x))[1]
    old=float(pad_up(old/(1-eps)))
    total=0.;max_margin=0.
    for t in range(50):
        q,e=state(powfn(t),x)
        ar=k@q; er=pad_up(abs(k)@e+ROUND*(abs(k)@abs(q)))
        lo=lower_square(q,e)+COST*lower_square(ar,er)
        total=max(0.,(total+lo)*(1.-ROUND)-SMALL)
        early=total-TAU*old-ROUND*(abs(total)+TAU*old)-SMALL
        if early>0.:
            return {'direction':x.tolist(),'lower_candidate':float(total),'upper_old':old,'paid_steps':t+1,
                    'strict_margin_lower':float((total-TAU*old)-ROUND*(abs(total)+TAU*old)-SMALL)}
    q,e=state(powfn(50),x);lb=quadratic(p,q,e)[0]
    total=max(0.,(total+max(0.,lb)/(1.+eps))*(1.-ROUND)-SMALL)
    margin=total-TAU*old-ROUND*(abs(total)+TAU*old)-SMALL
    if margin>0:return {'direction':x.tolist(),'lower_candidate':float(total),'upper_old':old,'paid_steps':50,
                        'terminal_used':True,'strict_margin_lower':float(margin)}
    return None


def main():
    ap=argparse.ArgumentParser();ap.add_argument('tier');args=ap.parse_args()
    g=json.loads(GAINS.read_text());start=time.monotonic()
    for seed in range(8):
        ell=HERE/'ellipsoids'/f'{args.tier}-{seed:02}.json'; r=json.loads(ell.read_text())
        if r['status']!='bounded': continue
        ko=np.zeros((3,N));ko[:,:3]=[v['center']for v in r['rows'][64:]]
        old=center_lyap(r['rows'],ko)
        for uid,methods in g.items():
            if f'/{args.tier}/{seed:02}/' not in uid:continue
            arch=uid.split('/')[-4]
            for m,gr in methods.items():
                d=HERE/'blind_results/family'/args.tier/f'{seed:02}'/(arch+'-'+m+'.npz')
                if not d.exists():continue
                with np.load(d,allow_pickle=False) as source:pc=source['N']
                k=np.asarray(gr['gain'],float);f,ef=center(r['rows'],k);fn=nominal_powers(f,ef)
                gw=guard_witness(fn,pc);pw=price_witness(fn,k,*old,pc) if old else None
                rec={'unit':uid,'method':m,'center_is_admissible':True,'gain_seal':gr['seal_sha256'],
                     'source':sha(ell),'old_certified_stable':old is not None,
                     'old_lyapunov_residual_bound':old[1] if old else None,
                     'guard_witness':gw,'price_witness':pw}
                out=HERE/'reverse_results'/args.tier/f'{seed:02}';out.mkdir(exist_ok=True,parents=True)
                (out/(arch+'-'+m+'.json')).write_text(json.dumps(clean(rec),allow_nan=False,sort_keys=True)+'\n')
        print(args.tier,seed,'elapsed',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main()
