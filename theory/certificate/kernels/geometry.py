"""Low-mode action-design factor from observed validation columns only."""
import csv, hashlib, json
from fractions import Fraction as F
from pathlib import Path
from estimate import HERE,BASE,rounded_gram,shift,determinant_pd,np
from scipy.linalg import eigh

def schur(a):
    return [[a[i][j]-a[i][0]*a[0][j]/a[0][0] for j in range(1,4)] for i in range(1,4)]

def bounds(z,amp):
    factors=np.ldexp(np.ones(4),-np.frexp(np.abs(z).max(axis=0))[1])
    g,e,top=rounded_gram(z*factors)
    convert=lambda a:[[h/(F(float(factors[i]))*F(float(factors[j])))for j,h in enumerate(row)] for i,row in enumerate(a)]
    lo,hi=[schur(convert(shift(g,e,sign)))for sign in [-1,1]]
    a,v=eigh(np.asarray(lo,float),subset_by_index=[0,0])
    L=F(float(a[0]))*F(999999,1000000)
    for _ in range(50):
        if L<=0:return None
        if determinant_pd([[x-(L if i==j else 0) for j,x in enumerate(row)]for i,row in enumerate(lo)]):break
        L*=F(999,1000)
    else:return None
    vv=[F(float(x))for x in v[:,0]]; H=sum(vv[i]*hi[i][j]*vv[j] for i in range(3)for j in range(3))/sum(x*x for x in vv)
    num=F(len(z))*amp*amp
    return [float(np.sqrt(float(num/H)))*(1.-1e-12),float(np.sqrt(float(num/L)))*(1.+1e-12)]

def main():
    b=json.loads((HERE/"source_inventory.json").read_text())["bundles"];rows=[]
    for key,r in sorted(b.items()):
        tier,seed=key.split("/")
        if tier=="LOG0":continue
        amp=F(float({"LOG2":.0025,"LOG3":.0158,"LOG4":.04,"EP3":.0158,"EP4":.04}[tier]))*F(float(22.118))
        pin=r['sets']['validation'];p=BASE/'inputs'/pin['path']
        if hashlib.sha256(p.read_bytes()).hexdigest()!=pin['sha256']:raise ValueError("source")
        with np.load(p,allow_pickle=False) as d:x,a=d['q'],d['a']
        g=[bounds(np.column_stack([x[:,i],a]),amp)for i in range(3)]
        lo,hi=np.median(g,axis=0); rows.append({'key':key,'tier':tier,'seed':seed,'source':pin['sha256'],
                **{f'g{i+1}_{k}':g[i][j]for i in range(3)for j,k in enumerate(['lo','hi'])},'median_lo':lo,'median_hi':hi,
                'hit':int(lo>=.85 and hi<=1.15),'miss':int(hi<.85 or lo>1.15)})
    with (HERE/'geometry.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    values={}
    for tier in sorted({r['tier'] for r in rows}):
        a=[r for r in rows if r['tier']==tier];values[tier]={
            'median_bounds':np.median([[r['median_lo'],r['median_hi']] for r in a],axis=0).tolist(),
            'range_bound':[min(r['median_lo']for r in a),max(r['median_hi']for r in a)],'hits':sum(r['hit']for r in a)}
    total={'units':len(rows),'pass':sum(r['hit']for r in rows),'fail':sum(r['miss'] for r in rows),'tiers':values}
    (HERE/'geometry.json').write_text(json.dumps(total,indent=2,sort_keys=True)+'\n');print(total)
if __name__=='__main__':main()
