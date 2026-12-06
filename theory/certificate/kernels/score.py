"""Apply the already sealed whole-controller forecast functions to outcomes and the E10 bank."""
from blind import *
from estimate import inverse,F
import csv,collections,datetime,sqlite3
HERE=Path(__file__).resolve().parent
W4=HERE.parent/'p1_action_regret'
T=HERE.parents[1]
ISSUED='9ae020e2ea5becdc004a4682f96b278f29a2b212796d36f0afa8015c62df2248'

def pack(z,x):
    lo=x[:,:P]
    return np.concatenate((lo@z[:P,:P].T,lo@z[P:,:P].T+x[:,P:]*z[P:,P]),axis=1)


def bank_guard(z,x):
    if len(z['M'])!=401:return False,'incomplete'
    ax=abs(x); xn=np.linalg.norm(x,axis=1); limit=10*xn*(1.-ROUND)-SMALL
    n,e,m=z['N'],z['E'],z['M']
    with np.errstate(over='ignore',invalid='ignore'):
        for i in range(1,401):
            # A true all-state bound also proves every individual bank row.
            if cheap_norm_upper(m[i])<=10.:continue
            v1=pad_up(np.linalg.norm(pad_up(pack(m[i],ax)),axis=1))
            midpoint=pack(n[i],x)
            ee=pad_up(pack(e[i],ax)+ROUND*pack(abs(n[i]),ax))
            v2=pad_up(np.linalg.norm(midpoint,axis=1)+np.linalg.norm(ee,axis=1))
            good=np.minimum(v1,v2)<=limit
            if not good.all():return False,f'{i}:{int(np.count_nonzero(~good))}'
    return True,None


def bank_cost(z,x,label,tau):
    if label+'_ll' not in z:return None
    s,t,es,et=[z[label+'_'+k]for k in ('ll','lh','ell','elh')]
    l=x[:,:P]; h=x[:,P:];al=abs(l);ah=abs(h)
    with np.errstate(over='ignore',invalid='ignore'):
        terms=(np.einsum('ij,ij->i',l@s,l),2*np.einsum('ij,ij->i',l@t,h),
               -(tau-1)*np.sum(h*h,axis=1),np.einsum('ij,ij->i',al@es,al),2*np.einsum('ij,ij->i',al@et,ah))
        absbudget=np.einsum('ij,ij->i',al@abs(s),al)+2*np.einsum('ij,ij->i',al@abs(t),ah)+sum(abs(a) for a in terms[2:])
        v=sum(terms)+ROUND*absbudget+SMALL
        # The 256-row arithmetic reduction also has an explicit margin.
        up=np.mean(v)+2e-12*np.mean(abs(v))+SMALL
    return float(up) if np.isfinite(up) else None


def coverage(arr):
    truth=np.column_stack([np.diag(arr['phi']),arr['gamma']]).tolist()+arr['k_old'][:,:3].tolist()
    out=[]
    for p in sorted((HERE/'ellipsoids').glob('*.json')):
        z=json.loads(p.read_text())
        for i,(row,theta) in enumerate(zip(z['rows'],truth)):
            h=inverse([[F(float(t))for t in rr]for rr in row['inverse_gram_upper']])
            delta=[F(float(th))-F(float(t))for th,t in zip(theta,row['center'])]
            q=sum(delta[j]*h[j][k]*delta[k]for j in range(len(h))for k in range(len(h)))
            out.append({'key':z['key'],'row':i,'kind':'plant' if i<64 else 'old',
                        **{lev+'_inside':q<=F(float(r))**2 for lev,r in row['radii'].items()},
                        **{lev+'_radial_fraction':np.sqrt(float(q))/r for lev,r in row['radii'].items()}})
    return out


def dump_csv(p,rows):
    with p.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    assert sha(HERE/'issued/sealed.json')==ISSUED
    seal=json.loads((HERE/'issued/sealed.json').read_text())
    assert all(sha(HERE/k)==v for k,v in seal['file_sha256'].items())
    dbind=json.loads((HERE/'d0.json').read_text())
    bank_p=W4/'inputs/arrays.npz';vp=W4/'observed/official.json';anchor=json.loads((W4/'observed/receipt.json').read_text())
    assert sha(vp)==anchor['outcomes_sha256']
    with np.load(bank_p) as z:arr={k:z[k]for k in ['evaluation_initial','phi','gamma','k_old']}
    x=arr['evaluation_initial'];assert x.shape==(256,64) and x.dtype==np.float64
    tru=json.loads(vp.read_text());gains=json.loads(GAINS.read_text());roster=json.loads((HERE/'source_inventory.json').read_text())['units']
    readmap=json.loads((HERE/'issued/maps.json').read_text())
    out=HERE/'scored';out.mkdir(exist_ok=True)
    hashes={'forecast_sha256':ISSUED,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'truth_sha256':sha(vp),'array_sha256':sha(bank_p)}
    if not(out/'opening.json').exists():(out/'opening.json').write_text(json.dumps(hashes,indent=2)+'\n')
    r0=coverage(arr);dump_csv(out/'parameter_coverage.csv',r0)
    rows=[];summary={}
    for b in csv.DictReader((HERE/'issued/forecasts.csv').open()):
        u=b['unit'];m=b['method'];level=b['level'];y=tru[u][m]; ar=b['backbone'];tier=b['tier'];sd=b['seed']
        p=HERE/'blind_results'/level/tier/sd/(ar+'-'+m+'.npz')
        if p.exists():
            assert sha(p)==readmap[str(p.relative_to(HERE))]==b['bank_maps_sha256']
            with np.load(p)as f:
                gr,reason=(True,None) if b['guard_pass']=='True' else bank_guard(f,x)
                v=bank_cost(f,x,'101',TAU);s=bank_cost(f,x,'100',1.)
        else:gr,reason,v,s=False,'ineligible',None,None
        rho_file=T/dbind[u]['source']; assert sha(rho_file)==dbind[u]['sha256']
        rho=json.loads(rho_file.read_text())['policies'][m]
        j=float(y['j']) if y['j'] is not None else None
        actual=bool(y['harmful']); assert actual==(bool(y['truth_diverged']) or j is None or j>TAU*y['j_old'])
        policy=gains[u][m];true_same=bool(np.array_equal(np.asarray(policy['gain']),arr['k_old']))
        rows.append({**b,'harmful':actual,'guard_truth':y['truth_diverged'],'price_truth':j,'old_price_truth':y['j_old'],
                     'fallback_design_failed':y['design_failed'],'equals_installed_old':true_same,'rho_released':rho['release'],
                     'bank_guard_pass':gr,'bank_guard_first_failed':reason,'bank_price_upper':v,'bank_strict_price_upper':s,
                     'bank_released':gr and v is not None and v<=0.,'bank_strict':gr and s is not None and s<0.,
                     'outcome_sha256':y['outcome_sha256']})
    dump_csv(out/'policies.csv',rows)
    for l in ['family','cluster']:
        for m in ['DPC','LR']:
            a=[r for r in rows if r['level']==l and r['method']==m and r['tier']!='LOG0']
            pos=[r for r in a if r['harmful']]; neg=[r for r in a if not r['harmful']]
            textbool=lambda r,k:r[k] in [True,'True','1']
            summary[l+'_'+m]={'positive_excitation':len(a),'harmful':len(pos),'safe':len(neg),
              'price_witness_in_safe':sum(textbool(r,'price_witness')for r in neg),
              'guard_witness_in_safe':sum(textbool(r,'guard_witness')for r in neg),
              'equal_old':sum(r['equals_installed_old']for r in a),'fallback_failed_design':sum(r['fallback_design_failed']for r in a)}
            for k in ['released','rho_released','bank_released','bank_strict','bank_guard_pass']:
                summary[l+'_'+m][k]={'harm':sum(textbool(r,k)for r in pos),'safe':sum(textbool(r,k)for r in neg)}
    summary['parameter_coverage']={k:sum(r[k+'_inside']for r in r0)for k in ['family','cluster']}
    summary['parameter_rows']=len(r0)
    (out/'summary.json').write_text(json.dumps(clean(summary),indent=2,sort_keys=True)+'\n');print(summary)
if __name__=='__main__':main()
