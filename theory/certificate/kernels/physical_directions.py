"""Price only the directions sealed at the fitted center, now on the separately released physical plant."""
from reverse import *
from score import ISSUED,W4,dump_csv
import csv,sqlite3,hashlib

def sums(v,e):
    lo=lower_square(v,e); a=pad_up(np.abs(v)+e)
    return lo,float(pad_up(a@a))


def truth_direction(fn,k,pm,eps,x):
    oldlo,oldhi=quadratic(pm,x,np.zeros_like(x))
    oldlo=max(0.,oldlo/(1+eps)*(1.-ROUND)-SMALL);oldhi=float(pad_up(oldhi/(1.-eps)))
    x2=float(x@x); limit_hi=float(pad_up(100*x2));limit_lo=100*x2*(1.-ROUND)-SMALL
    low=0.;high=0.;g_hit=None;unknown=0;max_guard_lb=0.
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        for t in range(401):
            if t>=51 and g_hit is not None:break
            n,e=fn(t)
            if not np.isfinite(n).all() or not np.isfinite(e).all():
                if t<=50:high=np.inf
                if g_hit is None:unknown+=1
                continue
            q,er=state((n,e),x); ql,qu=sums(q,er)
            if t>0 and g_hit is None:
                if ql>limit_hi:
                    g_hit=t;max_guard_lb=float(ql/limit_hi*100*(1.-ROUND))
                elif not qu<=limit_lo:unknown+=1
            if t<50:
                au=k@q; ae=pad_up(np.abs(k)@er+ROUND*(np.abs(k)@np.abs(q)))
                al,ah=sums(au,ae); low=max(0.,(low+ql+COST*al)*(1.-ROUND)-SMALL)
                high=float(pad_up(high+qu+COST*ah))
            elif t==50:
                cl,ch=quadratic(pm,q,er)
                low=max(0.,(low+max(0.,cl)/(1+eps))*(1.-ROUND)-SMALL)
                high=float(pad_up(high+max(0.,ch)/(1-eps)))
    margin_low=low-TAU*oldhi-ROUND*(abs(low)+TAU*oldhi)-SMALL
    margin_high=high-TAU*oldlo+ROUND*(abs(high)+TAU*oldlo)+SMALL
    price='yes' if margin_low>0. else 'no' if margin_high<=0 else 'unknown'
    guard='yes' if g_hit is not None else 'no' if unknown==0 else 'unknown'
    return {'price_violation':price,'guard_violation':guard,'guard_first_verified_t':g_hit,
            'guard_ratio_sq_lower_at_hit':max_guard_lb if g_hit is not None else None,
            'direction_price_margin_lower':margin_low,'direction_price_margin_upper':margin_high,
            'candidate_lb':low,'candidate_ub':high,'old_lb':oldlo,'old_ub':oldhi}

def main():
    assert sha(HERE/'issued/sealed.json')==ISSUED
    hh=json.loads((HERE/'issued/maps.json').read_text())
    with np.load(W4/'inputs/arrays.npz',allow_pickle=False)as z:
        truth=np.column_stack([np.diag(z['phi']),z['gamma']]);kold=z['k_old']
    rows=[{'center':p}for p in truth.tolist()]; pm,eps=center_lyap(rows,kold)
    gains=json.loads(GAINS.read_text()); observed=json.loads((W4/'observed/official.json').read_text())
    sources=json.loads((W4/'inputs/gain_sources.json').read_text())
    results=[];units=[];designs=[]
    for uid,methods in gains.items():
        bits=uid.split('/'); tier,seed,architecture=bits[-3],bits[-2],bits[-4]
        lp=HERE.parents[1]/'coordination/pessimism_intake/original_ledgers'/(sources[uid]['ledger_sha256']+'.sqlite3')
        assert sha(lp)==sources[uid]['ledger_sha256']
        with sqlite3.connect(lp.resolve().as_uri()+'?immutable=1',uri=True)as con:
            for m,seal_h,b in con.execute("select method,sha256,body from event join payload using(seq) where kind='seal' and method in ('DPC','LR')"):
                assert hashlib.sha256(b.encode()).hexdigest()==seal_h==methods[m]['seal_sha256']
                des=json.loads(b)['design']
                designs.append({'unit':uid,'tier':tier,'method':m,'status':des['status'],
                                'equals_old':np.array_equal(des['gain'],kold),'design_failed':observed[uid][m]['design_failed'],
                                'different_from_final_unprotected':(not np.array_equal(des['gain'],des['unprotected_gain'])) if m=='DPC' else None,
                                'protected_checkpoint_had_lower_design_cost':bool(des['best_objective']<des['endpoint_objective']) if m=='DPC' and des['endpoint_objective'] is not None and des['best_objective'] is not None else None})
        for m,g in methods.items():
            p=HERE/'reverse_results'/tier/seed/(architecture+'-'+m+'.json')
            if not p.exists():continue
            assert sha(p)==hh[str(p.relative_to(HERE))];v=json.loads(p.read_text()); k=np.array(g['gain'])
            f,ef=center(rows,k);fn=nominal_powers(f,ef)
            rows_for_policy=[]
            for typ in ['price','guard']:
                w=v[typ+'_witness']
                if not w:continue
                ans=truth_direction(fn,k,pm,eps,np.array(w['direction']))
                item={'unit':uid,'method':m,'tier':tier,'seed':seed,'backbone':architecture,'origin':typ,
                      'bank_harmful':observed[uid][m]['harmful'],'source_sha256':hh[str(p.relative_to(HERE))],**ans}
                results.append(item);rows_for_policy.append(item)
            units.append({'unit':uid,'method':m,'tier':tier,'bank_harmful':observed[uid][m]['harmful'],
                          'center_directions':len(rows_for_policy),
                          'true_cost_direction':any(z['price_violation']=='yes' for z in rows_for_policy),
                          'true_guard_direction':any(z['guard_violation']=='yes' for z in rows_for_policy),
                          'true_either':any('yes'in(z['price_violation'],z['guard_violation'])for z in rows_for_policy),
                          'uncertain_direction':any('unknown'in(z['price_violation'],z['guard_violation'])for z in rows_for_policy)})
    out=HERE/'scored';dump_csv(out/'true_directions.csv',results);dump_csv(out/'true_directions_per_policy.csv',units)
    dump_csv(out/'original_design_flags.csv',designs)
    summary={}
    for m in ['DPC','LR']:
        for cat,labels in [('all',[False,True]),('harmful',[True]),('safe',[False])]:
            a=[r for r in units if r['method']==m and r['bank_harmful'] in labels]
            summary[m+'_'+cat]={'policies':len(a),'policies_with_directions':sum(r['center_directions']>0 for r in a),
                                'directions_tried':sum(r['center_directions'] for r in a),
                                **{k:sum(r[k] for r in a)for k in ['true_cost_direction','true_guard_direction','true_either','uncertain_direction']}}
        for scope,setter in [('positive',lambda r:r['tier']!='LOG0'),('all',lambda r:True)]:
            a=[r for r in designs if r['method']==m and setter(r)]
            summary[m+'_'+scope+'_design']={'units':len(a),**{k:sum(bool(r[k]) for r in a)for k in ['equals_old','design_failed','different_from_final_unprotected','protected_checkpoint_had_lower_design_cost']}}
    sumfile=out/'true_directions_summary.json';sumfile.write_text(json.dumps(clean(summary),sort_keys=True,indent=2)+'\n');print(summary)
if __name__=='__main__':main()
