"""Independent pooled cell and paired-dose scores from frozen source tables."""
from collections import Counter,defaultdict
from statistics import mean
import json, math
from pathlib import Path
from score_w5 import V4,NAT,read,num
from verdicts import threshold,joint

def endpoint(r,pop):
    return r['tier'] if pop=='A' else 'dose_'+r['dose'] if r['arm']=='dose' else r['arm']

def bank(A,C,seeds=None):
    out={}
    for pop,source in [('A',A),('C',C)]:
        for r in source:
            if r['controller']!='DPC' or (pop=='A' and r['arm']!='natural'):continue
            seed=int(r['seed_index'])
            if seeds is not None and seed not in seeds:continue
            u=r['unit_id']
            if u in out:raise ValueError(('duplicate DPC unit',u))
            out[u]={'population':pop,'p':r['platform'],'b':r['backbone'],'seed':seed,
                'cell':endpoint(r,pop),'c':num(r['c']),'ell':num(r['loss_public'])}
    return out

def calc_paired(values):
    by=defaultdict(dict);res=defaultdict(list)
    for v in values:
        group=by[v['p'],v['b'],v['seed']]
        if v['cell'] in group:raise ValueError(('duplicate setting',v))
        group[v['cell']]=v
    for (p,b,s),v in by.items():
        for metric in ('c','ell'):
            dose_labels=('LOG4','dose_0.1','dose_0.3','EP4','double_budget')
            if all(x in v and v[x][metric] is not None for x in dose_labels[:4]):
                x=[0,.1,.3,1];xm=mean(x)
                ys=[v[n][metric] for n in dose_labels[:4]]
                slope=sum((a-xm)*y for a,y in zip(x,ys))/sum((a-xm)**2 for a in x)
                res[p,metric,'dose_slope'].append(slope)
            if all(x in v and v[x][metric] is not None for x in ('dose_0.1','double_budget')):
                res[p,metric,'dose10_minus_double'].append(v['dose_0.1'][metric]-v['double_budget'][metric])
            for left,right in [('polluted','clean'),('filtered','polluted'),('filtered_transient','clean')]:
                if all(z in v and v[z][metric] is not None for z in [left,right]):
                    res[p,metric,left+'_minus_'+right].append(v[left][metric]-v[right][metric])
    return res

def compare_pair(forecasts,obs):
    result=[]
    for f in forecasts:
        if f['weighting']!='coverage':continue
        x=float(f['prediction']);metric='c' if f['measure']=='c_prediction' else 'ell'
        k=(f['platform'],metric,f['contrast']);vals=obs.get(k,[])
        y=mean(vals) if vals else None
        tol=.25 if k[1:] ==('ell','dose_slope') else .15
        result.append({'platform':k[0],'outcome':metric,'contrast':k[2],'forecast':x,'actual':y,
                    'n':len(vals),'tolerance':tol,'met':None if y is None or len(vals)<3 else abs(x-y)<=tol and ((x>0)-(x<0))==((y>0)-(y<0))})
    return result

def compare(A,C,forecasts,pairs,seeds=None,unit_predictions=None,baselines=None):
    ground=bank(A,C,seeds);by=defaultdict(list)
    for u,r in ground.items():by[r['population'],r['p'],r['b'].lower(),r['cell']].append((u,r))
    cells=[];group_scores=defaultdict(list)
    for f in forecasts:
        if f['weighting']!='coverage':continue
        key=(f['population'],f['platform'],f['backbone'].lower(),f['cell'])
        subjects=by.get(key,[]);vv=[(u,r) for u,r in subjects if r['c'] is not None]
        y=mean(r['c'] for u,r in vv) if vv else None
        x=float(f['c_prediction']);t=f['population']
        aligned=[num(unit_predictions.get(u,{}).get('c_prediction')) for u,r in vv] if unit_predictions else []
        common_mean=mean(aligned) if aligned and None not in aligned else None
        item={'population':t,'platform':key[1],'backbone':key[2],'cell':key[3],'n_roster':len(subjects),
           'n_complete':len(vv),'n_c':len(vv),'n_ell':sum(r['ell'] is not None for u,r in subjects),'n_joint_c_ell':sum(r['c'] is not None and r['ell'] is not None for u,r in subjects),
           'registered_cell_point':x,'common_observable_historical_prediction':common_mean,'common_observable_abs_error':abs(y-common_mean) if y is not None and common_mean is not None else None,'prediction':x,'actual':y,'error_abs':abs(x-y) if y is not None and x is not None else None}
        item['met']=None if len(vv)<3 else item['error_abs']<=.15
        blind=baselines.get((key[1],key[2])) if baselines else None
        item['base_abs']=abs(blind-y) if blind is not None and y is not None else None
        cells.append(item);group_scores[t].append(item)
    totals={}
    for pop,g in group_scores.items():
        n=sum(v['n_roster'] for v in g);nf=sum(v['n_complete'] for v in g);ms=[v for v in g if v['met'] is not None]
        tol_n=54 if pop=='A' else math.ceil(.75*len(g))
        mae=mean(v['error_abs'] for v in ms) if ms else None
        bvals=[v['base_abs'] for v in ms if v['base_abs'] is not None]
        base=mean(bvals) if bvals else None;hits=sum(v['met'] for v in ms)
        decision=threshold((v['met'] for v in g),tol_n)
        cov=nf/n if n else None
        comparable=(cov is not None and cov>=.90) and all(r['base_abs'] is not None and r['met'] is not None for r in g)
        baseline_met=True if pop!='A' else (mae<base if comparable and mae is not None and base is not None else None)
        cm=[r['common_observable_abs_error'] for r in ms if r['common_observable_abs_error'] is not None]
        tol_count=decision['met']
        # Too few usable rows are recorded as unavailable, unless enough measured misses already rule out the prediction.
        coverage_met=True if cov is not None and cov>=.90 else None
        totals[pop]={'possible':len(g),'scored':len(ms),'n':n,'n_complete':nf,'tol_hits':hits,'count_interval':decision,
            'mae':mae,'common_observable_historical_mae':mean(cm) if cm else None,'tierblind_mae':base,'tierblind_full_scope_met':baseline_met,'required_cells':tol_n,'coverage':cov,
            'coverage_requirement_met':None if cov is None else cov>=.90,'joint_met':joint(coverage_met,tol_count,baseline_met)}
    p=compare_pair(pairs,calc_paired(ground.values()))
    pooled={}
    for metric,contrast in [('ell','dose_slope'),('ell','dose10_minus_double'),('c','dose_slope')]:
        vals=[r['met'] for r in p if r['outcome']==metric and r['contrast']==contrast]
        n=sum(i is not None for i in vals);h=sum(i is True for i in vals)
        pooled[metric+'/'+contrast]={'total':4,'scored':n,'hits':h,'threshold':3,'met':True if h>=3 else False if h+4-n<3 else None}
    return {'groups':totals,'cells':cells,'paired':p,'paired_primary':pooled}

def historical():
    a,c=read(NAT),read(NAT.with_name('C.csv'));h=V4/'derivations/d2/historical'
    raw=read(h/'unit_predictions.csv');units={r['unit']:r for r in raw if r['weighting']=='coverage'}
    donors=bank(a,c,range(4));base=defaultdict(list)
    for d in donors.values():
        if d['population']=='A' and d['c'] is not None:base[d['p'],d['b'].lower()].append(d['c'])
    return compare(a,c,read(h/'cell_forecasts.csv'),read(h/'paired_forecasts.csv'),range(4,8),units,{k:mean(v) for k,v in base.items()})

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('out',type=Path)
    cli.parse_args().out.write_text(json.dumps(historical(),indent=2,allow_nan=False)+'\n')
