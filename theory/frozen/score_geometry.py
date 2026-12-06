"""Use frozen source-domain coefficients; independently assemble held-target comparisons."""
import math,json
from collections import defaultdict
from statistics import mean,median
from score_w2 import indexed
from score_w5 import ba,num,flag,PLATFORMS
from score_transport import point,D,normalize_arch,classify_population

def core_score(a,geo,model):
    c=num(a.get('c_score'))
    if c is None:c=num(a.get('c'))
    if c is None:return None
    x=[min(1.5,max(0,c))]
    if len(model['mu'])==4:
        if not geo:return None
        v=[num(geo.get(k)) for k in ('dnorm','drift','anchor')]
        if any(k is None or k<0 for k in v):return None
        x.extend(math.log1p(z) for z in v)
    z=model['b'][0]+sum(b*(v-m)/s for b,v,m,s in zip(model['b'][1:],x,model['mu'],model['std']))
    return z>=0
def geometry(A,MPC,grows,forecasts,params):
    gg=indexed(grows,lambda r:r['unit_id']);out={}
    for slug,f in forecasts.items():
        p,m,b=slug.split('/');pool=A if m=='DPC' else MPC
        pool=[a for a in pool if b=='ALL' or normalize_arch(a['backbone'])==normalize_arch(b)]
        roster,rows,excluded,unknown=classify_population(pool,A,p,m,('c_score',),'geometry')
        res={}
        for model in ('core','rich'):
            co=params[p+'/'+m][model];vals=[];ncl={a['cluster_id'] for a in rows}
            for a in rows:
                target=a['ruler_b'];i=core_score(a,gg.get(a['unit_id']),co) if co else None
                if target and i is not None:vals.append({'near':target=='near_optimal','pred_near':i})
            o=ba(vals);avail=len(ncl)>=8 and len(vals)==len(rows) and not unknown
            observed=o['BA'] if avail else None
            x=f['geometry_forecast_'+('scalar' if model=='core' else 'rich')+'_BA']
            res[model]={**point(x,observed,.08,.8),'n':len(rows),'n_roster':len(roster),'eligible':len(rows),'structural_exclusions':excluded,'unknown_eligibility':unknown,'missing_prediction':len(rows)-len(vals),'clusters':len(ncl),'valid':len(vals),'class_counts':o}
            if model=='core':
                res['source_naive_BA']=f['historical_scalar_BA'];res['source_abs_error']=abs(f['historical_scalar_BA']-observed) if observed is not None and f['historical_scalar_BA'] is not None else None
        aa,bb=res['core']['actual'],res['rich']['actual']
        res['observed_gain']=bb-aa if aa is not None and bb is not None else None
        out[slug]=res
    return out
def mode_unit_scores(A,observations,shadows,params):
    g=indexed(shadows,lambda r:(r['unit_id'],r['method'],r['mode']));truth=indexed(observations,lambda r:(r['unit_id'],r['method']));by=defaultdict(dict)
    for r in A:
        if r['controller'] not in ('LR','DPC') or r['tier']!='LOG0' or r['arm']!='natural':continue
        p,m,b=r['platform'],r['controller'],normalize_arch(r['backbone']);u=r['unit_id'];ob=truth.get((u,m),{});ratio=num(ob.get('ratio'))
        for mode in ('scalar','complete'):
            y=g.get((u,m,mode),{});raw=num(y.get('ratio'));f=params.get('/'.join((p,m,b,mode)),{}).get('log_ratio_offset')
            if ratio is not None and raw is not None and min(raw,ratio)>0 and f is not None:by[p,m].setdefault(u,{})[mode]=abs(math.log(raw/ratio)+f)
    rs={};full=[]
    for (p,m),v in by.items():
        complete=[r for r in v.values() if len(r)==2]
        if complete:
            ea=median(r['scalar'] for r in complete);eb=median(r['complete'] for r in complete);full+=complete
            rs[p+'/'+m]={'n_common':len(complete),'median_abs_log_error_scalar':ea,'median_abs_log_error_complete':eb,'gain':ea-eb}
    if full:
        gain=median(r['scalar'] for r in full)-median(r['complete'] for r in full)
        rs['all']={'n_common':len(full),'gain':gain,'met':gain>=.05}
    return rs
def certificate(A,models,intervals,bootstrap=False):
    from scipy.stats import binom
    import numpy as np
    raw=indexed(intervals,lambda r:(r['unit_id'],r['method']))
    grp=defaultdict(list);discard=defaultdict(int)
    for a in A:
        m=a['controller'];u=a['unit_id'];p=a['platform']
        if a['arm']!='natural' or m not in ('LR','DPC') or float(a['sigma'])<=0:continue
        if flag(a['design_failed']) is not False:discard[(p,m)]+=1;continue
        v=raw.get((u,m),{});U=num(v.get('upper'));gr=num(v.get('gap'));rad=num(v.get('radius'))
        feasible=v.get('status')=='finite' and U is not None and gr is not None and rad is not None and rad>=0
        if feasible and abs(U-gr-rad)>1e-8*(1+abs(U)+abs(gr)+rad):raise ValueError(('interval inconsistency',u,m))
        if not feasible:U=None
        truej,old,harm,guard=num(a['j']),num(a['j_old']),flag(a['harmful']),flag(a['truth_diverged'])
        g=None if truej is None or old is None else truej-old
        eligible=flag(models.get(u,{}).get('eligible__free'));rho=num(models.get(u,{}).get(m.lower()+'_rho__free'))
        ro=bool(eligible and rho is not None and rho<1)
        cov=None if g is None or not feasible else abs(g-gr)<=rad
        cand=flag(v.get('simultaneous_model_gate')) is True and feasible
        item=(U,cov,ro,cand,harm,guard,p,a['tier'],a['cluster_id'])
        for k in ((m,p),(m,'ALL')):grp[k].append(item)
    def stats(sub):
        n=len(sub);known_h=[v for v in sub if v[4] is not None];unknown_h=n-len(known_h);unknown_g=sum(v[5] is None for v in sub)
        h=sum(v[4] for v in known_h);safe=len(known_h)-h
        rh=sum(v[4] and v[2] for v in known_h);rs=sum(not v[4] and v[2] for v in known_h)
        opt=defaultdict(list)
        for u,*rest in known_h:
            if u is not None:opt[u].append(rest[3])
        quota=rh;safe_mass=0;enough=sum(sum(t) for t in opt.values())>=rh
        for k,vs in sorted(opt.items()):
            mass=sum(vs)
            if mass>quota:
                safe_mass+=(len(vs)-mass)*(quota/mass);break
            safe_mass+=len(vs)-mass;quota-=mass
        finite=sum(v[0] is not None for v in sub);ng=sum(v[1] is not None for v in sub);nf=sum(v[1] is True for v in sub)
        enough=enough and not unknown_h
        gap=(safe_mass-rs)/safe if enough and safe else None
        return {'target':n,'finite_intervals':finite,'finite_coverage_n':ng,'finite_coverage':nf/ng if ng else None,
           'guard_failure_count':sum(v[5] is True for v in sub),'unknown_harm':unknown_h,'unknown_guard':unknown_g,
           'all_target_price_plus_guard_coverage':sum(v[1] is True and v[5] is False for v in sub)/n if not unknown_g else None,
           'all_target_price_plus_guard_coverage_bounds':[sum(v[1] is True and v[5] is False for v in sub)/n,sum(v[1] is True and v[5] is not True for v in sub)/n],
           'available_fraction':finite/n,'safe_known':safe,'harm_known':h,'safe':safe if not unknown_h else None,'harm':h if not unknown_h else None,'rho_harm':rh if not unknown_h else None,'rho_safe':rs if not unknown_h else None,
           'model_gate_harm':sum(v[3] and v[4] for v in known_h) if not unknown_h else None,'model_gate_safe':sum(v[3] and not v[4] for v in known_h) if not unknown_h else None,
           'matched_expected_safe':safe_mass if enough else None,'matched_safe_rate_delta':gap,'power_met':gap>=-.05 if gap is not None else None,
           'coverage_met':nf/ng>=.90 if ng else None,'availability_met':finite/n>=.8}
    out={}
    for (m,p),v in grp.items():
        ans=stats(v)
        if bootstrap and ans['matched_safe_rate_delta'] is not None:
            g=defaultdict(lambda:defaultdict(list))
            for z in v:g[z[6],z[7]][z[8]].append(z)
            rand=np.random.default_rng(24112443);bs=[]
            for _ in range(2000):
                sample=[]
                for stratum in g.values():
                    cells=list(stratum.values());sample.extend(r for i in rand.integers(0,len(cells),len(cells)) for r in cells[i])
                s=stats(sample)['matched_safe_rate_delta']
                if s is not None:bs.append(s)
            ans.update(bootstrap_requested=2000,bootstrap_valid=len(bs),delta_ci95=np.quantile(bs,[.025,.975]).tolist() if bs else None)
        out[m+'/'+p]=ans
    return out
