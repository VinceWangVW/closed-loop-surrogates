"""Score the five preregistered W2 forecasts from source outcomes and full-bank prices."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean,median
import argparse,csv,json,math
from score_w5 import PLATFORMS,NAT,BASE,read,num,flag

def key(r):
    return (r['platform'],r['backbone'].lower(),r['tier'],str(int(r.get('seed_index',r.get('seed')))))

def indexed(rows,keyfn):
    result={}
    for r in rows:
        k=keyfn(r)
        if k in result:raise ValueError(('duplicate',k))
        result[k]=r
    return result

def components(r,convention='finite'):
    if r is None or int(r['H'])!=50 or int(r['n_eval'])!=256 or r['status']!='complete':return None
    v=[num(r.get(convention+'_raw_'+k)) for k in ('A','Bx','Bw','Q')]
    gap,old,dm,df=[num(r.get(k)) for k in ('D','J_F_old','delta_M','delta_F')]
    if any(x is None for x in [*v,gap,old,dm,df]) or old<=0:return None
    err=abs(gap-sum(v))/(1+abs(dm)+abs(df)+sum(map(abs,v)))
    if err>1e-8:return None
    a,b,c,q=v
    return dict(D=gap,A=a,B=b+c,Q=q,old=old,dm=dm,df=df,error=err)

def desc(v):
    d,a,b,q=(v[k] for k in ('D','A','B','Q'))
    return dict(response=d<0 and -a>max(0,-b,-q) and -a>=-.5*d,
        anchor=d<0 and -b>max(0,-a,-q) and -b>=-.5*d,
        response_first=d<0 and -a>max(0,-b-q) and -a>=-.5*d,
        anchor_first=d<0 and -(a+q)>max(0,-b) and -(a+q)>=-.5*d,
        optimistic=d<0,positive_D=d>0,zero_D=d==0)

def count_props(d,keys,assess):
    vals=[]; missing=Counter(); by={}
    for k in keys:
        result=assess(k)
        if isinstance(result,str):missing[result]+=1
        else:by[k]=result;vals.append(result)
    names=sorted({m for r in vals for m in r})
    for n in names:d[n]={'met':sum(r[n] for r in vals),'n':len(vals)}
    d.update(target=len(keys),n_finite=len(vals),missing=dict(missing))
    for n in names:
        t=len(keys);hits=d[n]['met'];d[n]['bounds_all_target']=[hits/t,(hits+t-len(vals))/t] if t else None
    return d

def breach(row,c):
    if row is None:return 'missing_price'
    if c is None:return row.get('status') if row.get('status')!='complete' else 'invalid_reconstruction_or_objective'
    return None

def paired_b(B):
    ix=indexed([r for r in B if r['arm'] in ('natural','repair_response','repair_state') and r['controller'] in ('LR','DPC')],lambda r:(key(r),r['controller'],r['arm']))
    out={}
    for m in ('LR','DPC'):
        ids=sorted({k for k,t,arm in ix if t==m})
        rows={};rng=['natural','repair_response','repair_state']
        for arm in rng:
            ll=[ix[k,m,arm] for k in ids if (k,m,arm) in ix]
            rows[arm]={'available':len(ll),'near':sum(r['ruler_b']=='near_optimal' for r in ll),'harm':sum(flag(r['harmful']) is True for r in ll),'guard':sum(flag(r['truth_diverged']) is True for r in ll)}
        delta=[];openloop=[]
        for k in ids:
            if (k,m,rng[1]) not in ix or (k,m,rng[2]) not in ix:continue
            r,s=ix[k,m,rng[1]],ix[k,m,rng[2]]
            lr,ls,er,es=[num(x) for x in [r['loss_public'],s['loss_public'],r['e10'],s['e10']]]
            if None not in [lr,ls]:delta.append(lr-ls)
            if None not in [er,es]:openloop.append(er-es)
        hits=sum(x<0 for x in delta)
        out[m]={'target_pairs':len(ids),'distinct_cluster_ids':len({r['cluster_id'] for (_,t,_),r in ix.items() if t==m}),**rows,
                'loss_defined':len(delta),'response_better':hits,'tied':sum(x==0 for x in delta),'state_better_openloop':sum(x>0 for x in openloop),
                'openloop_defined':len(openloop),'lower_all_target':hits/len(ids) if ids else None,
                'strict_majority':hits*2>len(ids) if len(delta)==len(ids) and ids else None}
    return out

def alignment(z):
    parents=defaultdict(dict)
    for (p,b,t),subjects in z.items():
        if len(subjects)>=3:parents[p,b][t]=subjects
    terms=defaultdict(list);eligible={}
    for (p,b),group in parents.items():
        if len(group)<2:continue
        means=[(mean(u for u,r in rows),mean(r for u,r in rows)) for rows in group.values()]
        mu,mr=map(mean,zip(*means));eligible['/'.join((p,b))]={t:len(v) for t,v in group.items()}
        terms['across'].append((mean(((u-mu)-(r-mr))**2 for u,r in means),mean((u-mu)**2 for u,r in means)))
        w=[]
        for (x,y),rows in zip(means,group.values()):
            w.append((mean(((u-x)-(r-y))**2 for u,r in rows),mean((u-x)**2 for u,r in rows)))
        terms['within'].append(tuple(map(mean,zip(*w))))
    res={}
    for s in ('across','within'):
        e=sum(i[0] for i in terms[s]);v=sum(i[1] for i in terms[s])
        res[s]=1-e/v if v>0 else None
    valid=all(x is not None for x in res.values())
    return {**res,'observed_strata_met':res['across']>.5 and res['across']-res['within']>=.15 if valid else None,'parent_strata':eligible}

def score(A,B,paired,prices):
    target=indexed([r for r in A if r['arm']=='natural' and r['controller'] in ('DPC','LR')],lambda r:(key(r),r['controller']))
    redesign=indexed([r for r in paired if r['protection']=='protected' and r['method']=='DPC'],key)
    by=indexed(prices,lambda r:(key(r),r['method'],r['model'],r['gain_source']))
    def get(k,method='DPC',model='native',gain='natural_gain'):
        return by.get((k,method,model,gain))
    def assess(k,m='DPC',convention='finite',flip=False):
        row=get(k,m);v=components(row,convention);missing=breach(row,v)
        if missing:return missing
        if flag(row['official_harmful'])!=flag(target[k,m]['harmful']):raise ValueError(('official label mismatch',k,m))
        d=desc(v);d['official_400_guard']=flag(target[k,m]['truth_diverged']) is True
        if flip:
            rep=get(k,m,'exact_response');w=components(rep,convention)
            if breach(rep,w):return 'exact_response_'+breach(rep,w)
            if rep['gain_sha256']!=row['gain_sha256'] or not math.isclose(v['old'],w['old'],rel_tol=1e-10) or not math.isclose(v['df'],w['df'],rel_tol=1e-10,abs_tol=1e-10):raise ValueError(('unmatched candidate/objective',k))
            d['strict_accept_to_reject']=v['dm']<0<=w['dm'];d['nominal_matched_endpoint_disagreement']=v['dm']>=0
            d['matched_true_cost_worse']=v['df']>0
        return d
    def with_uncertain(d,unknown):
        known=d['target'];n=known+len(unknown)
        d['known_members']=known;d['unknown_eligibility']=len(unknown);d['unknown_units']=[list(k) for k in sorted(unknown)]
        d['eligible_denominator_interval']=[known,n]
        for name in ('response','anchor','strict_accept_to_reject'):
            if name not in d:continue
            r=d[name];r['bounds_known_eligible']=r['bounds_all_target']
            r['bounds_all_target']=[r['met']/n,(r['met']+n-r['n'])/n] if n else None
        return d
    def strata(keys,func,unknown=()):
        result={p:with_uncertain(count_props({},[k for k in keys if k[0]==p],func),[k for k in unknown if k[0]==p]) for p in PLATFORMS}
        result['ALL']=with_uncertain(count_props({},keys,func),unknown)
        rr=result['ALL'];t=len(keys)+len(unknown);cov=rr['n_finite']/t if t else 0
        ok=cov>=.8 and all(result[p]['n_finite']>=10 for p in PLATFORMS)
        rr['eligible_full_platform_support']=ok
        for field in ['response','strict_accept_to_reject']:
            if field not in rr:continue
            g=rr[field];lo,hi=g['bounds_all_target']
            ident=True if lo>.5 else False if hi<=.5 else None
            g['observed_priceable_majority']=g['met']*2>g['n'] if g['n'] else None
            g['primary_majority']=(ident if unknown else g['observed_priceable_majority']) if ok else None
            g['missingness_identified_majority']=ident
        return result
    harms=[k for (k,m),r in target.items() if m=='DPC' and flag(r['harmful']) is True]
    unknown_h=[k for (k,m),r in target.items() if m=='DPC' and flag(r['harmful']) is None]
    h1=strata(harms,assess,unknown_h)
    h1['P1_taylor']=with_uncertain(count_props({},[k for k in harms if k[0]=='P1'],lambda k:assess(k,convention='taylor')),[k for k in unknown_h if k[0]=='P1'])
    arms=paired_b(B);struct={}
    candidates={(key(r),r['controller']) for r in B if r['arm']=='repair_response' and r['controller'] in ('DPC','LR')}
    for name,idx,components_deleted in [('B_response',[0],('A','Q')),('B_state',[1,2],('Bx','Bw','Q'))]:
        for p in PLATFORMS:
            keys=[q for q in candidates if q[0][0]==p];query=[];direct=[];by_stage=[];stage_joint=[];hstatus=Counter()
            for k,m in keys:
                r=get(k,m,name);v=components(r)
                if breach(r,v):hstatus[breach(r,v)]+=1;continue
                q=r['query_max_d_hk_h0'];q=json.loads(q) if isinstance(q,str) else q
                query.append(max(q[i] for i in idx));direct.append(max(abs(float(r['finite_normalized_'+s])) for s in components_deleted))
                stages=[num(r.get('finite_max_abs_stage_'+s+'_over_Jold')) for s in components_deleted]
                if None not in stages:
                    by_stage.append(max(stages));stage_joint.append(query[-1]<=1e-8 and by_stage[-1]<=1e-8)
            struct[p+'/'+name]={'target':len(keys),'defined':len(query),'undefined':dict(hstatus),'coord_max':max(query,default=None),
              'max_abs_component_over_Jold':max(direct,default=None),'n_query_and_time_sum_within_1e8':sum(x<=1e-8 and y<=1e-8 for x,y in zip(query,direct)),
              'n_stage_means_available':len(by_stage),'max_abs_stage_mean_over_Jold':max(by_stage,default=None),
              'n_query_and_each_stage_mean_within_1e8':sum(stage_joint),'per_initial_value_term':'not stored; coordinate error maximum is over all states and stages'}
    ud=defaultdict(list);eligible3=[k for (k,m),r in target.items() if m=='DPC' and num(r['sigma']) is not None and num(r['sigma'])>0];miss3=Counter()
    for k in eligible3:
        r,s=get(k),get(k,model='corrected');v,w=components(r),components(s)
        if breach(r,v) or breach(s,w):miss3[str(breach(r,v) or breach(s,w))]+=1;continue
        if r['gain_sha256']!=s['gain_sha256'] or not math.isclose(v['old'],w['old'],rel_tol=1e-9):raise ValueError(('unaligned',k))
        ud[k[:3]].append(((v['D']-w['D'])/v['old'],(v['A']-w['A'])/v['old']))
    eq=alignment(ud);eq.update(target=len(eligible3),finite=sum(map(len,ud.values())),missing=dict(miss3))
    unknown_sigma=[k for (k,m),r in target.items() if m=='DPC' and num(r['sigma']) is None]
    eq['unknown_sigma_eligibility']=len(unknown_sigma)
    eq['full_scope_complete']=not miss3 and not unknown_sigma
    eq['full_scope_met']=eq['observed_strata_met'] if eq['full_scope_complete'] else None
    h4={}
    for m in ('DPC','LR'):
        ks=[];unknown=[]
        for (k,method),r in target.items():
            if method!=m:continue
            sigma,ope=num(r['sigma']),num(r['ope_design']);harm=flag(r['harmful']);fail=flag(r['design_failed'])
            status=r.get('ope_design_status','')
            if (sigma is not None and sigma<=0) or (ope is not None and ope>=1) or harm is False or fail is True:continue
            if ope is None and status in ('invalid','not_applicable','not_defined'):continue
            if sigma is None or ope is None or harm is None or fail is None:unknown.append(k)
            else:ks.append(k)
        h4[m]={'dominance':strata(ks,lambda k:assess(k,m),unknown),'fixed_gain_replacement':strata(ks,lambda k:assess(k,m,flip=True),unknown)}
    z=defaultdict(list);preds={};dmiss=Counter()
    for k,t in redesign.items():
        r=get(k,model='corrected',gain='redesigned_gain');w=components(r)
        if breach(r,w):dmiss[breach(r,w)]+=1;continue
        if flag(t['new_harmful__truth']) is not None and flag(r['official_harmful']) is not None and flag(t['new_harmful__truth'])!=flag(r['official_harmful']):raise ValueError(('corrected label mismatch',k))
        z[k[0],k[1],k[2]].append(abs(w['B'])/w['old']);preds[k]={**desc(w),'A_signed_over_old':w['A']/w['old'],'B_signed_over_old':w['B']/w['old']}
    p2keys=[k for k,r in redesign.items() if k[0]=='P2' and k[1]=='deeponet' and flag(r['new_harmful__truth'])]
    av=[preds[k] for k in p2keys if k in preds];ta={};sa=[];sb=[]
    for t in sorted({k[2] for k in redesign if k[0]=='P2'}):
        a=z['P2','deeponet',t];b=[v for (p,back,t2),vs in z.items() if p=='P2' and back!='deeponet' and t2==t for v in vs]
        ta[t]=dict(n_deep=len(a),n_other=len(b),deep=median(a) if a else None,other=median(b) if b else None)
        if min(len(a),len(b))>=3:sa.append(median(a));sb.append(median(b))
    unknown_h5=[k for k,r in redesign.items() if k[0]=='P2' and k[1]=='deeponet' and flag(r['new_harmful__truth']) is None]
    hits=sum(v['anchor'] for v in av);nt=len(p2keys);nu=nt+len(unknown_h5);ratio=median(sa)/median(sb) if sb and median(sb)>0 else None
    other={}
    for name,scope in [('P2_DeepONet',lambda k:k[0]=='P2' and k[1]=='deeponet'),('P2_other',lambda k:k[0]=='P2' and k[1]!='deeponet'),('P1_P3_P4',lambda k:k[0]!='P2')]:
        ids=[k for k,r in redesign.items() if scope(k) and flag(r['new_harmful__truth'])]
        vv=[preds[k] for k in ids if k in preds]
        uq=sum(scope(k) and flag(r['new_harmful__truth']) is None for k,r in redesign.items())
        other[name]=dict(target=len(ids),unknown_harm=uq,eligible_denominator_interval=[len(ids),len(ids)+uq],finite=len(vv),anchor_dominant=sum(r['anchor'] for r in vv),response_dominant=sum(r['response'] for r in vv),
                         signed_response_median=median(r['A_signed_over_old'] for r in vv) if vv else None,
                         signed_anchor_median=median(r['B_signed_over_old'] for r in vv) if vv else None)
    p2all=[k for k in redesign if k[0]=='P2']
    cov5=sum(k in preds for k in p2all)/len(p2all) if p2all else None
    h5=dict(p2_full_coverage=cov5,redesign_target=len(redesign),finite=len(preds),missing=dict(dmiss),harm_by_scope=other,anchor_hazard_target=nt,anchor_hazard_defined=len(av),anchor_hits=hits,
      unknown_harm=len(unknown_h5),anchor_hazard_denominator_interval=[nt,nu],anchor_bounds=[hits/nu,(hits+nu-len(av))/nu] if nu else None,
      observed_priceable_anchor_majority=hits*2>len(av) if av else None,
      anchor_primary=(True if hits/nu>.5 else False if (hits+nu-len(av))/nu<=.5 else None) if unknown_h5 and nu and len(av)>=5 and len(av)/nu>=.8 else (hits*2>len(av) if not unknown_h5 and nu and len(av)>=5 and len(av)/nu>=.8 else None),
      tier_medians=ta,common_eligible_tiers=len(sa),ratio=ratio,ratio_met=(ratio>=1.5) if ratio is not None and len(sa)>=2 and cov5 is not None and cov5>=.8 else None)
    return {'1_response_dominance':h1,'2_repairs':{'fixed_gains':struct,'redesigned_outcomes':arms},'3_alignment':eq,'4_ope':h4,'5_residual':h5,
       'price_row_count':len(by),'complete_rows':sum(components(r) is not None for r in prices),'status_inventory':dict(Counter(r['status'] for r in prices)),
       'priceable_with_official_400_guard':sum(components(r) is not None and flag(r['official_truth_diverged']) is True for r in prices)}
if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('output',type=Path);q.add_argument('prices',nargs='+',type=Path);a=q.parse_args()
    pay=score(read(NAT),read(NAT.with_name('B.csv')),read(BASE/'e10x/step2/score/paired_models.csv'),[r for p in a.prices for r in read(p)])
    a.output.write_text(json.dumps(pay,indent=2,allow_nan=False)+'\n')
