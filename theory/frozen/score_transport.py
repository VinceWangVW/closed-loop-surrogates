"""Independent target endpoints for the C1, C2, LOG0 and corrected-deployment families."""
from collections import defaultdict, Counter
from statistics import mean,median
import math,json
from pathlib import Path
from score_w5 import V4,num,flag,ba,PLATFORMS
from score_w2 import key,indexed
D=V4/'derivations/d3'
def point(x,y,tol,cut=None):
    return {'forecast':x,'actual':y,'abs_tolerance':tol,'cut':cut,'met':None if x is None or y is None else abs(x-y)<=tol and (cut is None or (x>=cut)==(y>=cut))}
def normalize_arch(b):
    return b.lower().replace('-','')
def fnum(x):
    return x if x is not None and math.isfinite(x) else None
def frac(v):
    return mean(v) if v and all(x is not None for x in v) else None
def repairs(B,one):
    ix=indexed([r for r in B if r['controller']=='DPC' and r['arm'] in ('repair_response','repair_state')],lambda r:(key(r),r['arm']))
    out={}
    for p in PLATFORMS:
        ids={k for k,a in ix if k[0]==p};both=[(ix.get((k,'repair_response')),ix.get((k,'repair_state'))) for k in ids]
        props={'C1.2_repair_response':[],'C1.2_repair_state':[],'C1.2_net':[],'C2.1':[]}
        cluster_ids=[]
        for r,s in both:
            identifiers={q['cluster_id'] for q in (r,s) if q is not None and q.get('cluster_id')}
            if len(identifiers)>1:raise ValueError(('paired arms use different cluster IDs',p,identifiers))
            cluster_ids.append(next(iter(identifiers),None))
            rn=None if not r or not r['ruler_b'] else int(r['ruler_b']=='near_optimal')
            sn=None if not s or not s['ruler_b'] else int(s['ruler_b']=='near_optimal')
            er=num(r['e10']) if r else None;es=num(s['e10']) if s else None
            for name,v in zip(props,(rn,sn,None if None in (rn,sn) else rn-sn,None if None in (er,es) else int(es<er))):props[name].append(v)
        for name,v in props.items():
            spec=one[name];n=len(v);obs=[i for i in v if i is not None];known=len(obs)
            low=-1 if name=='C1.2_net' else 0
            bound=[(sum(obs)+(n-known)*low)/n,(sum(obs)+n-known)/n] if n else None
            r=point(spec['point_by_platform'][p],mean(obs) if obs else None,spec['tolerance'])
            def check(q):
                return abs(q-r['forecast'])<=r['abs_tolerance'] and (q>0 if name=='C1.2_net' else q>=.8 if name=='C2.1' else True)
            roster_clusters={g for g in cluster_ids if g}
            usable_clusters={g for g,q in zip(cluster_ids,v) if g and q is not None}
            r.update(n=n,finite=known,bounds=bound,independent_clusters=len(roster_clusters),finite_clusters=len(usable_clusters),missing_cluster_ids=cluster_ids.count(None))
            if n<8 or len(usable_clusters)<8 or None in cluster_ids or known<.8*n:r['met']=None
            elif all(check(i) for i in bound):r['met']=True
            elif bound[1]<r['forecast']-r['abs_tolerance'] or bound[0]>r['forecast']+r['abs_tolerance'] or (name=='C1.2_net' and bound[1]<=0) or (name=='C2.1' and bound[1]<.8):r['met']=False
            else:r['met']=None
            out[name+'/'+p]=r
    return out
LABELS={'harmful','old_policy_tie','safe_suboptimal','near_optimal'}

def classify_population(src,A,p,method,fields,mode):
    """Reconstruct the source LOCO cohort and distinguish a known exclusion from an incomplete export."""
    pool=[r for r in src if r['platform']==p and r['controller']==method and r['arm']=='natural'
          and (mode!='official' or method!='MPC' or normalize_arch(r['backbone'])=='fno')]
    lr=indexed([r for r in A if r['controller']=='LR' and r['arm']=='natural'],lambda r:r['unit_id'])
    good=[];excluded={};uncertain={}
    for row in pool:
        u=row['unit_id'];old=lr.get(u,{});failed=flag(old.get('design_failed'))
        if failed is True:
            excluded[u]='linked LR design failed; official mediator unavailable';continue
        if failed is None:
            uncertain[u]='linked LR design eligibility not recorded';continue
        missing=[k for k in fields if num(row.get(k)) is None and not (mode=='geometry' and k=='c_score' and num(row.get('c')) is not None)]
        if missing:
            statuses=[row.get(k+'_status','') for k in missing]
            confirmed=row.get('classifier_eligibility_status')=='source_ineligible' or all(v in {'source_ineligible','not_defined','invalid','unavailable','not_applicable'} for v in statuses)
            dest=excluded if confirmed else uncertain
            dest[u]='missing required classifier feature(s): '+','.join(missing);continue
        if row.get('ruler_b') not in LABELS:
            dest=excluded if row.get('classifier_eligibility_status')=='source_ineligible' else uncertain
            dest[u]='unknown or source-ineligible official ruler';continue
        good.append(row)
    return pool,good,excluded,uncertain

def classifications(A,MPC,oo,one):
    preds=indexed(oo,lambda r:(r['unit_id'],r['method'],r['variant']))
    out={}
    for name,method,variant,src in [('DPC_official','DPC','official',A),('DPC_c_only','DPC','c_only',A),('MPC_official','MPC','official',MPC)]:
        spec=one[name]
        for p,x in spec['point_by_platform'].items():
            # E10 c-score-alone operates on the already selected multivariable parent cohort.
            fields=('c_score',) if p=='P1' else ('c_score','state_error')
            pop,eligible,excluded,unknown=classify_population(src,A,p,method,fields,'official')
            val=[];missing={};clusters={v['cluster_id'] for v in eligible if v.get('cluster_id')}
            for r in eligible:
                u=r['unit_id'];v=preds.get((u,method,variant))
                if v is None:missing[u]='missing OOF row';continue
                if not r.get('cluster_id') or v.get('heldout_cluster_id')!=r['cluster_id'] or flag(v.get('out_of_fold_verified')) is not True:
                    missing[u]='fold or cluster not verified';continue
                pr=flag(v.get('predict_near'))
                if pr is None:missing[u]='unknown predicted label';continue
                val.append({'near':r['ruler_b']=='near_optimal','pred_near':pr})
            obs=ba(val);y=obs['BA'] if not missing and not unknown and len(clusters)>=8 else None
            out[name+'/'+p]={**point(x,y,spec['tolerance'],spec['class_cut']),'n_roster':len(pop),'eligible':len(eligible),
              'structural_exclusions':excluded,'unknown_eligibility':unknown,'missing_prediction':missing,
              'scored':len(val),'clusters':len(clusters),'counts':obs}
    return out
def red(rs,target,fc):
    refs=target['W6.3'];out={};cluster={}
    units=[r for r in rs if r['protection']=='protected']
    def group(m,p,b):
        return [r for r in units if r['method']==m and (p=='all' or r['platform']==p) and (b=='all' or (normalize_arch(r['backbone'])!='deeponet' if b=='other_than_deeponet' else normalize_arch(b)==normalize_arch(r['backbone'])))]
    for slug,row in refs.items():
        m,p,b=slug.split('/')
        if b=='contrast':continue
        sub=group(m,p,b);s={}
        for n in ('improvement','new_harmful','newly_harmful'):
            if n=='improvement':
                vals=[None if num(r['new_loss_public__truth']) is None or num(r['old_loss_public__truth']) is None else float(r['new_loss_public__truth'])<float(r['old_loss_public__truth']) for r in sub]
            else:vals=[flag(r[n+'__truth']) for r in sub]
            y=frac(vals);res=point(row[n],y,.10)
            if n=='improvement' and p=='all' and b=='all' and y is not None:res['met']=res['met'] and y>.70
            res.update(n=len(vals),n_defined=sum(x is not None for x in vals));s[n]=res
        out[slug]=s
    for m in ('DPC','LR'):
        slug=m+'/P2/contrast';out[slug]={}
        for n,x in refs[slug].items():
            a=out[m+'/P2/deeponet'][n]['actual'];b=out[m+'/P2/other_than_deeponet'][n]['actual'];v=None if None in (a,b) else a-b
            out[slug][n]={'forecast':x,'actual':v,'sign_met':None if v is None else (x>0)-(x<0)==(v>0)-(v<0)}
    for slug,row in fc.items():
        m,p=slug.split('/');rs=[r for r in group(m,p.lower() if p=='ALL' else p,'all') if r['tier'] in ('LOG2','LOG3','LOG4','EP3')];gr=defaultdict(list)
        for r in rs:gr[r['cluster_id']].append(r)
        hs=[];ev=[]
        for k,cells in gr.items():
            rr=[flag(v['rho_gated_harmful__truth']) for v in cells]
            complete=(set(map(lambda a:normalize_arch(a['backbone']),cells))=={'deeponet','fno','unet'} and len(cells)==3)
            hs.append(True if complete and True in rr else False if complete and None not in rr else None)
            ev.extend(num(r['rho_gated_loss_public__truth']) for r in cells)
        y=frac(hs) if len(hs)>=8 else None
        el=mean(ev) if ev and None not in ev and all(len(cells)==3 and len({normalize_arch(v['backbone']) for v in cells})==3 for cells in gr.values()) else None
        cluster[slug]={'n_clusters':len(hs),'complete_labels':sum(x is not None for x in hs),'unit_n':len(ev),'risk':point(row['forecast_cluster_risk'],y,.05),'ell_mean':point(row['public_loss_mean'],el,.08),'ell_median':median(ev) if ev and None not in ev else None}
    for p in ('ALL',*PLATFORMS):
        lr,dp=cluster['LR/'+p]['risk'],cluster['DPC/'+p]['risk'];a,b=lr['actual'],dp['actual'];x,y=lr['forecast'],dp['forecast']
        cluster[p+'_order']={'forecast_sign':(y>x)-(y<x),'actual_sign':None if a is None or b is None else (b>a)-(b<a)}
    return {'unit_rates':out,'cluster_deployment':cluster}
def log0(obs,A):
    fc=json.loads((D/'directional_component/exante/forecast.json').read_text())
    ix=indexed(obs,lambda r:(r['unit_id'],r['method']))
    out={}
    for slug,f in fc.items():
        p,m,b,kind=slug.split('/')
        pop=[r for r in A if r['platform']==p and r['controller']==m and r['arm']=='natural' and r['tier']=='LOG0' and (b=='ALL' or normalize_arch(r['backbone'])==normalize_arch(b))]
        rr=[ix.get((r['unit_id'],m),{}) for r in pop];n=len(rr)
        rs=[num(r.get('ratio')) for r in rr];cs=[num(r.get('cosine')) for r in rr];rv=[x for x in rs if x is not None];cv=[x for x in cs if x is not None]
        wr=median(rv) if n and 2*len(rv)>=n and 2*f['n_defined']>=f['n'] else None
        wc=median(cv) if n and 2*len(cv)>=n and 2*f['n_defined']>=f['n'] else None
        rr=f['median_ratio'];cc=f['median_cosine']
        if wr is None or rr is None or min(wr,rr)<=0:rok=None
        else:rok=(wr>1)==(rr>1) and (wr<1)==(rr<1) and abs(math.log(wr/rr))<=math.log(1.5)
        cok=None if wc is None or cc is None else (wc<.90)==(cc<.90) and abs(wc-cc)<=.1
        out[slug]={'n':n,'finite_ratio':len(rv),'finite_cosine':len(cv),'forecast_ratio':rr,'true_ratio':wr,'forecast_cosine':cc,'true_cosine':wc,'ratio_met':rok,'cosine_met':cok}
    for mode in ('scalar','complete'):
        vals=[out[p+'/'+m+'/ALL/'+mode] for p in PLATFORMS for m in ('LR','DPC')]
        a=[r['ratio_met'] for r in vals];c=[r['cosine_met'] for r in vals]
        p3=[out['P3/'+m+'/ALL/'+mode]['ratio_met'] for m in ('LR','DPC')]
        def decide(q):
            h=sum(r is True for r in q);missing=sum(r is None for r in q)
            return True if h>=6 else False if h+missing<6 else None
        rr=decide(a);pm=False if False in p3 else True if all(v is True for v in p3) else None
        out['summary/'+mode]={'ratio_correct':sum(i is True for i in a),'cosine_correct':sum(i is True for i in c),'ratio_with_P3':False if rr is False or pm is False else True if rr is True and pm is True else None,'direction_6_of_8':decide(c)}
    return out
