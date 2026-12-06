"""Validate both W5 forecasts with original protected labels and exact quota matching."""
import argparse
import csv
import json
import math
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
from verdicts import threshold,joint

PLATFORMS=('P1','P2','P3','P4')
READOUTS=('e1','e10','PE','ens_log','ens_rollout','ope_design','ope_cross','action_deviation','lstd','nn_fqe')
V4=Path(__file__).resolve().parents[2]
THEORY=V4.parent
BASE=THEORY/'consistency/data/runs'
NAT=BASE/'e10/production/analysis/primary/inputs/A.csv'
MOD=BASE/'e10x/step1/score/models.csv'
SPLIT=range(4,8)

def read(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))

def num(x):
    try:
        f=float(x)
    except (ValueError,TypeError):
        return None
    return f if math.isfinite(f) else None

def flag(x):
    if x in ('True','true','1',True):return True
    if x in ('False','false','0',False):return False
    return None

def join(actual,models,seeds=None):
    records={}
    for a in actual:
        if a['arm']!='natural' or a['controller'] not in ('DPC','LR'):continue
        if seeds is not None and int(a['seed_index']) not in seeds:continue
        k=a['unit_id'],a['controller']
        if k in records:raise ValueError(('duplicate design',k))
        try:m=models[a['unit_id']]
        except KeyError:raise ValueError(('missing free readout unit',k))
        coef=num(m['kappa__free'])
        elig=flag(m['eligible__free'])
        rho=num(m[a['controller'].lower()+'_rho__free'])
        near=None if not a['ruler_b'] else a['ruler_b']=='near_optimal'
        harm=flag(a['harmful']);guard=flag(a['truth_diverged'])
        if near is not None and harm and near:raise ValueError('inconsistent official labels')
        records[k]={'unit':a['unit_id'],'method':a['controller'],'sigma':float(a['sigma']),
         'platform':a['platform'],'backbone':a['backbone'],'tier':a['tier'],'cluster':a['cluster_id'],
         'eligible':elig,'rho_release':bool(elig and rho is not None and rho<1),
         'pred_near':bool(elig and coef is not None and coef>=.31),
         'near':near,'harm':harm,'design_failed':flag(a['design_failed']),
         'risk':{s:num(a[s]) for s in READOUTS}}
    return list(records.values())

def ba(rows):
    counts=Counter((a['near'],a['pred_near']) for a in rows)
    pos=counts[True,True]+counts[True,False];neg=counts[False,True]+counts[False,False]
    if not pos or not neg or pos+neg!=len(rows):v=None
    else:v=.5*(counts[True,True]/pos+counts[False,False]/neg)
    return {'n':len(rows),'n_near':pos,'n_notnear':neg,'tp':counts[True,True],'tn':counts[False,False],'BA':v}

def toss(pos,neg):
    n=pos+neg
    return sum(math.comb(n,i) for i in range(pos,n+1))/2**n if n else 1.

def one_match(rows,method,scope,readout):
    rt=[a for a in rows if a['method']==method and a['sigma']>0 and a['design_failed'] is False]
    if any(a['harm'] is None for a in rt):
        return {'n':len(rt),'actual_win':None,'actual_extra_harm':None,'harm_total':None}
    groups=defaultdict(list)
    for row in rt:
        key=(row['platform'],row['backbone'])
        if scope=='tier':key=(*key,row['tier'])
        groups[key].append(row)
    cluster_diffs=defaultdict(Fraction)
    old_releases=other_releases=harm_old=harm_other=Fraction(0)
    for cells in groups.values():
        risks=defaultdict(list)
        for row in cells:
            r=row['risk'][readout]
            risks[math.inf if r is None else -r if readout=='PE' else r].append(row)
        budget=sum(r['rho_release'] for r in cells)
        old_releases+=budget
        remain=budget
        for k,bucket in sorted(risks.items()):
            fill=Fraction(min(remain,len(bucket)),len(bucket))
            remain-=fill*len(bucket)
            for r in bucket:
                other_releases+=fill
                if r['harm']:
                    harm_other+=fill;harm_old+=int(r['rho_release'])
                    cluster_diffs[r['cluster']]+=fill-int(r['rho_release'])
        assert remain==0
    assert old_releases==other_releases
    pos=sum(v>0 for v in cluster_diffs.values());neg=sum(v<0 for v in cluster_diffs.values())
    extra=harm_other-harm_old;harm_count=sum(r['harm'] for r in rt);p=toss(pos,neg)
    return {'n':len(rt),'harm_total':harm_count,'quota':int(old_releases),'rho_harm':float(harm_old),
        'other_harm':float(harm_other),'actual_extra_harm':float(extra),'clusters_pos':pos,'clusters_neg':neg,
        'p_one_sided':p,'actual_win':p<.05 and 20*extra>=harm_count}

def evaluate(forecast,rows):
    kap={}
    for p in PLATFORMS:
        for scope in ('all_positive','eligible_only','all_sigma'):
            rt=[a for a in rows if a['platform']==p and a['method']=='DPC' and
                (scope=='all_sigma' or a['sigma']>0) and (scope!='eligible_only' or a['eligible'])]
            key=p+' '+scope;obs=ba(rt);pred=forecast['kappa'].get(key,{}).get('pred_BA')
            v=obs['BA'];kap[key]={**obs,'forecast':pred,'joint_correct':None if pred is None or v is None else abs(v-pred)<=.08 and (pred>=.8)==(v>=.8)}
    group=defaultdict(list);detail=[]
    for fc in forecast['comparison']:
        k=fc['method'],fc['scope'];s=fc['score'];val=one_match(rows,*k,s)
        w=fc['predict_win'];gap=fc['extra_harm'];h=val['harm_total'];gap_tolerance=None if h is None else max(2,.1*h)
        q={**val,'method':k[0],'scope':k[1],'readout':s,
           'forecast_win':w,'forecast_extra_harm':gap,'absolute_tolerance':gap_tolerance,
           'win_correct':None if val['actual_win'] is None or w is None else val['actual_win']==w,
           'magnitude_correct':None if val['actual_extra_harm'] is None or gap is None else abs(val['actual_extra_harm']-gap)<=gap_tolerance}
        if val['n']!=fc['n']:q['forecast_cohort_n']=fc['n'];q['target_n_differs']=True
        else:q['target_n_differs']=False
        detail.append(q);group[k].append(q)
    stats={}
    for k,q in group.items():
        assert len(q)==10
        nwin=sum(a['actual_win'] is True for a in q)
        scored=sum(a['win_correct'] is not None for a in q)
        ncorrect=sum(a['win_correct'] is True for a in q);nmag=sum(a['magnitude_correct'] is True for a in q)
        stats['/'.join(k)]={'correct_win':ncorrect,'correct_magnitude':nmag,'scored_win':scored,'total':10,
           'all_win_baseline':nwin,'all_nonwin_baseline':sum(a['actual_win'] is False for a in q),
           'win_interval':threshold((r['win_correct'] for r in q),7,10),'magnitude_interval':threshold((r['magnitude_correct'] for r in q),7,10),
           'joint_met':joint(threshold((r['win_correct'] for r in q),7,10)['met'],threshold((r['magnitude_correct'] for r in q),7,10)['met'])}
    return {'kappa':kap,'match_rows':detail,'groups':stats}

def historical():
    a=read(NAT);m={r['unit_id']:r for r in read(MOD)}
    r=join(a,m,SPLIT);out={}
    versions={'additive_original':V4/'prereg/w5/E10_forecast_47.json','log_amendment':V4/'derivations/d1/log_transport_v2/results/forecast_conditional_47.json'}
    for v,p in versions.items():out[v]=evaluate(json.loads(p.read_text()),r)
    for tag,seeds in [('donor_03',range(4)),('holdback_47',SPLIT),('all_07',range(8))]:
        subset=join(a,m,seeds);out[tag]={}
        for platform in PLATFORMS:
            rt=[x for x in subset if x['method']=='DPC' and x['platform']==platform]
            out[tag][platform]={'including_zero_sigma':ba(rt),'positive_sigma':ba([x for x in rt if x['sigma']>0])}
    return out

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    a=cli.parse_args()
    a.output.write_text(json.dumps(historical(),indent=2,allow_nan=False)+'\n')
