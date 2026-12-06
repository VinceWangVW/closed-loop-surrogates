"""Positive-price W5 scoring from the sealed delivery, with explicit input paths."""
from score_w5 import evaluate, join
from verdicts import threshold, joint
import math


def w5_run(forecast,rows):
    result=evaluate(forecast,rows)
    for item in result['match_rows']:
        if item['target_n_differs']:
            item['cohort_scaled_exploratory_error']=None if item['forecast_extra_harm'] is None or item['actual_extra_harm'] is None else item['actual_extra_harm']-item['forecast_extra_harm']*item['n']/item['forecast_cohort_n']
            item['magnitude_correct']=None
    for cell in result['groups']:
        subset=[v for v in result['match_rows'] if v['method']+'/'+v['scope']==cell]
        g=result['groups'][cell];g['magnitude_scorable']=sum(v['magnitude_correct'] is not None for v in subset)
        g['correct_magnitude']=sum(v['magnitude_correct'] is True for v in subset)
        g['win_interval']=threshold((v['win_correct'] for v in subset),7,10)
        g['magnitude_interval']=threshold((v['magnitude_correct'] for v in subset),7,10)
        g['joint_met']=joint(g['win_interval']['met'],g['magnitude_interval']['met'])
    kk=[v['joint_correct'] for k,v in result['kappa'].items() if k.endswith(' all_positive')]
    result['positive_BA_4_platforms']={'scored':sum(s is not None for s in kk),'passed':sum(s is True for s in kk),'threshold':3,'met':threshold(kk,3,4)['met']}
    return result

def reference_comparability(a, ref_law):
    rv={}
    for p,x in ref_law.items():
        rs=[r for r in a if r['platform']==p and r['arm']=='natural' and r['controller']=='DPC' and float(r['sigma'])>0]
        vals=[float(r['j_ref'])/float(r['j_old']) for r in rs if r['j_ref'] and r['j_old'] and float(r['j_old'])>0]
        rv[p]={'registered_ratio':x,'n':len(rs),'defined':len(vals),'same_reference':bool(rs) and len(vals)==len(rs) and all(math.isclose(z,x,abs_tol=1e-10,rel_tol=1e-10) for z in vals)}
    return rv

def primary_w5(forecast, a, m, rv):
    z=w5_run(forecast,join(a,m))
    z['reference_comparability']=rv
    z['primary_platform_BA_semantically_comparable']={p:d['same_reference'] for p,d in rv.items()}
    for p,d in rv.items():
        if not d['same_reference']:z['kappa'][p+' all_positive']['joint_correct']=None
    vals=[v['joint_correct'] for k,v in z['kappa'].items() if k.endswith(' all_positive')]
    h=sum(x is True for x in vals);n=sum(x is not None for x in vals)
    z['positive_BA_4_platforms']={'scored':n,'passed':h,'threshold':3,'met':True if h>=3 else False if h+4-n<3 else None}
    return z
