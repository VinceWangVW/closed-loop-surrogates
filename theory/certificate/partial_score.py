"""Score two registered claims with shared warning/price labels and conservative missing-data bounds."""
from collections import defaultdict
from fractions import Fraction

TIERS={'LOG2','LOG3','LOG4','EP3'}

def as_range(x):
    return (0,1) if x is None else (int(x),int(x))

def independent_seed_count(rows):
    # Match base seed to a distinct observed validation-source identity when available.
    by={}
    for r in rows:
        v=r.get('validation_source')
        if v is not None:by.setdefault(r['seed'],set()).add(v)
    active={}
    def try_one(s,seen):
        for x in sorted(by[s]-seen):
            seen.add(x)
            if x not in active or try_one(active[x],seen):active[x]=s;return True
        return False
    for s in sorted(by):try_one(s,set())
    return len(active)
def summary(rows):
    def support(x):
        return {'clusters':len({r['cluster']for r in x}),'seeds':len({r['seed']for r in x}),'independent_observed_seed_witnesses':independent_seed_count(x),'tiers':len({r['tier']for r in x})}
    def rich(s):
        return s['clusters']>=8 and s['seeds']>=3 and s['tiers']>=2
    x=[r for r in rows if r['tier']in TIERS]
    ss=[r for r in x if r['harm'] is False];hh=[r for r in x if r['harm'] is True]
    ov=[r for r in x if r['harm'] is None]; known=ss+hh
    adequate=len(ss)>=24 and len(hh)>=8 and rich(support(known))
    # Unavailable sources yield a missing prediction, distinguished from a genuine no-release.
    harm_bounds=(sum(r['allow'] is True for r in hh),sum(r['allow'] is not False for r in hh+ov))
    sr=(sum(r['allow'] is True for r in ss),sum(r['allow'] is not False for r in ss+ov))
    pr=sorted([r for r in x if r['rho_released'] is True and r['rho'] is not None],key=lambda r:r['rho'])
    blocks=defaultdict(list)
    for r in pr:blocks[r['rho']].append(r)
    # Include the entire equal-score block, stopping before the first block containing any observed harm.
    lo=hi=0
    for block in blocks.values():
        if any(r['harm'] is not False for r in block):break
        lo+=len(block)
    for block in blocks.values():
        if any(r['harm'] is True for r in block):break
        hi+=len(block)
    uncertain_rho=[r for r in x if r['rho_released'] is None or (r['rho_released'] and r['rho'] is None)]
    if any(r['harm'] is not False for r in uncertain_rho):lo=0
    hi+=sum(r['harm'] is not True for r in uncertain_rho)
    # Label-sharing is exact when all decisions are available. With incomplete rows this safe
    # difference of extrema may widen the result, so a positive requires every completion to pass.
    contrast=(sr[0]-hi,sr[1]-lo)
    primary='fail' if harm_bounds[0]>0 else 'low_support' if not adequate else (
          'pass' if harm_bounds[1]==0 and contrast[0]>=0 else 'fail' if contrast[1]<0 else 'unknown')
    known_hit=sum(r['pixel'] is True for r in ss)
    known_nonhit=sum(r['pixel'] is False for r in ss)
    # Unknown bank labels are shared by numerator and denominator. To minimize rate include as safe
    # precisely the unknown-label rows whose direction can miss; the reverse assignment maximizes it.
    missable=sum(r['pixel'] is not True for r in ov)
    hittable=sum(r['pixel'] is not False for r in ov)
    low=Fraction(known_hit,len(ss)+missable) if len(ss)+missable else Fraction(0)
    upper=Fraction(len(ss)-known_nonhit+hittable,len(ss)+hittable) if len(ss)+hittable else Fraction(1)
    threshold=Fraction(3,4) if x and x[0]['method']=='DPC' else Fraction(1,3)
    direction='low_support'if not(adequate and rich(support(ss)))else (
        'pass'if low>=threshold else 'fail'if upper<threshold else 'unknown')
    strat={field:{v:{'planned':len(z),'safe':sum(r['harm'] is False for r in z),'harmful':sum(r['harm'] is True for r in z),'unknown':sum(r['harm'] is None for r in z)}for v in sorted({r[field]for r in x}) for z in [[r for r in x if r[field]==v]]}for field in ['tier','seed','architecture']}
    safe_max=len(ss)+len(ov)
    safe_rate=[str(Fraction(sr[0],safe_max)) if safe_max else None,str(min(Fraction(1),Fraction(sr[1],max(1,len(ss))))) if safe_max else None]
    return {'stratified_denominators':strat,'C_over_N':[str(Fraction(j,len(x))) if x else None for j in sr],'C_over_safe':safe_rate,'roster':len(x),'safe_known':len(ss),'harm_known':len(hh),'unknown_truth':len(ov),'support':support(known),
            'safe_support':support(ss),'admitted_safe':sr,'admitted_harmful':harm_bounds,'zero_budget_rho_with_known_score':len(pr),'raw_rho_known_approved':sum(r['rho_released'] is True for r in x),
            'raw_rho_known_harmful':sum(r['rho_released'] is True and r['harm'] is True for r in x),'raw_rho_known_safe':sum(r['rho_released'] is True and r['harm'] is False for r in x),
            'matched_rho_zero_harm_prefix':(lo,hi),'safe_release_advantage':contrast,'utility':primary,
            'direction_known_hits_among_known_safe':known_hit,'direction_known_misses_among_known_safe':known_nonhit,
            'direction_rate_bounds':[str(low),str(upper)],'direction':direction}
