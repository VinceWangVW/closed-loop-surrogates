"""After the last seal, confirm the real fixed policies and price the sole issued directions."""
from intake import *
from partial_score import summary,independent_seed_count
from reverse import center_lyap,center,nominal_powers
from physical_directions import truth_direction
from independent_reprice import load_assets,old_tail,price
def fnum(x):
    if x in (None,''):return None
    a=float(x);return a if np.isfinite(a) else None
def match(a,b):return a is not None and b is not None and abs(a-b)<=1e-9*max(abs(a),abs(b),1)
def grade(root,studyhash,planhash,uphash,originhash,fp,fh,bp,bh,bank_auth,bank_ah,release,rh,output):
    study,up,us,cs=roster(root,studyhash,planhash,uphash,originhash)
    f=pin(fp,fh);b=pin(bp,bh);a=pin(bank_auth,bank_ah);r=pin(release,rh)
    check(f['original_roster_receipt_sha256']==originhash,'original enrolled roster changed')
    check((f['study_sha256'],f['upstream_sha256'],f['plan_sha256'])==(studyhash,uphash,planhash)and f['program']==b['program']==program(),'stale study')
    check((a['forecast_sha256'],b['forecast_sha256'],b['authorization_sha256'])==(fh,fh,bank_ah) and a['scope']=='bank_only','invalid bank seal')
    check(r['scope']=='first_true_outcome_release' and r['bank_decisions_sha256']==bh and r['forecast_sha256']==fh and r.get('first_authorized_outcome_access') is True,'true release not bound')
    order(up['issued_utc'],f['issued_utc']);order(f['issued_utc'],a['issued_utc']);order(a['issued_utc'],b['issued_utc']);order(b['issued_utc'],r['issued_utc'])
    check(f['cohort']==b['cohort']==r['cohort']==study['cohort'],'mixed historical/new observations')
    kset={(uid,m)for uid in us for m in ['LR','DPC']}
    fr={(z['unit'],z['method']):z for z in f['records']};br={(z['unit'],z['method']):z for z in b['rows']}
    check(set(fr)==set(br)==kset and len(fr)==len(f['records'])and len(br)==len(b['rows']),'changed forecast roster')
    for (uid,m),z in fr.items():check(all(z[k]==v for k,v in us[uid].items()),'reassigned forecast')
    # No true price, bank physics or posterior gain source is touched until this point.
    native=records(root,r.get('official_bank'), 'outcome',us)
    design_cfg=pin(val(root,up['design_sources']),up['design_sources']['sha256'])
    design=records(root,design_cfg['protected_and_rho'],'design',us)
    late=records(root,r.get('released_protected_gains'),'released_gain',us)
    physical=None;pm=None;eps=None
    if r.get('physics'):
        p=val(root,r['physics']);check(r['physics']['role']=='real_P1_physics','physical source type')
        # The archive key names are a presentation choice. Plain JSON or named NPZ are both supported.
        physical=load_assets(p);oi=old_tail(physical); X=physical['evaluation_initial'];oldJ=float(np.mean(np.sum((X@oi)*X,axis=1)))
        realrows=[{'center':z}for z in np.column_stack([np.diag(physical['phi']),physical['gamma']]).tolist()]
        pm,eps=center_lyap(realrows,physical['k_old'])
    rows=[]
    for key in sorted(kset):
        frow=fr[key];dec=br[key];uid,m=key;orig=native.get(key);g=None;conflict=False
        try:
            g=protected(design.get(key));gpost=protected(late.get(key))
            if g is not None and signature(g)!=frow['gain_sha256']:conflict=True
            if gpost is not None:
                if g is not None and not np.array_equal(g,gpost):conflict=True
                elif g is None:g=gpost
            if g is None and physical is not None and frow['fallback'] is True:g=physical['k_old']
            if physical is not None and g is not None and frow['fallback'] and not np.array_equal(g,physical['k_old']):conflict=True
        except (ValueError,TypeError,OverflowError):conflict=True
        if conflict:g=None
        harm=witness=None;code='conflicting_gain_sources'if conflict else 'missing_bank_truth';di='missing_prediction_or_truth'
        if orig and g is not None and physical is not None:
            bound=bool(orig.get('source_event')) and orig.get('gain_sha256')==signature(g) and orig.get('bank_sha256')==VALUES['evaluation_initial']
            if not bound:code='unbound_official_row'
            else:
                try:
                    v=price({'unit':uid,'method':m,'gain':g,'deployed_old_fallback':frow['fallback'] is True},physical,oi)
                    j0=fnum(orig.get('J_old'));j=fnum(orig.get('J'));gd=flag(orig.get('guard'))
                    pair=gd is not None and gd==v['guard'] and match(j0,oldJ)
                    if pair and j is not None and v['J'] is not None:
                        lab=gd or j>1.01*j0;independent=v['guard'] or v['J']>1.01*oldJ
                        if match(j,v['J']) and lab==independent:harm=bool(lab);code='corroborated'
                        else:code='price_disagreement'
                    elif pair and gd and j is None and v['J'] is None:harm=True;code='corroborated_guard_nonfinite'
                    else:code='unresolved_or_conflicting_sources'
                except (ValueError,TypeError,OverflowError):code='invalid_individual_outcome'
        if frow['status']in ('ready','D0_invalid','unbounded_observed_set','design_failure_abstain'):
            if frow['direction'] is None:witness=False;di='issued_no_direction'
            elif physical is not None and g is not None:
                x=array(frow['direction']['x']);check(x.shape==(64,) and signature(x)==frow['direction']['sha256'],'actual issued direction changed')
                ff,ef=center(realrows,g);rec=truth_direction(nominal_powers(ff,ef),g,pm,eps,x)
                di=rec['price_violation'];witness={'yes':True,'no':False,'unknown':None}[di]
        rows.append({**us[uid],'method':m,'validation_source':frow['validation_source'],'harm':harm,'bank_evidence':code,'allow':dec['allow'],'pixel':witness,'direction_evidence':di,
                     'rho':frow['rho'],'rho_released':frow['rho_released']})
    s={m:summary([x for x in rows if x['method']==m])for m in ['LR','DPC']}
    def joint(values):
        return 'fail'if 'fail'in values else 'low_support'if 'low_support'in values else 'unknown'if 'unknown'in values else 'pass'
    across={key:joint([s[m][key]for m in ['LR','DPC']])for key in ['utility','direction']}
    across['both']=joint(list(across.values()))
    target={cl for cl,(tier,_)in cs.items()if tier in MAIN};geom=f['geometry']; known={cl for cl in target if geom.get(cl)is not None}
    hits=sum(geom[cl][0]>=.85 and geom[cl][1]<=1.15 for cl in known)
    miss=sum(geom[cl][1]<.85 or geom[cl][0]>1.15 for cl in known)
    geo_sources={cl:next(x.get('validation_source')for x in f['records']if x['cluster']==cl)for cl in known}
    distinct=len({v for v in geo_sources.values()if v is not None})
    independent=independent_seed_count([{'seed':cs[cl][1],'validation_source':v}for cl,v in geo_sources.items()])
    supp=distinct>=12 and len({cs[cl][0]for cl in known})>=2 and independent>=3
    geo='low_support' if not supp else 'pass'if 10*hits>=9*len(target) else 'fail'if 10*(len(target)-miss)<9*len(target)else 'unknown'
    out={'scope':'P1_confirmatory' if study['cohort']=='new_authorized' else 'historical_rehearsal','issued_utc':utc(),
         'bank_sha256':bh,'forecast_sha256':fh,'outcome_release_sha256':rh,'summary':s,'across_methods':across,'rows':rows,
         'geometry':{'positive_planned':len(target),'available':len(known),'distinct_validation_sources':distinct,'distinct_source_seed_matching':independent,'confirmed_hits':hits,'confirmed_misses':miss,'result':geo}}
    save(output,out);return out
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    for k in ['root','study_sha','plan_sha','upstream_sha','original_roster_sha','forecast','forecast_sha','bank_decisions','bank_sha','bank_authorization','bank_authorization_sha','truth_release','truth_sha','output']:
        a.add_argument(k,type=Path if k in ('root','forecast','bank_decisions','bank_authorization','truth_release','output') else str)
    n=a.parse_args();g=grade(*vars(n).values());print(g['scope'],g['summary'],g['geometry'])
