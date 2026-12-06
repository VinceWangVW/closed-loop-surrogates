"""Issue fixed-policy price/guard maps and at most one price direction per unit, before bank release."""
from intake import *
from estimate import build
from power import closed,powers,parts,old_tail,guard,pricing,schur,TAU
from reverse import center,nominal_powers,price_witness,center_lyap
from geometry import bounds
from fractions import Fraction as F

def double(x):
    if x is None or x=='':return None
    x=float(x);return x if np.isfinite(x) else None

def issue(root,studysha,plansha,upsha,originsha,output):
    study,up,units,clusters=roster(root,studysha,plansha,upsha,originsha)
    planned={seed_id(x)for x in up['target_base_seeds']}
    target={(r['tier'],r['seed'])for r in units.values()if r['tier']in MAIN}
    check(target=={(t,s) for t in MAIN for s in planned},'fixed four tiers do not cover the authorized base seeds')
    source=pin(val(root,up['design_sources']),up['design_sources']['sha256'])
    designs=records(root,source['protected_and_rho'], 'design',units)
    check(set(source['clusters'])<=set(clusters),'unregistered observation cluster')
    if output.exists() and any(output.iterdir()):raise ValueError('forecast destination must be empty')
    output.mkdir(parents=True,exist_ok=True);results=[];geometry={}; B=len(clusters)
    from collections import defaultdict
    owners=defaultdict(set)
    for cl,block in source['clusters'].items():
        if block:
            for role in ['train','validation']:
                v=block.get(role)
                if v:
                    for k in ['sha256','trajectory_stream','observed_semantic_sha256']:
                        
                        if v.get(k) is not None:owners[k,str(v[k])].add(cl)
    reused=set().union(*(cells for cells in owners.values()if len(cells)>1)) if owners else set()
    for cl,(tier,seed) in sorted(clusters.items()):
        block=source['clusters'].get(cl); rows=None; why='missing_log';mapdata={}
        observation_ok=False;validation_id=None
        if tier not in MAIN:why='outside_primary'
        elif block is not None and block.get('train') and block.get('validation'):
            try:
                tr,va=block['train'],block['validation']
                check(block.get('original_split_mapping_verified') is True,'unverified original cluster mapping')
                check(tr['role']=='observed_train'and va['role']=='observed_validation'and
                      all(tr[k]!=va[k]for k in ['sha256','trajectory_stream','observed_semantic_sha256']) and
                      block.get('independent_splits_attested')is True and block.get('cluster')==cl,'nonindependent or swapped log family')
                check(all(v.get('original_tier',tier)==tier for v in [tr,va]),'observation registered to another tier')
                (xt,ut,_)=split_data(root,tr);(x,u,y)=split_data(root,va)
                observation_ok=True;validation_id=va['observed_semantic_sha256']
            except (ValueError,KeyError,OSError,TypeError):why='unverified_observation'
        if observation_ok:
            a=frequency(tier);vsteps=10 if tier.startswith('EP') else 100
            geo_ok=(len(x)==2000 and va['steps']==vsteps and va['paths']==2000//vsteps and
                    va.get('logged_sigma')==a and va.get('logged_action_RMS')==22.118 and
                    va.get('original_tier')==tier and va.get('excitation_scheme_verified')is True)
            if geo_ok:
                try:
                    g=[bounds(np.column_stack([x[:,i],u]),F(float(a))*F(float(22.118)))for i in range(3)]
                    geometry[cl]=None if any(z is None for z in g) else np.median(g,axis=0).tolist()
                except (ArithmeticError,OverflowError,np.linalg.LinAlgError,ValueError):geometry[cl]=None
            try:
                rows=[build(np.column_stack([xt[:,i],ut]),np.column_stack([x[:,i],u]),y[:,i],B)for i in range(64)]
                rows.extend(build(xt[:,:3],x[:,:3],u[:,j],B)for j in range(3))
                f,uf,k,du=closed(rows,'family',None);po=powers(f,uf);op=parts(po,k,du)
                tail,_=old_tail(po,k,du);ko=np.zeros((3,64));ko[:,:3]=[r['center']for r in rows[64:]]
                lyap=center_lyap(rows,ko);why='ready'
            except (ArithmeticError,OverflowError,np.linalg.LinAlgError):rows=None;why='unbounded_observed_set'
        for uid,identity in sorted(units.items()):
            if identity['cluster']!=cl:continue
            for m in ['LR','DPC']:
                d=designs.get((uid,m));bad_design=False
                try:
                    g=protected(d)
                    if d:
                        for name in ['fallback','design_failed','d0_valid','rho_eligible','rho_released','rho_full_precision_verified']:flag(d.get(name))
                        double(d.get('rho'))
                except (ValueError,TypeError,OverflowError):d=None;g=None;bad_design=True
                z={**identity,'method':m,'status':why,'direction':None,'maps':None,'gain_sha256':None if g is None else signature(g),
                   'validation_source':validation_id,'registered_shared_observation':cl in reused,
                   'source_event':None if d is None else d.get('source_event'),'fallback':flag(d.get('fallback')) if d else None,
                   'rho':double(d.get('rho'))if d and flag(d.get('rho_full_precision_verified')) is True else None,'rho_eligible':flag(d.get('rho_eligible'))if d else None,
                   'rho_released':flag(d.get('rho_released'))if d else None}
                if (z['rho_released'] is True and (z['rho_eligible'] is False or (z['rho'] is not None and z['rho']>=1))) or (z['rho_eligible'] is True and z['rho'] is not None and z['rho_released']!=(z['rho']<1)):
                    z.update(rho=None,rho_eligible=None,rho_released=None,rho_conflict=True)
                if d and flag(d.get('d0_valid'))is False:z['status']='D0_invalid'
                if d and flag(d.get('design_failed')) is True:z['status']='design_failure_abstain'
                if z['status']=='ready' and (d is None or g is None or flag(d.get('d0_valid')) is None):z['status']='missing_design'
                if z['status']=='ready' and not d.get('source_event'):z['status']='missing_design'
                if z['status']=='ready':
                    f,uf,k,dk=closed(rows,'family',g);pc=powers(f,uf);cp=parts(pc,k,dk);gd,_,_=guard(pc)
                    maps=dict(N=pc[0],E=pc[1],M=pc[2]); z['whole_guard']=bool(gd)
                    for text,tau in [('101',TAU),('100',1.)]:
                        q=pricing(cp,op,tail,pc,po,tau)
                        if q is not None:
                            for tag,v in zip(['ll','lh','ell','elh'],q):maps[text+'_'+tag]=v
                        if text=='101':z['all_state']=bool(gd and schur(q)<=0.)
                    name=hashlib.sha256((uid+'\0'+m).encode()).hexdigest()+'.npz';p=output/'maps'/name;p.parent.mkdir(exist_ok=True)
                    np.savez(p,**maps);z['maps']={'file':'maps/'+name,'sha256':sha(p)}
                    if lyap is not None:
                        fc,ec=center(rows,g); w=price_witness(nominal_powers(fc,ec),g,*lyap,pc[0])
                        if w is not None:
                            check(w['strict_margin_lower']>0.,'uncertified directional witness')
                            dr=np.array(w['direction']);z['direction']={'x':dr.tolist(),'sha256':signature(dr),'center_margin_lower':w['strict_margin_lower']}
                results.append(z)
    out={'issued_utc':utc(),'protocol':PROTOCOL,'cohort':study['cohort'],'study_sha256':studysha,'upstream_sha256':upsha,'plan_sha256':plansha,'original_roster_receipt_sha256':originsha,
         'design_manifest_sha256':up['design_sources']['sha256'],'clusters':len(clusters),'family_multiplier':max(48,B),'units':len(units),
         'program':program(),'records':results,'geometry':geometry}
    order(up['issued_utc'],out['issued_utc']);save(output/'forecast.json',out);return out

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('study_sha');a.add_argument('plan_sha');a.add_argument('upstream_sha');a.add_argument('original_roster_sha');a.add_argument('output',type=Path)
    n=a.parse_args();r=issue(n.root,n.study_sha,n.plan_sha,n.upstream_sha,n.original_roster_sha,n.output);print(sha(n.output/'forecast.json'),len(r['records']))
