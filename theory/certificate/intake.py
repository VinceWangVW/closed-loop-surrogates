"""Custody checks and scientific adapters for observable records and staged releases."""
import csv, datetime as dt, hashlib, json, re, sys
from pathlib import Path
KERNELS=Path(__file__).resolve().parent/'kernels'
sys.path.insert(0,str(KERNELS))
from power import np
from independent_reprice import signature,VALUES

PROTOCOL='P1_logs_bank_safety_and_blind_direction_v1'
TASK={'plant':'P1-diagonal64-input3','old_feedback_support':3,'candidate_support':8,'cost_Q':'identity64','cost_R':'2e-5_identity3',
      'candidate_cost_steps':50,'continuation':'same_old_forever','guard_steps':400,'guard_ratio':10,'harm_ratio':'1.01','evaluation_count':256,
      'observed_output':'noisy_successor_reused_as_next_state','noise_model':'predictable_independent_Gaussian_constant_unknown_scale'}
MAIN={'LOG2','LOG3','LOG4','EP3'}
ARCH={'deeponet','fno','unet'}
HERE=Path(__file__).resolve().parent
def check(v,msg):
    if not v:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()
def stamp(x):
    t=dt.datetime.fromisoformat(x.replace('Z','+00:00'));check(t.tzinfo is not None,'time lacks offset');return t
def doc(p):
    return json.loads(p.read_bytes())
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x')as f:json.dump(x,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
def pin(p,h):
    check(isinstance(h,str)and re.fullmatch('[0-9a-f]{64}',h) and sha(p)==h,f'file digest differs: {p.name}')
    return doc(p)
def val(root,entry):
    check(isinstance(entry,dict) and entry.get('provenance'),'unattested authority source')
    p=(root/entry['path']).resolve()
    check(p==root.resolve() or root.resolve() in p.parents,'source outside supplied intake')
    check(sha(p)==entry['sha256'],'source hash differs: '+p.name)
    return p
def order(before,after):
    check(stamp(before)<stamp(after)<=dt.datetime.now(dt.timezone.utc),'invalid or unelapsed release sequence')
def program():
    return {str(p.relative_to(HERE)):sha(p)for p in [*sorted((HERE/'kernels').glob('*.py')),*[HERE/(n+'.py')for n in ['intake','predict','bank','grade','partial_score']]]}
def field(o,key):
    for k in key.split('/') if key else []:o=o[int(k)] if isinstance(o,list) else o[k]
    return o
def table(root,entry,role):
    p=val(root,entry);check(entry.get('role')==role,'wrong source role')
    if entry.get('format',p.suffix.lower()[1:])=='csv':
        with p.open(newline='',encoding='utf-8-sig')as f:r=list(csv.DictReader(f))
    else:
        r=field(doc(p),entry.get('rows_path',''));r=r if isinstance(r,list)else[r]
    cols=entry.get('fields')
    if role in ('design','roster'):
        block={'harmful','j','j_old','j_ref','truth_diverged','price_truth','per_initial_cost_truth','outcome','outcomes','guard_truth','cost_truth','evaluation_initial','y_clean','phi','gamma','gain_old_truth'}
        def unsafe(v):
            return(any(str(k).lower()in block or unsafe(x) for k,x in v.items()) if isinstance(v,dict) else
                   any(unsafe(x)for x in v if isinstance(x,(dict,list))) if isinstance(v,list) else False)
        check(not unsafe(r),'pre-outcome original table contains prohibited endpoints')
    if cols:r=[{k:field(row,v)for k,v in cols.items()}for row in r]
    return r
def flag(v):
    if v is None or v=='':return None
    if v in (True,'true','True','1',1):return True
    if v in (False,'false','False','0',0):return False
    raise ValueError('invalid boolean')
def frequency(tier):
    return {'LOG2':.0025,'LOG3':.0158,'LOG4':.04,'EP3':.0158}.get(tier)
def array(v):
    a=np.asarray(json.loads(v) if isinstance(v,str) else v)
    check(a.dtype.kind in 'fiu' and np.isfinite(a).all(),'invalid scientific array')
    b=a.astype('<f8',order='C',copy=True);check(np.array_equal(b.astype(a.dtype),a),'lossy binary64 cast')
    return b
def matrix(root,entry,role):
    p=val(root,entry);check(entry['role']==role,'array type does not match authorization')
    if entry.get('format')=='json': return array(field(doc(p),entry.get('key','')))
    if p.suffix.lower()=='.npy' or entry.get('format')=='npy':return array(np.load(p,allow_pickle=False))
    with np.load(p,allow_pickle=False)as obs:return array(obs[entry['key']])
def observation_digest(arrays):
    return hashlib.sha256(' '.join(signature(a,True) for a in arrays).encode()).hexdigest()
def split_data(root,entry):
    p=val(root,entry);check(entry['role']in('observed_train','observed_validation'),'wrong observational role')
    keys=entry.get('keys',{'q':'q','a':'a','y':'y'})
    check(set(keys)=={'q','a','y'} and all(k.split('/')[-1]!='y_clean' for k in keys.values()),'observed field mapping')
    if entry.get('format')=='json':
        j=doc(p);r=[array(field(j,keys[k]))for k in ('q','a','y')]
    elif entry.get('format')=='csv':
        with p.open(newline='')as f:rr=list(csv.DictReader(f))
        r=[array([json.loads(row[keys[k]])for row in rr])for k in ('q','a','y')]
    else:
        with np.load(p,allow_pickle=False)as obs:r=[array(obs[keys[k]])for k in ('q','a','y')]
    n=entry['paths']*entry['steps']
    check(r[0].shape==(n,64) and r[1].shape==(n,3) and r[2].shape==(n,64),'trajectory shape differs')
    if entry['steps']>1:
        check(np.array_equal(r[0].reshape(-1,entry['steps'],64)[:,1:],r[2].reshape(-1,entry['steps'],64)[:,:-1]),'trajectory ordering or observed successor differs')
    check(observation_digest(r)==entry['observed_semantic_sha256'],'observed coordinates differ from enrolled contents')
    return r
def seed_id(v):
    s=str(v).strip();check(bool(s) and s.lower() not in ('null','nan','none'),'missing base seed')
    if re.fullmatch(r'[+]?\d+(?:\.0+)?',s):return str(int(s.split('.')[0]))
    return s
def roster(root,studysha,plansha,upsha,originsha):
    study=pin(root/'study_release.json',studysha);up=pin(root/'upstream.json',upsha)
    check(study['program']==program() and study['protocol']==PROTOCOL,'different executable study')
    check(up.get('scientific_task')==TASK and up.get('authorized_observed_log_access') is True,'incompatible task or missing observed-data authority')
    check(up['cohort']==study['cohort'] and study['cohort']in ('historical_rehearsal','new_authorized'),'cohort mismatch')
    check(up['study_sha256']==studysha and up['plan']['sha256']==plansha,'plan/study binding')
    val(root,up['plan'])
    origin=pin(root/'original_roster_receipt.json',originsha)
    check(origin.get('plan_sha256')==plansha and up.get('original_roster_receipt_sha256')==originsha and
          origin.get('source_plan_membership_verified') is True and origin.get('role')=='original_complete_P1_enrollment'
          and bool(origin.get('custodian')),'original plan roster lacks external authorization')
    check(stamp(origin['issued_utc'])<=stamp(up['issued_utc']),'original enrolment arrived after upstream freeze')
    def identity_table(a):
        return [(str(x['unit']),str(x['cluster']),x['platform'],x['tier'],seed_id(x['base_seed']),x['architecture'])for x in a]
    native_plan_rows=identity_table(table(root,origin['original_roster'],'roster'))
    check(len(native_plan_rows)==len(set(native_plan_rows)),'original authority contains repeated enrollment')
    check(stamp(up['plan']['issued_utc'])<=stamp(up['issued_utc']),'plan chronology')
    order(study['issued_utc'],up['issued_utc'])
    check(all(up.get(k) is True for k in ['all_planned_P1_natural_units','base_seed_identity_verified','blind_and_complete','authoritative_original_sources']),'upstream plan or exposure unspecified')
    if up['cohort']=='new_authorized':
        check(up.get('fresh_base_seeds_verified')is True,'new seed proof missing')
        access=up.get('explicit_user_authorization',{})
        check(access.get('scope')=='new_P1_observed_inputs_only' and bool(access.get('source_reference')),'explicit future P1 access missing')
        order(study['issued_utc'],access['issued_utc'])
        check(stamp(access['issued_utc'])<=stamp(up['issued_utc']),'study data authority follows authenticated roster')
    r=table(root,up['roster'],'roster')
    check(set(identity_table(r))==set(native_plan_rows),'analysis roster differs from externally pinned original enrollment')
    check({seed_id(v)for v in up['target_base_seeds']}=={seed_id(v)for v in origin['target_base_seeds']},'changed original seed identity')
    us={};cs={};seen=set()
    for x in r:
        check(x['platform']=='P1' and x['architecture'] in ARCH,'outside declared natural P1')
        key=(x['tier'],seed_id(x['base_seed']),x['architecture']);check(key not in seen,'repeated plan cell')
        seen.add(key); uid=str(x['unit']);check(uid not in us,'duplicate natural unit')
        cluster=str(x['cluster']);pair=(x['tier'],seed_id(x['base_seed']))
        check(cluster not in cs or cs[cluster]==pair,'cluster index reused')
        cs[cluster]=pair;us[uid]={'unit':uid,'tier':x['tier'],'seed':seed_id(x['base_seed']),'cluster':cluster,'architecture':x['architecture']}
    check(len(set(cs.values()))==len(cs) and len(us)==3*len(cs),'missing backbone or inconsistent cluster')
    check(len(us)==up['planned_units']and len(cs)==up['planned_clusters'],'depleted roster')
    check(up['evaluation_bank_semantic_sha256']==VALUES['evaluation_initial'],'different target bank')
    return study,up,us,cs
def protected(x):
    if x is None:return None
    v=x.get('gain')
    if v is None or (isinstance(v,str) and v==''):return None
    g=array(v);check(g.shape==(3,64)and np.all(g[:,8:]==0.),'unsupported gain')
    return g
def records(root,entry,role,roster_keys):
    if entry is None:return {}
    xx=table(root,entry,role);out={}
    for row in xx:
        key=row.get('unit'),row.get('method')
        if key[0]not in roster_keys or key[1]not in ('DPC','LR'):continue
        out[key]=row if key not in out else {'unit':key[0],'method':key[1],'ambiguous_source_rows':True}
    return out
