"""Run the archived E11 price loop on a released endpoint record and frozen member."""
from hashlib import sha256
import hashlib
import os
from pathlib import Path
import time

from pde_control.e10.platforms import design_initial, evaluation_initial
from pde_control.e10.models import load_model
from pde_control.records import file_hash

import reprice_core as w
import reprice_nonlinear as nl

np = w.np


def one(unit, model_path, model_sha256, body, plant, choices, cache_dir):
    if file_hash(model_path) != model_sha256:
        raise ValueError(f"The deployed member differs from its frozen SHA256: {unit}")
    pid, arch, tier, s = unit.split('/')[-4:]
    os.environ['W2_UNIT'] = '/'.join((pid,arch,tier,s))
    nl.CACHE_ROOT = cache_dir
    rd = body["controller_readings"]
    phases = {(event["kind"], event["method"]): event["payload"] for event in body["events"]}
    xx,xd,old = evaluation_initial(plant),design_initial(plant),plant.k_old
    assert len(xx)==256
    net = load_model(model_path,actions=len(plant.R),device='cpu')
    est = phases["estimate", ""]
    designs = {f"natural-{method.lower()}": phases["natural_design", method] for method in ("LR", "DPC")}
    designs.update({f"corrected-{method.lower()}": phases["corrected_design", f"corrected_{method}"]
                    for method in ("LR", "DPC")})
    models,khat = w.model_functions(plant,net,{'sealed_response':est if est['G'] is not None else None})
    if khat is None and est['estimated_old_gain'] is not None:
        khat = np.asarray(est['estimated_old_gain'])
    rows=[]
    cache={}
    def get(key, fn):
        if key not in cache:
            cache[key]=fn()
        return cache[key]
    for method,origin,name in choices:
        start=time.monotonic()
        gainphase=('natural' if origin=='natural_gain' else 'corrected')+'-'+method.lower()
        design=designs[gainphase]
        k,fall=w.gain_matrix(design,old)
        key=k.tobytes(); mo=models[name]
        z=dict(method=method,gain_source=origin,model=name,fallback_old=fall,
               gain_equal_old=np.array_equal(k,old),gain_sha256=hashlib.sha256(key).hexdigest(),
               design_status=design['status'],official={})
        if origin=='natural_gain' and name in ('native','corrected'):
            z['archived_ope_or_rho']=rd[method][{'native':'ope_design','corrected':'rho'}[name]].get('value')
        if mo is None:
            z['status']='missing_fitted_response'
        else:
            xk,cm,fail=get(('eval',name,key),lambda:w.trace(xx,k,mo,plant))
            x0,co,fail0=get(('eval',name,old.tobytes()),lambda:w.trace(xx,old,mo,plant))
            z.update(model_failure_step_K=fail,model_failure_step_old=fail0)
            if khat is not None:
                _,a,_=get(('ope',name,key),lambda:w.trace(xd,k,mo,plant))
                _,b,_=get(('ope',name,khat.tobytes()),lambda:w.trace(xd,khat,mo,plant))
                z.update(ope_candidate=a,ope_old_estimated=b,ope_ratio=a/b if a is not None and b and b>0 else None)
            if xk is None or x0 is None:
                z['status']='model_path_nonfinite'
            elif pid=='P1':
                pk=get(('P',key),lambda:w.matrices(plant,k));p0=get(('P',old.tobytes()),lambda:w.matrices(plant,old))
                m=cm+w.quad(xk[-1],pk[-1]);m0=co+w.quad(x0[-1],p0[-1])
                z.update(w.sum_price(w.linears(plant,k,xk,x0,pk,p0,mo),m,m0,w.quad(xx,pk[0]),w.quad(xx,p0[0])))
            else:
                z.update(nl.price(plant,k,xk,x0,cm,co,mo,get,name,key))
            if z.get('delta_M') is not None and z.get('ope_candidate') is not None and z.get('ope_old_estimated') is not None:
                z['E_ope_minus_matched']=z['ope_candidate']-z['ope_old_estimated']-z['delta_M']
        z['seconds']=time.monotonic()-start
        rows.append(z)
    if ('bank',os.environ['W2_UNIT']) in cache:
        cache[('bank',os.environ['W2_UNIT'])].db.close()
    return rows
