"""Bank-level exact finite continuation values under the frozen checked nonlinear dynamics."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from pde_control.e10.platforms import evaluation_initial
from pde_control.e10.platforms.evaluation import _checked_step
import numpy as np
from pde_control.e3.l1.evaluation import _old_tail
from reprice_core import H,stage,sum_price,clean

def code_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

class BankValues:
    """One database per unit. Every scalar binds a policy, complete state bank and prefix."""
    def __init__(self,plant,unit):
        self.plant=plant
        self.step,self.diag=_checked_step(plant)
        site=CACHE_ROOT/str(unit)/(code_hash()+'.sqlite')
        site.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(site,timeout=60)
        self.db.execute('CREATE TABLE IF NOT EXISTS bank(k TEXT PRIMARY KEY,v REAL,reason TEXT,tail_steps INT,converged INT,elapsed REAL)')
        self.used=0;self.hit=0;self.new=0;self.n_tail=0;self.max_tail=0;self.not_converged=0

    def __call__(self,x,k,nsteps):
        self.used+=1
        assert len(x)==256
        h=hashlib.sha256()
        h.update(k.tobytes());h.update(nsteps.to_bytes(2,byteorder='big'));h.update(np.ascontiguousarray(x).tobytes())
        key=h.hexdigest()
        present=self.db.execute('select v,reason,tail_steps,converged from bank where k=?',(key,)).fetchone()
        if present is not None:
            self.hit+=1
            val,reason,tail_steps,converged=present
        else:
            self.new+=1
            start=time.monotonic();total=0.
            reason=None if np.isfinite(x).all() else 'nonfinite_start'
            for j in range(nsteps):
                if reason:break
                total+=stage(x,k,self.plant)
                x=self.step(x,x@k.T)
                if not np.isfinite(x).all() or not np.isfinite(total):
                    reason=f'nonfinite_true_prefix_step_{j+1}'
            val=None;tail_steps=None;converged=None
            if reason is None:
                tail,tail_steps,converged=_old_tail(x,true_step=self.step,Q=self.plant.Q,R=self.plant.R,old_gain=self.plant.k_old)
                val=total+np.mean(tail)
                if not np.isfinite(val):reason='nonfinite_true_tail';val=None
            self.db.execute('insert or replace into bank values(?,?,?,?,?,?)',(key,val,reason,tail_steps,converged,time.monotonic()-start))
            self.db.commit()
        if tail_steps is not None:
            self.n_tail+=1;self.max_tail=max(tail_steps,self.max_tail);self.not_converged+=not converged
        return val,reason

def price(plant,k,xk,x0,cm,co,mo,get,name,key):
    # w2_price exports the canonical W2 UNIT through the standalone worker argument.
    # Derive the same key for an in-process custom call through optional env override.
    import sys
    unit=os.environ.get('W2_UNIT') or next(z for z in sys.argv[1:] if z.startswith(plant.platform_id+'/'))
    bank=get(('bank',unit),lambda:BankValues(plant,unit))
    start=(bank.used,bank.hit,bank.new,bank.not_converged)
    step,diag=_checked_step(plant)
    old=plant.k_old
    xx=evaluation_initial(plant)
    initK,r1=bank(xx,k,H);init0,r2=bank(xx,old,H)
    tailK,r3=bank(xk[-1],old,0);tail0,r4=bank(x0[-1],old,0)
    jmk=cm+tailK if tailK is not None else None
    jm0=co+tail0 if tail0 is not None else None
    direct=dict(J_F_K=initK,J_F_old=init0,J_M_K=jmk,J_M_old=jm0,
                true_candidate_failure=r1,true_old_failure=r2,model_candidate_tail_failure=r3,model_old_tail_failure=r4)
    if None not in (jmk,jm0):
        direct['delta_M']=jmk-jm0
    if None not in (initK,init0):
        direct['delta_F']=initK-init0
    if 'delta_M' in direct and 'delta_F' in direct:
        direct['D']=direct['delta_M']-direct['delta_F']
    if any(reason is not None for reason in (r1,r2,r3,r4)):
        direct['status']='direct_endpoint_nonfinite'
        return direct
    previous_K,previous_0=initK,init0;series=[];query_max=np.zeros(3)
    discrepancies=np.zeros(2);comparisons=0
    for t in range(H):
        x=xk[t];z=x0[t];u=x@k.T;uc=x@old.T;a0=z@old.T
        y=step(x,u);anchor=step(x,uc);y0=step(z,a0)
        h=mo(x,uc)-anchor;h0=x0[t+1]-y0;e=xk[t+1]-y;d=e-h
        if not all(np.isfinite(a).all() for a in (h,h0,d,y,y0)):
            direct.update(status='counterfactual_query_nonfinite',first_unavailable_step=t)
            break
        query_max=np.maximum(query_max,[np.max(np.abs(d)),np.max(np.abs(h)),np.max(np.abs(h0))])
        if name in ('B_response','B_state'):
            native_u=plant.true_step(x,u);native_c=plant.true_step(x,uc)
            discrepancies=np.maximum(discrepancies,[np.max(np.abs(native_u-y)),np.max(np.abs(native_c-anchor))])
            comparisons+=len(x)
        # Bellman identity for base y = F(x,Kx): V_(t+1)(y)=V_t(x)-L_K(x).
        # V_t(x_t) was priced on its own original 256-state bank on the previous iteration.
        bK=previous_K-stage(x,k,plant);b0=previous_0-stage(z,old,plant)
        n=H-t-1
        # Explicit model endpoints avoid subtraction-created changes to floating point banks.
        proposals=[('K_response_first',y+d,k),('K_anchor_own',y+h,k),('K_anchor_old',y+h0,k),
                   ('K_model_next',xk[t+1],k),('old_model_next',x0[t+1],old)]
        vals=[]
        for label,start_x,policy in proposals:
            v,reason=bank(start_x,policy,n)
            if reason:
                direct.update(status='counterfactual_continuation_nonfinite',first_unavailable_step=t,failed_bank=label,failed_bank_reason=reason)
                break
            vals.append(v)
        if len(vals)!=5:break
        vd,vh,vh0,ve,ve0=vals
        A=vd-bK;Bx=vh-vh0;Bw=(vh0-bK)-(ve0-b0);Q=(ve-vh)-(vd-bK)
        series.append([A,Bx,Bw,Q])
        previous_K,previous_0=ve,ve0
    direct.update(defined_stages=len(series),query_max_d_hk_h0=query_max,
                  query_refinement=diag(),historical_base_checked_max_at_candidate_and_old=discrepancies if comparisons else None,
                  base_checked_rows=2*comparisons,
                  banks_requested=bank.used-start[0],banks_reused=bank.hit-start[1],banks_new=bank.new-start[2],
                  tail_numerical_stop_at_cap=bank.not_converged-start[3],tail_max_over_unit_so_far=bank.max_tail)
    if len(series)==H:
        direct.update(sum_price(dict(finite=np.asarray(series),query_max=query_max),jmk,jm0,initK,init0))
    return direct
