"""Apply fixed maps to the formerly hidden 256-row task bank and issue a second seal."""
from intake import *
from score import bank_guard,bank_cost
def apply(root,forecastfile,fsha,authfile,ahash,out):
    f=pin(forecastfile,fsha);auth=pin(authfile,ahash)
    check(f['protocol']==PROTOCOL and f['program']==program() and auth['scope']=='bank_only' and auth['forecast_sha256']==fsha,'bank custody')
    order(f['issued_utc'],auth['issued_utc'])  # Checked before any bank source opens.
    x=matrix(root,auth['bank'],'evaluation_initial')
    check(x.shape==(256,64) and signature(x,True)==VALUES['evaluation_initial'] and hashlib.sha256(np.asarray(x,dtype='<f8',order='C').tobytes()).hexdigest()=='2d994d10b38872ff10b2b774c7c649114640778189d2a779a3bd5d6bc5d29641','official P1 bank differs')
    decisions=[]
    for row in f['records']:
        allow=strict=guard=None; upper=None
        if row['status']=='ready':
            mp=forecastfile.parent/row['maps']['file'];check(sha(mp)==row['maps']['sha256'],'issued map changed')
            with np.load(mp,allow_pickle=False)as data:
                guard=bool(row['whole_guard']) or bank_guard(data,x)[0]
                upper=bank_cost(data,x,'101',1.01);s=bank_cost(data,x,'100',1.)
                allow=bool(guard and upper is not None and upper<=0)
                strict=bool(guard and s is not None and s<0)
        elif row['status']in ('D0_invalid','unbounded_observed_set','design_failure_abstain','outside_primary'):allow=strict=False
        decisions.append({'unit':row['unit'],'method':row['method'],'allow':allow,'strict':strict,'guard':guard,'price_upper':upper})
    r={'issued_utc':utc(),'scope':'bank_decisions','cohort':f['cohort'],'protocol':PROTOCOL,'program':program(),
       'forecast_sha256':fsha,'authorization_sha256':ahash,'bank_semantic_sha256':signature(x,True),'rows':decisions}
    order(auth['issued_utc'],r['issued_utc']);save(out,r);return r
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('forecast',type=Path);a.add_argument('forecast_sha');a.add_argument('authorization',type=Path);a.add_argument('authorization_sha');a.add_argument('output',type=Path)
    n=a.parse_args();apply(n.root,n.forecast,n.forecast_sha,n.authorization,n.authorization_sha,n.output);print(sha(n.output))
