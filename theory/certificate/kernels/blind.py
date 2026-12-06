"""Issue one independent unit decision and its frozen bank-evaluation maps."""
from power import *
import argparse,hashlib,json,time
from pathlib import Path

HERE=Path(__file__).parent.resolve()
GAINS=HERE.parent/'p1_action_regret/inputs/gains.json'


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v)for k,v in x.items()}
    if isinstance(x,list):return [clean(v)for v in x]
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    if isinstance(x,(np.bool_,bool)):return bool(x)
    if isinstance(x,(np.integer,int)):return int(x)
    return x


def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def write_case(dest,out):
    blob=json.dumps(clean(out),sort_keys=True,allow_nan=False)+'\n'
    if dest.exists():
        if dest.read_text()!=blob:raise ValueError("existing decision changed")
    else:dest.write_text(blob)


def solve(tier,seed,mode,source,dest,chosen_gain=None,old_source=None):
    key=f'{tier}/{seed:02}'
    ell=source/'ellipsoids'/(key.replace('/','-')+'.json')
    model=json.loads(ell.read_text());elig=json.loads((source/'d0.json').read_text())
    roster=json.loads((source/'source_inventory.json').read_text())['units']
    keys=sorted(uid for uid,v in roster.items()if v['bundle']==key)
    gains=json.loads(GAINS.read_text())
    outdir=dest/mode/tier/f'{seed:02}'; outdir.mkdir(parents=True,exist_ok=True)
    old_ok=model['status']=='bounded'
    if old_ok:
        ff,uf,kk,uk=closed(model['rows'],mode,None)
        po=powers(ff,uf); oldparts=parts(po,kk,uk)
        pold,tail=old_tail(po,kk,uk)
    for uid in keys:
        arch=uid.split('/')[-4]
        for method in ('LR','DPC'):
            tm=time.monotonic()
            gain=gains[uid][method]
            z=outdir/(arch+'-'+method+'.json')
            blob={'unit':uid,'method':method,'gain_sha256':gain['seal_sha256'],'original_d0':elig[uid]['original_d0_status'],
                  'gain_status':gain['status'],'cluster':key,'level':mode,'source_ellipsoid_sha256':sha(ell),
                  'released':False,'strict_all_x':False}
            if not old_ok or elig[uid]['original_d0_status']!='complete' or gain['status']!='complete':
                blob['status']=model['status'] if not old_ok else 'source_ineligible'
                write_case(z,blob);continue
            f,u,k,dk=closed(model['rows'],mode,np.asarray(gain['gain'],float))
            pc=powers(f,u);cs=parts(pc,k,dk)
            gd,at,um=guard(pc)
            cert101=pricing(cs,oldparts,pold,pc,po,TAU)
            cert1=pricing(cs,oldparts,pold,pc,po,1.)
            g=schur(cert101)
            blob.update(status="priced",guard_proved=gd,guard_first_unproved=at,guard_norm_upper=um,
                        price_schur_upper=g,price_proved=g<=0.,old_tail_upper=pold,tail_lengths=tail,
                        released=bool(gd and g<=0.),finite_power_rows=len(pc[0])-1)
            maps={"N":pc[0],"E":pc[1],"M":pc[2]}
            for label,matrices in [('101',cert101),('100',cert1)]:
                if matrices is not None:
                    for name,val in zip(['ll','lh','ell','elh'],matrices):maps[label+'_'+name]=val
            target=z.with_suffix('.npz')
            if not target.exists():np.savez(target,**maps)
            blob['bank_maps_sha256']=sha(target)
            write_case(z,blob)
            print(key,arch,method,mode,round(time.monotonic()-tm,2),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('tier');ap.add_argument('--seed',type=int);ap.add_argument('--level',choices=['family','cluster'])
    ap.add_argument('--output',type=Path,default=HERE/'blind_results')
    args=ap.parse_args();start=time.monotonic()
    for seed in range(8) if args.seed is None else [args.seed]:
        for mode in [args.level] if args.level else ['family','cluster']:
            solve(args.tier,seed,mode,HERE,args.output)
    print("elapsed seconds",round(time.monotonic()-start,2),flush=True)

if __name__=="__main__":main()
