"""Archived E.4 exact-rational counterexample kernel."""
from fractions import Fraction as F


def r2():
    # The model's feedback is inferred by pricing three initial actions, interpolating the
    # scalar quadratic and minimizing it. True deterministic rollouts use exact fractions.
    report={}
    for orient in (1,-1):
        bh=(0,F(1,2),orient)
        ah=(0,0,2+orient)
        def nominal(v):
            return 1+v**2+sum((ai+bi*v)**2 for ai,bi in zip(ah,bh))
        y0,ym,yp=nominal(0),nominal(-1),nominal(1)
        second=(yp+ym-2*y0)
        k=-(yp-ym)/(2*second)
        # two state-action charges, then zero state.
        x,u=(F(1),F(0),F(0)),k
        prices=[]
        for t in range(3):
            v=u*x[0]
            prices.append(sum(a*a for a in x)+v*v)
            x=(F(0),x[0]/2+v,2*x[0])
        report[str(orient)]={"gain":str(k),"true_stage_costs":list(map(str,prices)),"total":str(sum(prices))}
    assert [report[k]["total"] for k in ("1","-1")]==["269/36","1973/324"]
    return report


