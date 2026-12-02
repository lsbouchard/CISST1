"""Continue the five-site, two-oscillator junction at fixed microscopic parameters."""
import argparse
from pathlib import Path
from winding_transfer import ScatteringMap, Junction, reference_weight, average, record
from long_helix import save, ROOT


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sites",nargs="+",type=int,default=[39,60])
    p.add_argument("--levels",type=int,default=4)
    p.add_argument("--order",type=int,default=64)
    p.add_argument("--out",type=Path,default=ROOT/"data/long_helix_discrete.csv")
    a=p.parse_args()
    rows=[]
    for n in a.sites:
        m=Junction(sites=n)
        w=reference_weight()
        solver=ScatteringMap(m,a.levels,weight=w)
        r=record(m,a.levels,"extended","","%d"%a.order,average(solver,a.order),w)
        rows.append(dict(turns=m.turns,**r))
        save(a.out,rows)
        print(n,m.turns,r["P0"],r["D"],r["T"],flush=True)
