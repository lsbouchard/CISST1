"""Lead- and physical-spin-resolved scattering of one electron by two thermal modes."""
from dataclasses import replace
from pathlib import Path
import csv
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from junction_transport import Junction, ThermalBath
from momentum_transport import MomentumKernel

ROOT = Path(__file__).resolve().parents[1]


def reference_weight(epsilon=.4, temperature=.15):
    bath = ThermalBath.ohmic(.05,.5,60,temperature)
    return np.dot(bath.weights,2*bath.occupations+1)*np.tanh(epsilon/(2*temperature))


class ScatteringMap:
    def __init__(self, model, levels=4, epsilon=.4, sound_energy=1., temperature=.15, weight=1.):
        if not isinstance(levels,int) or levels < 2 or epsilon <= 0 or temperature < 0:
            raise ValueError("invalid oscillator parameters")
        self.model, self.epsilon = model, epsilon
        h, _ = model.operators()
        d, f = len(h), levels**2
        bath = ThermalBath((epsilon,),(1.,),temperature)
        if not np.isfinite(weight) or weight<0:
            raise ValueError("nonnegative spectral weight required")
        c,s = np.sqrt(weight)*MomentumKernel(model,bath,epsilon,sound_energy).vertices[0]
        x = sparse.diags((np.sqrt(np.arange(1,levels)),)*2,(-1,1),shape=(levels,levels))
        il = sparse.eye(levels)
        self.n = np.add.outer(np.arange(levels),np.arange(levels)).ravel()
        self.weights = ((self.n==0).astype(float) if temperature==0 else
                        np.exp(-self.n*epsilon/temperature))
        self.weights /= self.weights.sum()
        self.H = (sparse.kron(sparse.eye(f),h)+sparse.kron(sparse.diags(epsilon*self.n),sparse.eye(d))
                  +sparse.kron(sparse.kron(x,il),c)+sparse.kron(sparse.kron(il,x),s)).tocsc()
        self.ends = np.array([np.arange(f)[:,None]*d + offset + np.arange(2)
                              for offset in (0,d-2)])

    def evaluate(self, energy):
        """Probability matrices indexed by (exit port, outgoing z spin, incident z spin)."""
        n,w,ends = self.n,self.weights,self.ends
        result = np.zeros((2,2,2))
        inelastic = np.zeros_like(result)
        err = 0.
        for m in np.unique(n[w>0]):
            inc = np.where((n==m)&(w>0))[0]
            out_energy = energy+(m-n)*self.epsilon
            lead,gamma = self.model.embeddings(out_energy)
            sig = np.stack([lead[0,:,0,0],lead[1,:,-1,-1]])
            widths = np.stack([gamma[0,:,0,0].real,gamma[1,:,-1,-1].real])
            if widths[0,inc[0]]<=0:
                raise ValueError("incoming energy outside the propagating band")
            diag = np.full(self.H.shape[0],energy+m*self.epsilon,dtype=complex)
            diag[ends] -= sig[:,:,None]
            source = ends[0,inc].ravel()
            rhs = np.zeros((len(diag),len(source)),complex)
            rhs[source,np.arange(len(source))]=1.
            g = splu(sparse.diags(diag,format="csc")-self.H).solve(rhs)
            # Flux normalization and the incident wave in the reflection block.
            amp = -1j*np.sqrt(widths[:,:,None,None]*widths[0,inc[0]])*g[ends]
            amp[0,inc] += np.eye(len(source)).reshape(len(inc),2,len(source))
            a = amp.reshape(-1,len(source))
            err = max(err,float(np.linalg.norm(a.conj().T@a-np.eye(len(source)),ord=np.inf)))
            prob = abs(amp.reshape(2,len(n),2,len(inc),2))**2
            result += np.einsum("pfbis,i->pbs",prob,w[inc])
            inelastic += np.einsum("pfbis,f,i->pbs",prob,n!=m,w[inc])
        return result,inelastic,err


def summary(prob):
    kr = prob[1]
    tplus,tminus = kr.sum(axis=0)
    spin = kr[0]-kr[1]
    plus,minus = spin/[tplus,tminus]
    avg = (tplus+tminus)/2
    return dict(T=avg,T_plus=tplus,T_minus=tminus,P0=spin.sum()/(2*avg),
                P_plus=plus,P_minus=minus,D=(plus-minus)/2,
                charge_asymmetry=(tplus-tminus)/(2*avg),
                flip_asymmetry=(kr[0,1]-kr[1,0])/avg)


def average(solver, order):
    x,w = np.polynomial.legendre.leggauss(order)
    values = [solver.evaluate(1.+.4*v) for v in x]
    return (np.einsum("e,epba->pba",w/2,[v[0] for v in values]),
            np.einsum("e,epba->pba",w/2,[v[1] for v in values]), max(v[2] for v in values))


def record(model, levels, group, energy, order, result, weight):
    p,q,err = result
    if err>1e-9:
        raise ArithmeticError(f"probability conservation error: {err}")
    row = dict(group=group,sites=model.sites,chi=model.chi,winding=int(model.winding),
               zeta=model.zeta,eta=model.eta,weight=weight,levels=levels,E=energy,order=order,unitarity=err,**summary(p))
    for port,label in enumerate(("R","T")):
        for b,out in enumerate(("up","dn")):
            for a,inc in enumerate(("up","dn")):
                row[f"{label}_{out}_{inc}"] = p[port,b,a]
                row[f"{label}_exchange_{out}_{inc}"] = q[port,b,a]
    return row


def run():
    base = Junction(sites=5)
    rows = []
    weight = reference_weight()
    # The integration window is the interval between the reference lead chemical potentials.
    for winding in (True,False):
        for chi,zeta,eta in ((1,.15,.08),(-1,.15,.08),(1,0.,.08),(1,.15,0.)):
            model = replace(base,winding=winding,chi=chi,zeta=zeta,eta=eta)
            solver = ScatteringMap(model,5,weight=weight)
            rows.append(record(model,5,"beam","",24,average(solver,24),weight))
        model = replace(base,winding=winding)
        solver = ScatteringMap(model,5,weight=weight)
        for e in np.linspace(.6,1.4,41):
            rows.append(record(model,5,"energy",e,0,solver.evaluate(e),weight))
        for levels,order in ((4,24),(6,24),(5,48)):
            rows.append(record(model,levels,"resolution","",order,average(ScatteringMap(model,levels,weight=weight),order),weight))
        rows.append(record(model,5,"unit_weight","",24,average(ScatteringMap(model,5),24),1.))
        for sites in (9,13):
            m = replace(model,sites=sites)
            for levels,order in ((4,24),(5,48)):
                rows.append(record(m,levels,"length","",order,average(ScatteringMap(m,levels,weight=weight),order),weight))
    dest = ROOT/"data"
    dest.mkdir(exist_ok=True)
    with (dest/"winding_transfer.csv").open("w",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        if r["group"]!="energy":
            print(*(r[k] for k in ("group","winding","chi","sites","zeta","eta","levels","order","T","P0","D","charge_asymmetry","flip_asymmetry")),flush=True)
    plot(rows)
    make_table(rows)


def make_table(rows):
    lines=[]
    for r in rows:
        if r["group"]!="beam" or float(r["zeta"])!=.15 or float(r["eta"])!=.08:
            continue
        label="Winding" if int(r["winding"]) else "Fixed axis"
        values=[100*float(r[k]) for k in ("T_plus","T_minus","P_plus","P_minus","P0")]
        lines.append(f"{label} & {int(r['chi']):+d} & "+" & ".join(f"{v:.4f}" for v in values)
                     +f" & {float(r['D']):.5f}"+r" \\")
    dest=ROOT/"tables"
    dest.mkdir(exist_ok=True)
    (dest/"winding_transfer.tex").write_text("\n".join([
        r"\begin{table*}[t]",r"\caption{Spin and charge of the energy-averaged five-site beam. "
        r"Yields $T$ and conditional spin polarizations $P$ are in percent; $D_z$ is a fraction. "
        r"The fixed-axis control retains the indicated sign of the axial SOC component.}",
        r"\label{tab:beam}",r"\begin{ruledtabular}",r"\begin{tabular}{lrrrrrrr}",
        r"Texture & $\chi$ & $T(+1)$ & $T(-1)$ & $P(+1)$ & $P(-1)$ & $P(0)$ & $D_z$ \\",
        r"\hline",*lines,r"\end{tabular}",r"\end{ruledtabular}",r"\end{table*}",""]))


def plot(rows):
    from reciprocal_device import plt,METADATA
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.65),layout="constrained")
    for winding,label,color,ls in ((1,"Winding","#176854","-"),(0,"Fixed axis","#654184","--")):
        r = [v for v in rows if v["group"]=="energy" and v["winding"]==winding]
        e = [v["E"] for v in r]
        for ax,key,scale in zip(axes,("P0","D","T"),(100,1,1)):
            ax.plot(e,[scale*v[key] for v in r],ls,color=color,label=label,lw=1.6)
    for ax,yl,title in zip(axes,(r"$P_z(0)$ (%)",r"$D_z$",r"$T(0)$"),
                           ("(a) Generated spin","(b) Input memory","(c) Charge yield")):
        ax.set(xlabel=r"Incident energy $E/t_h$",ylabel=yl,title=title,xlim=(.6,1.4))
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
    # A common key outside the data axes keeps close charge curves visible.
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False,fontsize=8)
    (ROOT/"figures").mkdir(exist_ok=True)
    fig.savefig(ROOT/"figures/fig_winding_transfer.pdf",metadata=METADATA)
    plt.close(fig)


def reservoir_comparison():
    from junction_transport import energy_grid
    from momentum_transport import solve_momentum
    bath=ThermalBath.ohmic(.05,.5,60,.15)
    rows=[]
    for wind in (True,False):
        for zeta in (.15,0.):
            model=Junction(sites=5,winding=wind,zeta=zeta)
            obs=solve_momentum(model,bath,energy_grid(-5,9,.01)).observables()
            rows.append(dict(winding=int(wind),zeta=zeta,net_drain_rate=-obs["particle_into_right"],
                             P_net=obs["net_spin_per_particle_right"],P_extraction=obs["extraction_Pz_right"],
                             charge_balance=obs["charge_balance_relative"],spin_balance=obs["spin_balance"]))
    (ROOT/"data").mkdir(exist_ok=True)
    with (ROOT/"data/winding_reservoirs.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    for row in rows:
        print(row)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reservoirs",action="store_true",help="calculate the two-Fermi-lead reference")
    if parser.parse_args().reservoirs:
        reservoir_comparison()
    else:
        run()
