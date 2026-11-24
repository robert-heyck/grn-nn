"""Pilot 10b: can noise help? Mismatch per output direction (see docs/PILOT_LOG.md). Run from the repo root."""
# Noise along an output direction u raises log F (small noise) only if mean_e (d_e.u)^2 > tau^2.
# Print the largest eigenvalue of mean_e d_e d_e^T / tau^2 and the largest single-gene value.
import sys; sys.path.insert(0,'scripts')
import pilots as P, torch
from grnnn import model, train_gd, fitness
def crit(st,p,s,th,tau):
    with torch.no_grad():
        d=(model.forward(p,st,s)-th).double()/tau
        ev=torch.linalg.svdvals(d)**2/len(d)
        return {"logF":round(float(-(d**2).sum(1).mean()/2),3),"top_eigenvalue":round(float(ev[0]),3),"second":round(float(ev[1]),3) if len(ev)>1 else None,"max_single_gene":round(float((d**2).mean(0).max()),4)}
for mode,K,dt,g in ((2,4,2,.5),(2,16,2,.5),(3,16,2,.5),(2,16,3,1.),(2,64,2,.5)):
    st,p,s,th,tau,info=P.setup('full',mode,K,dt=dt,gamma=g)
    a=crit(st,p,s,th,tau)
    q,log=train_gd.train(p,st,s,th,tau,.01 if mode<3 else 1e-3,mode,0,max_steps=1500,stop_rule=False,optimizer='adam')
    print(f"mode{mode} K={K} delta/tau={dt} gamma={g} kappa_eff={info['kappa_eff']:.2f} clipped={info['clipped_fraction']:.2f}\n   start {a}\n   after 1500 Adam steps {crit(st,q,s,th,tau)}",flush=True)
