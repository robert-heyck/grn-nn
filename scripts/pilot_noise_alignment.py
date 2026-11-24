"""Pilot 13b: alignment of TF effects with the mismatch (see docs/PILOT_LOG.md). Run from the repo root."""
# For each regulator i: alignment of its output column J_i with the mismatch, (J_i.d_e)^2/(|J_i|^2 tau^2) averaged
# over environments; noise in i helps only if this exceeds about 1. Also random-column reference.
import sys; sys.path.insert(0,'scripts')
import pilots as P, torch
from grnnn import model, train_gd
for mode,K,dt,g in ((2,8,8,1.),(2,16,8,1.),(1,4,8,1.)):
    st,p,s,th,tau,_=P.setup('full',mode,K,dt=dt,gamma=g)
    q,_=train_gd.train(p,st,s,th,tau,1e-2,mode,0,max_steps=3000,stop_rule=False,optimizer='adam')
    with torch.no_grad():
        x=model.regulators_forward(q,st,s); h=model.output_inputs(q,st,x); d=(model.outputs(h)-th)
        slope=torch.sigmoid(-h)  # d x_out / d h
        W=q['W'][st.n_reg:]*st.mask[st.n_reg:]
        J=slope[:,:,None]*W[None]                # direct effect of TF i on outputs, (K,G,R)
        num=((J*d[:,:,None]).sum(1)**2).mean(0); den=((J**2).sum(1)*tau**2).mean(0)
        a=(num/den.clamp(min=1e-30)).cpu(); ok=den.cpu()>1e-6
        dg2=((d/tau)**2).mean().item()
        print(mode,K,dt,g,'| per-TF alignment: max',round(float(a[ok].max()),3),'median',round(float(a[ok].median()),4),'| mean_g d_g^2/tau^2 (no-alignment value)',round(dg2,4),'| n TF with >1:',int((a[ok]>1).sum()),'| top eigenvalue',round(float((torch.linalg.svdvals(d.double()/tau)**2/K)[0]),2),flush=True)
