"""Pilot 11b: D1 capacity between K = 80 and 112 (see docs/PILOT_LOG.md). Run from the repo root."""
import sys,json; sys.path.insert(0,'scripts')
import pilots as P
from grnnn import train_gd
res=[]
for K in (80,88,96,104,112):
    st,p,s,th,tau,info=P.setup('d1',3,K)
    _,log=train_gd.train(p,st,s,th,tau,3e-3,3,0,max_steps=30000,stop_rule=False,optimizer='adam',target=-0.5)
    v=log['logF']; res.append({"K":K,"reason":log["reason"],"steps":len(v),"best":max(v),"final":log["final"],"max_drop":P.drops(v)[0],"kappa_eff":info["kappa_eff"]})
    print(res[-1],flush=True); P.save("11b",res)
