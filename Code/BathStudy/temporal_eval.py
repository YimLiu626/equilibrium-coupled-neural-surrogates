"""Reporting only. No reference trajectories are exposed in time_op.train."""
from bath import *
from anchors import loads
from protocol import GRIDS
from time_op import predict
from scipy.interpolate import CubicSpline,PchipInterpolator
import torch
def metrics(a,pr,t):
    y,g,d=a.T;x,G,D=pr[:,:3].T;act=y>=.02;n=g-d;net=G-D
    strong=np.abs(n)>=.0001
    l2=lambda p,s:100*float(np.linalg.norm(p-s)/max(np.linalg.norm(s),1e-14))
    rms=lambda p:float(np.mean(p**2)**.5) if len(p) else None
    w0=np.flatnonzero(g>=1e-4);w=np.flatnonzero(G>=1e-4)
    return dict(n=len(t),num_mass=int(act.sum()),mass_rms_pct=100*rms((x[act]-y[act])/y[act]) if act.any() else None,
       mass_l2_pct=l2(x,y),max_early_kg=float(np.max(abs(x[~act]-y[~act]),initial=0.)),G_l2_pct=l2(G,g),
       D_l2_pct=l2(D,d),net_l2_pct=l2(net,n),net_rms_g_s=1000*rms(net-n),strong=int(sum(strong)),
       direction_errors=int(np.sum((n*net<=0)&strong)),direction_error_times_first5=t[(n*net<=0)&strong][:5].tolist(),
       onset=float(t[w[0]]) if len(w) else None,reference_onset=float(t[w0[0]]) if len(w0) else None)
def methods(tag,y,names,query):
    times=5*np.array(GRIDS[tag])
    out={}
    for meth in ['cubic','pchip','hermite','control','pinn']:
        if meth=='cubic':x=np.maximum(CubicSpline(times,y[:,:,:3],bc_type='natural',axis=1)(query),0.)
        elif meth=='pchip':x=np.maximum(PchipInterpolator(times,y[:,:,:3],axis=1)(query),0.)
        else:x=predict(tag,y,names,query,kind=meth)
        out[meth]=x
    return out
def validate(tag):
    torch.set_num_threads(2)
    y=loads(tag);times=5*np.arange(41);sel=~np.isin(times,np.array(GRIDS[tag])*5)
    out={};t=np.arange(4001)*.05
    actual=np.stack([raw(i)[:,1:4] for i in DEV])
    ff=loads('s05')
    for method,arr in methods(tag,y,DEV,t).items():
        mismatch=np.max(abs(arr[:,100*np.array(GRIDS[tag]),:3]-y[:,:,:3]))
        assert mismatch<1.e-6,(method,mismatch)
        newtime=~np.isin(np.arange(len(t)),100*np.array(GRIDS[tag]))
        hidden={i:metrics(a[newtime],b[newtime],t[newtime]) for i,a,b in zip(DEV,actual,arr)}
        off={i:metrics(a[sel,:3],b[::100][sel],times[sel]) for i,a,b in zip(DEV,ff,arr)} if np.any(sel) else {}
        out[method]=dict(dense_hidden=hidden,omitted5=off)
        z=lambda tab,key:'%.3f'%np.mean([r[key] for r in tab.values()]) if tab else '-'
        print(tag,method,'coarse (mass,n_L2)',z(off,'mass_rms_pct'),z(off,'net_l2_pct'),
              'dense hidden (mass, gen, net, wrong)',*[z(hidden,k) for k in ['mass_rms_pct','G_l2_pct','net_l2_pct','direction_errors']],flush=True)
    dump(W/'dev_scores'/(tag+'_time.json'),out)
if __name__=='__main__':
    for g in GRIDS:validate(g)
