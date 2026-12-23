"""Construct consistent concentration and signed reaction fields from endpoint descriptors."""
from bath import *
from protocol import GRIDS
from anchors import loads
from local_net import Local,loadnet,features
from exposure import pair,material
import torch,time
from scipy.interpolate import CubicSpline,PchipInterpolator
def subset(k,allowed=DEV):
    mark=np.zeros(860626,dtype=bool)
    for i in allowed:
        a=data(i,k)
        mark|=(a[3]>4.e-12)|(a[5]>1.e-8)
    return np.flatnonzero(mark)
def selected(k,allowed=DEV):
    ix=subset(k,allowed)
    return ix,{i:material(i,k,ix) for i in allowed}
def weights(t,l,h,method):
    a,b,p=P[l],P[h],P[t]
    if method=='temperature':
        v=(p['T']-a['T'])/(b['T']-a['T']);return [1-v,v]
    a0='theta' if method in ['phase','root'] else 'z'
    sc='A' if a0=='theta' else 'J'
    v=(p[a0]-a[a0])/(b[a0]-a[a0])
    return [(1-v)*p[sc]/a[sc],v*p[sc]/b[sc]]
def hbd(m,n):
    d=np.maximum(-n,0.);return np.stack([np.maximum(m-d,0.),np.maximum(n,0.),d])
def fromhbd(y):return np.stack([y[0]+y[2],y[1]-y[2]])
def direct(t,a,b,A,B,method='phase'):
    ma=A[0]*P[a]['J'];mb=B[0]*P[b]['J'];na=(A[1]-A[0])*P[a]['J'];nb=(B[1]-B[0])*P[b]['J']
    w,v=weights(t,a,b,method)
    if method=='root':
        w0=(P[b]['theta']-P[t]['theta'])/(P[b]['theta']-P[a]['theta'])
        return fromhbd(P[t]['A']*(w0*np.sqrt(hbd(ma,na)/P[a]['A'])+(1-w0)*np.sqrt(hbd(mb,nb)/P[b]['A']))**2)
    return np.stack([w*ma+v*mb,w*na+v*nb])
@torch.inference_mode()
def nonlinear(k,t,a,b,A,B,model,pre=False):
    x,E,u=pair(a,b,t,A,B)
    u=np.ascontiguousarray(u);delta=P[b]['z']-P[a]['z']
    inp=np.stack([A[0],B[0],A[1],B[1],E,u,E,E,E,np.full_like(E,x),np.full_like(E,delta),np.full_like(E,k/40.)],-1)
    lin=(1-x)*A[0]+x*B[0]
    qlin=(1-x)*A[1]+x*B[1]
    # Pure algebraic carrier correction, no NN.
    mp=np.maximum(0.,lin+.85*(E-qlin))
    device=next(model.parameters()).device
    z,co=features(torch.as_tensor(inp,device=device))
    mm,rr=model(z,co)
    result={'local':np.stack([mm.cpu().numpy(),rr.cpu().numpy()])*P[t]['J'],
            'carrier':np.stack([mp,E-mp])*P[t]['J']}
    return result
def totals(y,v):
    v=v.astype('f8',copy=False);m=y[0].astype('f8');r=y[1].astype('f8')
    return np.array([np.sum(v*m),np.sum(v*np.maximum(r,0)),np.sum(v*np.maximum(-r,0))])
def score(y,p,v):
    a,b=totals(y,v),totals(p,v);m,g,d=a
    def norm(z):return np.sum(v*z.astype('f8')**2)**.5
    return np.array([(b[0]/m-1) if m>.02 else np.nan,norm(p[0]-y[0])/max(norm(y[0]),1e-15) if m>.02 else np.nan,
             norm(p[1]-y[1])/max(norm(y[1]),1e-15) if g>1.e-4 else np.nan, b[1]-b[2],g-d,(b[1]-b[2])-(g-d),
             b[0]-m,b[1]-g,b[2]-d,m,g,d,b[0],b[1],b[2]])
def pilot():
    torch.set_num_threads(3)
    v,x=mesh();clock=time.time();folder=W/'development';folder.mkdir(exist_ok=True)
    anchors=['R02','R03','R08','R09'];model=loadnet(W/'models/s05/inner_local.pt','cuda' if torch.cuda.is_available() else 'cpu')
    rows={}
    for k in range(1,41):
        ids,U=selected(k,anchors)
        for t in ['R01','R07']:
            z=data(t,k);actual=np.stack([z[3]*z[4],z[5]])[:,ids]
            for a,b in [('R02','R08'),('R03','R08')]:
                vals=nonlinear(k,t,a,b,U[a],U[b],model)
                for m in ['phase','root','scaled']:vals[m]=direct(t,a,b,U[a],U[b],m)
                for name,y in vals.items():
                    rows.setdefault(f'{t}_{a}_{b}_{name}',[]).append(score(actual,y,v[ids]))
        if k%10==0:print(k,round(time.time()-clock,1),flush=True)
    np.savez(folder/'pair_diagnostic.npz',**rows)
    for name,vals in rows.items():
        y=np.array(vals);m=y[:,9];n=y[:,4]
        def rms(a,b):return np.linalg.norm(a-b)/max(np.linalg.norm(b),1.e-12)*100
        print(name,'mass rms%, field%, rate%, net_l2%, M_l2%, E_l2%, sign_err',*[round(float(a),3) for a in [
            100*np.nanmean(y[:,0]**2)**.5,100*np.nanmean(y[:,1]),100*np.nanmean(y[:,2]),rms(y[:,3],n),rms(y[:,12],m),rms(y[:,3]+y[:,12],m+n),np.sum((y[:,3]*n<0)&(abs(n)>=1e-4))]],flush=True)
if __name__=='__main__':pilot()
