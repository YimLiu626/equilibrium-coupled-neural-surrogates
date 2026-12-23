"""Conditional time PINN trained on observed knots, internal leave-knot tasks, and balances.
All derivatives with respect to physical time are evaluated analytically.
"""
from bath import *
from protocol import GRIDS
from anchors import loads
import torch, torch.nn as nn, time, argparse
from scipy.interpolate import CubicSpline, PchipInterpolator
def onset(times,Y,z):
    res=[]
    for y,p in zip(Y,z):
        nonzero=np.flatnonzero(y[:,0]>1e-10)
        if not len(nonzero):res.append(float(times[-1]));continue
        j=nonzero[0];root=np.sqrt(np.maximum(0,times))
        A=np.maximum.accumulate(y[:,4])
        t0=float(np.interp(p,A[:j+1],root[:j+1])**2)
        res.append(np.clip(t0,times[max(0,j-1)],times[j]-.02))
    return np.asarray(res)
def basis(s):
    return s*s*(3.-2.*s),s*(1.-s)**2,-s*s*(1.-s)
def deriv(s):return 6*s*(1-s),(1-s)*(1-3*s),s*(3*s-2)
def herm(y0,y1,dl,dr,x):
    a,b,c=basis(x)
    return y0+(y1-y0)*a+dl*b+dr*c
def herm_d(y0,y1,dl,dr,x):
    a,b,c=deriv(x)
    return (y1-y0)*a+dl*b+dr*c
def make(times,y,zc,query):
    # No query labels are used here. y contains only the given time knots.
    Q=np.array(query,dtype='f8');t=np.asarray(times,dtype='f8');t0=onset(t,y,zc)
    batch,n,dim=y.shape
    m,g,d,l=[y[:,:,a] for a in range(4)];net=g-d;turn=g+d
    v=CubicSpline(t,m,bc_type='natural',axis=1)(t,1)
    f=CubicSpline(t,net,bc_type='natural',axis=1)(t,1)
    h0=PchipInterpolator(t,turn,axis=1)(t,1)
    loc=np.searchsorted(t,Q,side='right').clip(1,n-1)-1
    ii,jj=loc,loc+1
    def A(x):return x[:,ii]
    def B0(x):return x[:,jj]
    def gather(x):return np.stack([A(x),B0(x)],-1)
    h=np.broadcast_to((t[jj]-t[ii])[None,:],(batch,len(loc)))
    s=(Q[None,:]-t[ii][None,:])/h
    # Per-knot scale, shared between the left and right interval derivative.
    peak=turn.max(1)[:,None]
    scale=np.maximum.reduce([np.abs(v),np.abs(net-l),.16*turn,.02*peak+np.zeros_like(v),np.zeros_like(v)+1e-7])
    grad=(net-l-v)/scale
    extra=np.maximum(t[None,:]-t0[:,None],0)
    X=np.stack([grad,(net-l)/scale,v/scale,np.tanh((turn-.25*scale)/scale),
                np.tanh(10*scale/(m+scale*2)),np.exp(-extra/30.),np.tanh(m/(peak*20+1e-8)),np.tanh(extra/40.)],-1)
    scl=np.maximum.reduce([A(scale),B0(scale),np.abs(B0(m)-A(m))/h])
    side=(B0(m)-A(m))/h
    Z=np.stack([(side-.5*(A(net-l)+B0(net-l)))/scl,(A(net-l)-B0(net-l))/scl,
               A(f)*h/scl,B0(f)*h/scl,A(grad),B0(grad),h/40.,
               np.exp(-A(extra)/25.),A(scale)/scl,B0(scale)/scl],-1)
    alive=Q[None,:]>t0[:,None]
    launch=(A(m)<1.e-10)&(B0(m)>1.e-10)
    age=np.maximum(t[jj][None,:]-t0[:,None],.02)
    r=np.clip((Q[None,:]-t0[:,None])/age,0.,1.)
    expo=np.clip(B0(net-l)*age/np.maximum(B0(m),1e-14),1.1,4.)
    # A non-negative start from a thermal threshold. Use a smoothly varying
    # local exponent. It leaves the observed end mass and its rate unchanged.
    dp=np.clip(2.55-expo,-.45,.9)
    power=r**expo*np.exp(-dp*(1.-r)**2)
    first_mass=B0(m)*power
    first_net=np.maximum(0,first_mass/age*(expo/np.maximum(r,1e-10)+2*dp*(1-r)*r))
    first_turn=B0(turn)*np.maximum(r,0.)**(expo-1)*np.exp(-dp*(1.-r)**2)
    dct=dict(X=X,Z=Z,lidx=ii,ridx=jj,S=scale,scl=scl,m=gather(m),net=gather(net),v=gather(v),
           f=gather(f),turn=gather(turn),h0=gather(h0),h=h,s=s,active=alive,launch=launch,
           first_mass=first_mass,first_net=first_net,first_turn=first_turn,l=A(l)*(1-s)+B0(l)*s,
           t0=t0,phase=np.broadcast_to(Q[None,:],s.shape))
    return {k:torch.from_numpy(np.array(a,copy=True)) for k,a in dct.items()}
class Kinetics(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        self.mass=nn.Sequential(nn.Linear(8,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1)).double()
        self.net=nn.Sequential(nn.Linear(10,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,2)).double()
        self.lin=nn.Linear(8,1,bias=False).double()
        self.lin2=nn.Linear(10,2,bias=False).double()
        for layer in [self.mass[-1],self.net[-1],self.lin,self.lin2]:
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:nn.init.zeros_(layer.bias)
    def forward(self,b,mode='neural'):
        x=b['s'];h=b['h'];m0,m1=b['m'].unbind(-1);n0,n1=b['net'].unbind(-1)
        v0,v1=b['v'].unbind(-1);f0,f1=b['f'].unbind(-1);w0,w1=b['turn'].unbind(-1);h0,h1=b['h0'].unbind(-1)
        if mode=='neural':
            ds=((self.mass(b['X'])+self.lin(b['X'])).squeeze(-1)*b['S'])
            ds0=ds[:,b['lidx']];ds1=ds[:,b['ridx']]
            r=(self.net(b['Z'])+self.lin2(b['Z']))*b['scl'][...,None]
            f0=f0+r[...,0]/h;f1=f1+r[...,1]/h
            v0=v0+ds0;v1=v1+ds1
        elif mode=='hermite':
            v0=n0;v1=n1
        mass=herm(m0,m1,v0*h,v1*h,x)
        dm=herm_d(m0,m1,v0*h,v1*h,x)/h
        net=herm(n0,n1,f0*h,f1*h,x)
        if mode=='hermite':net=dm+b['l']
        turn=herm(w0,w1,h0*h,h1*h,x)
        mask=b['launch']
        wr=lambda val,early:torch.where(b['active'],torch.where(mask,early,val),0.)
        mass=wr(mass,b['first_mass'])
        dm=wr(dm,b['first_net'])
        net=wr(net,b['first_net']+b['l'])
        turn=wr(turn,b['first_turn'])
        if mode=='neural':net=torch.where(mask & (x>=1-1e-13),n1,net)
        # Joint non-negativity. D cannot consume more than M over the relaxation time.
        available=mass.clamp_min(0.)
        rate=torch.maximum(net,-available)
        d=torch.minimum(((turn-rate)*.5).clamp_min(0.),available)
        g=(rate+d).clamp_min(0.)
        return torch.stack((available,g,d,g-d,dm),dim=-1)
def make_training(tag,names):
    y=loads(tag)[[DEV.index(i) for i in names]];z=np.array([P[i]['z'] for i in names])
    t=np.array(GRIDS[tag])*5
    examples=[]
    for step in ([2,3,4] if len(t)>9 else [2,3]):
        ids=np.unique(np.r_[np.arange(len(t))[::step],len(t)-1]);held=np.setdiff1d(np.arange(len(t)),ids)
        if len(held)==0:continue
        x=make(t[ids],y[:,ids],z,t[held])
        gt=torch.tensor(y[:,held,:3])
        examples.append((x,gt))
    grid=(t[:-1,None]+np.diff(t)[:,None]*np.linspace(0,1,9)[None,:]).ravel()
    coll=make(t,y,z,grid)
    return coll,examples
def train(tag,physics=True,steps=700,seed=230906,names=DEV,suffix=''):
    torch.set_num_threads(2);torch.manual_seed(seed)
    col,ex=make_training(tag,names)
    net=Kinetics()
    opt=torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    history=[];start=time.time()
    for it in range(steps):
        opt.zero_grad()
        b,gt=ex[it%len(ex)]
        y=net(b);m,g,d=gt.unbind(-1)
        # Only strictly interior observations of the training schedule are used for fit.
        mid=(~b['launch'])&b['active']
        taper=(1+(b['h']/40.).pow(4)).reciprocal()*mid
        assert mid.any()
        scale=((b['m'][...,1]-b['m'][...,0]).abs()+b['scl']*b['h']).clamp_min(.02)
        rel=(y[:,:,0]-m)/scale
        rate=(y[:,:,3]-g+d)/b['scl'].clamp_min(.002)
        fit=(((rel.square()*8+.06*rate.square())*taper).sum()/taper.sum().clamp_min(.0001))
        v=net(col)
        balance=(v[:,:,4]-v[:,:,3]+col['l'])/col['scl'].clamp_min(.002)
        coll=(balance.square()*(~col['launch'])*col['active']).mean()
        loss=fit+(1.2*coll if physics else 0.)
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.4)
        opt.step();sched.step()
        if it%150==0 or it==steps-1:history.append([it+1,float(fit.detach()),float(coll.detach()),float((v[:,:,4]-v[:,:,3]+col['l']).square().mean().sqrt().detach())])
    path=W/'models'/tag/('time_'+('pinn' if physics else 'control')+suffix+'.pt')
    path.parent.mkdir(exist_ok=True,parents=True)
    meta=dict(train=list(names),grid=GRIDS[tag],steps=steps,seed=seed,physics=physics,
              losses='step, within-grid data, scaled collocation residual MSE, rms dimensional closure kg/s',history=history)
    torch.save({'weights':net.state_dict(),**meta},path);dump(path.with_suffix('.json'),meta)
    print(tag,physics,'last',history[-1],round(time.time()-start,1),flush=True)
    return net
def restore(tag,physics=True,suffix=''):
    path=W/'models'/tag/('time_'+('pinn' if physics else 'control')+suffix+'.pt')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['grid']==GRIDS[tag] and ck['train']==list(DEV)
    net=Kinetics();net.load_state_dict(ck['weights']);net.eval()
    return net
@torch.no_grad()
def predict(tag,y,names,queries,kind='pinn',suffix=''):
    net=restore(tag,kind!='control',suffix)
    b=make(np.array(GRIDS[tag])*5,y,np.array([P[i]['z'] for i in names]),np.atleast_1d(queries))
    return net(b,mode='neural' if kind in ('pinn','control') else kind).cpu().numpy()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='all');p.add_argument('--steps',type=int,default=700)
    a=p.parse_args()
    for tag in (GRIDS if a.tag=='all' else [a.tag]):
        for physics in [True,False]:train(tag,physics,a.steps)
