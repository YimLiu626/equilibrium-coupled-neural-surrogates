from pathlib import Path
import torch,functools
import torch.nn as nn
import numpy as np
from graph_cuda import Kernel
HERE=Path(__file__).resolve().parent
CELLS=860626
@functools.lru_cache(1)
def geom():
    with np.load(HERE/'data/geometry.npz') as z:return z['volume'],z['xyz']
TFE=0.04781348567213732
A=0.325533861950956;B=.100504144768532;F=.0480537544443591
H_FEED=123.+(473400+157000)/1100.
RHO=2368.444


def equiv(y):
    """Unclipped concentration potential in kg/m3; inputs h,Fe deficit,Si increment,m."""
    h,f,s,m=y[:4]
    rho=RHO+.24*h
    phi=m/rho
    ds=(1.e-5*(s-f)+(.1*(1-A)-B)*phi)/(1-TFE+1.e-4*f-(1-A)*phi)
    beta=np.clip(h/20.,0.,1.)
    slope=np.where(ds>0,.092282630919+beta*(.0748648500075-.092282630919),.072358403316+beta*(.0559257009125-.072358403316))
    adj=-beta*(.04805375444436-.03842226277865)+slope*ds
    return rho*((TFE-F)-1.e-4*f-adj)/(A-F-adj)

def graph_arrays(t,geo,flux,mu,src,pr=.85,sc=.7,bias=1.,mix=0.,dt=.05,correct=0.,heat_scale=1.,s_scale=1.):
    v,x=geom()
    with np.load(geo)as g:a,b,ge=g['a'],g['b'],g['geometry']
    dim=ge[:,0]*np.maximum(abs(ge[:,1]),.4)**(-correct)
    viscosity=.5*(mu[a]+mu[b])
    a2=np.abs(flux)*np.float32(bias*.5)
    def diffuse(k):
        # Nonnegative edge weights with a central/upwind blend.
        return np.maximum(k-a2,0.)*(1-mix)+mix*k
    ht=diffuse((viscosity/np.float32(pr)+np.float32(86.5/1100))*dim)*np.float32(heat_scale)
    sp=diffuse((viscosity/np.float32(sc)+np.float32(3.2e-9*RHO))*dim)*np.float32(s_scale)
    coef=np.empty((len(a)*2,2),'f4')
    root=np.concatenate((a,b))
    j=np.concatenate((b,a))
    adv=np.maximum(np.concatenate((-flux,flux)),0.)
    coef[:,0]=adv+np.tile(ht,2)
    coef[:,1]=adv+np.tile(sp,2)
    mass=(RHO*v).astype('f4')
    coef/=mass[root,None]
    assert np.isfinite(coef).all() and np.min(coef)>=0.
    order=np.argsort(root,kind='stable')
    ptr=np.r_[0,np.cumsum(np.bincount(root,minlength=CELLS))].astype('i4')
    col=j[order]
    coef=coef[order]
    iron,feed=src[:,0]/RHO,src[:,1]/RHO
    den=np.add.reduceat(coef,ptr[:-1],axis=0)+(feed+iron)[:,None]
    inv=(1./(1.+np.float32(dt)*den)).astype('f4')
    rhs=np.column_stack([H_FEED*feed,1.e4*(TFE*(feed+iron)-iron),1.e5*(.1*TFE*feed-.1*(1-TFE)*iron),np.zeros(CELLS,'f4')])
    return [np.ascontiguousarray(x) for x in (ptr,col,coef,inv,rhs)]

class Stepper:
    def __init__(self,t,config,y,origin=None):
        self.t=t
        self.dt=config['dt'];self.sub=int(round(5./self.dt));self.jac=config['jacobi'];self.reaction=config['reaction']
        assert abs(5.-self.dt*self.sub)<1.e-7 and self.jac>=1
        self.kernel=Kernel(HERE/'rate_graph.cu','update')
        weights=['pr','sc','bias','mix','dt','correct','heat_scale','s_scale']
        if origin is None:raise ValueError('Missing transport state')
        arrays=graph_arrays(t,*origin,**{k:config[k] for k in weights})
        self.data=[torch.as_tensor(a,device='cuda')for a in arrays]
        self.cur=torch.as_tensor(np.ascontiguousarray(y.T,dtype='f4'),device='cuda')
        self.tmp1=torch.empty_like(self.cur)
        self.tmp2=torch.empty_like(self.cur)
        self.base=torch.empty_like(self.cur)
        # Keep initial state and all iterate arrays distinct under the restrict qualifier.
        if self.jac==1:ab=[(self.cur,self.tmp1)]
        else:
            ab=[(self.cur,self.tmp1)]
            for i in range(1,self.jac):
                ab.append((self.tmp2 if i%2==0 else self.tmp1,self.tmp1 if i%2==0 else self.tmp2))
        self.last=ab[-1][1]
        self.invoke=[self.kernel.bind(CELLS,CELLS,*self.data,self.base,x,z,self.dt,self.reaction)for x,z in ab]
        self._capture()
    def tick(self):
        self.base.copy_(self.cur)
        for q in self.invoke:q()
        self.cur.copy_(self.last)
    def _capture(self):
        # Use the nondefault stream under which the stepper was constructed.
        old=self.cur.clone()
        for j in range(3):self.tick()
        self.cur.copy_(old);torch.cuda.synchronize()
        self.g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g,stream=torch.cuda.current_stream()):
            for k in range(self.sub):self.tick()
        self.cur.copy_(old);torch.cuda.synchronize()
    def update(self):
        self.g.replay();torch.cuda.synchronize();self.t+=5
        y=self.cur.cpu().numpy().T.copy()
        assert np.isfinite(y).all() and y[3].min()>=0 and y[0].max()<12.
        return np.vstack((y,(np.maximum(equiv(y.astype('f8')),0)-y[3]).astype('f4')))

def inputs(hist,pred,lead,idx):
    v,x=geom()
    loc=x[idx];v0=v[idx]
    a,b,c,d=[q[:,idx]for q in hist]
    p=pred[:,idx];m,r=a[3],a[4];M,R=p[3],p[4]
    l=len(m)
    def same(t):return np.full(l,t,dtype='f4')
    def sg(z,t=1.):return np.arcsinh(z*t)
    def scaled(z):
        h,f,s,m,r=z[:5]
        return [h,f*.8,s*.4,sg(m,2),sg(r,40),sg(m,50)*.4,sg(r,2000)*.25,sg(h-.5,4)]
    z=[m,r,M,R,c[3],c[4]]
    # Keep coordinates and velocities in the same frame on opposite sides of the strip.
    sign=np.sign(loc[:,1])
    z+=scaled(p)+scaled(a)+scaled(c)+[
        sg(p[0]-a[0],3),sg(p[1]-a[1],3),sg(p[2]-a[2],5),
        sg(M-m,2),sg(R-r,50),sg(m-b[3],4),sg(r-b[4],80),sg(m-c[3],2),sg(r-c[4],40),
        sg(c[3]-d[3],3),sg(c[4]-d[4],60),sg(a[0]-c[0],4),sg(a[1]-c[1],5),
        sg(a[5],25),sg(sign*a[6],25),sg(a[7],25),sg(a[8],1),
        sg(a[5]-c[5],50),sg(sign*(a[6]-c[6]),50),sg(a[7]-c[7],50),sg(a[8]-c[8],3),
        (loc[:,0]+1.5)/2.,abs(loc[:,1]),loc[:,2],np.log(v0*1.e4)*.5,
        np.maximum(np.abs(loc[:,1])-.45,0),np.maximum(np.abs(loc[:,0]+1.5)-.3,0),np.maximum(np.abs(loc[:,2]+.75)-.35,0),
        same(np.log1p(lead/10)),same(1-np.exp(-lead/15)),same(lead/70)]
    return np.asarray(z,dtype='f4').T.copy()

class LagNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.register_buffer('mu',torch.zeros(n))
        self.register_buffer('sigma',torch.ones(n))
        self.layers=nn.Sequential(nn.Linear(n-6,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
    def forward(self,x):
        m,r,M,R,b,s=x[:,:6].unbind(1)
        features=((x[:,6:]-self.mu[6:])/self.sigma[6:]).clamp(-5,5)
        a,c,e,g=self.layers(features).unbind(1)
        # Mixing between the new and last known states, with a signed, support-scaled residual.
        amp=.16*(m+M)+.5*torch.abs(m-M)+.18*torch.abs(m-b)
        band=.28*(torch.abs(r)+torch.abs(R))+.45*torch.abs(r-R)+.25*torch.abs(r-s)
        mass=torch.relu(M+torch.sigmoid(a-1.7)*(m-M)+torch.tanh(e)*amp)
        rate=R+torch.sigmoid(c-1.)*(r-R)+torch.tanh(g)*band
        # Nonnegative equilibrium and suspended inventories; the reaction time is 1 s.
        rate=torch.maximum(-mass,rate)
        return mass,rate

def features(u,hist,p,lead,idx):
    a=inputs(hist,p,lead,idx)
    return np.column_stack([a,np.full(len(a),u-2,dtype='f4'),np.full(len(a),np.log(u/2.),dtype='f4'),
                            np.full(len(a),lead*u/100.,dtype='f4')])

def fix(guess,thermal,coating,v,dt,previous,net0,method):
    M,R=guess
    h=thermal[0];mg,rg=thermal[3:]
    # Dense positive and negative reaction sites are distinct. Use the transport step for the total redissolution.
    P=np.maximum(R,0)
    B=np.maximum(-R,0)
    G=v@P
    D0=v@B
    graph_loss=np.maximum(-rg,0)
    D=v@graph_loss
    assert G>0 and D0>0 and D>0
    if method=='proportional':
        loss=B*(D/D0)
    elif method=='tail':
        # Borrow weak redissolution downstream while retaining locally resolved peaks.
        idle=np.maximum(mg+rg,0.)<=1.e-6
        w=np.maximum(graph_loss-B,0.)*(P==0)*idle
        if v@w<1.e-10:w=B
        loss=B+w*((D-D0)/(v@w)) if D>D0 else B*(D/D0)
    elif method=='graph':
        loss=graph_loss*(P==0)
        loss*=D/(v@loss)
    elif method=='blend':
        raw=graph_loss*(P==0)
        loss=.5*B*(D/D0)+.5*raw*(D/(v@raw))
    else:raise KeyError(method)
    # The nonnegative part M-B and the 1 s relaxation bound permit a sign-preserving adjustment.
    support=np.maximum(M-B,0)
    s=v@support
    # Include the coating withdrawal L. The source fields are kg/(m^3 s), so L = sum V * takeoff * m/rho.
    w=v*coating/(2368.444+.24*h)
    scale=(previous+.5*dt*(net0+G-D-w@loss)-D)/(s+.5*dt*(w@support))
    assert scale>0
    mass=scale*support+loss
    rate=P-loss
    L=w@mass
    net=G-D-L
    err=v@mass-previous-.5*dt*(net+net0)
    assert abs(err)<1.e-8 and np.min(mass+rate)>-1.e-12 and abs(v@np.maximum(-rate,0)-D)<1.e-9
    return np.stack([mass,rate]),dict(M=float(v@mass),G=float(G),D=float(D),N=float(G-D),L=float(L),B=float(D0),error_kg=float(err),scale=float(scale))

def turnover(a):
    m,g,d=a[-1]
    n=a[:,1]-a[:,2]
    ratio=abs(g-d)/max(g+d,1e-12)
    return float(ratio),float(n[-1]),float(np.median(np.diff(n[-4:]))/5)

def rate(history,h,style='decay',scale=1.,limit=30.):
    ratio,n,b=turnover(history)
    t=np.clip((-n/b if n*b<0 else limit)*scale,2.5,limit)
    if style=='fixed':return np.zeros_like(h)
    if style=='linear_mass':return n*np.ones_like(h)
    if style=='fixed_rate':return n*np.exp(-h/limit)
    if style=='decay':return n*np.exp(-h/t)
    if style=='ramp':return n*np.maximum(1.-h/t,0.)
    raise KeyError(style)

def project_fields(ym,ylag,vol,withdrawal,thermal,G0,D0,net,Mprev,Nprev,dt=5.):
    raw_m,raw_r=ym
    g=np.maximum(raw_r,0.)
    b=np.maximum(-raw_r,0.)
    # Retain the predicted gross rate. Rescale dissolution proportionally to achieve the required net rate.
    assert abs(vol@g-G0)<3e-6 and G0>net and D0>0 and abs(vol@b-D0)<3e-6
    negative=b*((vol@g-net)/(vol@b))
    support=np.maximum(raw_m-b,0.)
    take=vol*withdrawal/(2368.444+.24*thermal)
    a=(Mprev+.5*dt*(Nprev+net-take@negative)-vol@negative)/(vol@support+.5*dt*(take@support))
    assert a>0
    mass=support*a+negative;rate=g-negative
    loss=take@mass;new=net-loss;M=vol@mass
    residual=M-Mprev-.5*dt*(Nprev+new)
    assert abs(residual)<1.e-8 and abs(vol@rate-net)<1e-9 and np.min(mass)>=0. and np.min(mass+rate)>-1.e-10
    return np.stack([mass,rate]).astype('f4'),dict(M=float(M),G=float(vol@g),D=float(vol@negative),N=float(net),L=float(loss),
        error_kg=float(residual),scale=float(a),change_D=float(vol@negative-D0))
