import torch,torch.nn as nn,torch.nn.functional as F

def base_features(row):
    m,b,e,f,q,u,_,_,_,x,g,age=row.unbind(-1)
    # Normalized units of equilibrium-equivalent cooling.
    ref=(m+b+e+f+q+1.e-8)
    lin=(1-x)*m+x*b
    dq=q-(1-x)*e-x*f
    scaled=lambda a:a/ref
    signed=lambda a:a/(ref+a.abs())
    z=torch.stack([scaled(m),scaled(b),scaled(e),scaled(f),scaled(q),signed(u),
        (e-m)/(m+e+1e-8),(f-b)/(b+f+1e-8),x,1-x,
        torch.log(ref.clamp_min(1e-7))/8.,scaled(dq),
        ((m-b)/(m+b+1.e-8)),(e-f)/(e+f+1.e-8)],dim=-1)
    co=torch.stack([lin,dq,x*(1-x)*(m-b).abs(),x*(1-x)*((e-m).abs()+(f-b).abs()),q],-1)
    return z,co

def losses(pred,row,physical=True):
    m,n=pred;y=row[...,6];r=row[...,7]-y;w=row[...,8]
    def avg(a):return (w*a).mean(-1)
    l2m=avg((m-y).square())/avg(y.square()).clamp_min(2e-14)
    l2r=avg((n-r).square())/avg(r.square()).clamp_min(2e-14)
    em=(avg(m-y)/avg(y).clamp_min(1.e-7)).square()
    en=(avg(n-r)/avg(r.abs()).clamp_min(1.e-6)).square()
    el=avg((m-y).abs())/avg(y).clamp_min(1.e-6)
    return torch.stack([l2m,l2r,em,en,el.square()],-1)

def inputs(row):
    z,co=base_features(row[...,:12])
    r0=row[...,2]-row[...,0];r1=row[...,3]-row[...,1]
    curv=row[...,9]*(1.-row[...,9])
    z=torch.cat([z,row[...,12:15]*.5,row[...,15:16]*.5,
        (row[...,10:11]-.4)*10,
        ((r0-r1)/(r0.abs()+r1.abs()+1e-9)).unsqueeze(-1),
        torch.tanh((row[...,4:5]/(row[...,2:3]+1.e-8))),
        torch.tanh((row[...,4:5]-row[...,0:1])/(row[...,0:1]+1.e-8))],-1)
    ns=(1.-row[...,9])*r0+row[...,9]*r1
    ref=curv*(r0.abs()+r1.abs()+.01*row[...,4])
    return z,torch.cat([co,ns.unsqueeze(-1),ref.unsqueeze(-1)],dim=-1)

class KineticNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(22,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,5))
        nn.init.zeros_(self.net[-1].weight);self.net[-1].bias.data.copy_(torch.tensor([.9,-1.2,0.,0.,0.]))
    def forward(self,z,co):
        tau,c,u,w,k=self.net(z).unbind(-1)
        start,dq,dm,dn,q,n0,scale=co.unbind(-1)
        branch_m=start+tau.sigmoid()*dq-2*c.sigmoid()*dm+.75*u.tanh()*dn
        branch_r=q-(n0+2.5*k.tanh()*scale)
        # Smooth transition between concentration and rate representations.
        m=F.relu(branch_m+w.sigmoid()*(branch_r-branch_m))
        return m,q-m

def location_loss(output,data):
    m,r=output;y=data[...,6];n=data[...,7]-y;wt=data[...,8]
    def avg(a):return (wt*a).mean(-1)
    loss0=losses(output,data)
    g=n.relu();b=r.relu()
    total=avg(g).clamp_min(1e-7)
    eg=(avg(b-g)/total).square()
    moment=(((wt*(b-g)).unsqueeze(-1)*data[...,12:15]).mean(-2)/total[...,None]).square().sum(-1)
    # Joint signal from positive and negative regions; sparse local source matters.
    epos=avg((g-b).abs())/total
    w=avg((g-b).square())/avg(g.square()).clamp_min(1e-14)
    return torch.cat([loss0,torch.stack([eg,moment,epos.square(),w],-1)],-1)
