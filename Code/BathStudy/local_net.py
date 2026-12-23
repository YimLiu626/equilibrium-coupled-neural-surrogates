"""Small feed-forward kinetic closure with a nonnegative inventory and phase constraint."""
from bath import *
from protocol import GRIDS
import torch,torch.nn as nn,torch.nn.functional as F,time,argparse
from exposure import pair,material
def features(row):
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
class Local(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(14,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3))
        nn.init.zeros_(self.net[-1].weight);self.net[-1].bias.data.copy_(torch.tensor([.6,-1.2,0.]))
    def forward(self,z,coeff):
        tau,curve,lag=self.net(z).unbind(-1)
        lin,dq,dm,dn,q=coeff.unbind(-1)
        mass=F.relu(lin+torch.sigmoid(tau)*dq-2*torch.sigmoid(curve)*dm+.8*torch.tanh(lag)*dn)
        rate=q-mass
        return mass,rate
def losses(pred,row,physical=True):
    m,n=pred;y=row[...,6];r=row[...,7]-y;w=row[...,8]
    def avg(a):return (w*a).mean(-1)
    l2m=avg((m-y).square())/avg(y.square()).clamp_min(2e-14)
    l2r=avg((n-r).square())/avg(r.square()).clamp_min(2e-14)
    em=(avg(m-y)/avg(y).clamp_min(1.e-7)).square()
    en=(avg(n-r)/avg(r.abs()).clamp_min(1.e-6)).square()
    el=avg((m-y).abs())/avg(y).clamp_min(1.e-6)
    return torch.stack([l2m,l2r,em,en,el.square()],-1)
def getarrays(tag,held=(),device='cpu'):
    rows=[];keys=[];times=[]
    for k in GRIDS[tag][1:]:
        with np.load(D/'spatial_samples'/f'{k:02}.npz') as s:
            for a,b in zip(s['triples'],s['sample']):
                rows.append(b);keys.append(tuple(a));times.append(k)
    data=torch.from_numpy(np.stack(rows)).to(device)
    ind=[q for q,a in enumerate(keys) if not any(k in a for k in held)]
    test=[q for q,a in enumerate(keys) if a[-1] in held and not set(a[:2])&set(held)]
    assert ind
    return data,keys,ind,test
def metrics(agg):
    return ((agg.mean(0).sqrt()*100).detach().cpu().numpy()).round(4).tolist()
def train(tag,held=(),steps=1200,seed=21071,device='cuda',name='fit'):
    torch.manual_seed(seed);torch.set_num_threads(3)
    if not torch.cuda.is_available():device='cpu'
    x,keys,indices,test=getarrays(tag,held,device)
    tr=torch.as_tensor(indices,device=device)
    z,co=features(x);net=Local().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=5e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    weights=torch.tensor([1.,.42,1.5,.5,.25],device=device)
    t0=time.time();history=[]
    for step in range(steps):
        batch=tr[torch.randint(tr.numel(),(8,),device=device)]
        mse=losses(net(z[batch],co[batch]),x[batch])
        # Robust log penalty, equal weight per constituent pseudo-query.
        loss=(torch.log1p(mse*500)*weights).sum(-1).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.0)
        opt.step();sched.step()
        if (step+1)%400==0 or step in [0,steps-1]:
            with torch.no_grad():
                v=losses(net(z,co),x)
                r=dict(step=step+1,train=metrics(v[tr]),seconds=round(time.time()-t0,3))
                if test:r.update(held=metrics(v[test]))
                print(tag,held,r,flush=True);history.append(r)
    root=W/'models'/tag;root.mkdir(exist_ok=True,parents=True)
    fp=root/(name+'_local.pt')
    torch.save(dict(state={k:v.cpu() for k,v in net.state_dict().items()},tag=tag,grid=GRIDS[tag],
               train=[i for i in DEV if i not in held],omitted=list(held),steps=steps,seed=seed),fp)
    obj=dict(tag=tag,grid=GRIDS[tag],ntr=len(tr),steps=steps,seed=seed,held=list(held),history=history,
        columns=['stock spatial rel L2 rms pct','net spatial rel L2 rms pct','stock rel RMS pct','net/turnover RMS pct','stock L1 relative rms pct'],scores={})
    with torch.no_grad():
        for pair0 in sorted(set(keys)):
            idx=[j for j,k in enumerate(keys) if k==pair0]
            if not set(idx).issubset(set(indices+test)):continue
            raw0=x[idx]
            ml=co[idx,:,0];e=raw0[:,:,2]*(1-raw0[:,:,9])+raw0[:,:,3]*raw0[:,:,9]
            mm=F.relu(co[idx,:,0]+.85*co[idx,:,1])
            obj['scores']['-'.join(pair0)]={'network':metrics(v[idx]),'secant':metrics(losses((ml,e-ml),raw0)),'local_equil':metrics(losses((mm,raw0[:,:,4]-mm),raw0))}
    dump(fp.with_suffix('.json'),obj)
    return fp
def loadnet(p,device='cpu'):
    state=torch.load(p,map_location='cpu',weights_only=True)
    model=Local();model.load_state_dict(state['state']);model.to(device);model.eval()
    return model
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--tag',default='s05');a.add_argument('--inner',action='store_true')
    a.add_argument('--steps',type=int,default=1500);a.add_argument('--seed',type=int,default=21071)
    opt=a.parse_args()
    for tag in (GRIDS if opt.tag=='all' else [opt.tag]):
        train(tag,['R01','R07'] if opt.inner else [],steps=opt.steps,name='inner' if opt.inner else 'fit',seed=opt.seed)
