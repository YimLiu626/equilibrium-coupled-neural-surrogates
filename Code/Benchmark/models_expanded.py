from common_expanded import *
from reused_core import *
import itertools
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
import itertools
class Independent(KineticNN):
 def forward(self,z,c):
  a,b,u,w,k=self.net(z).unbind(-1)
  start,dq,dm,dn,q,n0,scale=c.unbind(-1)
  ma=start+a.sigmoid()*dq-2*b.sigmoid()*dm+.75*u.tanh()*dn
  rate=n0+2.5*k.tanh()*scale
  return F.relu(ma+w.sigmoid()*(q-rate-ma)),rate
def row_for(law,pe,da,target,anchors,t,arrays,ids=None):
 n=64;x,y=grid(n);a,b=carriers(n,pe,t);Et,raw,bound,theta=equilibrium(law,target,x,y,t,a,b)
 pairs=[]
 for amp in anchors:
  E=equilibrium(law,amp,x,y,t,a,b)[0]
  pairs.append((arrays[amp],E,amp))
 pairs.sort(key=lambda v:theta/v[2])
 (m1,E1,J1),(m2,E2,J2)=pairs
 J=target;z1,z2,zt=theta/J1,theta/J2,theta/J
 lam=(zt-z1)/(z2-z1)
 u1,u2,q1,q2=m1/J1,m2/J2,E1/J1,E2/J2
 fields=[u1,u2,q1,q2,Et/J,raw/J,np.zeros_like(x),Et/J,np.ones_like(x),
         np.full_like(x,lam),np.full_like(x,z2-z1),np.full_like(x,t),
         x-.5,y-.5,np.zeros_like(x),np.hypot(x-.5,y-.5)]
 data=np.stack(fields,-1).reshape(-1,16).astype('f4')
 return data if ids is None else data[ids]
def prepare(transfer=False):
 rng=np.random.default_rng(91573);groups=[];records=[]
 for law in (['L']if transfer else['L','K']):
  for pe in PES:
   for da in DAS:
    arr={}
    for amp in TRAIN:
     p=DATA/(key(law,pe,da,amp)+'.npz')
     with np.load(p)as z:arr[amp]=z['m']
     records.append(dict(file=p.name,sha256=sha(p)))
    for j,t in enumerate(TIMES[1:21],1):
     for low,target,high in itertools.combinations(TRAIN,3):
      ids=rng.integers(0,64**2,768)
      row=row_for(law,pe,da,target,[low,high],float(t),{a:v[j]for a,v in arr.items()},ids)
      row[:,6]=arr[target][j].ravel()[ids]/target
      if row[:,6].max()>1e-7:groups.append(row)
 data=np.stack(groups)
 dump(DATA/('training_transfer.json'if transfer else'training.json'),dict(records=records,groups=len(data),shape=list(data.shape),max_label_time=2.,heldout_amplitudes=TEST,seed=91573))
 return torch.from_numpy(data).to(DEVICE)
def fit_all():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 print("device",DEVICE,flush=True)
 weights=ROOT/'Weights';weights.mkdir(exist_ok=True)
 for transfer in [False,True]:
  a=prepare(transfer);z,c=inputs(a);print('Prepared',transfer,a.shape,flush=True)
  for seed in SEEDS:
   for kind in (['coupled']if transfer else['independent','penalty','coupled']):
    name=('Lonly_'if transfer else'joint_')+kind+'_'+str(seed)
    p=weights/(name+'.pt')
    if p.exists()and p.with_suffix('.json').exists():continue
    torch.manual_seed(seed);net=(KineticNN()if kind=='coupled'else Independent()).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.0045,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3600,eta_min=.00005)
    rng=torch.Generator(device='cpu');rng.manual_seed(seed)
    batch=torch.randint(len(a),(3600,8),generator=rng).to(DEVICE)
    factors=torch.tensor([.55,.72,1.,.48,.15,.7,.7,.12,.4],device='cuda')
    start=time.perf_counter();hist=[]
    for step in range(3600):
     idx=batch[step];rows=a[idx];pred=net(z[idx],c[idx])
     errs=location_loss(pred,rows)
     loss=(torch.log1p(720*errs)*factors).sum(-1).mean()
     if kind=='penalty':
      res=((pred[0]+pred[1]-rows[...,4])**2).mean(-1)/((rows[...,7]-rows[...,6])**2).mean(-1).clamp_min(2e-14)
      loss=loss+.72*torch.log1p(720*res).mean()
     opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1)
     opt.step();schedule.step()
     if step in[0,1199,2399,3599]:
      hist.append([step+1,float(loss.detach())]);print(name,hist[-1],flush=True)
    state={k:v.detach().cpu()for k,v in net.state_dict().items()};torch.save(state,p)
    dump(p.with_suffix('.json'),dict(seed=seed,kind=kind,training_laws=['L']if transfer else['L','K'],
       steps=3600,seconds=time.perf_counter()-start,history=hist,sha256=sha(p),draw_sha256=hashlib.sha256(batch.cpu().numpy().tobytes()).hexdigest()))
  del a,z,c;torch.cuda.empty_cache()
 print('ALL MODELS FROZEN',flush=True)
if __name__=='__main__':fit_all()


