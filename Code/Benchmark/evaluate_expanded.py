from common_expanded import *
from models_expanded import KineticNN,Independent,inputs,row_for,DEVICE
import torch
def whole_equilibrium(law,pe,amp):
 x,y=grid(64);E=[];cap=[]
 for t in TIMES:
  a,b=carriers(64,pe,float(t));e,_,mx,_=equilibrium(law,amp,x,y,float(t),a,b);E.append(e);cap.append(mx)
 return np.array(E),np.array(cap)
def mass_targets(law,pe,da,amp):
 p=DATA/(key(law,pe,da,amp)+'_mass.npz')
 if p.exists():return np.load(p)['M']
 x,y=grid(64);M=0.;out=[M];lastE=0.;h=.005;z=-da*h
 p1,p2=np.expm1(z)/z,(np.expm1(z)-z)/z**2
 for j in range(1600):
  t=(j+1)*h;a,b=carriers(64,pe,t);E=equilibrium(law,amp,x,y,t,a,b)[0].mean()
  M=np.exp(z)*M+h*da*(p1*lastE+p2*(E-lastE));lastE=E
  if (j+1)%20==0:out.append(M)
 out=np.array(out);np.savez_compressed(p,M=out)
 return out
def project(m,cap,M,E):
 w=np.maximum(m,0)+1e-12*E
 lo=np.full(len(m),-40.);hi=np.full(len(m),40.)
 for j in range(50):
  mid=(lo+hi)*.5;v=np.minimum(cap,w*np.exp(mid[:,None,None])).mean((1,2))
  lo=np.where(v<M,mid,lo);hi=np.where(v>=M,mid,hi)
 out=np.minimum(cap,w*np.exp(((lo+hi)/2)[:,None,None]));out[M<1e-14]=0
 assert np.min(out)>=0
 return out
def scores(m,r,truth,E,da,cap):
 rt=da*(E-truth);active=truth.mean((1,2))>1e-7;active[0]=False
 norm=lambda a:np.sqrt((a*a).sum((1,2)))
 em=norm(m-truth)/np.maximum(norm(truth),1e-12)*100
 er=norm(r-rt)/np.maximum(norm(rt),1e-12)*100
 Eeq=norm(r-da*(E-m))/np.maximum(norm(rt),1e-12)*100
 A=r>1e-4;B=rt>1e-4
 iou=np.logical_and(A,B).sum((1,2))/np.maximum(np.logical_or(A,B).sum((1,2)),1)*100
 M=truth.mean((1,2));pm=m.mean((1,2))
 eM=(pm-M)/np.maximum(M,1e-12)*100
 N=rt.mean((1,2));pn=r.mean((1,2))
 nerr=np.linalg.norm(pn-N)/max(np.linalg.norm(N),1e-12)*100
 G=np.maximum(rt,0).mean((1,2));pg=np.maximum(r,0).mean((1,2))
 D=np.maximum(-rt,0).mean((1,2));pd=np.maximum(-r,0).mean((1,2))
 def summary(mask):
  ids=active&mask
  return dict(concentration=float(em[ids].mean()),rate=float(er[ids].mean()),iou=float(iou[ids].mean()),
      mass=float(np.sqrt((eM[ids]**2).mean())),equation=float(Eeq[ids].mean()))
 s=summary(np.ones(len(m),bool));s.update(early=summary(TIMES<=2),late=summary(TIMES>2),net=float(nerr),
   gross_precipitation=float(np.linalg.norm(pg-G)/np.linalg.norm(G)*100),
   gross_dissolution=float(np.linalg.norm(pd-D)/np.linalg.norm(D)*100),
   minimum_m=float(m.min()),minimum_liquid=float((cap-m).min()))
 curves=dict(mass=pm.tolist(),concentration=em[1:].tolist(),rate=er[1:].tolist(),iou=iou[1:].tolist(),eq=Eeq[1:].tolist(),
       G=pg.tolist(),D=pd.tolist(),truthM=M.tolist(),truthG=G.tolist(),truthD=D.tolist())
 return s,curves
def inference(net,rows,device=DEVICE):
 with torch.no_grad():
  rows=torch.from_numpy(rows).to(device);z,c=inputs(rows)
  ms=[];rs=[]
  for j in range(0,len(rows),32768):
   m,r=net(z[j:j+32768],c[j:j+32768]);ms.append(m.cpu().numpy());rs.append(r.cpu().numpy())
 return np.concatenate(ms),np.concatenate(rs)
def run():
 torch.set_num_threads(2)
 records=[];curves=[];selected={}
 # Freeze a hash list before accessing held-out labels.
 weights=sorted((ROOT/'Weights').glob('*.pt'));assert len(weights)==12
 dump(ROOT/'frozen_weights.json',{p.name:sha(p)for p in weights})
 for law in ['L','K']:
  for pe in PES:
   for da in DAS:
    arr={amp:np.load(DATA/(key(law,pe,da,amp)+'.npz'))['m']for amp in TRAIN}
    for amp in TEST:
     E,cap=whole_equilibrium(law,pe,amp);targetmass=mass_targets(law,pe,da,amp)
     # Only now read target concentrations for evaluation.
     with np.load(DATA/(key(law,pe,da,amp)+'.npz'))as q:truth=q['m'].astype('f8')
     low=max(a for a in TRAIN if a<amp);high=min(a for a in TRAIN if a>amp)
     pairs=([low,high],[.25,1.05])
     rows=[np.concatenate([row_for(law,pe,da,amp,pair,float(t),{a:v[j]for a,v in arr.items()})for j,t in enumerate(TIMES)])for pair in pairs]
     names=[]
     def record(name,m,r,seed=None):
      m=np.asarray(m,dtype='f8');r=np.asarray(r,dtype='f8')
      s,c=scores(m,r,truth,E,da,cap)
      records.append(dict(law=law,Pe=pe,Da=da,amplitude=amp,method=name,seed=seed,**s))
      curves.append(dict(law=law,Pe=pe,Da=da,amplitude=amp,method=name,seed=seed,**c))
      if law=='K'and pe==32 and da==2 and amp==.55:
       selected[(name,str(seed))]=np.stack([m,r]).astype('f4')
     # Raw interpolation in amplitude.
     low,high=pairs[0];w=(amp-low)/(high-low)
     m=(1-w)*arr[low]+w*arr[high]
     r0=[]
     for a in[low,high]:
      Ea,_=whole_equilibrium(law,pe,a);r0.append(da*(Ea-arr[a]))
     record('Linear',m,(1-w)*r0[0]+w*r0[1])
     ml=project(m,cap,targetmass,E);record('Linear + mass',ml,da*(E-ml))
     # Thermodynamic coordinate interpolation with target-equilibrium correction.
     theta=.1 if law=='L'else np.log(1.1);zs=sorted([theta/low,theta/high])
     # rows contain the same normalized reference and equilibrium representation as the net.
     row=rows[0];lam=row[:,9];m=amp*((1-lam)*row[:,0]+lam*row[:,1]+row[:,4]-((1-lam)*row[:,2]+lam*row[:,3]))
     m=np.maximum(m,0).reshape(truth.shape)
     record('Phase interpolation',m,da*(E-m))
     mp=project(m,cap,targetmass,E);record('Phase + mass',mp,da*(E-mp))
     for prefix in(['joint_','Lonly_']if law=='K'else['joint_']):
      kinds=['independent','penalty','coupled']if prefix=='joint_'else['coupled']
      for kind in kinds:
       for seed in SEEDS:
        p=ROOT/'Weights'/f'{prefix}{kind}_{seed}.pt'
        net=(KineticNN()if kind=='coupled'else Independent()).to(DEVICE)
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));net.eval()
        got=[inference(net,row)for row in rows]
        m=amp*(got[0][0]+got[1][0])/2;m=m.reshape(truth.shape)
        # q-u represents tau*r/J, not the physical rate for tau != 1.
        r=(da*amp*(got[0][1]+got[1][1])/2).reshape(truth.shape)
        name=({'independent':'Independent outputs','penalty':'Residual penalty','coupled':'Coupled outputs'}[kind])
        if prefix=='Lonly_':name='L-to-K transfer'
        record(name,m,r,seed)
        if kind=='coupled':
         mp=project(m,cap,targetmass,E)
         record('Coupled + mass'if prefix=='joint_'else'Transfer + mass',mp,da*(E-mp),seed)
        del net
     print('Scored',key(law,pe,da,amp),flush=True)
 dump(ROOT/'scores.json',records);dump(ROOT/'curves.json',curves)
 np.savez_compressed(ROOT/'selected_predictions.npz',**{'|'.join(k):v for k,v in selected.items()})
 summary=[]
 for law in['L','K']:
  methods=sorted(set(r['method']for r in records if r['law']==law))
  for method in methods:
   v=[r for r in records if r['law']==law and r['method']==method]
   means={k:float(np.mean([r[k]for r in v]))for k in['concentration','rate','mass','iou','equation','net','gross_precipitation','gross_dissolution']}
   means.update(law=law,method=method,n=len(v),late_concentration=float(np.mean([r['late']['concentration']for r in v])))
   summary.append(means);print(means,flush=True)
 dump(ROOT/'summary.json',summary)
 print('BENCHMARK EVALUATION COMPLETE',flush=True)
if __name__=='__main__':run()

