from common_expanded import *
from reference_expanded import solve_group
out=read(DATA/'reference_verification.json')
h=.005;da=8.;eq=.6;v=.2
z=-da*h
for j in range(round(2/h)):v=np.exp(z)*v+da*h*np.expm1(z)/z*eq
truth=eq+(.2-eq)*np.exp(-da*2)
out['uniform_error']=abs(v-truth)
cfg,frames,_,qa=solve_group(32.,dt=.0025,end=2.)
checks=[]
for j,(law,da,amp)in enumerate(cfg):
 with np.load(DATA/(key(law,32.,da,amp)+'.npz'))as z:old=z['m'][:21].astype('f8')
 fine=frames[j].astype('f8')
 err=np.linalg.norm((old-fine).reshape(21,-1),axis=1)/np.maximum(np.linalg.norm(fine.reshape(21,-1),axis=1),1e-12)
 mask=fine.mean((1,2))>1e-7
 checks.append(dict(law=law,Da=da,amplitude=amp,mean=float(err[mask].mean()),terminal=float(err[-1])))
out.update(refinement=checks,refined_QA=qa)
dump(DATA/'reference_verification.json',out)
print('Uniform error',out['uniform_error'],'max mean refinement error',max(v['mean']for v in checks),flush=True)

