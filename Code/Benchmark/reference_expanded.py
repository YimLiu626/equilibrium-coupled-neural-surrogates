from common_expanded import *
def phi(z):
 return np.expm1(z)/z,(np.expm1(z)-z)/(z*z)
def solve_group(pe,n=64,dt=.005,end=8.,save=.1):
 x,y=grid(n);L=symbol(n,pe)
 a0=1+.04*np.cos(2*np.pi*x)+.02*np.cos(2*np.pi*y)
 b0=1+.03*np.sin(2*np.pi*(x+y))
 af,bf=np.fft.fft2(a0),np.fft.fft2(b0)
 cfg=[(law,da,amp)for law in ['L','K']for da in DAS for amp in AMPS]
 da=np.array([c[1]for c in cfg])[:,None,None]
 Z=(L[None]-da)*dt;expz=np.exp(Z);p1,p2=phi(Z)
 def eqs(t):
  a=np.fft.ifft2(af*np.exp(L*t)).real;b=np.fft.ifft2(bf*np.exp(L*t)).real
  Es={}
  for law in ['L','K']:
   for amp in AMPS:Es[(law,amp)]=equilibrium(law,amp,x,y,t,a,b)[0]
  return np.stack([Es[(law,amp)]for law,_,amp in cfg])
 m=np.zeros((len(cfg),n,n));mf=np.fft.fft2(m)
 E=eqs(0);Ef=np.fft.fft2(E)
 frames=[m.astype('f4')];hist=[np.zeros((len(cfg),4))];maxbal=0.;minimum=0.
 stride=round(save/dt);steps=round(end/dt)
 for j in range(steps):
  t=(j+1)*dt;En=eqs(t);Enf=np.fft.fft2(En)
  nxt=expz*mf+dt*da*(p1*Ef+p2*(Enf-Ef))
  mass_from_ode=(np.exp(-da[:,0,0]*dt)*mf[:,0,0].real/n**2
     +dt*da[:,0,0]*(p1[:,0,0].real*E.mean((1,2))+p2[:,0,0].real*(En-E).mean((1,2))))
  maxbal=max(maxbal,float(np.max(np.abs(nxt[:,0,0].real/n**2-mass_from_ode))))
  mf=nxt;E,Ef=En,Enf
  if (j+1)%stride==0:
   m=np.fft.ifft2(mf).real;minimum=min(minimum,float(m.min()))
   r=da*(E-m)
   frames.append(m.astype('f4'))
   hist.append(np.stack([m.mean((1,2)),np.maximum(r,0).mean((1,2)),np.maximum(-r,0).mean((1,2)),E.mean((1,2))],axis=1))
 assert minimum>=-2e-10,(pe,minimum)
 return cfg,np.array(frames).swapaxes(0,1),np.array(hist).swapaxes(0,1),dict(minimum=minimum,maximum_balance_residual=maxbal)
def verify():
 rows=[]
 for n in [32,64,128]:
  L=symbol(n,8.);x,y=grid(n);da=2.;omega=np.pi;k=2*np.pi
  lam=L[1,0];B=da*.2/(da-lam-1j*omega)
  exact0=.5+np.real(B*np.exp(1j*k*x))
  for h in [.04,.02,.01,.005]:
   z=(L-da)*h;p1,p2=phi(z);expz=np.exp(z);mf=np.fft.fft2(exact0)
   E=.5+.2*np.cos(k*x)
   for j in range(round(2/h)):
    t=(j+1)*h;En=.5+.2*np.cos(k*x-omega*t)
    mf=expz*mf+h*da*(p1*np.fft.fft2(E)+p2*np.fft.fft2(En-E));E=En
   got=np.fft.ifft2(mf).real;truth=.5+np.real(B*np.exp(1j*(k*x-omega*2)))
   contB=da*.2/(da+k*k/8+1j*(k-omega))
   cont=.5+np.real(contB*np.exp(1j*(k*x-omega*2)))
   rows.append(dict(n=n,dt=h,semidiscrete_error=float(np.linalg.norm(got-truth)/np.linalg.norm(truth)),
       continuum_error=float(np.linalg.norm(got-cont)/np.linalg.norm(cont))))
 # Spatially uniform exact relaxation.
 da=8.;h=.005;initial=.2;eq=.6
 got=eq+(initial-eq)*np.exp(-da*2)
 exact=eq+(initial-eq)*np.exp(-da*2)
 dump(DATA/'reference_verification.json',dict(forced_mode=rows,uniform_error=abs(got-exact),scheme='ETD2 with exact Fourier diagonalization of a conservative central-FV operator'))
 print('Reference verification',rows[-1],flush=True)
def run():
 verify();manifest=[]
 for pe in PES:
  needed=[DATA/(key(law,pe,da,amp)+'.npz')for law in['L','K']for da in DAS for amp in AMPS]
  if all(p.exists()for p in needed):
   for p in needed:manifest.append(dict(file=p.name,sha256=sha(p)))
   continue
  start=time.perf_counter();cfg,frames,hist,qa=solve_group(pe)
  for j,(law,da,amp)in enumerate(cfg):
   p=DATA/(key(law,pe,da,amp)+'.npz')
   if p.exists():
    with np.load(p)as old:assert np.array_equal(old['m'],frames[j]),p.name
   else:np.savez_compressed(p,m=frames[j],hist=hist[j],times=TIMES,Pe=pe,Da=da,amplitude=amp,law=law)
   manifest.append(dict(file=p.name,sha256=sha(p),**qa))
  print('Generated Pe',pe,'seconds',round(time.perf_counter()-start,2),'QA',qa,flush=True)
 dump(DATA/'manifest.json',manifest)
 print('REFERENCE COMPLETE',len(manifest),flush=True)
if __name__=='__main__':run()

