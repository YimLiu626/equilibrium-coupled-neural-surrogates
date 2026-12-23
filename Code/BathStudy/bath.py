"""Case constants from the native inputs, with no trained parameters."""
from pathlib import Path
import os,json,numpy as np
from prepare import D,W,B,DEV,FINAL,read,dump,sha
C=read(D/'nominal.json')
Tk=np.array([933.15,953.15,973.15,1000.15,1023.15])
Sk=np.array([.08,.10,.12])
FS=np.array([
 [.02916001523599,.02996359415521,.02935018171995],
 [.0373037487604,.03842226277865,.0399195596778],
 [.04660658633804,.04805375444436,.04989940706274],
 [.05522360262963,.05636478563743,.05846316014591],
 [.06286588704425,.06378954673254,.06577997304735]])
def properties(c):
    f=c['saturation_Fe_wt_percent']/100;f0=c['initial_Fe_mass_fraction']
    s=c['Si_wt_percent_on_Al_Si']/100
    T=c['temperature_C']+273.15;rho=c['density_kg_m3'];w=c['solid_mass_fractions']
    i=list(Tk).index(T);j=list(Sk).index(s)
    kt=(f-FS[i-1,j])/(T-Tk[i-1])
    b=(s*(1-w['FE'])-w['SI'])/(1-f)
    d=1 if b>0 else -1
    ms=(FS[i,j+d]-f)/(.02*d) if 0<=j+d<=2 else 0.
    theta=(f-f0)/kt;gain=kt/(w['FE']-f+ms*b)
    heat=(T-850.15+(473400+1000*(850.15-693.15))/1100)
    scale=heat/(953.15-850.15+(473400+1000*(850.15-693.15))/1100)*2373.244/rho
    return dict(T=T,s=s,f=f,f0=f0,si0=(1-f0)*s,rho=rho,kt=kt,b=b,ms=ms,theta=theta,
                gain=gain,wfe=w['FE'],wsi=w['SI'],wal=w['AL'],H=heat,scale=scale,
                z=theta/scale,J=gain*rho*scale,A=gain*rho)
P={i:properties(c) for i,c in C.items()}
def mesh():
    with np.load(D/'geometry.npz') as z:return z['volume'],z['xyz']
def data(i,k):
    assert i in DEV
    return np.load(D/'fields'/i/f'{k:02}.npy',mmap_mode='r')
def raw(i):
    assert i in DEV
    folder='dense_test' if i in ('R02','R08') else 'dense_dev'
    with np.load(B/'refinement_dec14'/folder/(C[i]['name']+'.npz')) as z:
        return z['data']
def sat(T,s):
    s=np.clip(s,.08,.12);T=np.clip(T,Tk[0],Tk[-1])
    j=(s>.1).astype('int32');i=np.clip(np.searchsorted(Tk,T)-1,0,3)
    u=(s-Sk[j])*50;v=(T-Tk[i])/(Tk[i+1]-Tk[i])
    return (1-u)*((1-v)*FS[i,j]+v*FS[i+1,j])+u*((1-v)*FS[i,j+1]+v*FS[i+1,j+1])
def eq(dt,df,ds,phi,p):
    fe=df+p['f0'];si=ds+p['si0']
    s=(si-p['wsi']*phi)/(1-fe-(1-p['wfe'])*phi)
    f=sat(dt+p['T'],s)+p['f']-sat(np.array(p['T']),np.array(p['s']))
    return (fe-f)/(p['wfe']-f)
def raw_fields(a):
    m=a[3].astype('f8')*a[4];n=a[5].astype('f8')
    h=np.maximum(0,m+np.minimum(n,0))
    return np.stack([h,np.maximum(n,0),np.maximum(-n,0)])
def skim():
    v,x=mesh()
    print('Nominal T, Si, gain, theta, thermal scale, scaled theta')
    for i,p in P.items():print(i,*[round(p[k],6) for k in ['T','s','A','theta','scale','z']])
    for k in [1,4,12,24,40]:
        print('time',k*5)
        for i in DEV:
            p=P[i];a=data(i,k);m=a[3]*a[4];q=np.maximum(m+a[5],0);u=m>1e-10
            vals=[v@m, v@q,v@np.maximum(a[5],0),v@np.maximum(-a[5],0),a[0].min(),(a[1]/p['f0']).min(),(a[1]/p['f0']).max(),np.max(abs(a[2]+a[1]*p['s'])),np.max(m),max(q),v@(a[6]*a[3])]
            print(i,' '.join(f'{v0:.5g}' for v0 in vals),u.sum(),(q>1e-6).sum())
    for k in [4,20,40]:
        print('anomalies scaled to R01 at t=',k*5)
        a=data('R01',k);b=data('R07',k)
        for field in [0,1,2]:
            print('field',field)
            for i in DEV[1:]:
                y=data(i,k)[field].astype('f8');z=a[field].astype('f8')
                for j in [np.ones(len(v),bool)] if field!=0 else [np.ones(len(v),bool),a[3]>1e-9]:
                    w=v*j;h=(w@(y*z))/(w@(z*z))
                    print(i,'slope',round(h,6),'err', round(((w@(h*z-y)**2)/(w@y**2))**.5,5),'rho or scale',round(P[i]['scale'] if field==0 else P[i]['f0']/P['R01']['f0'],5))
if __name__=='__main__':skim()
