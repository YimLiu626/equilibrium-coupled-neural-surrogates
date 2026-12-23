"""Learn the change in local inventory as saturation shifts.
The phase target follows the same ternary law. All features come from endpoint fields.
"""
from bath import *
from itertools import product
import time
def material(i,k,ids=None):
    p=P[i];a=data(i,k)
    if ids is not None:a=a[:,ids]
    m=a[3].astype('f8')*a[4]/p['J']
    e=np.maximum(0,m+a[5]/p['J'])
    return np.stack((m,e,a[0]/p['scale'],a[1]/p['f0'],a[2]/p['s'])).astype('f4')
def pair(a,b,t,A,B):
    # A,B have channels normalized mass, equilibrium amount, normalized temperature, Fe and Si changes.
    pp,pq,p=P[a],P[b],P[t]
    x=(p['z']-pp['z'])/(pq['z']-pp['z'])
    f=(p['T']-pp['T'])/(pq['T']-pp['T'])
    m0,e0=A[0],A[1];m1,e1=B[0],B[1]
    dt=((1-f)*A[2]+f*B[2]).astype('f8')*p['scale']
    df=((1-f)*A[3]+f*B[3]).astype('f8')*p['f0']
    ds=((1-f)*A[4]+f*B[4]).astype('f8')*p['s']
    rho=p['rho']-.24*dt
    trial=np.maximum(0,((1-x)*m0+x*m1))*p['J']/rho
    sat_eq=eq(dt,df,ds,trial,p)
    ratio=sat_eq*rho/p['J']
    # Monotone implicit correction for small solvent shifts.
    E=np.maximum(0,ratio).astype('f4')
    # Corrected equilibrium after a first local update.
    prox=np.maximum(0,trial+(E-((1-x)*e0+x*e1))*.8*p['J']/rho)
    E=(np.maximum(0,eq(dt,df,ds,prox,p))*rho/p['J']).astype('f4')
    return float(x),E,ratio.astype('f4')
def enumerate_triples(allowed):
    sel0=[j for j in allowed if P[j]['T']<970];sel1=[j for j in allowed if P[j]['T']>990]
    return [(a,b,y) for a,b,y in product(sel0,sel1,allowed) if P[a]['z']<P[y]['z']<P[b]['z']]
def sample_training(k,vol,n=1536,allowed=DEV):
    # One random grid per endpoint pair and time. Sample proportional to
    # volume-weighted stock and reaction, not uniformly over empty cells.
    rng=np.random.default_rng(18490+k)
    masks=np.zeros(len(vol),bool)
    for i in allowed:
        a=data(i,k);m=a[3]*a[4]
        masks|=(m>3e-7)|(a[5]>3e-7)
    idx=np.flatnonzero(masks)
    if not len(idx):return []
    states={i:material(i,k,idx) for i in allowed}
    weights={}
    for i,(m,e,_,_,_) in states.items():
        r=np.abs(m-e)
        z=sum(vol[idx]*a/max(float(vol[idx]@a),1e-12) for a in [m,m*m,r,r*r,np.minimum(m+e,.0003)])
        weights[i]=z
    samples=[]
    for a,b,t in enumerate_triples(allowed):
        if states[t][0].max()<1e-7:continue
        p=weights[a]+weights[b]+2*weights[t];p/=p.sum()
        ids=rng.choice(len(p),size=n,replace=True,p=p)
        A=states[a][:,ids];B=states[b][:,ids];Y=states[t][:,ids]
        x,E,u=pair(a,b,t,A,B)
        cols=[A[0],B[0],A[1],B[1],E,u,Y[0],Y[1],vol[idx][ids]/p[ids],np.full(n,x),np.full(n,P[b]['z']-P[a]['z']),np.full(n,k/40)]
        samples.append((a,b,t,np.stack(cols,axis=-1).astype('f4')))
    return samples
def build():
    folder=D/'spatial_samples';folder.mkdir(exist_ok=True)
    v,x=mesh();t0=time.time()
    for k in list(range(8,41,8))+[q for q in range(1,41) if q%8]:
        file=folder/f'{k:02}.npz'
        if file.exists():continue
        rows=sample_training(k,v)
        np.savez(file,triples=np.asarray([a[:3] for a in rows]),sample=np.stack([a[3] for a in rows]))
        print(k,'triples',len(rows),'elapsed',round(time.time()-t0,2),flush=True)
if __name__=='__main__':build()
