"""Frozen snapshot features from two temperatures. Each file depends only on k."""
from bath import *
from spatial import selected,weights,direct,hbd,fromhbd,totals
from exposure import pair
from local_net import features,loadnet
from protocol import GRIDS
import torch,time
BANK=W/'operator_cache'
# Low and high anchors with adjacent equivalent thresholds. Other compositions
# enter the measured carrier and the learned shared map; no 700 C CFD input.
PAIRS=[('R01','R07'),('R02','R08')]
def cache(k):
    path=BANK/'by_time'/f'{k:02d}.npz'
    if path.exists():return
    assert k>0
    path.parent.mkdir(exist_ok=True,parents=True)
    idx,U=selected(k)
    # Normalized T and element deviations. Composition correction enters phi_eq explicitly.
    low=np.mean([U[i][2:] for i in DEV[:3]],axis=0)
    high=np.mean([U[i][2:] for i in DEV[3:]],axis=0)
    packed={'ids':idx.astype('i4'),'low':low,'high':high}
    for i in DEV:packed[i]=U[i][:2]
    tmp=path.with_suffix('.writing.npz');np.savez(tmp,**packed);os.replace(tmp,path)
def unpack(k):
    with np.load(BANK/'by_time'/f'{k:02d}.npz') as g:return {key:g[key] for key in g.files}
def drive(t,Z):
    p=P[t];f=(p['T']-953.15)/47.
    env=(1.-f)*Z['low']+f*Z['high']
    dt,df,ds=[a.astype('f8')*b for a,b in zip(env,[p['scale'],p['f0'],p['s']])]
    rho=p['rho']-.24*dt
    # Shared baseline chemical potential. Solve the solvent ratio with current inventory.
    def equilibrium(m):
        phi=m/rho
        return np.maximum(eq(dt,df,ds,phi,p)*rho,0.)
    return equilibrium,rho,df+p['f0'],ds+p['si0']
def baseinfo(t,Z,k):
    a,b=DEV[FINAL.index(t)],DEV[FINAL.index(t)+3]
    results={n:direct(t,a,b,Z[a],Z[b],n).astype('f4') for n in ('temperature','phase','root')}
    E,rho,fe,si=drive(t,Z)
    pairset=[]
    for l,h in PAIRS:
        A,B0=Z[l],Z[h];x=(P[t]['z']-P[l]['z'])/(P[h]['z']-P[l]['z'])
        lin=(1-x)*A[0]+x*B0[0];qlin=(1-x)*A[1]+x*B0[1]
        pairset.append((l,h,x,lin,qlin))
    m0=(pairset[0][3]+pairset[1][3])*(.5*P[t]['J'])
    q0=(pairset[0][4]+pairset[1][4])*(.5*P[t]['J'])
    e0=E(m0)
    mp=np.maximum(m0+.85*(e0-q0),0.)
    e1=E(mp)
    mc=np.maximum(m0+.85*(e1-q0),0.)
    ec=E(mc)
    results['carrier']=np.stack([mc,ec-mc]).astype('f4')
    return results,pairset,ec,rho,fe,si
def exact_for_rate(t,N,Z,niter=4):
    el,_,_,_=drive(t,Z);m=np.maximum(-N,0.)
    for j in range(niter):m=np.maximum(0.,el(m)-N)
    return np.stack([m,el(m)-m])
@torch.inference_mode()
def neural(t,k,models,Z,pairset,E):
    # Reuse the same endpoint features for independent schedules which include k.
    device=next(next(iter(models.values())).parameters()).device
    answers={}
    q=(E/P[t]['J']).astype('f4')
    p=P[t];f=(p['T']-953.15)/47.
    drift=(1.-f)*Z['low']+f*Z['high']
    cap=-(drift[0]+p['z']*(1.-drift[1]*p['f0']/(p['f']-p['f0'])))
    u=np.where(q>0,q,np.minimum(0,cap))
    for a,b,x,lin,qlin in pairset:
        A,B0=Z[a],Z[b]
        inp=np.stack([A[0],B0[0],A[1],B0[1],q,u,q,q,q,np.full_like(q,x),np.full_like(q,P[b]['z']-P[a]['z']),np.full_like(q,k/40.)],-1)
        z,co=features(torch.as_tensor(inp,device=device))
        for tag,net in models.items():
            value=net(z,co)[0].cpu().numpy()*P[t]['J']
            answers[tag]=answers.get(tag,0.)+value/len(pairset)
    return answers
def init_model(tags):
    models={}
    for tag in tags:models[tag]=loadnet(W/'models'/tag/'fit_local.pt','cuda' if torch.cuda.is_available() else 'cpu')
    return models
def predict_knots():
    torch.set_num_threads(3)
    v,xyz=mesh()
    allmodels=init_model(GRIDS)
    start=time.time();dest=BANK/'provisional'
    dest.mkdir(exist_ok=True,parents=True)
    for k in range(1,41):
        cache(k);Z=unpack(k);ids=Z['ids']
        tags=[tag for tag in GRIDS if k in GRIDS[tag]]
        nets={key:allmodels[key] for key in tags}
        for t in FINAL:
            file=dest/f'{t}_{k:02}.npz'
            if file.exists():
                with np.load(file) as r:
                    if all(i in r.files for i in nets):continue
            fields,pairset,E,rho,fe,si=baseinfo(t,Z,k)
            answers=neural(t,k,nets,Z,pairset,E)
            chemical,_,_,_=drive(t,Z)
            cr=P[t]
            cap=np.minimum.reduce([fe/cr['wfe'],si/cr['wsi'],(1-fe-si)/cr['wal']])*rho
            for tag,m in answers.items():
                assert np.isfinite(m).all() and np.min(m)>=0 and np.min(cap-m)>-1.e-7
                fields[tag]=np.stack([m,chemical(m)-m]).astype('f4')
            tmp=file.with_suffix('.writing.npz');np.savez(tmp,**fields);os.replace(tmp,file)
        print('knots',k,'cells',len(ids),'models',len(nets),'time',round(time.time()-start,1),flush=True)
    print('OK projections')
if __name__=='__main__':predict_knots()
