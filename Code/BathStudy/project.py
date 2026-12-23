"""Reconcile the normalized latent inventory and signed spatial source.
The perturbation is integrated from endpoint interpolation; all targets are predictions.
"""
from bank import *
from closure import reference,correction
from anchors import loads
from time_op import onset
from protocol import GRIDS
import time
PROJECTED=BANK/'projected'
def schedule_keys(k):
    return [g for g in GRIDS if k in GRIDS[g]]
def aggregate():
    v,_=mesh()
    tables={t:{key:np.zeros((41,3)) for key in ['temperature','phase','root','carrier',*GRIDS]} for t in FINAL}
    for k in range(1,41):
        with np.load(BANK/'by_time'/f'{k:02d}.npz') as cache:idx=cache['ids']
        for t in FINAL:
            with np.load(BANK/'provisional'/f'{t}_{k:02d}.npz') as m:
                for key in m.files:tables[t][key][k]=totals(m[key],v[idx])
    return tables
def closure_plan(t,g,Y):
    # Propagate the discrepancy between the thermal equilibrium prediction
    # and the reference computed with the two surrounding training temperatures.
    refs=[reference(g,a,b,t) for a,b in PAIRS]
    mix=np.mean(refs,axis=0)
    time=5*np.array(GRIDS[g])
    z=correction(g,t,Y,mix)
    E=Y[:,0]+Y[:,1]-Y[:,2]
    t0=onset(time,mix[None],np.array([P[t]['z']]))[0]
    age=np.maximum(0,time-t0)
    # Near the first nonzero inventory, M is proportional to time above
    # saturation raised to a power (the activated support also grows).
    active=(E>0)&(age<4.)
    z=np.where(active,np.clip(.5*(z+E*2.55/(2.55+age)),0.,E),z)
    out=np.stack([z,mix[:,3],mix[:,4]],1)
    return out
def reconcile(y,v,wanted,E):
    # Sign-separated least-change flux adjustment. E and m are in kg/m3.
    m,n=y.astype('f8')
    q=np.maximum(m+n,0.)
    b=np.maximum(n,0.);d=np.maximum(-n,0.)
    G=np.sum(v*b);D0=np.sum(v*d)
    if G+D0<1.e-14:return y,0.,0.
    delta=wanted-(G-D0)
    ratio=np.clip(delta/max(G+D0,1e-16),-1,1)
    nr=np.minimum(q,b*(1+ratio))-d*(1-ratio)
    deficit=wanted-np.sum(v*nr)
    if deficit>1.e-12:
        room=np.maximum(q-nr,0.)
        nr+=room*min(1.,deficit/max(np.sum(v*room),1.e-12))
    elif deficit< -1.e-12:
        rate=np.abs(nr);nr+=rate*(deficit/max(np.sum(v*rate),1.e-12))
    m=np.maximum(0.,q-nr)
    for _ in range(3):
        q=E(m);m=np.maximum(q-nr,0.)
    q=E(m);err=float(np.sum(v*(q-m))-wanted)
    return np.stack([m,q-m]).astype('f4'),float(ratio),err
def predict():
    v,_=mesh();tic=time.time()
    Y=aggregate()
    PROJECTED.mkdir(parents=True,exist_ok=True)
    plans={};summaries={}
    for g,ids in GRIDS.items():
        for t in FINAL:
            for n in ['pinn','algebra']:
                x=Y[t][g if n=='pinn' else 'carrier'][ids]
                z=closure_plan(t,g,x)
                plans[g,t,n]={k:p for k,p in zip(ids,z)}
                summaries[g,t,n]=np.zeros((len(ids),5))
    changes=[];viol=0;mins=[];check=[]
    for k in range(1,41):
        tags=schedule_keys(k);Z=unpack(k);ids=Z['ids'];vv=v[ids]
        for t in FINAL:
            p=P[t];E,rho,fe,si=drive(t,Z)
            cap=np.minimum.reduce((fe/p['wfe'],si/p['wsi'],(1-fe-si)/p['wal']))*rho
            results={}
            with np.load(BANK/'provisional'/f'{t}_{k:02d}.npz') as scan:
                arrays={key:scan[key] for key in ['carrier',*tags]}
            for g in tags:
                for n in ['pinn','algebra']:
                    name=g+'_'+n
                    expected,L,aux=plans[g,t,n][k]
                    val,ratio,err=reconcile(arrays[g if n=='pinn' else 'carrier'],vv,expected,E)
                    sums=totals(val,vv)
                    assert np.min(val[0])>=0 and np.isfinite(val).all() and np.min(val[0]+val[1])>=-1e-6
                    viol+=int(np.sum(val[0]-cap>1.e-7))
                    mins.append(float(val[0].min()))
                    # Check the original local equilibrium formula after float32 casting.
                    if n=='pinn':
                        rate_recomputed=E(val[0].astype('f8'))-val[0]
                        check.append(float(np.sqrt(np.sum(vv*(rate_recomputed-val[1])**2)/max(np.sum(vv*rate_recomputed**2),1.e-18))))
                    changes.append([g,t,n,k,ratio,err])
                    results[name]=val
                    summaries[g,t,n][GRIDS[g].index(k)]=[*sums,L,aux]
            target=PROJECTED/f'{t}_{k:02d}.npz';tmp=target.with_suffix('.writing.npz')
            np.savez(tmp,**results);os.replace(tmp,target)
        if k%5==0:print('balanced',k,'elapsed',round(time.time()-tic,1),flush=True)
    assert viol==0 and max(check)<5e-5
    for g,ids in GRIDS.items():
        vals={}
        for t in FINAL:
            for n in ['pinn','algebra']:vals[t+'_'+n]=summaries[g,t,n]
            for n in ['temperature','phase','root','carrier','rawnet']:
                base=Y[t][g if n=='rawnet' else n][ids]
                vals[t+'_'+n]=np.column_stack([base,summaries[g,t,'pinn'][:,3:]])
        np.savez(PROJECTED/(g+'.npz'),**vals)
    report=dict(label_sources=list(DEV),test_labels_used=False,min_mass_density=min(mins),capacity_violations=viol,
          integrated_imbalance_from_projection_max_kg_s=max(abs(x[5]) for x in changes),
          integrated_imbalance_from_projection_median_kg_s=float(np.median([abs(x[5]) for x in changes])),
          independent_recomputed_source_max_rel_l2=max(check),projection_changes=changes)
    dump(PROJECTED/'integrity.json',report);print({k:v for k,v in report.items() if k!='projection_changes'})
if __name__=='__main__':predict()
