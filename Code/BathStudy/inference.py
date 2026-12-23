"""Predict every sealed nominal case and the matched alternatives. No reference fields read."""
from project import PROJECTED,BANK
from bath import *
from protocol import GRIDS
from anchors import loads
from time_op import predict
from spatial import weights
from temporal_eval import methods
from decode import assemble,block_decode,from_modes
from scipy.interpolate import CubicSpline,PchipInterpolator
import torch,time
OUT=W/'frozen'
PRED=OUT/'traces'
MODES=OUT/'modes'
MAP={'temperature':'temperature','phase':'phase','root':'root','phase_rate':'phase','carrier':'carrier',
     'algebra':'algebra','neural_raw':'rawnet','control':'pinn','rate_hermite':'pinn','pinn':'pinn'}
METHODS=list(MAP)
def curve(y,x,t,mode):
    if mode=='pchip':val=PchipInterpolator(x,y[:,:3],axis=0)(t);dv=PchipInterpolator(x,y[:,0])(t,1)
    else:val=CubicSpline(x,y[:,:3],bc_type='natural',axis=0)(t);dv=CubicSpline(x,y[:,0],bc_type='natural')(t,1)
    val=np.maximum(val,0.)
    val[:,2]=np.minimum(val[:,0],val[:,2])
    return np.column_stack([val,val[:,1]-val[:,2],dv])
def table(tag):
    with np.load(PROJECTED/(tag+'.npz')) as ry:return {k:ry[k] for k in ry.files}
def traces(tag,times):
    K=table(tag);X=5*np.array(GRIDS[tag]);tg=FINAL;out={}
    for method in METHODS:
        Y=np.array([K[i+'_'+MAP[method]] for i in tg])
        if method in ('pinn','control','algebra','rate_hermite','phase_rate'):
            kind=method if method in ['pinn','control'] else 'hermite'
            z=predict(tag,Y,tg,times,kind)
        else:z=np.array([curve(y,X,times,'cubic') for y in Y])
        out[method]=z
    for n in ['84031','15283']:
        for method in ('pinn','control'):
            out[method+'_seed'+n]=predict(tag,np.stack([K[i+'_pinn'] for i in tg]),tg,times,method,'_s'+n)
    A=loads(tag)
    # PCHIP on all six normalized states sorted on scaled cooling.
    order=np.argsort([P[i]['z'] for i in DEV]);ticks=[P[DEV[k]]['z'] for k in order]
    by=np.stack([A[k,:,:3]/P[DEV[k]]['J'] for k in order])
    direct={'root_mass':[],'all_six':[],'phase_pchip':[]}
    for j,t in enumerate(tg):
        a,b=DEV[j],DEV[j+3];l=(P[b]['theta']-P[t]['theta'])/(P[b]['theta']-P[a]['theta'])
        y=(l*np.sqrt(np.maximum(A[j,:,:3],0)/P[a]['A'])+(1-l)*np.sqrt(np.maximum(A[j+3,:,:3],0)/P[b]['A']))**2*P[t]['A']
        yc=PchipInterpolator(ticks,by,axis=0)(P[t]['z'])*P[t]['J']
        direct['root_mass'].append(curve(y,X,times,'cubic'))
        direct['all_six'].append(curve(yc,X,times,'cubic'))
        direct['phase_pchip'].append(curve(K[t+'_phase'],X,times,'pchip'))
    for k,s in direct.items():out[k]=np.stack(s)
    for k,y in out.items():
        assert np.isfinite(y).all() and np.min(y[:,:,:3])>-1e-10 and np.max(abs(y[:,:,1]-y[:,:,2]-y[:,:,3]))<1e-10,(k,tag)
        if k in MAP:
            expected=np.stack([K[i+'_'+MAP[k]][:,:3] for i in tg])
            indices=np.searchsorted(times,X-1e-10)
            err=np.max(abs(expected-y[:,indices,:3]))
            assert err<2e-6,(k,tag,err)
    return out
def knots(tag,t,method):
    typ=MAP[method];grid=GRIDS[tag]
    parts=[];arrays=[]
    for k in grid[1:]:
        path=(PROJECTED if typ in ['pinn','algebra'] else BANK/'provisional')/f'{t}_{k:02}.npz'
        key=tag+'_'+typ if typ in ['pinn','algebra'] else tag if typ=='rawnet' else typ
        with np.load(BANK/'by_time'/f'{k:02}.npz') as z:parts.append(z['ids'])
        with np.load(path) as z:arrays.append(z[key])
    ids=np.unique(np.concatenate(parts))
    inv=np.full(860626,-1,dtype='i4');inv[ids]=np.arange(len(ids))
    Y=np.zeros((len(grid),2,len(ids)),dtype='f4')
    for j,(inds,p) in enumerate(zip(parts,arrays)):
        Y[j+1][:,inv[inds]]=p
    return ids,Y
def write_traces():
    torch.set_num_threads(2);times=np.arange(4001)*.05
    PRED.mkdir(exist_ok=True,parents=True)
    for tag in GRIDS:
        vals=traces(tag,times)
        np.savez(PRED/(tag+'.npz'),time=times,**vals)
        print('traces',tag,len(vals),flush=True)
def build_modes(tags=None):
    v,xyz=mesh();start=time.time()
    MODES.mkdir(exist_ok=True,parents=True)
    audit=[]
    for tag in (tags if tags else GRIDS):
        x=5*np.array(GRIDS[tag])
        with np.load(PRED/(tag+'.npz')) as f:scalar=f['pinn'][:,::100]
        for j,t in enumerate(FINAL):
            path=MODES/f'{tag}_{t}.npz'
            ids,Y=knots(tag,t,'pinn')
            weights=assemble(Y,v,ids)
            curve_in=table(tag)[t+'_pinn']
            np.savez(path,knot_s=x,forcing=curve_in,**weights)
            # Compare the POD deployed decoder with equivalent snapshot-space predictions.
            idx=np.unique(np.r_[1,3,11,20,39,40,GRIDS[tag][1]])
            mismatch=[];diff=[]
            for k,u in zip(idx,block_decode(Y,v[ids],x,idx*5,scalar[j,idx])):
                y=from_modes(weights,v,x,5*k,scalar[j,k])
                err=[float(np.linalg.norm(y[q,ids]-u[q])/max(np.linalg.norm(u[q]),1e-10)) for q in range(2)]
                mismatch.append(err)
                totals=np.array([v@y[0],v@np.maximum(y[1],0.),v@np.maximum(-y[1],0.)])
                diff.append(max(abs(totals-scalar[j,k,:3])))
            record=dict(scheme=tag,case=t,frames=idx.tolist(),max_decoder_relative_l2=np.max(mismatch,axis=0).tolist(),
                largest_integral_mismatch=float(max(diff)),ranks=[int(weights[k+'_basis'].shape[0]) for k in ('retained','generation','dissolution')],
                sha256=sha(path),bytes=path.stat().st_size)
            audit.append(record)
            print(tag,t,'POD',record['ranks'],'decoder err',np.max(mismatch),'kg',max(diff),'sec',round(time.time()-start,2),flush=True)
            del weights,Y
    dump(OUT/'decoder_checks.json',audit)
if __name__=='__main__':
    write_traces()
    build_modes()
