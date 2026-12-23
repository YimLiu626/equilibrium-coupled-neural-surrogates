"""Validation access beyond this point only. All forward models are frozen."""
from bath import *
from seal import check
from datetime import datetime,timezone
import h5py,time
EVAL=W/'evaluation'
LABEL=W/'evaluation_only'
def load_logs():
    receipt=check()
    result=[]
    for t in FINAL:
        file=B/'refinement_dec14/dense_dev'/(C[t]['name']+'.npz')
        with np.load(file) as r:
            assert list(r['columns'][:4])==['t','solid','precip_kg_s','dissolve_kg_s']
            y=r['data'][:,:4]
        assert y.shape==(4001,4) and np.max(abs(y[:,0]-.05*np.arange(len(y))))<1e-8
        result.append(y[:,1:4])
    return np.stack(result)
def prepare():
    EVAL.mkdir(exist_ok=True,parents=True)
    checks=check(True)
    dump(EVAL/'opened.json',dict(seal=checks,utc=datetime.now(timezone.utc).isoformat()))
    idx=read(LABEL/'index.json')
    v,x=mesh();t0=time.time();audit={}
    ref=load_logs()
    for j,t in enumerate(FINAL):
        p=P[t];c=idx[t];dest=LABEL/t;dest.mkdir(exist_ok=True)
        actual=[];max_l2=[];checked={}
        for k,row in enumerate(c['frames']):
            f=Path(row['source_file'])
            with np.load(row['file']) as meta:
                expected=meta['inventory'][2];meshfile=str(meta['mesh_cache'])
            if meshfile not in checked:
                with np.load(meshfile) as m:assert np.array_equal(m['volume'],v) and np.array_equal(m['xyz'],x)
                checked[meshfile]=True
            with h5py.File(f,'r') as r:
                cells=r['results/1/phase-1/cells'];take=lambda key:cells['SV_'+key+'/1'][:].ravel().astype('f8')
                phi=take('UDS_2');rho=take('DENSITY')
                m=rho*phi;n=cells['SV_UDM_I/1'][:,2].astype('f8')
                eqcheck=eq(take('T')-p['T'],take('UDS_0')-p['f0'],take('UDS_1')-p['si0'],phi,p)
                n2=rho*(np.maximum(eqcheck,0)-phi)
            err=float(np.sqrt(np.sum(v*(n2-n)**2)/max(np.sum(v*n**2),1e-24)))
            assert np.isfinite(m).all() and np.isfinite(n).all() and err<1.e-6,(t,k,err)
            assert abs(v@m-expected)<1.e-8,(t,k,v@m,expected)
            actual.append([v@m,v@np.maximum(n,0),v@np.maximum(-n,0)])
            max_l2.append(err)
            np.save(dest/f'{k:02d}.npy',np.stack([m,n]))
            if k%10==0:print(t,k,'elapsed',round(time.time()-t0,1),flush=True)
        np.save(dest/'totals.npy',np.array(actual))
        audit[t]=dict(peak_abs_log_mismatch=np.abs(np.array(actual)-ref[j,::100]).max(axis=0).tolist(),
          max_phase_l2=max(max_l2),geometry=bool(checked),checks=41,stock_200=actual[-1][0])
        dump(dest/'audit.json',audit[t])
    dump(EVAL/'label_audit.json',dict(seal=checks,cases=audit));print(audit)
if __name__=='__main__':prepare()
