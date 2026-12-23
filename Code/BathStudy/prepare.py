"""Isolate nominal case constants, endpoint labels and the 700 C evaluation index."""
from pathlib import Path
import os,json,numpy as np,h5py,time,hashlib,shutil
W=Path(__file__).resolve().parents[1]
B=W.parent
D=W/'inputs'
DEV=('R01','R02','R03','R07','R08','R09')
FINAL=('R04','R05','R06')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,obj):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    D.mkdir(exist_ok=True)
    C=read(B/'refinement_dec14/delivery/cases.json')
    ix={c['name'][:3]:c for c in read(B/'data/dataset.json')['cases']}
    assert all(C[i]['temperature_C'] in [680,727] for i in DEV) and all(C[i]['temperature_C']==700 for i in FINAL)
    assert all(C[i]['strip_speed_m_s']==2 and C[i]['relaxation_s']==1 for i in C)
    dump(D/'nominal.json',C)
    dump(D/'endpoints.json',{i:dict(name=ix[i]['name'],frames=[{k:f[k] for k in ['source_file','source_sha256','mesh_sha256','time_s']} for f in ix[i]['frames']]) for i in DEV})
    # Only case settings, paths and file identities are read in this partition step.
    dump(W/'evaluation_only/index.json',{i:dict(name=ix[i]['name'],frames=[{k:f[k] for k in ['source_file','source_sha256','mesh_sha256','time_s','file']} for f in ix[i]['frames']]) for i in FINAL})
    shutil.copyfile(B/'refinement_dec14/inference_inputs/geometry.npz',D/'geometry.npz')
    with np.load(D/'geometry.npz') as z:v=z['volume'];xyz=z['xyz']
    checks={};first=time.time()
    for i in ['R02','R08','R01','R03','R07','R09']:
        cfg=C[i];name=ix[i]['name'];F=ix[i]['frames']
        dest=D/'fields'/i;dest.mkdir(parents=True,exist_ok=True)
        assert len(F)==41 and all(f['time_s']==5*k for k,f in enumerate(F))
        with np.load(F[0]['file']) as g:mesh=str(g['mesh_cache'])
        with np.load(mesh) as g:assert np.array_equal(v,g['volume']) and np.array_equal(xyz,g['xyz'])
        c0=cfg['initial_Fe_mass_fraction'];s0=(1-c0)*cfg['Si_wt_percent_on_Al_Si']/100
        checks[i]=[]
        for t in [40,1,20,8,4,12,24,32,0]+[j for j in range(41) if j not in (40,1,20,8,4,12,24,32,0)]:
            frame=F[t];out=dest/f'{t:02d}.npy';old=B/'development_native_cache'/name/f'{t:02d}.npy'
            if out.is_file():a=np.load(out,mmap_mode='r')
            elif old.is_file():
                assert read(old.with_suffix('.json'))['source_sha256']==frame['source_sha256']
                z=np.load(old,mmap_mode='r');a=np.array(z[[0,1,2,3,5,13,12]],dtype='f4')
            else:
                with h5py.File(frame['source_file'],'r') as f:
                    cells=f['results/1/phase-1/cells'];take=lambda name:cells['SV_'+name+'/1'][:].ravel()
                    udm=cells['SV_UDM_I/1'][:]
                    a=np.array([take('T')-(cfg['temperature_C']+273.15),take('UDS_0')-c0,take('UDS_1')-s0,take('UDS_2'),take('DENSITY'),udm[:,2],udm[:,7]],dtype='f4')
            assert a.shape==(7,len(v)) and np.all(np.isfinite(a))
            if not out.is_file():
                tmp=out.with_suffix('.tmp.npy');np.save(tmp,a);os.replace(tmp,out)
            with np.load(frame['file']) as z:expected=z['inventory'][2]
            value=float(v@(a[3].astype('f8')*a[4]))
            assert np.isclose(value,expected,rtol=1e-6,atol=2e-9)
            checks[i].append({'id':t,'abs_kg':abs(value-expected),'source':frame['source_sha256']})
            if len(checks[i])%10==1:print(i,len(checks[i]),round(time.time()-first,1),flush=True)
        dump(dest/'integrity.json',checks[i])
    dump(D/'ready.json',dict(count=sum(map(len,checks.values())),cases=list(DEV),cells=len(v),geometry=sha(D/'geometry.npz'),channels=['T-T0','Fe-Fe0','Si-Si0','solid','rho','net_rate','withdrawal'],max_abs_kg=max(x['abs_kg'] for rows in checks.values() for x in rows)))
    print(read(D/'ready.json'))
if __name__=='__main__':main()
