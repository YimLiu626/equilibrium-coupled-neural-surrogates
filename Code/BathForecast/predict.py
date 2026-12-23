"""Offline, causal bath forecasting on the canonical finite volume mesh. No cluster connection."""
from pathlib import Path
import argparse,os,time,hashlib,json,sys
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from operators import *
import spatial as sp
ROOT=Path(__file__).resolve().parent
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def hashfile(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def savej(p,msg):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.pending'+str(os.getpid()))
    temp.write_text(json.dumps(msg,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    os.replace(temp,p)
def loadnets(label):
    d=ROOT/'weights'/label;spec=readj(d/'network.json')
    assert hashfile(d/'selection.json')==spec['selection_sha256']
    nets=[]
    for m in spec['members']:
        f=d/m['file']
        assert hashfile(f)==m['sha256']
        net=LagNet(64)
        with np.load(f,allow_pickle=False)as z:net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
        nets.append(net.cuda().eval())
    assert len(nets)==3
    return nets,spec
def data_from(p,doc):
    assert doc['speed'] in (1,2,3)
    for file,sig in doc['files'].items():
        assert Path(file).name==file and hashfile(p/file)==sig,file
    hist=[]
    for lag in (0,5,15,25):
        with np.load(p/f'state_{lag}.npz',allow_pickle=False)as f:
            block=np.concatenate([f['fields'],f['flow']])
            assert block.shape==(9,CELLS) and np.isfinite(block).all()
            assert block[3].min()>=-1.e-9 and np.min(block[3]+block[4])>-1e-5
            hist.append(block)
    with np.load(p/'transport.npz',allow_pickle=False)as f:
        flux,mu,s=f['flux'],f['mu'],f['source']
    assert flux.shape==(3893883,) and mu.shape==(CELLS,) and s.shape==(CELLS,3)
    assert all(np.isfinite(a).all()for a in (flux,mu,s))
    assert abs(geom()[0]@s[:,1]-.2268*doc['speed'])<5.e-4
    return hist,(ROOT/'data'/'graph.npz',flux,mu,s)
def apply_one(y,active,coat,v,x,att,k,ref):
    if k in ['balance','base']:return y,{}
    goal,trans,guided=sp.proposed(v,x,active,ref,att)
    here=sp.shape(v,x,y[0])
    if k=='front':
        # Damped transport of the thermal disturbance, with a nonnegative, mass-neutral update.
        desired=goal
        weight=.65
        radius=False
    elif k=='thermal':
        desired=guided;weight=1.;radius=False
    elif k=='spread':
        desired=goal;weight=1.;radius=True
    elif k=='graph':
        desired=trans;weight=1.;radius=False
    else:raise ValueError('Unknown spatial method')
    q,extra=sp.shift(y,desired,v,x,coat,active[0].astype('f8'),radius=radius,extend=True)
    new=y+weight*(q-y)
    return new,dict(target=desired.tolist(),before=here.tolist(),weight=weight,**extra)
@torch.no_grad()
def predict(name,folder=None,out=None,nsteps=None,save=True,keys=None,strict=False,override=None,dev=False):
    if not torch.cuda.is_available():raise RuntimeError('A CUDA-capable GPU with CUDA PyTorch is required.')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.perf_counter()
    env=readj(ROOT/'settings.json')
    for path,digest in env['common'].items():
        if hashfile(ROOT/path)!=digest:raise ValueError('Modified model component: '+path)
    d=ROOT/'data'/name if folder is None else Path(folder).resolve()
    spec=readj(d/'start.json')
    if folder is None:
        if name not in env['examples'] or hashfile(d/'start.json')!=env['examples'][name]:raise ValueError('Input manifest mismatch.')
    key=override or (spec['model']if folder is None else 'full')
    assert hashfile(ROOT/'weights'/key/'network.json')==env['networks'][key]
    nets,net=loadnets(key)
    u=spec['speed'];cut=spec['cut'];end=spec['stop'];future=spec['time_s']
    if folder is None and spec['use']!='unverified_future':assert net['cutoffs'][str(u)]<=cut
    assert cut>=30 and end>cut and end-cut<=100 and future==list(range(cut+5,end+1,5)) and future
    assert net['config']==spec['config']
    if nsteps is not None:
        if nsteps<1 or nsteps>len(future):raise ValueError('Invalid step count')
        future=future[:nsteps]
    methods=keys or [env['method']]
    if out is None:out=ROOT/'results'/('external' if folder is not None else name)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    h,startflow=data_from(d,spec)
    v,x=geom();coat=startflow[3][:,2].astype('f8')
    history=np.array(spec['rate_history'],dtype='f8')
    assert history.shape==(4,3) and np.isfinite(history).all()
    h0=h[0].astype('f8');m0,r0=h0[3:5]
    assert abs(v@m0-history[-1,0])<1e-5 and abs(v@r0-(history[-1,1]-history[-1,2]))<1.e-5
    previous={k:(v@m0,v@(r0-coat*m0/(2368.444+.24*h0[0])))for k in methods}
    ratio,net0,trend=turnover(history)
    ref=sp.reference(v,x,h)
    rows=[];stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        engine=Stepper(cut,spec['config'],h[0][:4].copy(),startflow)
        for t in future:
            active=engine.update();att=t-cut
            assert engine.t==t
            raw=np.empty((2,CELLS),dtype='f4')
            for j in range(0,CELLS,98304):
                sl=slice(j,j+98304)
                inp=torch.as_tensor(features(u,h,active,att,sl),device='cuda')
                raw[:,sl]=torch.stack([torch.stack(model(inp)) for model in nets]).mean(0).cpu().numpy()
            wanted=float(rate(history,np.array([att]),'ramp')[0])if ratio<=.05 else None
            values={};trace={}
            for method in methods:
                prev,rhs=previous[method]
                y=sp.conservative(raw,active,coat,v,prev,rhs,None if method=='balance' else wanted)
                y,adjust=apply_one(y,active,coat,v,x,att,method,ref)
                rec=sp.record(y,active,coat,v,prev,rhs)
                previous[method]=rec['M'],rec['N']-rec['L']
                z=y.astype('f4')
                packed=hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()
                rec.update(dict(centroid_R_m=sp.shape(v,x,z[0]).tolist(),correction=adjust,field_sha256=packed,
                        min_m=float(z[0].min()),min_equilibrium=float((z[0]+z[1]).min())))
                assert rec['min_m']>=-1e-8 and rec['min_equilibrium']>-1.e-6
                if strict:
                    ticket=readj(ROOT/'verification'/(name+'.json'))
                    gold=ticket['rows'][(att//5)-1]
                    assert gold['t']==t and gold['stats'][method]['field_sha256']==packed,(name,t,method)
                trace[method]=rec
                values[method]=z
            if dev:values['raw']=raw;values['transport']=active[3:]
            if save:
                path=out/f'{t:03d}s.npz'
                if dev:np.savez(path,**values)
                else:
                    z=values[methods[0]]
                    np.savez(path,solid_kg_m3=z[0],net_rate_kg_m3_s=z[1],time_s=np.array(t),speed_m_s=np.array(u))
            rows.append(dict(t=t,stats=trace))
            if not dev or t==future[-1]:print(name,t,'s',methods[0],round(trace[methods[0]]['M'],5),'kg',flush=True)
        del engine
    doc=dict(case=name,cut=cut,end_s=future[-1],speed=u,network=key,history='provided'if folder is not None else spec['use'],
        trained_through=net['cutoffs'],input=hashfile(d/'start.json'),weights=env['networks'][key],methods=methods,
        initial_net_ratio=ratio,rows=rows,seconds=time.perf_counter()-start,device=torch.cuda.get_device_name(),
        torch=torch.__version__,numpy=np.__version__,checked_against_record=strict)
    savej(out/'prediction.json',doc)
    return doc
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('example',help='U1, U2, U3, all, forward, latest, test_U1, test_U2, test_U3, rolling or external')
    p.add_argument('--inputs',type=Path,help='Case directory for external prediction (start.json and arrays)')
    p.add_argument('--out',type=Path)
    p.add_argument('--steps',type=int)
    p.add_argument('--strict',action='store_true')
    p.add_argument('--summary-only',action='store_true')
    a=p.parse_args()
    cases=readj(ROOT/'settings.json')['examples']
    if a.example=='external':
        if not a.inputs or a.strict:p.error('External cases require --inputs and cannot use --strict.')
    elif a.inputs or a.example not in [*cases,'all','rolling','checks']:p.error('Unknown example or unexpected --inputs')
    menu={'all':['U1','U2','U3'],'rolling':['forward','update220','update240','update260','update280'],'checks':[e for e in cases if e not in ('U1','U2','U3')]}
    for nm in menu.get(a.example,[a.example]):
        steps=4 if a.example=='rolling'else a.steps
        target=(a.out/nm) if a.out is not None else (ROOT/'results'/'rolling'/nm if a.example=='rolling'else None)
        predict(nm,folder=a.inputs,out=target,nsteps=steps,save=not a.summary_only,strict=a.strict)

