"""Prepare new Al-Si forecast origins directly from the native CAS/DAT pairs on the fixed grid."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import re,hashlib,sys,json,argparse,functools
import h5py
import numpy as np
ROOT=Path(__file__).resolve().parent
N=860626
K=3893883
FIELDS=('cooling_K','Fe_deficit_1e4','Si_change_1e5','solid_kg_m3','source_kg_m3_s')
F0=.04781348567213732
def getj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def putj(p,doc):p.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def decode(d):
    x=np.asarray(d[()]).reshape(-1)[0]
    return (x.decode()if isinstance(x,bytes)else str(x)).strip('\x00\r\n ')
def identify(folder):
    c=getj(folder/'case.json')
    u=int(c['strip_speed_m_s'])
    require(u in (1,2,3) and abs(c['strip_speed_m_s']-u)<1e-8,'Select a 1, 2 or 3 m/s case.')
    require(c['temperature_C']==700 and c['Si_wt_percent_on_Al_Si']==10 and abs(c['initial_Fe_mass_fraction']-F0)<1e-12,
            'This predictor requires the nominal 700 C, 10% Si reference composition.')
    return u
def locate(folders,t):
    for root in folders:
        files=[p for p in root.glob('checkpoint*-*.dat.h5')if p.name.rsplit('-',1)[1].split('.')[0].isdigit()
               and int(p.name.rsplit('-',1)[1].split('.')[0])==20*t]
        if len(files)>1:raise ValueError('Ambiguous snapshots at '+str(t)+' s')
        if files:return files[0]
        if t==200 and (root/'restart.dat.h5').is_file():return root/'restart.dat.h5'
    raise FileNotFoundError('Missing checkpoint for '+str(t)+' s. For a restart, also specify --earlier.')
def readmesh(cas,a,b,checks):
    if cas in checks:return
    require(cas.is_file(),'Missing paired mesh '+cas.name)
    with h5py.File(cas,'r')as f:
        mesh=f['meshes/1']
        for key,expected in [('c0',a),('c1',b)]:
            arr=mesh['faces/'+key+'/1'][:K].ravel().astype('i4')-1
            require(np.array_equal(arr,expected),'Interior faces have different connectivity or ordering.')
        nodes=np.ascontiguousarray(mesh['nodes/coords/1'][:])
        tag=hashlib.sha256(nodes.tobytes()).hexdigest()
        require(tag in getj(ROOT/'native_mesh.json')['nodes_sha256'],'The node coordinates differ from the verified mesh.')
    checks[cas]=tag
def parcels(phase,t):
    groups=[]
    if 'particles'in phase:
        for _,d in phase['particles'].items():
            if 'user-1'not in d or not d['user-1'].size:continue
            def take(key):return d[key][:].ravel()
            sel=(take('on_wall_flag').astype('i8')&2048)==0
            uid=take('user-1')[sel]
            require(np.all((uid>0)&(uid<2**53)&(uid==np.floor(uid))),'Bad parcel IDs.')
            groups.append(dict(uid=uid.astype('u8'),x=np.column_stack([take('position_'+k)[sel]for k in 'xyz']),
               w=(take('mass')*take('number_in_parcel'))[sel],birth=take('birth_time')[sel],diam_um=take('diameter')[sel]*1e6))
    if not groups:return None
    merged={k:np.concatenate([row[k]for row in groups])for k in groups[0]}
    order=np.argsort(merged['uid'])
    require(len(order)==len(np.unique(merged['uid']))and np.all(merged['w']>0)and np.all(merged['birth']<=t+1e-6),
            'Inconsistent parcel history.')
    require(all(np.isfinite(x).all()for x in merged.values()),'Nonfinite DPM field.')
    return {k:a[order]for k,a in merged.items()}
def readone(path,lag,cut,u,v,feed,a,b,checks,cloud):
    t=cut-lag
    with h5py.File(path,'r')as f:
        raw=decode(f['settings/Data Variables'])
        time=float(re.search(r'\(flow-time\s+([\d.eE+-]+)',raw)[1])
        pair=decode(f['settings/Case File']).replace('\\','/').rsplit('/',1)[-1]
        require(abs(time-t)<1.e-7 and pair.endswith('.cas.h5') and Path(pair).name==pair,'Inconsistent checkpoint metadata.')
        cas=path.parent/pair
        readmesh(cas,a,b,checks)
        phase=f['results/1/phase-1']
        p=parcels(phase,t)if cloud and lag<=20 else None
        rec=dict(lag_s=lag,time_s=t,file=path.name,case=pair,node_hash=checks[cas])
        if lag==20:return rec,None,None,p
        cells=phase['cells']
        def col(k):return cells['SV_'+k+'/1'][:].ravel()
        T,rho,fe,si,s=[col(k)for k in ('T','DENSITY','UDS_0','UDS_1','UDS_2')]
        md=cells['SV_UDM_I/1'][:]
        require(np.array_equal(feed,md[:,3]>0)and np.all(rho>0),'Unexpected feed region or density.')
        fields=np.asarray([973.15-T,(F0-fe)*1e4,(si-(1.-F0)*.1)*1e5,rho*s,md[:,2]],dtype='f4')
        flow=np.asarray([col(k)for k in ('U','V','W','MU_T')],dtype='f4')
        require(fields.shape==(5,N)and flow.shape==(4,N)and np.isfinite(fields).all()and np.isfinite(flow).all(),'Invalid cell fields.')
        output=dict(fields=fields,flow=flow,columns=np.asarray(FIELDS))
        if lag==25:return rec,output,None,p
        src=md[:,[4,5,7]].astype('f4')
        face=phase['faces/SV_FLUX/1'][:].ravel()
        flux=face[:K].astype('f4')
        require(np.max(abs(face[K:]),initial=0.)<1e-10 and np.isfinite(flux).all(),'Unexpected boundary flux.')
        mass=(src[:,0]+src[:,1]-src[:,2])*v
        div=np.bincount(a,weights=flux,minlength=N)-np.bincount(b,weights=flux,minlength=N)
        sign=1 if div@mass>0 else -1
        err=float(np.linalg.norm(sign*div-mass)/np.linalg.norm(mass))
        require(abs(src[:,1]@v-u*.2268)<5.e-4 and err<1.,'Unexpected feed rate or flux order.')
        rec.update(flux_relative_difference=err,flux_sign=sign)
        return rec,output,(sign*flux,flow[3],src),p
def motion(p,out,cut,u,stop):
    import forecast_particles as fp
    cfg=getj(ROOT/'particle_inputs.json')['U'+str(u)]
    groups=[];excluded={}
    for lag in [20,15,10,5,0]:
        d=p.get(lag)
        require(d is not None,'Missing parcel fields. Select --fields-only for the Eulerian variables.')
        valid=fp.interior(d)
        excluded[str(lag)]=int((~valid).sum())
        q={k:a[valid]for k,a in d.items()}
        q['diam']=np.rint(q['diam_um']).astype('i4')
        require(set(q['diam'].tolist())==set(fp.DIAMETERS),'Insufficient or unknown particle size classes.')
        groups.append(q)
    y=fp.run(groups,stop-cut,cfg['theta'])
    y['time_s']=cut+y['lead_s']
    np.savez(out/'particle_cloud.npz',**y)
    putj(out/'particle_cloud.json',dict(count=len(groups[-1]['uid']),cut=cut,stop=stop,theta=cfg['theta'],
        excluded_by_lag=excluded,fields={k:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()for k,a in y.items()}))
def build(folders,cut,horizon,out,cloud=True,prepare=False):
    require(__debug__,'Run Python without -O.')
    require(30<=cut and cut%5==0 and 0<horizon<=100 and horizon%5==0,'Select a 5 s multiple with 5-100 s lead.')
    u=identify(folders[0])
    require(all(identify(f)==u for f in folders),'Restart and earlier cases have different strip speeds.')
    paths={lag:locate(folders,cut-lag)for lag in ([25,20,15,10,5,0]if cloud else[25,15,10,5,0])}
    env=getj(ROOT/'settings.json')
    for name in ('data/graph.npz','data/geometry.npz'):
        require(sha(ROOT/name)==env['common'][name],'Geometry files changed.')
    with np.load(ROOT/'data/geometry.npz',allow_pickle=False)as g:v,x=g['volume'],g['xyz']
    with np.load(ROOT/'data/graph.npz',allow_pickle=False)as g:a,b=g['a'],g['b']
    feed=((x[:,0]>=-1.80)&(x[:,0]<=-1.20)&(x[:,1]>=-.45)&(x[:,1]<=.45)&(x[:,2]>=-1.10)&(x[:,2]<=-.40))
    spec=getj(ROOT/f'data/U{u}/start.json')
    config=spec['config'];checks={};packets={};flow={};history=[];files={};readings=[]
    require(not out.exists(),'Output already exists. Choose a new folder.')
    require(not any(root.resolve()==out or root.resolve()in out.parents for root in folders),'Keep outputs outside the CFD case.')
    out.mkdir(parents=True)
    inputs=out/'inputs';inputs.mkdir()
    for lag,path in paths.items():
        print('Reading',cut-lag,'s',path.name,flush=True)
        rec,fields,trans,p=readone(path,lag,cut,u,v,feed,a,b,checks,cloud)
        readings.append(rec)
        if p is not None:packets[lag]=p
        if fields is not None and lag!=10:
            f=inputs/f'state_{lag}.npz';np.savez(f,**fields);files[f.name]=sha(f)
        if trans is not None:
            flow[lag]=trans
            m,r=fields['fields'][3:].astype('f8')
            history.append([float(v@m),float(v@np.maximum(r,0.)),float(v@np.maximum(-r,0.))])
    weights=np.exp(-np.linspace(0.,1.,config['navg']));weights/=weights.sum()
    flux,mu,src=flow[0];f=0.;h=0.
    for j,w in enumerate(weights):
        f=f+np.float32(w)*flow[5*j][0];h=h+np.float32(w)*flow[5*j][1]
    beta=np.float32(config['momentum']+1 if config['momentum']else 0.)
    target=inputs/'transport.npz'
    np.savez(target,flux=(f+(flux-f)*beta)*np.float32(config['rate']),mu=np.maximum(h+(mu-h)*beta,.001),source=src)
    files[target.name]=sha(target)
    stop=cut+horizon
    doc=dict(name='external',model='full',speed=u,cut=cut,stop=stop,config=config,rate_history=history,
             time_s=list(range(cut+5,stop+1,5)),files=files,history_lags_s=[0,5,10,15,25],
             available_through=spec['available_through'],use='user_origin')
    putj(inputs/'start.json',doc);putj(out/'native_sources.json',readings)
    if cloud:motion(packets,out,cut,u,stop)
    if prepare:return
    if horizon<=50:
        from short import run_case
        run_case('external',outroot=out,folder=inputs)
    else:
        from predict import predict
        predict('external',folder=inputs,out=out/'external')
    print('Forecast saved to',out,flush=True)
if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument('--case',type=Path,required=True,help='Directory with case.json, paired *.cas.h5 and checkpoint*-STEP.dat.h5')
    c.add_argument('--earlier',type=Path,help='Earlier history for the same restarted run')
    c.add_argument('--time',type=int,required=True,help='Origin, in seconds')
    c.add_argument('--horizon',type=int,default=50,help='Forecast horizon, in seconds')
    c.add_argument('--output',type=Path,required=True,help='A new results folder outside the supplied CFD data')
    c.add_argument('--fields-only',action='store_true',help='Do not forecast the existing DPM cohort')
    c.add_argument('--prepare-only',action='store_true',help='Write reusable inputs without running the neural network')
    args=c.parse_args()
    folders=[f.resolve()for f in [args.earlier,args.case]if f is not None]
    build(folders,args.time,args.horizon,args.output.resolve(),not args.fields_only,args.prepare_only)

