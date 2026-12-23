"""Fifty-second specialist. History and instantaneous transport both estimate the small difference G-D."""
from predict import *
from rate_model_50 import predict as predict_rate
@torch.no_grad()
def run_case(name,outroot=None,strict=False,ablate=False,save=True,folder=None):
    tic=time.perf_counter();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    manifest=readj(ROOT/'settings.json');s=readj(ROOT/'short_settings.json')
    if folder is None:
        if name not in s['cases']:raise ValueError('Unknown case')
        d=ROOT/'data'/name
        if hashfile(d/'start.json')!=manifest['examples'][name]:raise ValueError('Input manifest changed.')
    else:d=Path(folder)
    for a,h in {**manifest['common'],**s['code']}.items():
        if hashfile(ROOT/a)!=h:raise ValueError('Component changed: '+a)
    conf=readj(d/'start.json')
    u=conf['speed'];t0=int(conf['cut']);end=int(conf['stop'])
    split=conf['model']if folder is None else 'full'
    assert end>t0 and end-t0<=50 and conf['time_s']==list(range(t0+5,end+1,5))
    key=split+'50'+('_noeq'if ablate else '')
    assert hashfile(ROOT/'weights'/key/'network.json')==s['weights'][key]
    cfg=s['rate_models'][split]
    nets,net=loadnets(key)
    assert net['config']==conf['config'] and cfg['cuts']==net['cutoffs']
    assert t0>=net['cutoffs'][str(u)] or folder is not None
    hist,origin=data_from(d,conf)
    v,x=geom()
    h0=hist[0].astype('f8');coat=origin[3][:,2].astype('f8')
    R=np.array(conf['rate_history']);assert R.shape==(4,3)
    nbase=v@h0[4];m=v@h0[3]
    assert abs(m-R[-1,0])<1e-5 and abs(nbase-R[-1,1]+R[-1,2])<1e-5
    rhs=nbase-v@(coat*h0[3]/(2368.444+.24*h0[0]))
    ratio,_,_=turnover(R)
    mix=.5/np.sqrt(1.+(ratio/.05)**2)
    est=predict_rate(R,u,cfg,(end-t0)//5)
    ref=sp.reference(v,x,hist)
    label=name+('_noeq'if ablate else '')
    folder_out=(ROOT/'results'/'short' if outroot is None else Path(outroot))/label
    folder_out.mkdir(parents=True,exist_ok=True)
    rows=[];stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        engine=Stepper(t0,net['config'],h0[:4].astype('f4'),origin)
        for i,t in enumerate(conf['time_s']):
            active=engine.update();lead=t-t0
            assert engine.t==t
            raw=np.empty((2,CELLS),'f4')
            for j in range(0,CELLS,98304):
                sl=slice(j,j+98304)
                X=torch.as_tensor(features(u,hist,active,lead,sl),device='cuda')
                raw[:,sl]=torch.stack([torch.stack(n(X))for n in nets]).mean(0).cpu().numpy()
            gross=v@np.maximum(raw[1].astype('f8'),0.)
            dissolve=v@np.maximum(-active[4].astype('f8'),0.)
            primary=float(rate(R,np.array([lead]),'ramp')[0])if ratio<=.05 else float(gross-dissolve)
            wanted=(1-mix)*primary+mix*est[i]
            y=sp.conservative(raw,active,coat,v,m,rhs,wanted)
            y,adjust=apply_one(y,active,coat,v,x,lead,'front',ref)
            rec=sp.record(y,active,coat,v,m,rhs)
            assert abs(rec['N']-wanted)<1.e-8
            m=rec['M'];rhs=rec['N']-rec['L']
            y=y.astype('f4')
            assert y[0].min()>=-1.e-8 and np.min(y[0]+y[1])>=-1e-6
            signature=hashlib.sha256(y.tobytes()).hexdigest()
            rec.update(field_sha256=signature,t=t,history_net=float(est[i]),primary_net=primary,correction=adjust,centroid_R_m=sp.shape(v,x,y[0]).tolist())
            if strict:
                gold=readj(ROOT/'verification'/('short_'+label+'.json'))['rows'][i]
                assert gold['t']==t and gold['field_sha256']==signature,(t,label)
            if save:np.savez(folder_out/f'{t:03d}s.npz',time_s=np.asarray(t),speed_m_s=np.asarray(u),solid_kg_m3=y[0],net_rate_kg_m3_s=y[1])
            rows.append(rec)
        del engine
    info=dict(example=label,speed=u,cut=t0,end=end,weight=float(mix),weights=s['weights'][key],model=key,
        training_ends=net['cutoffs'],rows=rows,source=hashfile(d/'start.json'),time_s=time.perf_counter()-tic,strict=strict,
        torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name())
    savej(folder_out/'prediction.json',info)
    print(label,key,t0,end,round(info['rows'][-1]['M'],5),'kg',round(info['time_s'],2),'s',flush=True)
    return info
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('case',choices=['U1','U2','U3','test_U1','test_U2','test_U3','latest','all','external'])
    p.add_argument('--strict',action='store_true');p.add_argument('--no-equilibrium',action='store_true')
    p.add_argument('--out',type=Path);p.add_argument('--inputs',type=Path);p.add_argument('--summary-only',action='store_true')
    a=p.parse_args()
    if a.no_equilibrium and a.case not in ('test_U1','test_U2','test_U3','latest'):p.error('Ablation models apply to time tests only.')
    if a.case=='external' and (not a.inputs or a.strict):p.error('Use --inputs without --strict for external runs.')
    if a.case!='external' and a.inputs:p.error('Specify external to use --inputs.')
    for name in (['U1','U2','U3']if a.case=='all'else [a.case]):run_case(name,a.out,a.strict,a.no_equilibrium,not a.summary_only,a.inputs)

