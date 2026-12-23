"""Replay released tests in a clean directory. Compare bitwise float32 fields to pre-archive records."""
from pathlib import Path
import sys,os,hashlib,argparse,json,time
import predict,short,forecast_particles
import numpy as np
root=Path(__file__).resolve().parent
def evaluate(full=True):
    if not __debug__:raise RuntimeError('Run without -O: verification uses assertions.')
    target=root/'checks'
    doc=predict.readj(root/'settings.json')
    special=predict.readj(root/'short_settings.json')
    particles=predict.readj(root/'particle_inputs.json')
    runs=[];elapsed=time.perf_counter()
    def record(label,key,steps,sec,err,hashes):
        runs.append(dict(name=label,mode=key,steps=steps,seconds=sec,max_residual=err,hashes=hashes))
        predict.savej(target/'progress.json',dict(runs=runs))
        print('checked',key,label,steps,'frames',flush=True)
    for name in special['cases']if full else ['U1','U2','U3']:
        for a in ([False,True]if full and name in ('latest','test_U1','test_U2','test_U3')else[False]):
            r=short.run_case(name,outroot=target/'short',strict=True,ablate=a,save=False)
            record(r['example'],'short',len(r['rows']),r['time_s'],max(abs(b['residual_kg'])for b in r['rows']),len(r['rows']))
    for name in doc['examples']if full else ['forward']:
        r=predict.predict(name,out=target/'standard'/name,strict=True,save=False)
        record(name,'standard',len(r['rows']),r['seconds'],max(abs(b['stats']['front']['residual_kg'])for b in r['rows']),len(r['rows']))
        net=r['network']+'_noeq'
        if full and net in doc['networks']:
            r=predict.predict(name,out=target/'without_eq'/name,save=False,override=net)
            ctl=predict.readj(root/'verification'/f'{name}_{net}.json')
            assert len(r['rows'])==len(ctl['rows'])
            for row,item in zip(r['rows'],ctl['rows'],strict=True):
                assert row['t']==item['t']and row['stats']['front']['field_sha256']==item['stats']['front']['field_sha256']
            record(name,'without_eq',len(r['rows']),r['seconds'],max(abs(b['stats']['front']['residual_kg'])for b in r['rows']),len(r['rows']))
    for name in particles if full else ['U1','U2','U3']:
        r=forecast_particles.main(name,outdir=target/'particles',strict=True)
        record(name,'particle',1+(r['stop']-r['cut'])//5,r['seconds'],None,len(r['fields']))
    elapsed=time.perf_counter()-elapsed
    nfields=sum(v['steps']for v in runs if v['mode']!='particle')
    count=sum(v['hashes']for v in runs if v['mode']=='particle')
    peak=max(z['max_residual']or 0. for z in runs)
    if full:assert len(runs)==41 and nfields==312,(len(runs),nfields)
    assert peak<1.e-8
    summary=dict(full=full,runs=runs,experiments=len(runs),field_pairs=nfields,
        particle_arrays=count,elapsed_s=elapsed,bitwise=True,maximum_residual_kg=peak,python=sys.version.split()[0],
        numpy=np.__version__,torch=predict.torch.__version__,gpu=predict.torch.cuda.get_device_name())
    predict.savej(target/('full_verification.json'if full else'quick_verification.json'),summary)
    print('SUCCESS',len(runs),nfields,count,peak,round(elapsed,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--quick',action='store_true')
    evaluate(not p.parse_args().quick)

