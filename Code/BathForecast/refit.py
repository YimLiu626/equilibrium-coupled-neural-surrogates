"""Refit the learned closure from archived training windows on CUDA. No native case or remote account required."""
import argparse,io,os,time,sys,hashlib,zipfile,json
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import torch
from operators import LagNet
from model_losses import loss,objective
from predict import readj,savej,hashfile
ROOT=Path(__file__).resolve().parent
def samples(input_,selection,network):
    proxy=network['split']=='proxy';k=network['K']
    n=network['n']//k
    if torch.cuda.mem_get_info()[0]<n*k*73*4+650*1024**2:raise RuntimeError('Insufficient free GPU memory.')
    x=torch.empty((n,k,64),device='cuda')
    y=torch.empty((n,k,9),device='cuda')
    rows=selection['origins']if proxy else selection['windows']
    seen=0
    for r in rows:
        key=('proxy/'+r['data'])if proxy else ('native/'+r['file'])
        expected=r['sha256']if proxy else r['sha']
        raw=input_.read(key)
        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Wrong training window: '+key)
        with np.load(io.BytesIO(raw),allow_pickle=False)as a:
            if proxy:
                b=r['n']//k
                X=a['x'].reshape(b,k,61)
                add=np.zeros((b,k,3),'f4');add[:,:,2]=(np.arange(1,b+1)*5)[:,None]*2/100.
                X=np.concatenate([X,add],axis=-1);Y=a['y'].reshape(b,k,9)
                assert r['end']<=200
            else:
                b=r['blocks'];X=a['x'][:b*k].reshape(b,k,64);Y=a['y'][:b*k].reshape(b,k,9)
                assert r['last']<=selection['cutoffs'][str(r['speed'])] and r['origin']+b*5==r['last']
                assert hashlib.sha256(X.tobytes()+Y.tobytes()).hexdigest()==r['training_array_sha256']
        x[seen:seen+b].copy_(torch.from_numpy(X));y[seen:seen+b].copy_(torch.from_numpy(Y))
        seen+=b
    assert n==seen
    return x,y
def refit(key,archive,out,seedone=None):
    tick=time.perf_counter()
    origin=ROOT/'weights'/key
    network=readj(origin/'network.json')
    assert hashfile(origin/'selection.json')==network['selection_sha256']
    short=network['capacity_seconds']==50
    assert short or network['capacity_seconds']==100
    selection=readj(origin/'selection.json')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    with zipfile.ZipFile(archive)as z:X,Y=samples(z,selection,network)
    n,k,_=X.shape
    A=X.flatten(0,1);B=Y.flatten(0,1)
    mean=A[::10].mean(0);std=A[::10].std(0).clamp(min=.12)
    steps=network['steps'];bs=network['batch'];eq=int(network['eq_weight']>0)
    results=[]
    for member in network['members']:
        seed=member['seed']
        if seedone is not None and seedone!=seed:continue
        start=time.perf_counter();torch.manual_seed(seed)
        net=LagNet(64).cuda()
        net.mu.copy_(mean);net.sigma.copy_(std)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001,fused=True)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
        for i in range(steps):
            if short:
                idx=torch.randint(n*k,(bs,),device='cuda')
                opt.zero_grad(set_to_none=True)
                obj=loss(net,A[idx],B[idx],eq=float(eq))
            else:
                g=network['groups']
                row=torch.randint(n,(g,1),device='cuda')
                col=torch.randint(k,(g,bs//g),device='cuda')
                opt.zero_grad(set_to_none=True)
                obj=objective(net,X[row,col].flatten(0,1),Y[row,col].flatten(0,1),groups=g,eq=float(eq))
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
            opt.step();sch.step()
        expected=origin/member['file']
        assert hashfile(expected)==member['sha256']
        tensors={name:v.detach().cpu().numpy()for name,v in net.state_dict().items()}
        assert all(np.isfinite(v).all()for v in tensors.values())
        with np.load(expected,allow_pickle=False) as z:
            assert set(tensors)==set(z.files)
            err=max(float(np.max(abs(z[k]-v)))for k,v in tensors.items())
            same=all(z[k].tobytes()==v.tobytes()for k,v in tensors.items())
        out.mkdir(exist_ok=True,parents=True)
        path=out/member['file']
        assert path.resolve()!=expected.resolve()
        np.savez(path,**tensors)
        rec=dict(seed=seed,identical=same,max_abs=err,steps=steps,duration_s=time.perf_counter()-start,
                 sha256=hashfile(path),expected=member['sha256'],parameters=len(tensors))
        results.append(rec)
        print(key,seed,'samples',n*k,'bitwise',same,'max delta',err,flush=True)
    assert results
    receipt=dict(model=key,source=hashfile(origin/'selection.json'),n=n*k,members=results,
                 total_s=time.perf_counter()-tick,torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name())
    savej(out/'refit.json',receipt)
    return receipt
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('models',nargs='+',choices=[p.name for p in (ROOT/'weights').glob('*')if p.is_dir()])
    cli.add_argument('--windows',type=Path,default=ROOT.parent/'Training_windows.zip')
    cli.add_argument('--seed',type=int,choices=(803,1907,4123))
    cli.add_argument('--strict',action='store_true')
    args=cli.parse_args()
    if not __debug__:raise RuntimeError('Do not use Python -O.')
    for key in args.models:
        d=refit(key,args.windows,ROOT/'refit'/key,args.seed)
        if args.strict:assert all(r['identical']for r in d['members'])
        torch.cuda.empty_cache()

