"""Hash the complete forward computation before accessing the validation solutions."""
from bath import *
from protocol import GRIDS
from datetime import datetime,timezone
from pathlib import Path
import sys
LOCK=W/'frozen'/'seal.json'
def receipt(p):return dict(path=p.relative_to(W).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
def lock():
    assert not LOCK.exists()
    items=[]
    for name,pattern in [('src','*.py'),('models','*.pt'),('frozen/modes','*.npz'),('frozen/traces','*.npz'),
                         ('operator_cache/projected','*.*'),('operator_cache/provisional','*.npz'),('operator_cache/by_time','*.npz'),
                         ('inputs/quadrature','*.npy')]:
        items.extend(sorted((W/name).rglob(pattern)))
    items.extend([W/'protocol.json',W/'protocol_extended.json',D/'nominal.json',D/'ready.json',D/'geometry.npz',
                D/'endpoints.json',W/'frozen/decoder_checks.json'])
    results=read(W/'frozen/decoder_checks.json')
    assert len(results)==24
    assert max(max(s['max_decoder_relative_l2']) for s in results)<1e-5
    assert max(s['largest_integral_mismatch'] for s in results)<1e-7
    assert all(read(W/'models'/g/'time_pinn.json')['train']==list(DEV) and read(W/'models'/g/'time_pinn.json')['grid']==ks for g,ks in GRIDS.items())
    assert all(read(W/'models'/g/'time_pinn.json')['history'][-1][1]>0 and read(W/'models'/g/'time_control.json')['history'][-1][1]>0 for g in GRIDS)
    assert all((W/'frozen/traces'/(g+'.npz')).exists() for g in GRIDS)
    manifests=[receipt(p) for p in items]
    dump(LOCK,dict(utc=datetime.now(timezone.utc).isoformat(),train=list(DEV),test=list(FINAL),primary='s05',
        sparse_primary=['b11','b21'],report_all=list(GRIDS),source_labels='Only six endpoint temperature CFD series. At prediction, 700 C is specified by its nominal material properties, table, and operating settings.',
        sparse_design='Equal and non-uniform designs; method choices based on endpoint studies only. b11 and b21 fixed before scoring.',
        evaluation='Previous exposure in earlier studies; 700 C retrospective holdout in the new run. No post-scoring tuning.',
        headline_seed=230906,extra_time_seeds=[84031,15283],no_refit_after_lock=True,
        primary_errors='Equal mean of per-case RMS relative stock errors over M>=0.02 kg and mean volume-weighted spatial relative L2. Same evaluation times for all methods.',
        items=manifests))
    print(len(items),sum(i['bytes'] for i in manifests),sha(LOCK),flush=True)
def check(all_files=False):
    data=read(LOCK)
    assert data['train']==list(DEV) and data['test']==list(FINAL)
    for obj in data['items']:
        if all_files or obj['path'].startswith(('src/','frozen/traces/','models/','protocol','inputs/nominal')):
            assert receipt(W/obj['path'])==obj,obj
    return sha(LOCK)
if __name__=='__main__':
    if '--verify' in sys.argv:print('verified',check(True))
    else:lock()
