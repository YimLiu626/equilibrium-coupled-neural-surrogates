"""Fixed-cohort motion and independent radius forecast. The CFD parcel weights are only for statistics."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,time,argparse
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
import numpy as np
ROOT=Path(__file__).resolve().parent
DIAMETERS=(10,20,30,300)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def interior(p):
    # Bounds are the extrema of the canonical CAS nodes. The tolerance handles round-off on boundary faces.
    x=p['x']
    return ((x>=np.array([-2.4,-2.,-1.2])-1.e-8)&(x<=np.array([3.8,2.,2.8])+1.e-8)).all(axis=1)
def match(a,b):
    _,i,j=np.intersect1d(a['uid'],b['uid'],assume_unique=True,return_indices=True)
    assert np.allclose(a['w'][i],b['w'][j],rtol=1e-8,atol=1e-14)
    assert (a['diam'][i]==b['diam'][j]).all()
    return i,j
def radius(x,w):
    w=w/w.sum()
    c=w@x
    return np.sqrt((w@((x-c)**2)).sum())
def operator(tree,q,k=4):
    distance,indices=tree.query(q,k=k,workers=1)
    p=1./np.maximum(.01,distance);p/=p.sum(1)[:,None]
    assert np.max(abs(p.sum(1)-1))<1e-12
    return csr_matrix((p.ravel(),indices.ravel(),np.arange(0,k*(len(q)+1),k)),shape=(len(q),tree.n)).T.tocsr()
def moments(x,w):
    m=w[:,0];total=m.sum();s=m@x
    q=(m@(x*x)).sum();xy=np.einsum('ij,ij->',x,w[:,1:])
    a=np.clip(x[:,(0,2)],[-2.4,-1.2],[3.8,2.8])
    assert np.max(abs(a-x[:,(0,2)]))<1.e-8
    i=np.minimum(30,((a[:,0]+2.4)*5).astype(int))
    j=np.minimum(19,((a[:,1]+1.2)*5).astype(int))
    hist=np.bincount(j*31+i,weights=m,minlength=620)
    return np.r_[total,s,q,xy,hist]
def unpack(s):
    assert np.max(abs(s[:,0]/s[0,0]-1.))<1e-10
    z=s/s[:,0,None];c=z[:,1:4];q=z[:,4]
    drift2=((c-c[0])**2).sum(1)
    disp=q+q[0]-2*z[:,5]-drift2
    assert np.min(disp)>-1e-9
    disp[0]=0.
    return dict(center_m=c,radius_transport_m=np.sqrt(np.maximum(0,q-(c**2).sum(1))),
        drift_m=np.sqrt(drift2),dispersion_m=np.sqrt(np.maximum(0,disp)),mass_share_xz=z[:,6:].reshape(-1,20,31))
def run(p,span,theta):
    assert len(p)==5 and 0<span<=100 and span%5==0
    groups=[];a=p[-1]
    matched=[match(before,after)for before,after in zip(p,p[1:])]
    for diam in DIAMETERS:
        x=[];y=[]
        for before,after,(i,j)in zip(p,p[1:],matched):
            keep=before['diam'][i]==diam
            x.append(before['x'][i[keep]]);y.append(after['x'][j[keep]])
        x=np.ascontiguousarray(np.concatenate(x));y=np.ascontiguousarray(np.concatenate(y))
        sel=a['diam']==diam
        orig=a['x'][sel]
        assert len(orig)>0 and len(x)>100
        w=a['w'][sel,None]*np.column_stack([np.ones(len(orig)),orig])
        tree=cKDTree(x,leafsize=24)
        start=operator(tree,orig);advance=operator(tree,y)
        rows=[moments(orig,w)];w=start@w
        for dt in range(5,span+1,5):
            rows.append(moments(y,w))
            if dt<span:w=advance@w
        groups.append(rows)
    z=np.asarray(groups)
    combined=unpack(z.sum(0))
    sep=[unpack(group) for group in z]
    i,j=match(p[0],p[-1])
    change=radius(a['x'][j],a['w'][j])-radius(p[0]['x'][i],p[0]['w'][i])
    timeline=np.arange(0,span+1,5)
    # A separate scalar forecast of the radius fitted from matched cohorts. It does not move or reweight any parcel.
    practical=combined['radius_transport_m'][0]+change*(theta/20.)*(-np.expm1(-timeline/theta))
    assert practical.min()>0. and np.allclose(combined['mass_share_xz'].sum((1,2)),1.,rtol=1e-9)
    out=dict(**combined,radius_trend_m=practical,diameters_um=np.asarray(DIAMETERS),
        x_edges_m=np.linspace(-2.4,3.8,32),z_edges_m=np.linspace(-1.2,2.8,21),lead_s=timeline)
    out.update({'by_diameter_'+k:np.array([s[k]for s in sep])for k in combined})
    return out
def main(name,outdir=None,strict=False):
    doc=json.loads((ROOT/'particle_inputs.json').read_text(encoding='utf8'))[name]
    cut=doc['cut'];end=doc['stop'];src=ROOT/'data'/name
    p=[]
    for lag in [20,15,10,5,0]:
        f=src/f'parcels_{lag}.npz'
        assert digest(f)==doc['files'][f.name]
        with np.load(f,allow_pickle=False)as z:
            cloud={k:z[k]for k in z.files}
        valid=interior(cloud)
        assert int((~valid).sum())==doc['excluded'][f.name]
        cloud={k:y[valid] for k,y in cloud.items()}
        cloud['diam']=np.rint(cloud['diam_um']).astype('i4')
        assert np.all(np.diff(cloud['uid'].astype('i8'))>0)and cloud['birth'].max()<=cut-lag+1.e-6
        p.append(cloud)
    start=time.perf_counter()
    ans=run(p,end-cut,doc['theta']);ans['time_s']=cut+ans['lead_s']
    signature={k:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()for k,a in ans.items()}
    outdir=ROOT/'results'/name if outdir is None else Path(outdir)/name
    outdir.mkdir(parents=True,exist_ok=True)
    np.savez(outdir/'particle_cloud.npz',**ans)
    if strict:
        expected=json.loads((ROOT/'verification'/('particles_'+name+'.json')).read_text(encoding='utf8'))
        assert signature==expected['fields']
    msg=dict(name=name,cut=cut,stop=end,count=len(p[-1]['uid']),excluded_at_origin=doc['excluded']['parcels_0.npz'],theta=doc['theta'],
        fields=signature,seconds=time.perf_counter()-start,strict=strict)
    (outdir/'particle_cloud.json').write_text(json.dumps(msg,indent=2)+'\n',encoding='utf8')
    print(name,'particles',msg['count'],'end',end,'radius',round(float(ans['radius_trend_m'][-1]),4),flush=True)
    return msg
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('case',choices=['all','U1','U2','U3','test_U1','test_U2','test_U3','forward','latest'])
    cli.add_argument('--out',type=Path)
    cli.add_argument('--strict',action='store_true')
    args=cli.parse_args()
    for case in (['U1','U2','U3'] if args.case=='all'else [args.case]):main(case,args.out,args.strict)

