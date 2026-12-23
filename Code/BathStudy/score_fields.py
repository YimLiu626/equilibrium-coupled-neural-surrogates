"""Unseen temperature: full 860626-cell metrics with zeros outside the predicted support."""
from inference import *
from reference import LABEL,EVAL
from seal import check
import argparse,sys
def prep(t,v,x):
    ref=np.empty((41,2,len(v)),dtype='f8')
    meta=[]
    for k in range(41):
        a=np.load(LABEL/t/f'{k:02d}.npy',mmap_mode='r')
        ref[k]=a;m,n=a;g=np.maximum(n,0)
        u=v*g
        meta.append(dict(m=float(v@m),M2=float(v@(m*m)),N2=float(v@(n*n)),G2=float(v@(g*g)),G=float(v@g),
            N=float(v@n),act=float(v@(n>1e-4)),mu=u@x.astype('f8')/max(u.sum(),1e-30)))
    return ref,meta
def one(t,a,p,v,x,s):
    m,n=p;y,r=a;gt=float(s['m']);G=float(s['G'])
    pm=v@m;pn=v@n;gp=np.maximum(n,0);pg=v@gp
    # Full-grid squared norms retain the energy of all cells outside the active union.
    def err(y,p,total):
        return float(np.sqrt(max(0.,total+v@(p*(p-2*y)))/max(total,1.e-25)))
    if G>=1.e-4:
        mask=n>1.e-4
        i=float(v@(mask&(r>1.e-4)));u=s['act']+float(v@mask)-i
        centre=float(np.linalg.norm((v*gp)@x/pg-s['mu'])) if pg>1e-14 else None
        iou=i/u if u>0 else None
    else:centre=iou=None
    return dict(time=int(t),cfd_kg=gt,pred_kg=float(pm),mass_rel=float((pm-gt)/gt) if gt>=.02 else None,
        mass_abs_kg=float(abs(pm-gt)),cfd_generation=G,pred_generation=float(pg),cfd_net=s['N'],pred_net=float(pn),
        concentration_l2=err(y,m,s['M2']) if gt>=.02 else None,
        net_field_l2=err(r,n,s['N2']) if G>=1.e-4 else None,
        positive_field_l2=err(np.maximum(r,0),gp,s['G2']) if G>=1.e-4 else None,
        iou=iou,centre_m=centre,missed_fraction=float(max(0.,1-np.sum(v*np.maximum(r,0)*(n>1.e-4))/G)) if G>=1.e-4 else None,
        wrong_sign=bool(abs(s['N'])>=1.e-4 and pn*s['N']<=0),min_concentration_kg_m3=min(0.,float(m.min())))
def summary(rows):
    if not rows:return {}
    get=lambda k:np.array([r[k] for r in rows if r[k]!=None])
    avg=lambda q,func=np.mean:float(func(q)) if len(q) else None
    l2=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1.e-14)*100)
    m=get('mass_rel');c=get('concentration_l2');q=get('net_field_l2');i=get('iou')
    return dict(frames=len(rows),mass_frames=len(m),source_frames=len(q),
        mass_rms_pct=avg(100*m,lambda z:np.mean(z*z)**.5),mass_l2_pct=l2(get('pred_kg'),get('cfd_kg')),max_early_g=max([j['mass_abs_kg']*1000 for j in rows if j['mass_rel']==None]+[0.]),
        field_pct=avg(100*c),field_max_pct=avg(100*c,np.max),rate_pct=avg(100*q),rate_max_pct=avg(100*q,np.max),
        positive_pct=avg(100*get('positive_field_l2')),net_l2_pct=l2(get('pred_net'),get('cfd_net')),G_l2_pct=l2(get('pred_generation'),get('cfd_generation')),
        region_pct=avg(100*i),min_region_pct=avg(100*i,np.min),center_mm=avg(1000*get('centre_m')),miss_pct=avg(100*get('missed_fraction')),
        wrong_sign=int(sum(get('wrong_sign'))),negative_frames=int(sum(get('min_concentration_kg_m3')<0)))
def assess(t,only=None):
    assert (LABEL/t/'audit.json').exists()
    seal=check();j=FINAL.index(t);tic=time.time()
    v,x=mesh();x=x.astype('f8');ref,meta=prep(t,v,x)
    folder=EVAL/'fields'/t;folder.mkdir(exist_ok=True,parents=True)
    for tag in (only or ['s05','b11','b21','s10','s20','s40','a11','a21']):
        times=np.arange(41)*5;times_in=np.array(GRIDS[tag])*5
        use=METHODS if tag=='s05' else ['phase','root','phase_rate','algebra','control','rate_hermite','pinn']
        saved=folder/f'{tag}.json'
        if saved.exists() and read(saved)['seal']==seal:continue
        results={};peak=0.
        with np.load(PRED/(tag+'.npz')) as bundle:
            for method in use:
                amp=bundle[method][j,::100]
                if tag=='s05' and method in ['phase_rate','rate_hermite','control']:
                    results[method]=results['phase' if method=='phase_rate' else 'pinn'] if 'pinn' in results or method=='phase_rate' else None
                    continue
                ids,Y=knots(tag,t,method)
                # Only active support is materialized. Reference norms and reference
                # totals are computed on all cells, including off-support mass.
                vv=v[ids];xx=x[ids];rows=[]
                if len(times_in)==41:
                    def sequence():
                        for z in Y:yield z.astype('f8')
                    decoded=sequence()
                else:decoded=block_decode(Y,vv,times_in,times,amp)
                for k,b in enumerate(decoded):
                    row=one(k*5,ref[k][:,ids],b,vv,xx,meta[k])
                    diff=max(abs(row['pred_kg']-amp[k,0]),abs(row['pred_generation']-amp[k,1]),abs(row['pred_net']-amp[k,3]))
                    peak=max(peak,diff)
                    assert diff<1.e-5,(t,k,method,diff)
                    rows.append(row)
                groups={s:summary([z for z in rows if fn(z['time'])]) for s,fn in
                          [('all',lambda t:True),('knots',lambda t:t in times_in),('between',lambda t:t not in times_in)]}
                results[method]=dict(frames=rows,**groups)
                del Y,ids,decoded
        if tag=='s05':
            for key in ('rate_hermite','control'):results[key]=results['pinn']
        dump(saved,dict(case=t,tag=tag,seal=seal,methods=results,peak_scalar_field_disagreement=peak))
        print(t,tag,'elapsed',round(time.time()-tic,1),*(str(key)+':'+','.join('%.3f'%results[key]['all'][n] for n in ['mass_rms_pct','field_pct','rate_pct','region_pct']) for key in ['phase','pinn']),flush=True)
if __name__=='__main__':
    for i in (sys.argv[1:] or FINAL):assess(i)
