"""Read-only assessment of the precomputed tables and temporal models."""
from reference import *
from scipy.integrate import trapezoid
from temporal_eval import metrics
from protocol import GRIDS
from inference import PRED
def compact(cases):
    return {k:float(np.mean([x[k] for x in cases.values()])) for k in ['mass_rms_pct','mass_l2_pct','G_l2_pct','D_l2_pct','net_l2_pct','net_rms_g_s','max_early_kg']}|dict(wrong=sum(x['direction_errors'] for x in cases.values()),tested=sum(x['strong'] for x in cases.values()))
def report():
    labels=load_logs();out={};snap={}
    frames=(EVAL/'label_audit.json').is_file()
    if frames:m0=np.stack([np.load(LABEL/i/'totals.npy') for i in FINAL])
    for tag,grid in GRIDS.items():
        tab=out.setdefault(tag,{});snap[tag]={}
        with np.load(PRED/(tag+'.npz')) as f:
            time=f['time']
            for meth in f.files:
                if meth=='time':continue
                y=f[meth]
                g=tab[meth]={}
                for i,a,p in zip(FINAL,labels,y):
                    s=metrics(a,p,time)
                    s['stock_end_cfd_kg']=float(a[-1,0]);s['stock_end_kg']=float(p[-1,0]);s['end_rel_pct']=float(100*(p[-1,0]/a[-1,0]-1))
                    s['end_net_kg_s']=float(p[-1,1]-p[-1,2]);s['end_net_cfd_kg_s']=float(a[-1,1]-a[-1,2])
                    s['peak_gross_generation_kg_s']=float(np.max(p[:,1]));s['onset_delta']=float(s['onset']-s['reference_onset']) if s['onset'] is not None else None
                    s['curve_sum_G_D_kg']=trapezoid(p[:,1:3],x=time,axis=0).tolist()
                    s['cfd_sum_G_D_kg']=trapezoid(a[:,1:3],x=time,axis=0).tolist()
                    s['dM_minus_net_kg_s_rms']=float(np.mean((p[:,4]-p[:,3])**2)**.5)
                    s['integrated_imbalance_abs_kg']=float(abs(p[-1,0]-trapezoid(p[:,3],x=time)))
                    g[i]=s
                g['mean']=compact(g)
                if frames:
                    z=snap[tag][meth]={}
                    for subset,sel in [('all',np.ones(41,bool)),('between',~np.isin(np.arange(41),grid)),('knots',np.isin(np.arange(41),grid))]:
                        if sel.sum()==0:continue
                        item={i:metrics(a[sel],b[::100][sel],time[::100][sel]) for i,a,b in zip(FINAL,m0,y)}
                        item['mean']=compact(item)
                        z[subset]=item
    dump(EVAL/'dense_700.json',out)
    if frames:dump(EVAL/'snapshot_700.json',snap)
    print('Every 0.05 s, mass % R04 R05 R06, mean %. Formation L2, net L2 %, direction errors, time offset')
    for tag in GRIDS:
        for meth in (['temperature','phase','phase_rate','root','root_mass','all_six','carrier','neural_raw','algebra','control','rate_hermite','pinn'] if tag=='s05' else ['phase','algebra','rate_hermite','pinn']):
            q=out[tag][meth];m=q['mean']
            print(tag,meth,*[round(q[t]['mass_rms_pct'],3) for t in FINAL],*[round(m[k],3) for k in ('mass_rms_pct','G_l2_pct','net_l2_pct')],m['wrong'],[round(q[i]['onset_delta'],2) for i in FINAL])
if __name__=='__main__':report()

