"""Read allowed snapshot labels only, reduce and group. Independent mesh integrals."""
from bath import *
from protocol import GRIDS
def endpoints(tag):
    ids=GRIDS[tag];v,xyz=mesh()
    tgt=[]
    for i in DEV:
        rows=[]
        for k in ids:
            a=data(i,k);m=a[3].astype('f8')*a[4];n=a[5].astype('f8')
            M=v@m;G=v@np.maximum(n,0);N=v@n;L=v@(a[3]*a[6])
            # Effective cooling at zero solid, scaled for the wall-fed bulk.
            p=P[i];s=(1.-a[1]/(p['f']-p['f0']))
            potential=np.max(-a[0]/np.maximum(s,1e-5))/p['scale']
            rows.append([M,G,G-N,L,potential])
        tgt.append(rows)
    return np.array(tgt)
def loads(tag):
    path=D/'quadrature'/f'{tag}.npy'
    if path.exists():return np.load(path)
    path.parent.mkdir(exist_ok=True)
    y=endpoints(tag);np.save(path,y)
    return y
def interval(i,j):return P[i]['z']-P[j]['z']
def scale(i):return P[i]['J']
if __name__=='__main__':
    for g in GRIDS:
        y=loads(g)
        print(g,y.shape,'max L',float(y[:,:,3].max()),'activation')
        if g=='s05':print(np.round(y[:,:9,4],6))
