"""Linear forced relaxation of the integrated equilibrium perturbation.
No measured quantity at the query is required. Use the nearest reference(s)
to cancel temporal interpolation error common to all compositions.
"""
from bath import *
from protocol import GRIDS
from anchors import loads
from time_op import onset
from scipy.interpolate import CubicSpline,PchipInterpolator
def propagate(time,E,kind='cubic'):
    # deltaM'+deltaM = deltaE for tau = 1s. Integrate cubic polynomials
    # exactly on each interval. The integral is initialized at equilibrium zero.
    if kind=='pchip':p=PchipInterpolator(time,E,axis=0)
    else:p=CubicSpline(time,E,bc_type='natural',axis=0)
    c=p.c;h=np.diff(time);res=np.zeros_like(E)
    for k,t in enumerate(h):
        aa,b,d,g=c[:,k]
        # particular polynomial z(x) for z'+z=p(x)
        v=b-3*aa;w=d-2*v;z=g-w
        res[k+1]=((aa*t+v)*t+w)*t+z+(res[k]-z)*np.exp(-t)
    return res
def reference(tag,l,h,t,method='linear'):
    y=loads(tag);a=y[DEV.index(l)];b=y[DEV.index(h)];p=P[t]
    z=(p['z']-P[l]['z'])/(P[h]['z']-P[l]['z'])
    f=(p['T']-P[l]['T'])/(P[h]['T']-P[l]['T'])
    aux=(1-f)*a[:,4]+f*b[:,4]
    A=a[:,:4]/P[l]['J'];B0=b[:,:4]/P[h]['J']
    if method=='linear':
        out=((1-z)*A+z*B0)*p['J']
    elif method=='root':
        out=((1-z)*np.sqrt(np.maximum(A,0))+z*np.sqrt(np.maximum(B0,0)))**2*p['J']
    elif method=='near':
        out=(A if z<=.5 else B0)*p['J']
    elif method=='cubic':
        seq=sorted(DEV,key=lambda i:P[i]['z'])
        args=np.array([P[i]['z'] for i in seq])
        V=np.stack([y[DEV.index(i),:,:4]/P[i]['J'] for i in seq])
        out=PchipInterpolator(args,V,axis=0)(p['z'])*p['J']
    return np.column_stack([out,aux])
def correction(tag,t,Y,ref,kind='cubic',startup=True):
    times=5*np.array(GRIDS[tag])
    m,g,d=Y[:,:3].T
    net=g-d;E=m+net
    M,G,D,L,Z=ref.T;E0=M+G-D
    delta=E-E0
    proposed=M+propagate(times,delta,kind)
    proposed=np.clip(proposed,0,np.maximum(E,0)*2.0)
    nraw=E-proposed
    if startup:
        t0=onset(times,ref[None],np.array([P[t]['z']]))[0]
        age=np.maximum(0,times-t0)
        # The local network sees support at the exact time; rely on its rate
        # at startup where a 5 s quadrature spans the entire induction.
        beta=np.minimum(1.,age/np.maximum(2*np.r_[1,np.diff(times)],1.))
        beta=np.where(age<=1.5,0.,beta)
        nraw=(1-beta)*net+beta*nraw
    return nraw
def pilot():
    names=np.load(W/'development/pair_diagnostic.npz')
    for t,l,h in [('R01','R02','R08'),('R01','R03','R08'),('R07','R02','R08'),('R07','R03','R08')]:
        q=names[f'{t}_{l}_{h}_local'];Y=np.vstack([np.zeros(3),q[:,12:15]])
        GT=np.vstack([np.zeros(3),q[:,9:12]]);gt=GT[:,1]-GT[:,2];m=GT[:,0]
        sel=m>.02
        def show(a):
            e=Y[:,0]+Y[:,1]-Y[:,2]-a
            return [round(100*np.linalg.norm(a-gt)/np.linalg.norm(gt),3),int(((a*gt<=0)&(abs(gt)>1e-4)).sum()),round(100*np.mean((e[sel]/m[sel]-1)**2)**.5,3)]
        print(t,l,h,'raw',show(Y[:,1]-Y[:,2]))
        for mix in ('linear','root','near'):
            r=reference('s05',l,h,t,mix)
            print(mix,'cubic, pchip',*[show(correction('s05',t,Y,r,inter)) for inter in ('cubic','pchip')])
if __name__=='__main__':pilot()
