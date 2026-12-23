"""Weighted POD of the predicted inventories. Compatible with the portable predictor."""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
def factor(z,mass,vol,ids):
    # z is mass density, shape [time,cell]. Normalize all active snapshots.
    good=np.where(mass>1.e-13)[0]
    if not len(good):raise ValueError('No support')
    A=z[good].astype('f4',copy=True)
    np.maximum(A,0,out=A)
    A*=vol[ids].astype('f4')[None]
    A/=mass[good,None].astype('f4')
    e=np.sum(A,axis=0,dtype='f8')
    mask=e>1.e-15
    dropped=float(e[~mask].sum())
    B=np.ascontiguousarray(A[:,mask])
    np.sqrt(B,out=B);del A
    # Snapshot POD. Discard only directions below Gram roundoff.
    gram=np.zeros((len(B),len(B)))
    for i in range(0,B.shape[1],24000):
        x=B[:,i:i+24000].astype('f8')
        gram+=x@x.T
    w,u=np.linalg.eigh(gram);order=np.argsort(-w);w=w[order];u=u[:,order]
    keep=w>max(1.e-13*w[0],1.e-14)
    v=u[:,keep];s=np.sqrt(w[keep]);c=v*s
    coeff=np.empty((len(z),len(s)),dtype='f8')
    j=np.argmin(abs(np.arange(len(z))[:,None]-good[None,:]),axis=1)
    coeff[:]=c[j]
    basis=np.empty((len(s),B.shape[1]),dtype='f4')
    for i in range(0,B.shape[1],24000):
        basis[:,i:i+24000]=((v/s).T@B[:,i:i+24000].astype('f8'))
    return ids[mask].astype('i4'),basis,coeff,1.-float(w[keep].sum()/w.sum()),dropped
def assemble(Y,vol,idx):
    # H is the retained portion, B and D are generated/dissolved over tau=1 s.
    d=np.maximum(-Y[:,1],0.)
    results={}
    for tag,z in [('retained',np.maximum(0.,Y[:,0]-d)),('generation',np.maximum(0.,Y[:,1])),('dissolution',d)]:
        a=z@vol[idx]
        cells,sp,co,loss,drop=factor(z,a,vol,idx)
        for key,val in [('cells',cells),('basis',sp),('coeff',co),('loss',loss),('drop',drop)]:
            results[tag+'_'+key]=val
    return results
def shape_weights(knots,t,active):
    """Cubic interpolation on unit-sphere coordinates. No extrapolation."""
    vec=np.eye(len(knots))
    mask=np.nonzero(active)[0]
    if not len(mask):return np.zeros((len(t),len(knots)))
    nn=np.argmin(abs(np.arange(len(knots))[:,None]-mask[None,:]),axis=1)
    return CubicSpline(knots,vec[mask[nn]],axis=0,bc_type='natural')(np.atleast_1d(t))
def fuse(H,B,D,m,g,d,vol):
    # Nonnegative H,B,D. Remove overlapping generated and dissolved
    # intensities so that integrating the signed rate returns G and D.
    if m<=1e-15 and g<=1.e-15:return np.zeros((2,len(vol)),dtype='f8')
    H=np.maximum(H,0.).astype('f8');B=np.maximum(B,0.).astype('f8');D=np.maximum(D,0.).astype('f8')
    H=H/max(np.sum(H),1.e-24)
    G=B/max(np.sum(B),1.e-24)
    L=D/max(np.sum(D),1.e-24)
    if g>0 and d>0:
        u=G*g-L*d
        b1=np.maximum(u,0.);d1=np.maximum(-u,0.)
        if b1.sum()>g*1.e-5 and d1.sum()>d*1.e-5:
            G=b1/b1.sum();L=d1/d1.sum()
    return np.stack([(H*max(m-d,0.)+L*d)/vol,(G*g-L*d)/vol])
def from_modes(basis,volume,knots,time,scalar):
    vectors=[]
    for name in ['retained','generation','dissolution']:
        ids,mat,co=[basis[name+'_'+kk] for kk in ['cells','basis','coeff']]
        chi=CubicSpline(knots,co,axis=0,bc_type='natural')(time)
        x=np.zeros(len(volume))
        x[ids]=(chi.astype('f4')@mat)**2
        vectors.append(x)
    return fuse(*vectors,*scalar[:3],volume)
def block_decode(Y,volume,knots,query,glob):
    """Same decoder in the equivalent snapshot basis, sharing one matrix product."""
    d=np.maximum(-Y[:,1],0.)
    out=[]
    for v in [np.maximum(0.,Y[:,0]-d),np.maximum(0.,Y[:,1]),d]:
        y=v@volume
        maps=shape_weights(knots,query,y>1e-13)
        V=np.sqrt(v.astype('f4')*volume.astype('f4')[None,:]/np.maximum(y[:,None],1.e-14).astype('f4'))
        out.append((maps.astype('f4')@V)**2)
    for i,t in enumerate(query):
        yield fuse(*[a[i] for a in out],*glob[i,:3],volume)
