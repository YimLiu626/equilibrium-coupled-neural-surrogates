"""Causal bulk and spatial correction for the 700 C bath. SI units, 5 s reporting, tau=1 s."""
import numpy as np
def shape(v,xyz,m):
    w=v*m;total=w.sum()
    if total<1.e-10:raise ValueError('The present model needs an established suspended phase.')
    c=w@xyz/total
    r=np.sqrt(max(0.,(w@(xyz*xyz)).sum()/total-c@c))
    return np.r_[c,r]
def reference(v,xyz,hist):
    # Use only the archived incoming states. Temperatures are temperature deficits.
    orig=np.array([shape(v,xyz,h[3].astype('f8')) for h in hist])
    cool=np.array([shape(v,xyz,h[0].astype('f8')) for h in hist])
    intervals=np.array([5.,15.,25.])[:,None]
    dm=(orig[0]-orig[1:])/intervals;dh=(cool[0]-cool[1:])/intervals
    # Ridge shrinkage toward common advection, to handle vanishing thermal drift.
    prior=np.array([.75,.75,1.,1.])
    w=np.array([.15,.35,.5])[:,None]
    denom=(w*dh**2).sum(0)
    eps=.003**2
    coupling=np.clip(((w*dm*dh).sum(0)+eps*prior)/(denom+eps),.15,1.6)
    return orig[0],cool[0],coupling,(w*dm).sum(0)
def proposed(v,xyz,active,ref,lead):
    m0,h0,coupling,trend=ref
    transported=shape(v,xyz,active[3].astype('f8'))
    heat=shape(v,xyz,active[0].astype('f8'))
    guided=m0+(heat-h0)*coupling
    duration=60.*(1.-np.exp(-lead/60.))
    extrap=m0+duration*trend
    # The age of the forecast controls how strongly to use the advected thermal disturbance.
    mix=1.-np.exp(-lead/40.)
    target=transported+mix*np.array([.92,0.,.52,.75])*(guided-transported)
    target[3]=.72*target[3]+.28*extrap[3]
    return target,transported,guided
def shift(y,goal,v,xyz,coat,thermal,radius=True,extend=False):
    # Minimal weighted change in concentration. Leave the reaction rate and its sign unchanged.
    m=y[0].astype('f8');r=y[1].astype('f8')
    floor=np.maximum(-r,0.)
    room=np.maximum(m-floor,0.)
    # A cold cell can contain transported suspended material even when local signed production is negative.
    active=np.maximum(thermal,0.) if extend else np.zeros_like(room)
    ids=np.flatnonzero((room>1.e-10)|(active>.02))
    if len(ids)<20:raise ArithmeticError('Insufficient support for spatial reconstruction.')
    # Holding this weighted integral fixed includes the coating loss in trapezoidal quadrature.
    alpha=1.+2.5*coat/(2368.444+.24*thermal)
    pivot=xyz-goal[:3]
    basis=[alpha,pivot[:,0],pivot[:,2]]
    if radius:basis.append((pivot*pivot).sum(axis=1)-goal[3]**2)
    B=np.ascontiguousarray(np.stack(basis))
    rhs=-(B@(v*m));rhs[0]=0.
    R=B[:,ids];w=v[ids];support=room[ids]
    # The dense source core is expensive to distort. Changes are capped in very dilute cells.
    lo=-support
    hi=4.*support+active[ids]
    mob=support/(support+.035)
    if extend:
        mob=np.maximum(mob,np.clip((active[ids]-.02)/.18,0.,1.))
    x=np.zeros(len(rhs))
    complete=False
    for j in range(18):
        delta0=mob*(x@R)
        delta=np.clip(delta0,lo,hi)
        free=(delta0>=lo)&(delta0<=hi)
        err=rhs-R@(w*delta)
        if np.max(abs(err))<5.e-10:complete=True;break
        jac=(R*(w*mob*free))@R.T
        try:
            dx=np.linalg.solve(jac,err)
            if not np.isfinite(dx).all() or np.max(abs(dx))>100.:break
            x+=dx
        except np.linalg.LinAlgError:break
    if not complete:
        if radius:return shift(y,goal,v,xyz,coat,thermal,False,extend)
        return y.copy(),dict(applied=False,radius=False)
    m[ids]+=delta
    assert np.min(m)>-1.e-11 and np.min(m+r)>-1.e-10
    assert abs((v*alpha)@(m-y[0]))<1.e-8
    return np.stack([m,r]),dict(applied=True,radius=radius,iterations=j+1,
        delta_l2_pct=float(100.*np.sqrt((v@(m-y[0])**2)/(v@y[0]**2))))
def conservative(guess,active,coat,v,prev,rhs,forced_net=None):
    m,r=guess.astype('f8')
    pos=np.maximum(r,0.)
    sink=np.maximum(-r,0.)
    g=v@pos;b=v@sink
    d=v@np.maximum(-active[4].astype('f8'),0.) if forced_net is None else g-forced_net
    if min(g,b,d)<=0:raise ArithmeticError('Need nonzero precipitation and dissolution.')
    rem=np.maximum(m-sink,0.)
    sinks=(d/b)*sink
    z=coat/(2368.444+.24*active[0].astype('f8'))
    scale=(prev+2.5*(rhs+g-d-(v*z)@sinks)-d)/((v*(1+2.5*z))@rem)
    assert scale>0.
    y=np.stack([scale*rem+sinks,pos-sinks])
    return y
def record(y,active,coat,v,prev,rhs):
    m,r=y
    M=v@m;G=v@np.maximum(r,0.);D=v@np.maximum(-r,0.);L=(v*coat/(2368.444+.24*active[0].astype('f8')))@m
    err=M-prev-2.5*(rhs+G-D-L)
    assert abs(err)<1.e-8 and m.min()>=-1e-10 and np.min(m+r)>=-1.e-10 and np.isfinite(y).all(),(err,m.min(),(m+r).min())
    return dict(M=float(M),G=float(G),D=float(D),N=float(G-D),L=float(L),residual_kg=float(err))

