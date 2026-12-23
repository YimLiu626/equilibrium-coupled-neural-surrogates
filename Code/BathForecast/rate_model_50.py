"""Short-horizon prediction of the small residual of precipitation and dissolution."""
from pathlib import Path
import json,numpy as np
def state(h,u):
    m,g,d=np.asarray(h).T
    rate=g-d
    mag=max(g[-1]+d[-1],1e-6)
    trend=(rate[-1]-rate[0])/mag
    return np.array([m[-1]/mag/24.,2.*rate[-1]/mag,trend*3.,(g[-1]-g[0])/mag*4.,
          (g[-1]-g[-2])/mag*6.,(rate[-1]-rate[-2])/mag*4.,(u-2.)*.21]),mag
def predict(h,u,learned,steps):
    m,g,d=np.asarray(h).T; n=g-d
    x,s=state(h,u)
    out=[]
    for i in range(steps):
        step=learned['offsets'][i]
        X=np.asarray(step['X']);Y=np.asarray(step['Y'])
        dist=((X-x)**2).sum(axis=1)
        # A fixed local linear smoother with the intercept regularized by recent kinetic history.
        K=np.exp(-dist/.20)
        dt=5*(i+1)
        prior=(n[-1]/s)*np.exp(-dt/30.)
        A=np.column_stack([np.ones(len(dist)),X-x])
        scale=np.diag([1.5]+[.6]*len(x))
        target=np.zeros(A.shape[1]);target[0]=prior;target[2]=np.exp(-dt/30.)*.5
        coeff=np.linalg.solve((A.T*K)@A+scale,A.T@(K*Y)+scale@target)
        out.append(float(coeff[0]*s))
    return np.array(out)
