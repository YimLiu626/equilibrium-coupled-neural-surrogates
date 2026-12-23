"""Losses used to train the 50 s specialist and 100 s model."""
import torch
GROUPS=4
def loss(model,x,y,eq=1.):
    a,b=model(x)
    m,r,q,wm,wr,wq,vol,ms,gs=y.unbind(1)
    mass=wm*(a-m).square()
    signed=wr*(b-r).square()
    pos=wr*(torch.relu(b)-torch.relu(r)).square()
    thermo=wq*(a+b-q).square()
    residual=1.2*mass+.9*signed+.35*pos+.55*eq*thermo
    # The quadrature samples are stratified; these weights undo that change of measure.
    balance=(ms*(a-m)).mean().square()+(gs*(torch.relu(b)-torch.relu(r))).mean().square()
    onset=vol*(torch.asinh(500*b)-torch.asinh(500*r)).square()
    return residual.mean()+.35*balance+.025*onset.mean()
def objective(model,x,y,groups=GROUPS,eq=1.):
    a,b=model(x)
    m,r,q,wm,wr,wq,vol,ms,gs=y.unbind(1)
    dm=a-m;dr=b-r
    dp=torch.relu(b)-torch.relu(r)
    dd=torch.relu(-b)-torch.relu(-r)
    fit=1.2*wm*dm.square()+.9*wr*dr.square()+.35*wr*dp.square()+.55*eq*wq*(a+b-q).square()
    onset=vol*(torch.asinh(500*b)-torch.asinh(500*r)).square()
    # The within-frame integral is evaluated before squaring, so opposing errors at different times cannot cancel.
    def block(z):return z.reshape(groups,-1).mean(1)
    mass=block(ms*dm)
    g=block(gs*dp);d=block(gs*dd)
    # x[:,51] = (x + 1.5)/2; x[:,53] = z. Center the moment to split translation and mass errors.
    def moment(z):
        zbar=block(ms*m*z)/block(ms*m).clamp(min=.1)
        return block(ms*dm*z)-zbar*mass
    mx=moment(x[:,51]);mz=moment(.5*x[:,53])
    balance=.65*mass.square()+.35*(g.square()+d.square())+.65*(g-d).square()+.60*(mx.square()+mz.square())
    return fit.mean()+.025*onset.mean()+balance.mean()
