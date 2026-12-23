"""Repeat only the temporal training with two new seeds. Same six groups and time mask."""
from time_op import *
from temporal_eval import metrics
def run():
    for s in (84031,15283):
        for g in GRIDS:
            for phy in [True,False]:
                suffix='_s'+str(s)
                f=W/'models'/g/('time_'+('pinn' if phy else 'control')+suffix+'.pt')
                if not f.exists():train(g,phy,seed=s,suffix=suffix)
    print('3 seeds complete')
if __name__=='__main__':run()
