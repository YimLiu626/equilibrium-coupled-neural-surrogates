from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
S=ROOT/'Expanded';G=PAPER/'Figures';PRE=ROOT/'Previews';PRE.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'font.weight':'bold','font.style':'italic',
 'axes.labelsize':8,'axes.labelweight':'bold','xtick.labelsize':6.8,'ytick.labelsize':6.8,
 'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
 'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix','savefig.facecolor':'white'})
COL={'Linear':'#9A774E','Linear + mass':'#7E6B4B','Phase interpolation':'#B18A2C','Phase + mass':'#008576',
'Independent outputs':'#8056A5','Residual penalty':'#C56726','Coupled outputs':'#5B91B8','Coupled + mass':'#075B92',
'L-to-K transfer':'#BE5A78','Transfer + mass':'#BA4A75'}
METHODS=['Linear + mass','Phase + mass','Independent outputs','Residual penalty','Coupled outputs','Coupled + mass']
def save(fig,name):
 fig.savefig(G/(name+'.pdf'),bbox_inches='tight',pad_inches=.03)
 fig.savefig(G/(name+'.svg'),bbox_inches='tight',pad_inches=.03)
 fig.savefig(PRE/(name+'.png'),bbox_inches='tight',dpi=160,pad_inches=.03)
 plt.close(fig);print('Figure',name,flush=True)
def panel(ax,s):
 ax.text(.5,1.04,'('+s+')',transform=ax.transAxes,ha='center',va='bottom',fontstyle='normal',fontsize=10)
 ax.grid(axis='y',ls=(0,(2,3)),color='#ccd5de',lw=.4,zorder=0)
def run():
 scores=read(S/'scores.json');curves=read(S/'curves.json');summary=read(S/'summary.json')
 # Aggregate all cases equally; each trained method has three fits per case.
 fig,axs=plt.subplots(3,2,figsize=(7.2,7.9))
 fig.subplots_adjust(left=.09,right=.98,bottom=.07,top=.92,hspace=.43,wspace=.30)
 for j,law in enumerate(['L','K']):
  for i,metric in enumerate(['concentration','rate']):
   ax=axs[i,j];panel(ax,chr(97+i*2+j))
   names=METHODS+(['Transfer + mass']if law=='K'else[])
   for k,method in enumerate(names):
    v=np.array([r[metric]for r in curves if r['law']==law and r['method']==method])
    avg=v.mean(0)
    ax.plot(TIMES[1:],avg,color=COL[method],ls=['--','-.',':','--','-.','-','-'][k],lw=1.35)
   ax.axvline(2,color='#555',lw=.6,ls=(0,(2,2)))
   ax.set(xlabel='time',ylabel=('concentration error (%)'if i==0 else'local-rate error (%)'),xlim=(.1,8))
   ax.text(.97,.94,'linear solubility'if law=='L'else'solubility product',transform=ax.transAxes,ha='right',va='top',fontsize=7)
 ax=axs[2,0];panel(ax,'e')
 for method in METHODS:
  v=[r for r in scores if r['method']==method]
  for law,mk in[('L','o'),('K','s')]:
   vv=[r for r in v if r['law']==law]
   ax.scatter([max(r['equation'],1e-6)for r in vv],[r['rate']for r in vv],s=10,color=COL[method],marker=mk,alpha=.5,linewidths=.3,edgecolors='white')
 ax.set_xscale('log');ax.set(xlabel='phase-equation residual (%)',ylabel='local-rate error (%)')
 ax=axs[2,1];panel(ax,'f')
 labels=['Linear + mass','Phase + mass','Residual penalty','Coupled + mass','Transfer + mass']
 width=.35;x=np.arange(len(labels))
 for j,law in enumerate(['L','K']):
  vals=[]
  for name in labels:
   a=[r['iou']for r in summary if r['law']==law and r['method']==name]
   vals.append(a[0]if a else np.nan)
  ax.bar(x+(j-.5)*width,vals,width,color=('#768E9E'if j==0 else'#075B92'),label=law)
 ax.set_xticks(x,labels,rotation=35,ha='right',fontsize=6.5);ax.set_ylabel('precipitation-region IoU (%)');ax.set_ylim(70,100)
 handles=[Line2D([],[],color=COL[m],lw=1.7,ls=['--','-.',':','--','-.','-'][j],label=m)for j,m in enumerate(METHODS)]
 handles.append(Line2D([],[],color=COL['Transfer + mass'],lw=1.7,label='L-to-K + mass'))
 fig.legend(handles=handles,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.52,1.005),columnspacing=1.2,fontsize=7.6)
 save(fig,'Benchmark_accuracy')
 # Cross-regime scores.
 fig,axs=plt.subplots(2,3,figsize=(7.2,4.8))
 fig.subplots_adjust(left=.08,right=.93,bottom=.14,top=.94,hspace=.5,wspace=.35)
 for row,metric in enumerate(['concentration','rate']):
  vals=[]
  for c,method in enumerate(['Linear + mass','Phase + mass','Coupled + mass']):
   z=np.array([[np.mean([r[metric]for r in scores if r['law']=='K'and r['method']==method and r['Pe']==pe and r['Da']==da])for da in DAS]for pe in PES])
   vals.append(z)
  vmax=max(v.max()for v in vals)
  for c,z in enumerate(vals):
   ax=axs[row,c];panel(ax,chr(97+row*3+c))
   im=ax.imshow(z,origin='lower',cmap='YlGnBu',vmin=0,vmax=vmax)
   for i in range(3):
    for j in range(3):ax.text(j,i,f'{z[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white'if z[i,j]>.52*vmax else'#152732')
   ax.set_xticks(range(3),['0.5','2','8']);ax.set_yticks(range(3),['2','8','32']);ax.set(xlabel='Da',ylabel='Pe')
   if row==0:ax.text(.5,1.25,['Linear + mass','Phase + mass','Coupled + mass'][c],transform=ax.transAxes,ha='center',fontsize=8)
  fig.colorbar(im,ax=axs[row,:],shrink=.85,pad=.02,label=metric+' error (%)')
 save(fig,'Benchmark_regimes')
 # Full-grid comparisons at common physical times, no smoothing in scores.
 case='K_P32_D2_A0.55'
 truth=np.load(S/'Benchmark'/(case+'.npz'))['m'];selected=np.load(S/'selected_predictions.npz')
 mlin=selected['Linear + mass|None'][0]
 mc=np.mean([selected[f'Coupled + mass|{seed}'][0]for seed in SEEDS],axis=0)
 x,y=grid(64);Es=[]
 for t in TIMES:
  a,b=carriers(64,32,float(t));Es.append(equilibrium('K',.55,x,y,float(t),a,b)[0])
 E=np.array(Es)
 for kind,data,cm,lo,hi in [('m',[truth,mlin,mc],'viridis',0,float(max(truth.max(),mlin.max(),mc.max()))),
                           ('r',[2*(E-truth),selected['Linear + mass|None'][1],np.mean([selected[f'Coupled + mass|{seed}'][1]for seed in SEEDS],0)],'PuOr_r',-.6,.6)]:
  fig,axs=plt.subplots(3,4,figsize=(7.1,5.6),sharex=True,sharey=True)
  fig.subplots_adjust(left=.12,right=.91,bottom=.07,top=.92,wspace=.07,hspace=.13)
  for i,(method,arr)in enumerate(zip(['Reference','Linear + mass','Coupled + mass'],data)):
   for j,idx in enumerate([5,10,20,80]):
    ax=axs[i,j];im=ax.imshow(arr[idx].T,origin='lower',extent=(0,1,0,1),cmap=cm,vmin=lo,vmax=hi,interpolation='bilinear')
    ax.add_patch(Circle((.65,.5),.16,fill=False,edgecolor='#6450b5',lw=.6,ls=(0,(3,2))))
    ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.tick_params(labelsize=6,pad=1)
    if i==0:ax.text(.5,1.08,f't = {TIMES[idx]:g}',transform=ax.transAxes,ha='center',fontsize=8)
    if j==0:ax.set_ylabel(method+'\ny',fontsize=7)
    if i==2:ax.set_xlabel('x',fontsize=7)
  fig.colorbar(im,ax=axs.ravel().tolist(),fraction=.028,pad=.02,label='solid concentration'if kind=='m'else'signed reaction rate')
  save(fig,'Benchmark_fields'if kind=='m'else'Benchmark_rates')
 # Reference accuracy, training and reaction cycling.
 ver=read(S/'Benchmark/reference_verification.json')
 fig,axs=plt.subplots(2,2,figsize=(7.1,5.3))
 fig.subplots_adjust(left=.10,right=.98,bottom=.10,top=.94,wspace=.30,hspace=.40)
 ax=axs[0,0];panel(ax,'a')
 for n,c in zip([32,64,128],['#8056A5','#008576','#075B92']):
  v=[r for r in ver['forced_mode']if r['n']==n];v.sort(key=lambda r:r['dt'])
  ax.loglog([r['dt']for r in v],[r['semidiscrete_error']for r in v],'o-',ms=3,color=c,label=f'n = {n}')
 ax.set(xlabel='time step',ylabel='relative temporal error');ax.legend(frameon=False,fontsize=7)
 ax=axs[0,1];panel(ax,'b')
 for h,c in zip([.04,.02,.01,.005],['#9A774E','#8056A5','#008576','#075B92']):
  v=[r for r in ver['forced_mode']if r['dt']==h]
  ax.loglog([1/r['n']for r in v],[r['continuum_error']for r in v],'o-',ms=3,color=c,label=f'h = {h:g}')
 ax.set(xlabel='cell width',ylabel='relative continuum error');ax.legend(frameon=False,fontsize=7)
 ax=axs[1,0];panel(ax,'c')
 for kind,c in [('independent','#8056A5'),('penalty','#C56726'),('coupled','#075B92')]:
  for j,seed in enumerate(SEEDS):
   meta=read(S/'Weights'/f'joint_{kind}_{seed}.json');h=np.array(meta['history'])
   ax.semilogy(h[:,0],h[:,1],color=c,ls=['-','--',':'][j],lw=1.1,label=kind if j==0 else None)
 ax.set(xlabel='AdamW step',ylabel='training objective');ax.legend(frameon=False,fontsize=7)
 ax=axs[1,1];panel(ax,'d')
 for da,c in zip(DAS,['#8056A5','#008576','#075B92']):
  h=np.load(S/'Benchmark'/(key('K',32,da,.55)+'.npz'))['hist']
  ax.plot(TIMES,h[:,1],color=c,lw=1.2,label=f'G, Da = {da:g}')
  ax.plot(TIMES,h[:,2],color=c,lw=1.2,ls='--',label=f'D, Da = {da:g}')
 ax.set(xlabel='time',ylabel='gross reaction rate');ax.legend(frameon=False,ncol=2,fontsize=6.8)
 save(fig,'Benchmark_verify')
 dump(ROOT/'figure_data.json',dict(score_source=str(S/'scores.json'),curve_source=str(S/'curves.json'),
  selected=str(S/'selected_predictions.npz'),figures=['Benchmark_accuracy','Benchmark_regimes','Benchmark_fields','Benchmark_rates','Benchmark_verify']))
if __name__=='__main__':run()

