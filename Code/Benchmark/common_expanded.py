from pathlib import Path
import numpy as np,json,hashlib,time,os,shutil
ROOT=Path(os.environ.get('JCP_OUTPUT_ROOT',Path(__file__).resolve().parent.parent/'Study'))/'Expanded'
CODE=Path(__file__).resolve().parent
PAPER=Path(os.environ.get('JCP_PAPER_ROOT',Path(__file__).resolve().parent.parent/'Paper_JCP'))
PAPER.mkdir(parents=True,exist_ok=True)
(PAPER/'Figures').mkdir(exist_ok=True)
DATA=ROOT/'Benchmark';DATA.mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for a in iter(lambda:f.read(2**20),b''):h.update(a)
 return h.hexdigest()
def dump(p,a):
 Path(p).parent.mkdir(parents=True,exist_ok=True)
 Path(p).write_text(json.dumps(a,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
PES=[2.,8.,32.];DAS=[.5,2.,8.];AMPS=[.25,.35,.45,.55,.65,.75,.85,.95,1.05]
TRAIN=[.25,.45,.65,.85,1.05];TEST=[.35,.55,.75,.95];SEEDS=[21072,21073,21074]
TIMES=np.arange(81)*.1
def key(law,pe,da,amp):return f'{law}_P{pe:g}_D{da:g}_A{amp:.2f}'
def grid(n):
 x=(np.arange(n)+.5)/n
 return np.meshgrid(x,x,indexing='ij')
def symbol(n,pe):
 k=2*np.pi*np.fft.fftfreq(n);kx,ky=np.meshgrid(k,k,indexing='ij')
 return -4*n*n/pe*(np.sin(kx/2)**2+np.sin(ky/2)**2)-1j*n*(np.sin(kx)+.35*np.sin(ky))
def carriers(n,pe,t):
 x,y=grid(n);L=symbol(n,pe)
 a0=1+.04*np.cos(2*np.pi*x)+.02*np.cos(2*np.pi*y)
 b0=1+.03*np.sin(2*np.pi*(x+y))
 return tuple(np.fft.ifft2(np.fft.fft2(v)*np.exp(L*t)).real for v in [a0,b0])
def equilibrium(law,amp,x,y,t,a,b):
 q=(1-np.exp(-3*t))*(.45+.6*np.cos(2*np.pi*x-np.pi*t)+.35*np.cos(2*np.pi*y))
 if law=='L':
  raw=a-(1.1-amp*q);bound=a;theta=.1
 else:
  K=1.21*np.exp(-2*amp*q)
  raw=.5*(a+b-np.sqrt((a-b)**2+4*K));bound=np.minimum(a,b);theta=np.log(1.1)
 return np.clip(raw,0,bound),raw,bound,theta
