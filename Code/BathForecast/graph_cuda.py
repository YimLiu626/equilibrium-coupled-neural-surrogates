"""Compile a small four-field graph update with the NVRTC library bundled with the Al-Si environment."""
import os,ctypes as ct
from pathlib import Path
import torch
_lib=None
def load():
    global _lib
    if _lib:return _lib
    torch.cuda.init()
    torch.empty(1,device='cuda')
    folder=Path(torch.__file__).resolve().parent/'lib'
    _lib=ct.WinDLL(str(folder/'nvrtc64_120_0.dll')),ct.WinDLL('nvcuda.dll')
    return _lib
def success(rc):
    if rc:raise RuntimeError(f'CUDA return code {rc}')
def cptr(x):return ct.c_void_p(x)
class Kernel:
    def __init__(self,filename,name):
        lib,driver=load()
        src=Path(filename).read_bytes()
        p=cptr(0);B=ct.byref
        success(lib.nvrtcCreateProgram(B(p),src,b'rate_graph.cu',0,None,None))
        opts=(ct.c_char_p*2)(('--gpu-architecture=compute_%d%d'%torch.cuda.get_device_capability()).encode(),b'--std=c++14')
        rc=lib.nvrtcCompileProgram(p,2,opts)
        if rc:
            n=ct.c_size_t()
            success(lib.nvrtcGetProgramLogSize(p,B(n)))
            buf=ct.create_string_buffer(n.value);success(lib.nvrtcGetProgramLog(p,buf))
            raise RuntimeError(buf.value.decode(errors='replace'))
        n=ct.c_size_t()
        success(lib.nvrtcGetPTXSize(p,B(n)))
        buf=ct.create_string_buffer(n.value)
        success(lib.nvrtcGetPTX(p,buf))
        success(lib.nvrtcDestroyProgram(B(p)))
        self.module=cptr(0);self.func=cptr(0)
        success(driver.cuModuleLoadData(B(self.module),buf))
        success(driver.cuModuleGetFunction(B(self.func),self.module,name.encode()))
        self.run=driver.cuLaunchKernel
        self.stream=cptr(torch.cuda.current_stream().cuda_stream)
    def bind(self,n,*inputs):
        for q in inputs:
            if isinstance(q,torch.Tensor):assert q.is_cuda and q.is_contiguous()
        args=[cptr(t.data_ptr())if isinstance(t,torch.Tensor) else ct.c_int(t)if isinstance(t,int)else ct.c_float(float(t)) for t in inputs]
        ptr=(ct.c_void_p*len(args))(*(ct.addressof(q)for q in args))
        def invoke():
            keep=inputs,args,ptr
            success(self.run(self.func,(n+127)//128,1,1,128,1,1,0,self.stream,ptr,None))
        return invoke
