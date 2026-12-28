# SPDX-License-Identifier: Apache-2.0
"""DFly Q5 fused gate/up weight grids. Input K order is fixed."""
M=5
K=3072
N=18432
AIC=28
# width, panel, prefetch distance, L0 reduction, direct B, tile-major order, continuous prefetch
CASES={
    "d96":(96,512,3,128,True,False,True),
    "t96":(96,512,3,128,False,False,True),
    "s96":(96,512,3,128,True,True,True),
    "single":(96,512,3,128,True,False,False),
    "short":(96,256,4,128,True,False,True),
    "s64":(64,768,3,128,True,False,True),
    "d128":(128,384,3,128,True,False,True),
    "d192":(192,256,3,64,True,False,True),
    "d256":(256,192,3,64,True,False,True),
}
def parameters(tag):
    n,p,distance,step,direct,sequential,ahead=CASES[tag]
    assert N%n==K%p==p%step==0
    assert n%16==p%16==0 and K//p>=distance and N//n>=AIC
    assert 2*(16*K+n*p*(distance+1))<=512*1024 and 4*n*step<=65536
    assert 4*n*16*2<=128*1024
    return n,p,distance,step,direct,sequential,ahead


def bank_key(tag):
    n,p,_,_,direct,sequential,_=parameters(tag)
    return n,p,direct,sequential


def block_view(w,tag):
    n,p,direct,sequential=bank_key(tag)
    if direct:
        view=w.reshape(N//n,n,K//p,p//16,16)
        return view.permute((0,2,3,1,4) if sequential else (2,0,3,1,4))
    view=w.reshape(N//n,n//16,16,K//p,p)
    return view.permute((0,3,1,4,2) if sequential else (3,0,1,4,2))


def pack(w,tag):
    """Explicit ND descriptor for the DLPack launch ABI."""
    import torch
    import torch_npu
    if w.shape!=(N,K) or w.dtype!=torch.bfloat16 or not w.is_contiguous() or torch_npu.get_npu_format(w) not in (0,2):
        raise ValueError("Expected the original contiguous BF16 gate-up weight")
    n,p,*_=parameters(tag)
    original=block_view(w.detach(),tag)
    out=torch.empty((N//n*(K//p),n*p),device=w.device,dtype=w.dtype)
    out.view(original.shape).copy_(original)
    return out
