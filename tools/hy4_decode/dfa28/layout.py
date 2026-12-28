# SPDX-License-Identifier: Apache-2.0
"""DFly Q5 fused Q-A, KV-A and attention-gate weight grids. Input K order is fixed."""
M=5
K=3072
Q=1024
KV=576
GATE=8192
N=Q+KV+GATE
AIC=28
# width, panel, prefetch distance, L0 reduction, direct B, tile-major order, continuous prefetch
CASES={
    "a32":(32,1024,3,256,True,False,True),
    "c32":(32,1024,3,512,True,False,True),
    "t32":(32,1024,3,256,False,False,True),
    "p32":(32,1536,2,512,True,False,True),
    "a64":(64,768,3,256,True,False,True),
    "t64":(64,768,3,256,False,False,True),
    "l64":(64,768,3,128,True,False,True),
    "p64":(64,512,4,256,True,False,True),
}
def parameters(tag):
    n,p,distance,step,direct,sequential,ahead=CASES[tag]
    assert Q%n==KV%n==GATE%n==0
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
