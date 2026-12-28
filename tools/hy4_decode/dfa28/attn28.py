# SPDX-License-Identifier: Apache-2.0
"""A5 fixed BF16 M=5, K=3072, N=1024+576+8192. Consecutive 28-core rounds share a weight FIFO."""
import cannbotdsl as dsl
from cannbotdsl import MemLoc, ProfileSpec, Tensor, dtypes, host, kernel
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.tensor import tile_slice
from cann_ops_transformer.ops.attention.quant_mla_prolog.op_dsl.quant_mla_prolog import (
    WKB_WEIGHT_L2_CACHE_CTL, accumulator, copy, copy_plan, make_tensor_view, ring_buffer
)
from layout import AIC,K,M,N,Q,KV,GATE,parameters


@kernel(profile=ProfileSpec(name="hy4_dfa28_inputs",op_type="hy4_dfa28_inputs",
                           inputs=("x","w"),outputs=("q","kv","gate")))
class _Sweep:
    def __init__(self,tag):
        self.n,self.p,self.distance,self.step,self.direct,self.seq,self.ahead=parameters(tag)
        self.tiles=N//self.n
        self.panels=K//self.p

    def __call__(self,x:Tensor,w:Tensor,q:Tensor,kv:Tensor,gate:Tensor):
        n=self.n
        p=self.p
        d=self.distance
        step=self.step
        tiles=self.tiles
        panels=self.panels
        core=get_block_idx()
        m=5
        bf=dtypes.bfloat16
        al=ring_buffer(MemLoc.L1,(16,3072),bf,depth=1)
        bl=ring_buffer(MemLoc.L1,(1,p*n),bf,data_format="nd",depth=d+1)
        a=ring_buffer(MemLoc.L0A,(16,step),bf,depth=2)
        if dsl.const_expr(self.direct):
            b=ring_buffer(MemLoc.L0B,(n,step),bf,data_format="nz",depth=2)
        else:
            b=ring_buffer(MemLoc.L0B,(step,n),bf,data_format="zn",depth=2)
        c=ring_buffer(MemLoc.L0C,(16,n),dtypes.float32,depth=2)
        copy(make_tensor_view(al.next_write(),shape=(m,3072)),x,plan=copy_plan(format_transform="nd2nz"))
        hold=al.next_read()
        if dsl.const_expr(self.ahead):
            for t in range(d):
                if dsl.const_expr(self.seq):
                    pos=core*panels+t
                else:
                    pos=t*tiles+core
                copy(bl.next_write(),tile_slice(w,(1,p*n),(pos,0)),l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL)
        for tile in range(core,tiles,28):
            if dsl.const_expr(not self.ahead):
                for t in range(d):
                    pos=t*tiles+tile
                    copy(bl.next_write(),tile_slice(w,(1,p*n),(pos,0)),l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL)
            target,acc=accumulator(c,m,n)
            for i in range(panels):
                if i+d<panels:
                    if dsl.const_expr(self.seq):
                        pos=tile*panels+i+d
                    else:
                        pos=(i+d)*tiles+tile
                    copy(bl.next_write(),tile_slice(w,(1,p*n),(pos,0)),l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL)
                else:
                    if dsl.const_expr(self.ahead):
                        if tile+28<tiles:
                            if dsl.const_expr(self.seq):
                                pos=(tile+28)*panels+i+d-panels
                            else:
                                pos=(i+d-panels)*tiles+tile+28
                            copy(bl.next_write(),tile_slice(w,(1,p*n),(pos,0)),l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL)
                if dsl.const_expr(self.direct):
                    local=make_tensor_view(bl.next_read(),shape=(n,p),dtype=bf,data_format="nz")
                else:
                    local=make_tensor_view(bl.next_read(),shape=(p,n),dtype=bf,data_format="nz")
                for j in range(p//step):
                    group=i*(p//step)+j
                    lhs=tile_slice(hold,(16,step),(0,group))
                    copy(make_tensor_view(a.next_write(),shape=(m,step)),
                         make_tensor_view(lhs,shape=(m,step)))
                    if dsl.const_expr(self.direct):
                        copy(b.next_write(),tile_slice(local,(n,step),(0,j)))
                    else:
                        copy(b.next_write(),tile_slice(local,(step,n),(j,0)),transpose=True)
                    matmul(target,make_tensor_view(a.next_read(),shape=(m,step)),b.next_read(),init=group==0)
            c.next_read()
            if tile<1024//n:
                copy(tile_slice(q,(m,n),(0,tile)),acc)
            else:
                if tile<1600//n:
                    copy(tile_slice(kv,(m,n),(0,tile-1024//n)),acc)
                else:
                    copy(tile_slice(gate,(m,n),(0,tile-1600//n)),acc)


class _Entry:
    def __init__(self,tag):
        self.op=_Sweep(tag)
    @host
    def run(self,x:Tensor,w:Tensor,q:Tensor,kv:Tensor,gate:Tensor):
        self.op[28](x,w,q,kv,gate)


def compile_program(tag):
    n,p,*_=parameters(tag)
    def spec(h,w):
        return dsl.TensorSpec((h,w),dtypes.bfloat16)
    return dsl.compile(_Entry(tag).run,spec(M,K),spec(K//p*(N//n),n*p),spec(M,Q),spec(M,KV),spec(M,GATE))
