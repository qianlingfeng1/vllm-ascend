# SPDX-License-Identifier: Apache-2.0
"""Q6 sparse projections, independent BF16 outputs in one 9572 launch."""
import cannbotdsl as dsl
from cannbotdsl import MemLoc, ProfileSpec, Tensor, dtypes, host, kernel
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.tensor import tile_slice
from cann_ops_transformer.ops.attention.quant_mla_prolog.op_dsl.quant_mla_prolog import (
    WKB_WEIGHT_L2_CACHE_CTL, accumulator, copy, copy_plan, make_tensor_view, ring_buffer
)
from layout import M,N,K,CASES,pattern


@kernel(profile=ProfileSpec(name="hy4_sparse_in28",op_type="hy4_sparse_in28",inputs=("x","sx","w"),outputs=("q","latent","pos")))
class _Pair:
    def __init__(self,tag):
        self.n,self.c,self.step,self.d,bypass,self.pad=CASES[tag]
        self.cache=WKB_WEIGHT_L2_CACHE_CTL if bypass else None
        self.tiles=len(pattern(self.n,self.pad))

    def __call__(self,x:Tensor,sx:Tensor,w:Tensor,q:Tensor,latent:Tensor,pos:Tensor):
        n=self.n
        cores=self.c
        d=self.d
        tiles=self.tiles
        step=self.step
        core=get_block_idx()
        rows=6
        fp8=dtypes.float8_e4m3fn
        ms=dtypes.float8_e8m0
        ax=ring_buffer(MemLoc.L1,(16,3072),fp8,data_format="nz",depth=1)
        scales=ring_buffer(MemLoc.L1,(16,96),ms,data_format="zn",depth=1)
        bank=ring_buffer(MemLoc.L1,(1,n*1056),dtypes.uint8,data_format="nd",depth=d+1)
        a=ring_buffer(MemLoc.L0A,(16,step),fp8,data_format="nz",depth=2)
        b=ring_buffer(MemLoc.L0B,(n,step),fp8,data_format="nz",depth=2)
        c=ring_buffer(MemLoc.L0C,(16,n),dtypes.float32,depth=2)
        ae=copy_plan(format_transform="nd2nz")
        se=copy_plan(format_transform="mx_scale_and")
        xs=make_tensor_view(sx,dtype=ms,shape=(rows,48,2))
        copy(make_tensor_view(scales.next_write(),shape=(rows,96)),
             tile_slice(xs,dsl.make_tiler((16,48,2),alignment=(16,2,2)),(0,0,0)),plan=se)
        sx1=make_tensor_view(scales.next_read(),shape=(rows,96))
        copy(make_tensor_view(ax.next_write(),shape=(rows,3072)),x,plan=ae)
        local_x=ax.next_read()
        for i in range(d):
            copy(bank.next_write(),tile_slice(w,(1,n*1056),(core*3+i,0)),l2_cache_ctl=self.cache)
        for tile in range(core,tiles,cores):
            target,acc=accumulator(c,rows,n)
            for i in range(3):
                if i+d<3:
                    copy(bank.next_write(),tile_slice(w,(1,n*1056),(tile*3+i+d,0)),l2_cache_ctl=self.cache)
                else:
                    if tile+cores<tiles:
                        nxt=(tile+cores)*3+i+d-3
                        copy(bank.next_write(),tile_slice(w,(1,n*1056),(nxt,0)),l2_cache_ctl=self.cache)
                slab=bank.next_read()
                local_w=make_tensor_view(slab,shape=(n,1024),dtype=fp8,data_format="nz")
                local_s=make_tensor_view(slab,shape=(32,n),dtype=ms,offset=1024*n,data_format="nz")
                for j in range(1024//step):
                    group=i*(1024//step)+j
                    tx=tile_slice(local_x,(16,step),(0,group))
                    tw=tile_slice(local_w,(n,step),(0,j))
                    copy(make_tensor_view(a.next_write(),shape=(rows,step)),make_tensor_view(tx,shape=(rows,step)),
                         mx_scale=tile_slice(sx1,(16,step//32),(0,group)))
                    copy(b.next_write(),tw,mx_scale=tile_slice(local_s,(step//32,n),(j,0)))
                    matmul(target,make_tensor_view(a.next_read(),shape=(rows,step)),b.next_read(),
                           init=group==0,mx_mode=True)
            c.next_read()
            if dsl.const_expr(self.pad):
                if tile < 16:
                    copy(tile_slice(q,(rows,64),(0,tile)),acc)
                else:
                    if tile < 24:
                        copy(tile_slice(latent,(rows,48),(0,tile-16)),make_tensor_view(acc,shape=(rows,48)))
                    else:
                        if tile < 26:
                            copy(tile_slice(latent,(rows,64),(0,tile-18)),acc)
                        else:
                            copy(tile_slice(pos,(rows,32),(0,tile-26)),make_tensor_view(acc,shape=(rows,32)))
            else:
                if tile < 1024 // n:
                    copy(tile_slice(q,(rows,n),(0,tile)),acc)
                else:
                    if tile < 1536 // n:
                        copy(tile_slice(latent,(rows,n),(0,tile-1024//n)),acc)
                    else:
                        copy(tile_slice(pos,(rows,n),(0,tile-1536//n)),acc)


class _Entry:
    def __init__(self,tag):
        self.op=_Pair(tag)
        self.count=CASES[tag][1]
    @host
    def run(self,x:Tensor,sx:Tensor,w:Tensor,q:Tensor,latent:Tensor,pos:Tensor):
        self.op[self.count](x,sx,w,q,latent,pos)


def compile_program(tag):
    n,c,step,d,bypass,pad=CASES[tag]
    tiles=len(pattern(n,pad))
    spec=dsl.TensorSpec
    return dsl.compile(_Entry(tag).run,spec((M,K),dtypes.float8_e4m3fn),spec((M,K//32),dtypes.uint8),
                       spec((tiles*3,1056*n),dtypes.uint8),spec((M,1024),dtypes.bfloat16),
                       spec((M,512),dtypes.bfloat16),spec((M,64),dtypes.bfloat16))
