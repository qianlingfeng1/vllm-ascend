# SPDX-License-Identifier: Apache-2.0
"""Independent Q-A, latent, and positional outputs on the 28-Cube partition."""
M,K,N=6,3072,1600
# Width, count, K chunks, prefetch, use explicit bypass, spread 576 KV columns.
CASES={
'p25':(64,25,512,3,True,False),'p28':(64,28,512,3,True,True),
'k25':(64,25,256,3,True,False),'k28':(64,28,256,3,True,True),
'f25':(64,25,512,1,True,False),'f28':(64,28,512,1,True,True),
'c25':(64,25,512,3,False,False),'c28':(64,28,512,3,False,True),
't28':(32,28,512,3,True,False),'m28':(32,28,1024,3,True,False),
}
ARMS={tag:'pair' for tag in CASES}

def pattern(n,padded):
    if padded:
        assert n==64
        return [64]*16+[48]*8+[64]*2+[32]*2
    return [n]*(N//n)
def proof(tag):
    n,c,k,d,_,sp=CASES[tag]
    widths=pattern(n,sp)
    assert 16<=n<=64 and n%16==0 and 1024%k==0 and n*k*2<=65536
    assert c<=28 and c<=len(widths) and 0<d<=3
    assert (d+1)*n*1056+16*K+16*96<=524288
    emitted=[]
    for core in range(c):
        owned=list(range(core,len(widths),c))
        queue=[(core,i) for i in range(d)]
        for tile in owned:
            for i in range(3):
                if i+d<3:queue.append((tile,i+d))
                elif tile+c<len(widths):queue.append((tile+c,i+d-3))
                assert len(queue)<=d+1 and queue.pop(0)==(tile,i)
            if sp and 16<=tile<24:begin=1024+(tile-16)*48
            elif sp and tile<26 and tile>=24:begin=1024+(tile-18)*64
            elif sp and tile>=26:begin=1536+(tile-26)*32
            else:begin=tile*n
            assert sum(widths[:tile])==begin
            emitted.extend(range(begin,begin+widths[tile]))
        assert not queue
    assert sorted(emitted)==list(range(1600))

if __name__=='__main__':
    for tag in CASES:proof(tag)
    print('PROVED',len(CASES))
