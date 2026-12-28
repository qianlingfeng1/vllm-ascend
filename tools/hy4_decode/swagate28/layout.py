# SPDX-License-Identifier: Apache-2.0
M=6
K=3072
N=16384
P=1024
CASES={
    'g64':(64,28,3,512),
    'g32':(32,28,3,512),
    'g128':(128,28,2,256),
    'l64':(64,28,3,256),
    'g26':(64,26,3,512),
    'g24':(64,24,3,512),
    'g20':(64,20,3,512),
    'g16':(64,16,3,512),
    'g12':(64,12,3,512),
}
def parameters(tag):
    n,c,d,s=CASES[tag]
    assert N%n==0 and P%s==0 and n*s*2<=65536
    assert 16*K+16*96+1056*n*(d+1)<=524288
    assert c<=28 and d<=3
    return CASES[tag]
