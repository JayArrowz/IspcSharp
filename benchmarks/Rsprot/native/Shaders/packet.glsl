// One workgroup owns a viewer. Each field has an exclusive bit range. OR
// permits adjacent writers to share a word, including unaligned boundaries.
#ifndef ISPC_GROUP_SIZE
#define ISPC_GROUP_SIZE 128
#endif
#ifdef RESIDENT
#include "Workgroup.glsl"
#define lane ISPC_LANE
#define prefix ispcExclusiveSum
#else
#define lane gl_LocalInvocationID.x
#endif
layout(local_size_x=ISPC_GROUP_SIZE) in;
layout(binding=0,std430) readonly buffer Snapshot { int d[]; };
layout(binding=1,std430) buffer History { uint state[]; };
layout(binding=2,std430) writeonly buffer Result { uint rows[]; };
layout(push_constant) uniform Params { uint first; } p;

// A bijection over the fixed 2,000 viewers. Interleave eight blocks of
// viewers so groups publishing long rows can run alongside short rows.
#ifdef INTERLEAVE
#define viewerIndex ((gl_WorkGroupID.x%8u)*250u+gl_WorkGroupID.x/8u)
#else
#define viewerIndex gl_WorkGroupID.x
#endif
#define viewer (viewerIndex+1u)
shared uint packet[2048];
shared uint members[254];
shared uint masks[508], starts[508];
#ifndef RESIDENT
shared uvec4 sums[128];
#endif

void beginRow() {
    for(uint i=lane;i<2048;i+=ISPC_GROUP_SIZE) packet[i]=0;
    for(uint i=lane;i<254;i+=ISPC_GROUP_SIZE) members[i]=0;
    barrier();
}
void member(uint index, uint id) {
    if(index<508) atomicOr(members[index/2],id<<((index&1)*16));
}
bool inRange(uint v, uint a, int radius) {
    int x=d[a], z=d[a+1];
    return d[a+2]==d[v+2] && max(abs(x-d[v]),abs(z-d[v+1]))<=radius &&
           x>=d[v+3] && z>=d[v+4] && x<=d[v+5] && z<=d[v+6];
}
// Exclusive offsets and inclusive workgroup totals. Components count
// bitstream bits, extended bytes, extended blocks and published members.
#ifndef RESIDENT
uvec4 prefix(uvec4 v, out uvec4 total) {
    sums[lane]=v;
    barrier();
    for(uint i=1;i<128;i*=2) {
        uvec4 prev=lane<i ? uvec4(0) : sums[lane-i];
        barrier();
        sums[lane]+=prev;
        barrier();
    }
    total=sums[127];
    uvec4 base=sums[lane]-v;
    barrier();
    return base;
}
#endif
void put(inout uint bit, uint n, uint val) {
    if(n==0) return;
    uint i=bit>>5, rem=32-(bit&31);
    val &= 0xffffffffu>>(32-n);
    if(i<2048) atomicOr(packet[i],n<=rem ? val<<(rem-n) : val>>(n-rem));
    if(n>rem && i+1<2048) atomicOr(packet[i+1],val<<(32+rem-n));
    bit+=n;
}
void addMask(inout uvec4 at, uint desc) {
    if(desc==0) return;
    if(at.z<508) {
        masks[at.z]=desc;
        starts[at.z]=at.y;
    }
    at.y+=desc>>24;
    at.z++;
}
uint swapBytes(uint x) {
    uint t=((x&0xff00ffu)<<8)|((x>>8)&0xff00ffu);
    return (t<<16)|(t>>16);
}
void publish(uvec4 total) {
    barrier();
    uint header=(total.x+7)/8;
    uint bytes=header+total.y;
#ifdef RESIDENT
    // First 2,000 contiguous 1 KiB headers, then 128-byte aligned
    // packet starts. Each warp writes a full cache line at a time.
    uint base=viewerIndex*256u;
    uint payload=2000u*256u+viewerIndex*10016u;
#else
    uint base=viewerIndex*10256;
    #define payload (base+256)
#endif
    if(lane==0) {
        rows[base]=bytes<=40000 && header<=8192 && total.z<=508 ? bytes : 0xffffffffu;
        rows[base+1]=total.w;
    }
    for(uint i=lane;i<min(254u,(total.w+1)/2);i+=ISPC_GROUP_SIZE) rows[base+2+i]=members[i];
    // Keep shared memory bounded even on resize ticks with 20+ KiB of
    // appearance data. A descriptor may straddle two transfer windows.
    for(uint window=0;window<min(bytes,40000u);window+=8192) {
        if(window!=0) {
            barrier();
            for(uint i=lane;i<2048;i+=ISPC_GROUP_SIZE) packet[i]=0;
            barrier();
        }
        for(uint i=lane;i<min(total.z,508u);i+=ISPC_GROUP_SIZE) {
            uint dest=header+starts[i], size=masks[i]>>24, src=masks[i]&0xffffff;
            if(dest+size<=window || dest>=window+8192) continue;
            uint j=dest<window ? window-dest : 0;
            uint at=8*(dest+j-window);
            if((j&3)!=0) {
                uint n=min(size-j,4-(j&3));
                put(at,n*8,swapBytes(uint(d[src+j/4])>>((j&3)*8))>>(32-n*8));
                j+=n;
            }
            for(;j<size && dest+j<window+8192;j+=4) {
                uint n=min(4,size-j)*8;
                put(at,n,swapBytes(uint(d[src+j/4]))>>(32-n));
            }
        }
        barrier();
        for(uint i=lane;i<min(2048u,(min(bytes,40000u)-window+3)/4);i+=ISPC_GROUP_SIZE)
            rows[payload+window/4+i]=swapBytes(packet[i]);
    }
}
