// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <iostream>
#include "shader_recompiler/virtual_cube_edges.h"
using namespace Shader::Virtual::CubeTexture;
int main() {
    // Independently enumerated adjacency for left, right, top, bottom.
    constexpr Word adjacent[6][4]={{4,5,2,3},{5,4,2,3},{1,0,5,4},
                                   {1,0,4,5},{1,0,2,3},{0,1,2,3}};
    // Independent direction on a face at a boundary (scaled by size).
    const auto direction=[](Word face,int s,int t,int n){
        switch(face){
        case 0:return std::array<int,3>{n,-t,-s};
        case 1:return std::array<int,3>{-n,-t,s};
        case 2:return std::array<int,3>{s,n,t};
        case 3:return std::array<int,3>{s,-n,-t};
        case 4:return std::array<int,3>{s,-t,n};
        default:return std::array<int,3>{-s,-t,-n};
        }
    };
    std::size_t checked=0;
    for (Word n: {1u,2u,3u,4u,7u,16u,31u,128u,1024u,16384u}) {
        for (Word cube: {0u,1u,12u,2729u}) for (Word f=0;f<6;++f) {
            Word layer=cube*6+f;
            for (Word edge=0;edge<4;++edge) for (Word i=0;i<n;++i) {
                const int k=2*int(i)+1-int(n), N=int(n);
                const int x=edge==0?-1:edge==1?N:int(i);
                const int y=edge==2?-1:edge==3?N:int(i);
                auto out=ResolveTap(layer,x,y,n);
                assert(out.count==1);
                auto a=out.taps[0];
                assert(a.layer==cube*6+adjacent[f][edge] && a.x<n && a.y<n);
                const auto d=direction(f,edge==0?-N:edge==1?N:k,edge==2?-N:edge==3?N:k,N);
                // On neighbor, the boundary coordinate is exactly +/-N; test
                // all possible boundary choices, including one-texel faces.
                bool match=false;
                for (Word e=0;e<4;++e) {
                    if ((e==0 && a.x!=0)||(e==1 && a.x!=n-1)||
                        (e==2 && a.y!=0)||(e==3 && a.y!=n-1))continue;
                    int s=2*int(a.x)+1-N,t=2*int(a.y)+1-N;
                    if(e==0)s=-N;
                    if(e==1)s=N;
                    if(e==2)t=-N;
                    if(e==3)t=N;
                    if(direction(a.layer%6,s,t,N)==d)match=true;
                }
                assert(match); ++checked;
            }
            for(int sx:{-1,int(n)})for(int sy:{-1,int(n)}) {
                auto out=ResolveTap(layer,sx,sy,n);
                assert(out.count==3);
                auto d=direction(f,sx<0?-int(n):int(n),sy<0?-int(n):int(n),int(n));
                for(Word j=0;j<3;++j) {
                    auto a=out.taps[j];
                    assert(a.layer/6==cube && a.x<n && a.y<n);
                    if(j)assert(out.taps[j-1].layer<a.layer);
                    bool match=false;
                    for(int xx:{-1,int(n)})for(int yy:{-1,int(n)}) {
                        if(a.x!=(xx<0?0:n-1)||a.y!=(yy<0?0:n-1))continue;
                        if(direction(a.layer%6,xx<0?-int(n):int(n),yy<0?-int(n):int(n),int(n))!=d)continue;
                        assert(ResolveTap(a.layer,xx,yy,n).taps==out.taps);
                        match=true;
                    }
                    assert(match);++checked;
                }
            }
        }
    }
    assert(ResolveTap(0,0,0,0).count==0);
    assert(ResolveTap(0,-2,0,4).count==0);
    assert(ResolveTap(0,0,5,4).count==0);
    assert((ResolveTap(7,2,3,4).taps[0]==TexelTap{7,2,3}));
    // Integer-valued texels in multiples of 768 keep all expected averages exact.
    const auto fetch=[](TexelTap t) { return (t.layer+1)*768u; };
    const auto lerp=[](Word a,Word b,Word f)->std::optional<Word> {
        return (a*(256-f)+b*f)/256;
    };
    const auto avg=[](Word a,Word b,Word c)->std::optional<Word> {return (a+b+c)/3;};
    for (Word n: {1u,2u,3u,16u,16384u}) for(Word layer=0;layer<12;++layer) {
        const Word own=fetch({layer,0,0});
        const int mid=int(n)*128, end=int(n)*256;
        assert(SampleSeamless(layer,n,mid,mid,true,fetch,lerp,avg)==own);
        for(Word edge=0;edge<4;++edge) {
            const Word neighbor=(layer/6)*6+adjacent[layer%6][edge];
            int x=edge==0?0:edge==1?end:mid, y=edge==2?0:edge==3?end:mid;
            assert(SampleSeamless(layer,n,x,y,false,fetch,lerp,avg)==own);
            assert(SampleSeamless(layer,n,x,y,true,fetch,lerp,avg)==(own+fetch({neighbor,0,0}))/2);
            checked+=2;
        }
        for(int x:{0,end})for(int y:{0,end}) {
            Word a=(layer/6)*6+adjacent[layer%6][x?1:0];
            Word b=(layer/6)*6+adjacent[layer%6][y?3:2];
            assert(SampleSeamless(layer,n,x,y,true,fetch,lerp,avg)==(own+fetch({a,0,0})+fetch({b,0,0}))/3);
            ++checked;
        }
    }
    for (Word n : {2u, 4u, 16u}) {
        const int end = int(n) * 256;
        for (Word layer = 0; layer < 12; ++layer) {
            const int qx = int(n) * 128;
            const int qy = int(n) * 128;
            const auto shifted = SampleSeamlessOffset(layer, n, qx, qy, 256, -256, true,
                                                       fetch, lerp, avg);
            const auto direct = SampleSeamless(layer, n, qx + 256, qy - 256, true,
                                                 fetch, lerp, avg);
            assert(shifted == direct);
            // A nonzero offset may move the filter footprint onto an adjacent
            // face while the adjusted sample coordinate remains in range.
            const int edge_qx = end - 320 + 256;
            assert(SampleSeamlessOffset(layer, n, end - 320, qy, 256, 0, true,
                                        fetch, lerp, avg) ==
                   SampleSeamless(layer, n, edge_qx, qy, true, fetch, lerp, avg));
            assert(!SampleSeamlessOffset(layer, n, end - 128, qy, 256, 0, true,
                                         fetch, lerp, avg));
            ++checked;
        }
    }
    for (Word n : {2u, 4u, 16u}) {
        const int end = int(n) * 256;
        for (Word layer = 0; layer < 12; ++layer) {
            const Word face = layer % 6;
            const Word next = layer - face + adjacent[face][1];
            const int qy = int(n) * 128;
            assert(GatherSeamlessOffset(layer, n, end - 128, qy, 0, 0, 1, fetch) ==
                   fetch({next, 0, 0}));
            // The diagonal gather position at a cube corner has no unique
            // neighboring face in this profile and must be rejected.
            assert(!GatherSeamlessOffset(layer, n, end - 128, 0, 0, 0, 2, fetch));
            ++checked;
        }
    }
    assert(!SampleSeamless(0,4,-1,0,true,fetch,lerp,avg));
    std::cout<<"Cube edge/corner topology checks: "<<checked<<'\n';
}
