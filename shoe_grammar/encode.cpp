// Greedy approximation by the union of translated disks, in decreasing gain.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
struct Circle {
    int x, y, r, gain;
    std::vector<int> pixels;
};

extern "C" int decompose(const uint8_t *mask, const double *dist, int *out) {
    std::vector<Circle> cand;
    for(int i=0;i<4096;i++) if(mask[i]) {
        // Pick an integer radius within 0.1 of the distance to background or smaller.
        int r=std::clamp(int(dist[i]+.1),1,16);
        cand.push_back({i%64,i/64,r,0,{}});
    }
    std::vector<std::vector<int>> incidence(4096);
    for(int k=0;k<int(cand.size());k++) {
        auto &c=cand[k];
        for(int y=std::max(0,c.y-c.r);y<=std::min(63,c.y+c.r);y++)
          for(int x=std::max(0,c.x-c.r);x<=std::min(63,c.x+c.r);x++)
            if((x-c.x)*(x-c.x)+(y-c.y)*(y-c.y)<=c.r*c.r) {
                int j=y*64+x;
                c.pixels.push_back(j);
                c.gain+=mask[j]?1:-2;
                incidence[j].push_back(k);
            }
    }
    bool used[4096]={};
    int n=0;
    for(;n<64;n++) {
        auto best=std::max_element(cand.begin(),cand.end(),
            [](auto &a, auto &b){return a.gain<b.gain;});
        if(best==cand.end() || best->gain<6)break;
        out[n*3]=best->r-1; out[n*3+1]=best->x; out[n*3+2]=best->y;
        for(int j:best->pixels) if(!used[j]) {
            used[j]=true;
            for(int k:incidence[j]) cand[k].gain-=mask[j]?1:-2;
        }
    }
    return n;
}
