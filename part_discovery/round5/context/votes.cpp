// Optional fused version of the trilinear histogram in run.py.
#include <cmath>
#include <cstdint>
#include <algorithm>
struct Angle {float a,b; int lo,hi;};
struct Cell {int i; float weight;};
extern "C" void hist(const uint8_t* input, int n, float* out) {
    static const auto lookup=[](){
        auto tab=new Angle[511*511];
        for(int y=-255;y<=255;y++)for(int x=-255;x<=255;x++){
            double angle=atan2(y,x)*8/M_PI;
            float alpha=angle-floor(angle),mag=hypot(y,x);
            int low=(int)floor(angle)&7;
            tab[(y+255)*511+(x+255)]={mag*(1-alpha),mag*alpha,low,(low+1)&7};
        }
        return tab;
    }();
    Cell cells[1600][4]={};
    float t[5][40];
    for(int j=0;j<5;j++){
        float s=0;
        for(int p=0;p<40;p++){t[j][p]=std::max(0.f,1.f-std::abs((p+.5f)/8-(j+.5f)));s+=t[j][p];}
        for(auto& v:t[j]) v/=s;
    }
    for(int y=0;y<40;y++)for(int x=0;x<40;x++){
        int k=0;
        for(int b=0;b<5;b++)for(int a=0;a<5;a++)if(t[b][y]*t[a][x]>0)
            cells[40*y+x][k++]={(5*b+a)*8,t[b][y]*t[a][x]};
    }
    for(int im=0;im<n;im++,input+=1600,out+=200){
        std::fill(out,out+200,0.f);
        for(int y=0;y<40;y++)for(int x=0;x<40;x++){
            int p=y*40+x;
            int dy=input[p+(y<39?40:0)]-input[p-(y>0?40:0)];
            int dx=input[p+(x<39)]-input[p-(x>0)];
            auto v=lookup[(dy+255)*511+dx+255];
            for(auto c:cells[p]){
                out[c.i+v.lo]+=v.a*c.weight;
                out[c.i+v.hi]+=v.b*c.weight;
            }
        }
    }
}
