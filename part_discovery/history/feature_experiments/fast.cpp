// A literal implementation of the table lookups in relations.blocks.
// The same offsets are shared across views. Out-of-view sources do not vote.
#include <cstdint>
#include <algorithm>
extern "C" void pool_votes(int count, int M, int size, int dim, int L, int n, int start,
   const int16_t *ids,const float *v,const float *t,const float *bg,float *out) {
    const int base=L?24:0;
    #pragma omp parallel for schedule(static)
    for(int b=0;b<count;b++){
        for(int row=0;row<n;row++) for(int col=0;col<n;col++) {
            int i=b*M+start+row*n+col;
            float *center=out+i*56+base;
            int id=ids[2*i+L];
            std::copy(v+id*dim,v+(id+1)*dim,center);
            for(int h=0;h<3;h++) {
                int r=2<<h;
                int stride=count*M*56;
                float *tied=center+(h+1)*stride,*direct=center+(h+4)*stride;
                int j=0,w=0;
                for(int dy=-r;dy<=r;dy+=r) for(int dx=-r;dx<=r;dx+=r){
                    if(dx==0 && dy==0)continue;
                    int a=row+dy,c=col+dx;
                    if(a>=0 && a<n && c>=0 && c<n) {
                        int neighbor=ids[(i+dy*n+dx)*2+L];
                        const float *p=t+((h*8+j)*size+neighbor)*dim;
                        const float *q=bg+(h*size+neighbor)*dim;
                        for(int k=0;k<dim;k++){
                            tied[k]+=q[k];
                            direct[k]+=p[k];
                        }
                        w++;
                    }
                    j++;
                }
                if(w)for(int k=0;k<dim;k++){tied[k]/=w;direct[k]/=w;}
            }
        }
    }
}
