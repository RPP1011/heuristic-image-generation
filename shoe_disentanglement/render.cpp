#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
inline float sat(float a){return max(0.f,min(1.f,a));}
inline int at(int n,int y,int x){return clamp(y,0,n-1)*n+clamp(x,0,n-1);}
template<int N,int C> void up(const float *a,float *b){
 for(int y=0;y<N*2;y++)for(int x=0;x<N*2;x++){
  int j=(y+1)/2-1,i=(x+1)/2-1;
  float u=(x%2)?.25f:.75f,v=(y%2)?.25f:.75f;
  for(int c=0;c<C;c++){
   auto p=[&](int r,int l){return a[at(N,r,l)*C+c];};
   *b++=((1-u)*p(j,i)+u*p(j,i+1))*(1-v)+((1-u)*p(j+1,i)+u*p(j+1,i+1))*v;
  }
 }
}
template<int N> void refine(float* a,float* b,const float* bank,const float* z,float gain,float noise){
 const float *centers=bank,*w=centers+192*25,*l=w+192*100;
 up<N,3>(a,b);
 float g[N*N];
 for(int i=0;i<N*N;i++)g[i]=(a[3*i]+a[3*i+1]+a[3*i+2])/3;
 for(int i=0;i<N*N;i++){
  float patch[25],s=0;
  for(int j=0;j<25;j++){
   float d=g[at(N,i/N+j/5-2,i%N+j%5-2)]-g[i];patch[j]=d;s+=d*d;
  }
  if(s<1e-11f && g[i]>=1)continue;
  s=sqrtf(s/25+.035f*.035f);
  for(float& f:patch)f/=s;
  int k=0;float best=1e20;
  for(int h=0;h<192;h+=32){
   alignas(64) float dist[32]={};
   for(int j=0;j<25;j++){
    float v=patch[j];
    #pragma omp simd
    for(int t=0;t<32;t++){float q=v-centers[j*192+h+t];dist[t]+=q*q;}
   }
   for(int t=0;t<32;t++)if(dist[t]<best){best=dist[t];k=h+t;}
  }
  for(int e=0;e<4;e++){
   float r=0,tex=0;
   for(int j=0;j<25;j++)r+=patch[j]*w[k*100+j*4+e];
   for(int j=0;j<4;j++)tex+=z[4*i+j]*l[k*16+4*j+e];
   float total=(r+noise*tex*sat((1-g[i])*8))*gain*s;
   int p=(i/N*2+e/2)*N*2+(i%N*2+e%2);
   for(int c=3*p;c<3*p+3;c++)b[c]=sat(b[c]+total);
  }
 }
}
void render(const float *f,int dim,const float *b,const float *noise,const float *par,float *out){
 float low[768],mid[3072],tmp[4096];
 for(int i=0;i<256;i++)for(int c=0;c<3;c++)low[i*3+c]=1-sat(.5f+f[i*4]*par[2]*.5f)*(1-sat(f[i*4+1+c]));
 refine<16>(low,mid,b,noise,par[0],par[1]);
 up<16,4>(f,tmp);
 float mix=dim>1024?.82f:.35f;
 for(int i=0;i<1024;i++){
  float sd=dim>1024?f[1024+i]:tmp[4*i],a=sat(.5f+sd*par[2]),v=dim>1024?f[2048+i]:0;
  for(int c=0;c<3;c++)mid[3*i+c]=(1-mix)*mid[3*i+c]+mix*(1-a*(1-sat(tmp[4*i+1+c]+v)));
 }
 refine<32>(mid,out,b+192*141,noise+1024,par[0],par[1]);
}
extern "C" void batch(int count,int dim,const float *fields,const float *bank,const float *noise,const float *par,float *out){
 #pragma omp parallel for if(count>12)
 for(int i=0;i<count;i++)render(fields+dim*i,dim,bank,noise+5120*i,par,out+12288*i);
}

// Twelve visible traits plus four audit-only measurements.
extern "C" void metrics(int count,const float *all,double *out){
 #pragma omp parallel for if(count>12)
 for(int h=0;h<count;h++){
  auto a=all+h*12288;
  double m=1e-8,x=0,y=0,xx=0,yy=0,xy=0,xxy=0,gray=0,r=0,t=0,gg=0,gx=0,gy=0,edge=0,satc=0,xxx=0;
  for(int i=0;i<4096;i++){
   double R=a[i*3],G=a[i*3+1],B=a[i*3+2],u=i%64,v=i/64;
   double g=(R+G+B)/3,w=clamp((.97-g)/.23,0.,1.);
   m+=w;x+=u*w;y+=v*w;xx+=w*u*u;yy+=w*v*v;xy+=w*u*v;xxy+=w*u*u*v;
   gray+=w*g;gg+=w*g*g;gx+=u*w*g;gy+=v*w*g;r+=w*(R-B);t+=w*(G-.5*(R+B));
   if(v>0)edge+=abs(g-(a[3*i-3*64]+a[3*i-3*64+1]+a[3*i-3*64+2])/3.);
   satc+=w*(max({R,G,B})-min({R,G,B}));xxx+=w*u*u*u;
  }
  x/=m;y/=m;gray/=m;
  double sx=sqrt(max(.01,xx/m-x*x)),sy=sqrt(max(.01,yy/m-y*y));
  double q[]={x,y,sx,sy,(xy/m-x*y)/(sx*sy),(xxy/m-y*xx/m-2*x*xy/m+2*x*x*y)/(sx*sx*sy),
    gray,r/m,t/m,sqrt(max(0.,gg/m-gray*gray)),(gx/m-x*gray)/sx,(gy/m-y*gray)/sy,
    m,edge/4096,satc/m,(xxx/m-3*x*xx/m+2*x*x*x)/(sx*sx*sx)};
  copy(q,q+16,out+16*h);
 }
}
