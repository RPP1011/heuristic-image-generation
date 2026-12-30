// Adjacency constrained Ward segmentation in RGB and aspect-corrected coordinates.
#include <array>
#include <vector>
#include <queue>
#include <set>
#include <tuple>
#include <cmath>
#include <algorithm>

using Point = std::array<double,5>;
using Item = std::tuple<double,int,int,int,int>;
extern "C" int partition_rgb(int w,int h,const unsigned char* im,const unsigned char* mask,
                             double aspect,int budget,int* labels) {
    int n=w*h,live=0;
    std::vector<int> parent(n),count(n);
    std::vector<Point> sums(n);
    std::vector<std::set<int>> neighbors(n);
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
    auto offer=[&](int i,int j){
        if(i>j)std::swap(i,j);
        double a=count[i],b=count[j],d=0;
        for(int k=0;k<5;k++){
            double v=sums[i][k]/a-sums[j][k]/b;
            d+=v*v;
        }
        heap.emplace(d*a*b/(a+b),i,j,count[i],count[j]);
    };
    for(int i=0;i<n;i++){
        parent[i]=i;
        if(!mask[i])continue;
        ++live;count[i]=1;
        double ratio=std::sqrt(std::clamp(aspect,.2,5.));
        sums[i]={double(im[i*3]),double(im[i*3+1]),double(im[i*3+2]),
                 (i%w)*1.45*ratio,(i/w)*1.45/ratio};
        for(int j:{i-1,i-w})if(j>=0 && (j!=i-1 || i%w) && mask[j]){
            neighbors[i].insert(j);neighbors[j].insert(i);offer(i,j);
        }
    }
    while(live>budget && !heap.empty()){
        auto [cost,a,b,u,v]=heap.top();heap.pop();
        if(count[a]!=u || count[b]!=v)continue;
        if(u<v)std::swap(a,b);
        parent[b]=a;count[a]+=count[b];count[b]=0;--live;
        for(int k=0;k<5;k++)sums[a][k]+=sums[b][k];
        neighbors[a].erase(b);
        for(int c:neighbors[b])if(c!=a){
            neighbors[c].erase(b);neighbors[c].insert(a);neighbors[a].insert(c);
        }
        neighbors[b].clear();
        for(int c:neighbors[a])offer(a,c);
    }
    int next=1;
    for(int i=0;i<n;i++)labels[i]=count[i]?next++:0;
    for(int i=0;i<n;i++)if(mask[i]){
        int p=i;while(parent[p]!=p)p=parent[p];labels[i]=labels[p];
    }
    return live;
}
