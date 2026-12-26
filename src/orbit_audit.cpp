// Exhaustive check of a 5-input representative list. C++17, little endian.
// Input is 616126 uint32 words. Byte occupancy records multiplicities, not
// just a checksum. One bit per truth table, plus a sorted orbit buffer.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
using W=std::uint32_t;
constexpr int N=616126;
constexpr W masks[]={0x55555555u,0x33333333u,0x0f0f0f0fu,0x00ff00ffu,0x0000ffffu};
W flip(W x,int j){ int s=1<<j; return ((x&masks[j])<<s)|((x>>s)&masks[j]); }
W exchange(W x,int i,int j){
    int d=(1<<j)-(1<<i);
    W t=(x^(x>>d)) & masks[j] & ~masks[i];
    return x^t^(t<<d);
}
void require(bool ok){if(!ok)throw std::runtime_error("incomplete or intersecting orbits");}
int main(int argc,char**argv){
    require(argc==2);
    std::ifstream in(argv[1],std::ios::binary);
    std::vector<std::uint64_t> seen(1ull<<26);
    std::map<int,int> hist;
    std::array<W,7680> orbit{};
    std::uint64_t total=0;
    std::ofstream file("orbit-sizes.bin",std::ios::binary);
    for(int r=0;r<N;r++){
        W x;require(bool(in.read((char*)&x,4))); int cnt=0;
        // Insert variable j in one of the j+1 places by swapping j with i.
        W perm[120]={x};int m=1;
        for(int j=1;j<5;j++){
            for(int i=0;i<j;i++)for(int l=0;l<m;l++)perm[(i+1)*m+l]=exchange(perm[l],i,j);
            m*=j+1;
        }
        for(W z:perm)for(int t=0;t<32;t++){
            if(t) z=flip(z,__builtin_ctz(t));
            orbit[cnt++]=z;orbit[cnt++]=~z;
        }
        require(cnt==7680);
        std::sort(orbit.begin(),orbit.end());
        auto last=std::unique(orbit.begin(),orbit.end());
        std::uint16_t size=last-orbit.begin();
        require(7680%size==0);hist[size]++;total+=size;
        for(auto it=orbit.begin();it!=last;it++){
            W val=*it;auto &word=seen[val>>6];auto bit=1ull<<(val&63);
            require(!(word&bit));word|=bit;
        }
        file.write((char*)&size,2);
    }
    require(total==(1ull<<32)&&in.peek()==EOF&&bool(file));
    for(auto w:seen)require(w==~0ull);
    std::cout<<"classes "<<N<<" tables "<<total<<"\n";
    for(auto [size,n]:hist)std::cout<<size<<" "<<n<<"\n";
}
