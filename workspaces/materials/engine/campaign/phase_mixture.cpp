// Six-state rotor Monte Carlo on a periodic lattice with quenched chemical identities.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
int main(int argc,char** argv){
    if(argc!=14 && argc!=17) return 2;
    bool biased=argc==17;
    double center=biased?stod(argv[14]):0, spring=biased?stod(argv[15]):0;
    int nx=stoi(argv[1]),ny=stoi(argv[2]),nz=stoi(argv[3]),n=nx*ny*nz,steps=stoi(argv[4]);
    mt19937 rng(stoul(argv[5]));
    double fraction=stod(argv[6]), kt=0.001987204259*(273.15+stod(argv[7]));
    double en[3][6][6];
    for(int pair=0;pair<3;pair++){
        double j=stod(argv[8+2*pair]),k=stod(argv[9+2*pair]);
        for(int a=0;a<6;a++) for(int b=0;b<6;b++){
            int dot=(a==b)-(a%3==b%3 && a!=b);
            en[pair][a][b]=-j*dot-.5*k*(3*dot*dot-1);
        }
    }
    vector<int> chem(n),v(n); fill_n(chem.begin(),lround(n*fraction),1);
    shuffle(chem.begin(),chem.end(),rng);
    if(biased) rng.seed(stoul(argv[16]));
    uniform_int_distribution<int> site(0,n-1),state(0,5);
    uniform_real_distribution<double> unit(0,1);
    for(int& a:v) a=state(rng);
    vector<array<int,6>> nb(n);
    auto idx=[&](int x,int y,int z){return ((z+nz)%nz*ny+(y+ny)%ny)*nx+(x+nx)%nx;};
    for(int z=0;z<nz;z++) for(int y=0;y<ny;y++) for(int x=0;x<nx;x++)
        nb[idx(x,y,z)]={idx(x+1,y,z),idx(x-1,y,z),idx(x,y+1,z),idx(x,y-1,z),idx(x,y,z+1),idx(x,y,z-1)};
    array<int,3> total{};
    for(int a:v) total[a%3]+=(a<3?1:-1);
    auto bias=[&](const array<int,3>& p){
        double m=sqrt(inner_product(p.begin(),p.end(),p.begin(),0.0))/n;
        return .5*spring*(m-center)*(m-center);
    };
    for(int sweep=0;sweep<steps;sweep++){
        for(int trial=0;trial<n;trial++){
            int i=site(rng),b=state(rng),a=v[i];
            if(a==b) continue;
            double de=0;
            for(int j:nb[i]){
                auto &e=en[chem[i]+chem[j]];
                de+=e[b][v[j]]-e[a][v[j]];
            }
            auto next=total;
            next[a%3]-=(a<3?1:-1); next[b%3]+=(b<3?1:-1);
            if(biased) de+=kt*(bias(next)-bias(total));
            if(de<=0 || unit(rng)<exp(-de/kt)){v[i]=b;total=next;}
        }
        if(sweep>=steps/4){
            array<int,3> polar{},stagger{},axes{};
            for(int i=0;i<n;i++){
                int d=v[i]%3,s=(v[i]<3?1:-1);
                int parity=(i%nx+i/nx%ny+i/(nx*ny))%2;
                polar[d]+=s;stagger[d]+=(parity?-s:s);axes[d]++;
            }
            if(polar!=total) return 4;
            auto norm=[&](array<int,3>& a){return sqrt(inner_product(a.begin(),a.end(),a.begin(),0.0))/n;};
            cout<<norm(polar)<<" "<<norm(stagger)<<" "<<1.5*(*max_element(axes.begin(),axes.end()))/n-.5<<"\n";
        }
    }
}
