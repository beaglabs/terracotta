// Nearest-neighbour axial polar lattice. Signed spins can flip. kB = J = 1.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
struct State {
    vector<int> spins;
    int energy=0, magnetization=0, walker;
};
int main(int argc, char** argv) {
    if(argc != 6) return 1;
    int nx=atoi(argv[1]), ny=atoi(argv[2]), nz=atoi(argv[3]), sweeps=atoi(argv[4]);
    int n=nx*ny*nz;
    mt19937_64 rng(stoull(argv[5]));
    uniform_real_distribution<double> unit(0,1);
    uniform_int_distribution<int> site(0,n-1);
    vector<array<int,6>> neighbors(n);
    auto index=[&](int x,int y,int z){return ((z+nz)%nz*ny+(y+ny)%ny)*nx+(x+nx)%nx;};
    for(int z=0;z<nz;z++) for(int y=0;y<ny;y++) for(int x=0;x<nx;x++)
        neighbors[index(x,y,z)]={index(x+1,y,z),index(x-1,y,z),index(x,y+1,z),index(x,y-1,z),index(x,y,z+1),index(x,y,z-1)};
    // Equal intervals in temperature; more replicas as energy distributions narrow.
    int half=max(3,int(ceil(sqrt(double(n))/5.0)));
    int replicas=2*half+1, mid=half, local=replicas;
    vector<double> temp(replicas+1);
    vector<State> states(replicas+1);
    vector<array<double,7>> prob(replicas+1);
    for(int r=0;r<=replicas;r++){
        temp[r]= r==local ? 4.5 : 4.5+0.7*(r-mid)/half;
        for(int k=0;k<7;k++) prob[r][k]=exp(-(4*k-12)/temp[r]);
        auto& s=states[r]; s.walker=r; s.spins.resize(n);
        for(int& spin:s.spins){spin=unit(rng)<0.5 ? -1:1; s.magnetization+=spin;}
        for(int i=0;i<n;i++) for(int k=0;k<6;k+=2) s.energy-=s.spins[i]*s.spins[neighbors[i][k]];
    }
    vector<int> touched(replicas,0);
    vector<long> accepted(replicas-1,0),attempted(replicas-1,0);
    int trips=0;
    for(int t=0;t<sweeps;t++){
        for(int r=0;r<=replicas;r++){
            auto& s=states[r];
            for(int i=0;i<n;i++){
                int j=site(rng),sum=0,old=s.spins[j];
                for(int nb:neighbors[j]) sum+=s.spins[nb];
                int de=2*old*sum;
                if(de<=0 || unit(rng)<prob[r][(de+12)/4]){
                    s.spins[j]=-old; s.magnetization-=2*old; s.energy+=de;
                }
            }
        }
        for(int r=t%2;r<replicas-1;r+=2){
            auto& a=states[r];auto& b=states[r+1];
            double log_accept=(1/temp[r]-1/temp[r+1])*(a.energy-b.energy);
            if(t>=sweeps/4) attempted[r]++;
            if(log_accept>=0 || log(unit(rng))<log_accept){
                swap(a,b);
                if(t>=sweeps/4) accepted[r]++;
            }
        }
        if(t>=sweeps/4){
            int& lo=touched[states[0].walker]; int& hi=touched[states[replicas-1].walker];
            if(lo==2) trips++;
            lo=1;
            if(hi==1) hi=2;
            cout<<states[mid].magnetization<<" "<<states[local].magnetization<<" "<<states[mid].energy<<" "<<trips;
            for(int r : {0,replicas-1}) cout<<" "<<states[r].magnetization;
            cout<<"\n";
        }
    }
    for(auto& s:states){
        int en=0;
        for(int i=0;i<n;i++) for(int k=0;k<6;k+=2) en-=s.spins[i]*s.spins[neighbors[i][k]];
        if(en!=s.energy || accumulate(s.spins.begin(),s.spins.end(),0)!=s.magnetization) return 3;
    }
    double minimum=1;
    for(int r=0;r<replicas-1;r++) minimum=min(minimum,double(accepted[r])/attempted[r]);
    cerr<<minimum<<" "<<replicas;
}
