// Conditional orientational lattice. Coordinates are in lattice units.
// The inputs contain pair contact free energies and external boundary sensitivities.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using Vec = std::array<double,3>;
static double dot(const Vec& a,const Vec& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
static void simulate(int L,int sweeps,uint32_t seed,int initial,double rt,
                    double glass,double air,int open_z,const double* frac,const double* energy,
                    double* out, double* layers_out) {
    const int N=L*L*L;
    std::mt19937 gen(seed),chemgen(seed^0x2a82d99u); std::uniform_real_distribution<double> U(0,1);
    const double pi=std::acos(-1.);
    auto random_spin=[&](){
        double z=2*U(gen)-1,phi=2*pi*U(gen),r=std::sqrt(1-z*z);
        return Vec{r*std::cos(phi),r*std::sin(phi),z};
    };
    std::vector<int> type(N); std::vector<Vec> spin(N);
    std::vector<std::array<int,6>> nb(N);
    bool film=(open_z&1)!=0;
    for(int i=0;i<N;i++) {
        double r=U(chemgen);type[i]=(r<frac[0]?0:r<frac[0]+frac[1]?1:2);
        Vec v=random_spin();
        spin[i]=initial==0?v:initial==1?Vec{0,0,1}:Vec{0,0,U(gen)<.5?-1.:1.};
        int x=i%L,y=i/L%L,z=i/(L*L);
        nb[i]={i-x+(x+1)%L,i-x+(x+L-1)%L,i-y*L+L*((y+1)%L),i-y*L+L*((y+L-1)%L),
               film&&z==L-1?-1:i-z*L*L+L*L*((z+1)%L),film&&z==0?-1:i-z*L*L+L*L*((z+L-1)%L)};
    }
    if(open_z&2) {
        int guests=int(std::round(frac[2]*N)), dio=std::min(N-guests,int(std::round(frac[0]*N)));
        for(int i=0;i<N;i++)type[i]=i<dio?0:i<N-guests?1:2;
        std::shuffle(type.begin(),type.end(),chemgen);
    }
    auto cost=[&](int i,const Vec& v) {
        double e=0;
        for(int j:nb[i]) if(j>=0) {
            double b=std::clamp((dot(v,spin[j])+1)*4-.5,0.,7.);
            int low=int(b),high=std::min(low+1,7);
            const double* p=energy+8*(3*type[i]+type[j]);
            e+=p[low]+(b-low)*(p[high]-p[low]);
        }
        int layer=i/(L*L);
        if(layer==0)e-=glass*rt*v[2]*v[2];
        if(layer==L-1)e-=air*rt*v[2]*v[2];
        return e;
    };
    std::fill(out,out+12,0.);
    if(layers_out)std::fill(layers_out,layers_out+3,0.);
    int samples=0; double accepted=0,first=0,last=0;
    for(int sweep=0;sweep<sweeps;sweep++){
        for(int j=0;j<N;j++){
            int i=std::min(int(U(gen)*N),N-1);Vec v=random_spin();
            if(U(gen)<.5){for(int d=0;d<3;d++)v[d]=spin[i][d]+.45*v[d];
                double norm=std::sqrt(dot(v,v));for(double& a:v)a/=norm;}
            double de=cost(i,v)-cost(i,spin[i]);
            if(de<=0 || U(gen)<std::exp(-de/rt)){spin[i]=v;accepted++;}
        }
        if(sweep<sweeps/2 || sweep%4)continue;
        Vec pol{};double q[3][3]={},ch=0;
        std::vector<Vec> layers(L);
        for(int i=0;i<N;i++){
            const auto& v=spin[i];int z=i/(L*L),j=nb[i][4];
            if(layers_out) {
                int region=z==0?0:z==L-1?1:2;
                layers_out[region]+=(1.5*v[2]*v[2]-.5)/(L*L*(region==2?L-2:1));
            }
            for(int d=0;d<3;d++){pol[d]+=v[d];layers[z][d]+=v[d];
                for(int f=0;f<3;f++)q[d][f]+=v[d]*v[f];}
            if(j>=0)ch+=v[0]*spin[j][1]-v[1]*spin[j][0];
        }
        double p=std::sqrt(dot(pol,pol))/N,n2=0,peak=0;int harmonic=0;
        for(int d=0;d<3;d++)for(int f=0;f<3;f++)n2+=std::pow(q[d][f]/N-(d==f?1./3:0.),2);
        for(int k=1;k<=L/2;k++){Vec re{},im{};
            for(int z=0;z<L;z++)for(int d=0;d<3;d++){double phase=2*pi*k*z/L;
                re[d]+=layers[z][d]*std::cos(phase);im[d]+=layers[z][d]*std::sin(phase);}
            double strength=(dot(re,re)+dot(im,im))/(N*N);
            if(strength>peak){peak=strength;harmonic=k;}
        }
        double S=std::sqrt(1.5*n2);
        out[0]+=p;out[1]+=S;out[2]+=peak;out[3]+=ch/(film?N-L*L:N);
        out[4]+=harmonic;out[5]+=p>=.5;out[6]+=S>=.5;out[7]+=1.5*q[2][2]/N-.5;
        if(sweep<sweeps*3/4)first+=S;else last+=S;
        samples++;
    }
    if(layers_out)for(int i=0;i<3;i++)layers_out[i]/=samples;
    for(int i=0;i<8;i++)out[i]/=samples;
    out[8]=accepted/(N*sweeps);out[9]=2*(last-first)/samples;
    out[10]=std::count(type.begin(),type.end(),2);out[11]=samples;
}

extern "C" void run(int L,int sweeps,uint32_t seed,int initial,double rt,double glass,double air,int open_z,const double* frac,const double* energy,double* out){
    simulate(L,sweeps,seed,initial,rt,glass,air,open_z,frac,energy,out,nullptr);
}
extern "C" void run_layers(int L,int sweeps,uint32_t seed,int initial,double rt,double glass,double air,int open_z,const double* frac,const double* energy,double* out,double* layer_means){
    simulate(L,sweeps,seed,initial,rt,glass,air,open_z,frac,energy,out,layer_means);
}
