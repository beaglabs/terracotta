// Mobile bulk sensitivity model. Free translations and rotations in a periodic cell.
#include <cmath>
#include <array>
#include <vector>
#include <random>
#include <algorithm>
using V=std::array<double,3>;
static double dot(const V&a,const V&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
extern "C" void fluid(int N,int steps,unsigned seed,double density,int start,double rt,
                      const int* counts,const double* radii,const double* depth,double* out){
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(0,1);
    auto axis=[&](){double z=2*U(rng)-1,p=6.283185307*U(rng),r=std::sqrt(1-z*z);return V{r*std::cos(p),r*std::sin(p),z};};
    std::vector<int> t;double vol=0;
    for(int a=0;a<3;a++){t.insert(t.end(),counts[a],a);vol+=counts[a]*4.188790205*radii[2*a]*std::pow(radii[2*a+1],2);}
    double box=std::cbrt(vol/density);std::shuffle(t.begin(),t.end(),rng);
    std::vector<V>x(N),u(N);int side=std::ceil(std::cbrt(N)-1e-9);
    // Randomly jittered, permuted centers avoid initial pathological overlap.
    std::vector<int> grid(side*side*side);for(int i=0;i<(int)grid.size();i++)grid[i]=i;
    std::shuffle(grid.begin(),grid.end(),rng);
    for(int i=0;i<N;i++){int j=grid[i];for(int d=0;d<3;d++){x[i][d]=box*(j%side+.2+.6*U(rng))/side;j/=side;}
        V random=axis();u[i]=start==0?random:V{0,0,1};}
    auto pair=[&](int i,int j,const V& pos,const V& spin){
        V r;for(int d=0;d<3;d++){r[d]=x[j][d]-pos[d];r[d]-=box*std::nearbyint(r[d]/box);}
        double len=std::sqrt(std::max(1e-12,dot(r,r))),width=0.;
        for(int d=0;d<3;d++)r[d]/=len;
        for(int k=0;k<2;k++){int a=t[k?j:i];double h=dot(r,k?u[j]:spin),l=radii[2*a],b=radii[2*a+1];
            width+=std::sqrt(b*b+(l*l-b*b)*h*h);}
        double gap=len-width;
        if(gap>3.)return 0.;
        double index=std::clamp(4*(1+dot(spin,u[j]))-.5,0.,7.);int lo=int(index);
        const double* p=depth+8*(3*t[i]+t[j]);
        double e=p[lo]+(index-lo)*(p[std::min(7,lo+1)]-p[lo]);
        // Finite contact well and overlap penalty. Range in angstrom.
        double attraction=e*std::exp(-std::pow(std::max(gap,0.)/.85,2));
        return attraction+12.*std::pow(std::min(gap,0.),2);
    };
    std::fill(out,out+8,0.);int samples=0;double accepted=0;
    for(int step=0;step<steps;step++){
        for(int trial=0;trial<N;trial++){int i=int(N*U(rng));V p=x[i],v=u[i],rnd=axis();bool rotate=U(rng)<.5;
            if(rotate){for(int d=0;d<3;d++)v[d]+=.55*rnd[d];double r=std::sqrt(dot(v,v));for(auto&d:v)d/=r;}
            else for(int d=0;d<3;d++){p[d]+=2.*rnd[d];p[d]-=box*std::floor(p[d]/box);}
            double diff=0;for(int j=0;j<N;j++)if(i!=j)diff+=pair(i,j,p,v)-pair(i,j,x[i],u[i]);
            if(diff<=0 || U(rng)<std::exp(-diff/rt)){u[i]=v;x[i]=p;accepted++;}
        }
        if(step<steps/2 || step%4)continue;
        V pol{};double tensor[3][3]={},peak=0;
        for(auto&v:u)for(int a=0;a<3;a++){pol[a]+=v[a];for(int b=0;b<3;b++)tensor[a][b]+=v[a]*v[b];}
        double q=0;for(int a=0;a<3;a++)for(int b=0;b<3;b++)q+=std::pow(tensor[a][b]/N-(a==b?1./3:0.),2);
        // Maximum low harmonic of the number density along the three box axes.
        for(int d=0;d<3;d++)for(int k=1;k<=3;k++){double re=0,im=0;
            for(auto&p:x){double ph=6.283185307*k*p[d]/box;re+=std::cos(ph);im+=std::sin(ph);}
            peak=std::max(peak,(re*re+im*im)/(N*N));}
        out[0]+=std::sqrt(1.5*q);out[1]+=std::sqrt(dot(pol,pol))/N;out[2]+=peak;
        out[3]+=step<3*steps/4?-std::sqrt(1.5*q):std::sqrt(1.5*q);samples++;
    }
    for(int i=0;i<4;i++)out[i]/=samples;out[3]*=2;
    out[4]=accepted/(steps*N);out[5]=box;out[6]=counts[2];out[7]=samples;
}
