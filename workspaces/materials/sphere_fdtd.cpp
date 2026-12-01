// Periodic Yee cell illuminated from glass. A pulsed source and graded matched
// loss at the z boundaries isolate the outgoing transmission into air.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <vector>
#include <string>

using std::vector;
using Complex = std::complex<double>;
constexpr double pi = 3.141592653589793;
struct Sphere { double x, y, r; };

int main(int argc, char** argv) {
    const std::string mode=argc==2 ? argv[1] : "";
    const bool ellipsoids=mode=="--through-ellipsoids";
    const bool through=mode=="--through" || ellipsoids;
    if (argc>1 && !through) return 2;
    int n, mx, my, polarization, count;
    double side, wavelength, particle_index;
    if (!(std::cin >> n >> side >> wavelength >> particle_index >> mx >> my >> polarization >> count)) return 1;
    struct Ellipsoid { double x,y,z; std::array<double,6> inv; };
    vector<Ellipsoid> solids;
    double matrix_index=1., film_height=0.;
    if (ellipsoids) {
        if (!(std::cin >> matrix_index >> film_height)) return 2;
        solids.resize(count);
        for (auto &s:solids) {
            if (!(std::cin>>s.x>>s.y>>s.z)) return 2;
            for (auto &v:s.inv) if (!(std::cin>>v)) return 2;
        }
    }
    vector<Sphere> spheres(ellipsoids ? 0 : count);
    for (auto& s : spheres) std::cin >> s.x >> s.y >> s.r;
    const double dx = side/n, dt = .50*dx, k0 = 2*pi/wavelength;
    const int nz = static_cast<int>(std::ceil(6.4/dx)), cells=n*n*nz;
    std::array<vector<float>,3> e,h,step;
    for (int c=0;c<3;c++) {
        e[c].resize(cells); h[c].resize(cells); step[c].resize(cells);
    }
    vector<float> damp(nz);
    for (int z=0;z<nz;z++) {
        double zz=z*dx;
        double depth=std::clamp(std::max(1.-zz, zz-(nz*dx-1.)),0.,1.);
        damp[z]=std::exp(-dt*9*depth*depth);
        for (int c=0;c<3;c++) for (int y=0;y<n;y++) for (int x=0;x<n;x++) {
            double px=(x+.5*(c==0))*dx, py=(y+.5*(c==1))*dx, pz=zz+.5*dx*(c==2);
            if (through) pz=6.6-pz;
            double eps=pz<3. ? 2.25 : 1.;
            if (ellipsoids && pz>=3. && pz<3.+film_height) {
                eps=matrix_index*matrix_index;
                for (const auto &s:solids) {
                    const double a=std::remainder(px-s.x,side), b=std::remainder(py-s.y,side), v=pz-3.-s.z;
                    const auto &q=s.inv;
                    if (a*a*q[0]+b*b*q[1]+v*v*q[2]+2*(a*b*q[3]+a*v*q[4]+b*v*q[5])<1.) {
                        eps=particle_index*particle_index;
                        break;
                    }
                }
            }
            if (pz>=3.) for (auto s:spheres) {
                double a=std::remainder(px-s.x,side), b=std::remainder(py-s.y,side), v=pz-3.-s.r;
                if (a*a+b*b+v*v<s.r*s.r) {eps=particle_index*particle_index;break;}
            }
            step[c][(z*n+y)*n+x]=dt/(dx*eps);
        }
    }
    const int src=std::lround(1.55/dx), det=std::lround(4.75/dx);
    vector<Complex> weights(n*n);
    for(int y=0;y<n;y++) for(int x=0;x<n;x++)
        weights[y*n+x]=std::polar(1.,-2*pi*(mx*x+my*y)/n);
    Complex ax=0,ay=0;
    vector<Complex> detector(through ? 2*n*n : 0);
    const float courant=dt/dx;
    for(int t=0;t*dt<17.;t++) {
        for(int z=1;z<nz-1;z++) for(int y=0;y<n;y++) for(int x=0;x<n;x++){
            int i=(z*n+y)*n+x, ix=i+(x+1==n?1-n:1), iy=i+(y+1==n?n*(1-n):n), iz=i+n*n;
            h[0][i]=damp[z]*(h[0][i]-courant*(e[2][iy]-e[2][i]-e[1][iz]+e[1][i]));
            h[1][i]=damp[z]*(h[1][i]-courant*(e[0][iz]-e[0][i]-e[2][ix]+e[2][i]));
            h[2][i]=damp[z]*(h[2][i]-courant*(e[1][ix]-e[1][i]-e[0][iy]+e[0][i]));
        }
        for(int z=1;z<nz-1;z++) for(int y=0;y<n;y++) for(int x=0;x<n;x++){
            int i=(z*n+y)*n+x, ix=i+(x==0?n-1:-1), iy=i+(y==0?n*(n-1):-n), iz=i-n*n;
            e[0][i]=damp[z]*(e[0][i]+step[0][i]*(h[2][i]-h[2][iy]-h[1][i]+h[1][iz]));
            e[1][i]=damp[z]*(e[1][i]+step[1][i]*(h[0][i]-h[0][iz]-h[2][i]+h[2][ix]));
            e[2][i]=damp[z]*(e[2][i]+step[2][i]*(h[1][i]-h[1][ix]-h[0][i]+h[0][iy]));
        }
        double time=(t+1)*dt;
        float pulse=std::exp(-std::pow((time-2.)/.57,2))*std::sin(k0*(time-2.));
        Complex sx=0,sy=0;
        Complex harmonic=std::polar(1.,k0*time);
        for(int j=0;j<n*n;j++){
            e[polarization][src*n*n+j]+=pulse;
            if (through) {
                detector[j]+=double(e[0][det*n*n+j])*harmonic;
                detector[j+n*n]+=double(e[1][det*n*n+j])*harmonic;
                continue;
            }
            sx+=weights[j]*double(e[0][det*n*n+j]);
            sy+=weights[j]*double(e[1][det*n*n+j]);
        }
        ax+=sx*harmonic; ay+=sy*harmonic;
    }
    if (through) {
        std::cout.write(reinterpret_cast<const char*>(detector.data()), detector.size()*sizeof(Complex));
        return 0;
    }
    ax*=std::polar(1.,-pi*mx/n); ay*=std::polar(1.,-pi*my/n);
    double ux=mx*wavelength/side,uy=my*wavelength/side,uz=std::sqrt(1-ux*ux-uy*uy);
    std::cout<<std::setprecision(15)<<uz*(std::norm(ax)+std::norm(ay)+std::norm((ux*ax+uy*ay)/uz))<<"\n";
}
