// Native S4, full 2D lattice. Input ellipses are cross-sections of deposited particles.
#include "S4.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(int code) {
    if (code != 0) throw std::runtime_error("S4 error " + std::to_string(code));
}

int main() {
    double side, height, host, particle, wave;
    int basis, layers;
    if (!(std::cin >> side >> height >> host >> particle >> wave >> basis >> layers)) return 1;
    double lattice[] = {side,0,0,side};
    std::unique_ptr<S4_Simulation,decltype(&S4_Simulation_Destroy)> sim(
        S4_Simulation_New(lattice,basis,nullptr),S4_Simulation_Destroy);
    auto *s=sim.get();
    if (!s) return 2;
    auto mat=[&](const char *name,double index) {
        double e=index*index;
        int id=S4_Simulation_SetMaterial(s,-1,name,S4_MATERIAL_TYPE_SCALAR_REAL,&e);
        if (id<0) throw std::runtime_error(name);
        return id;
    };
    auto layer=[&](std::string name,double dz,int medium) {
        int id=S4_Simulation_SetLayer(s,-1,name.c_str(),&dz,-1,medium);
        if (id<0) throw std::runtime_error(name);
        return id;
    };
    int air=mat("air",1),matrix=mat("matrix",host),inclusion=mat("particle",particle),glass=mat("glass",1.5);
    int incident=layer("incident",0,air);
    for(int z=0;z<layers;z++) {
        int id=layer(std::to_string(z),height/layers,matrix), count;
        if (!(std::cin>>count)) return 3;
        for(int i=0;i<count;i++) {
            double center[2],radii[2],angle;
            if (!(std::cin>>center[0]>>center[1]>>radii[0]>>radii[1]>>angle)) return 3;
            check(S4_Layer_SetRegionHalfwidths(s,id,inclusion,S4_REGION_TYPE_ELLIPSE,radii,center,&angle));
        }
    }
    layer("exit",0,glass);
    const int n=S4_Simulation_GetBases(s,nullptr);
    std::vector<int> g(2*n);
    S4_Simulation_GetBases(s,g.data());
    double freq[]={1/wave,0},zero[]={0,0},one[]={1,0},sy[]={0,1,0};
    check(S4_Simulation_SetFrequency(s,freq));
    std::cout<<std::setprecision(16);
    double angle;
    while(std::cin>>angle) for(int pol=0;pol<2;pol++) {
        double rad=angle*std::acos(-1)/180,dir[]={std::sin(rad),0,std::cos(rad)};
        check(S4_Simulation_ExcitationPlanewave(s,dir,sy,pol?zero:one,pol?one:zero));
        double offset=0, incoming[4];
        check(S4_Simulation_GetPowerFlux(s,incident,&offset,incoming));
        std::vector<double> t(4*n),r(4*n);
        check(Simulation_GetPoyntingFluxByG(s,Simulation_GetLayerByName(s,"incident",nullptr),0,r.data()));
        check(Simulation_GetPoyntingFluxByG(s,Simulation_GetLayerByName(s,"exit",nullptr),0,t.data()));
        for(int j=0;j<n;j++) std::cout<<angle<<' '<<pol<<' '<<g[2*j]<<' '<<g[2*j+1]<<' '
            <<t[4*j]/incoming[0]<<' '<<-r[4*j+1]/incoming[0]<<'\n';
    }
}
