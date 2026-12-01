// Native driver for the slanted, one-dimensional transmission grating.
#include "S4.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr double pi = 3.14159265358979323846;

void check(int status, const char* action) {
    if (status != 0) {
        throw std::runtime_error(std::string(action) + " returned " + std::to_string(status));
    }
}

int material(S4_Simulation* simulation, const std::string& name, double index) {
    const double epsilon = index * index;
    const int id = S4_Simulation_SetMaterial(
        simulation, -1, name.c_str(), S4_MATERIAL_TYPE_SCALAR_REAL, &epsilon);
    if (id < 0) {
        throw std::runtime_error("Could not create material " + name);
    }
    return id;
}

int layer(S4_Simulation* simulation, const std::string& name, double thickness, int medium) {
    const int id = S4_Simulation_SetLayer(simulation, -1, name.c_str(), &thickness, -1, medium);
    if (id < 0) {
        throw std::runtime_error("Could not create layer " + name);
    }
    return id;
}
}

int main(int argc, char** argv) {
    const bool composite = argc == 2 && std::string(argv[1]) == "--composite";
    const bool raster = composite || (argc == 2 && std::string(argv[1]) == "--raster");
    try {
        double wavelength, period, kz, thickness, index, modulation, backing, backing_index;
        int basis, slices, stripes;
        if (!(std::cin >> wavelength >> period >> kz >> thickness >> index >> modulation
              >> backing >> backing_index >> basis >> slices >> stripes)) {
            throw std::runtime_error("Incomplete grating settings");
        }

        const double lattice[] = {period, 0, 0, 0};
        std::unique_ptr<S4_Simulation, decltype(&S4_Simulation_Destroy)> owned(
            S4_Simulation_New(lattice, basis, nullptr), S4_Simulation_Destroy);
        auto* simulation = owned.get();
        if (!simulation) {
            throw std::runtime_error("Could not create S4 simulation");
        }

        const int air = material(simulation, "air", 1);
        const int polymer = material(simulation, "polymer", index);
        const int tac = material(simulation, "TAC", backing_index);
        const int background = composite ? material(simulation, "matrix", modulation) : air;
        const int incident = layer(simulation, "incident", 0, air);
        const double dz = thickness / slices;
        const double dx = period / stripes;
        const double halfwidth[] = {dx / 2, 0};
        const double rotation = 0;

        // Sample n(x,z) at the cell centers. At fixed z, shift the periodic
        // profile relative to x rather than changing the lateral supercell.
        std::vector<int> bins;
        for (int x = 0; x < stripes && !raster; ++x) {
            const double phase = 2 * pi * (x + 0.5) / stripes;
            bins.push_back(material(simulation, "stripe-" + std::to_string(x),
                                    index + modulation * std::cos(phase)));
        }
        for (int z = 0; z < slices; ++z) {
            const int slice = layer(simulation, "slice-" + std::to_string(z), dz, raster ? background : polymer);
            if (raster) {
                std::string row;
                if (!(std::cin >> row) || row.size() != static_cast<size_t>(stripes)
                    || row.find_first_not_of("01") != std::string::npos)
                    throw std::runtime_error("Invalid material raster");
                for (size_t first = row.find('1'); first != std::string::npos;) {
                    size_t end = row.find('0', first);
                    if (end == std::string::npos) end = row.size();
                    const double span[] = {(end-first)*dx/2, 0};
                    const double center[] = {-period/2 + (first+end)*dx/2, 0};
                    check(S4_Layer_SetRegionHalfwidths(simulation, slice, polymer,
                          S4_REGION_TYPE_INTERVAL, span, center, &rotation), "Raster interval");
                    first = row.find('1', end);
                }
                continue;
            }
            const double shift = kz * (z + 0.5) * dz * period / (2 * pi);
            for (int x = 0; x < stripes && modulation != 0; ++x) {
                const double center[] = {-period / 2 + (x + 0.5) * dx + shift, 0};
                check(S4_Layer_SetRegionHalfwidths(simulation, slice, bins[x],
                      S4_REGION_TYPE_INTERVAL, halfwidth, center, &rotation), "SetRegion");
            }
        }
        if (!raster) layer(simulation, "backing", backing, tac);
        layer(simulation, "exit", 0, raster ? tac : air);

        const int count = S4_Simulation_GetBases(simulation, nullptr);
        std::vector<int> orders(2 * count);
        S4_Simulation_GetBases(simulation, orders.data());
        std::vector<double> transmitted(4 * count), reflected(4 * count);
        const double frequency[] = {1 / wavelength, 0};
        check(S4_Simulation_SetFrequency(simulation, frequency), "SetFrequency");

        std::cout << std::setprecision(16);
        double angle;
        while (std::cin >> angle) {
            const double radians = angle * pi / 180;
            const double direction[] = {std::sin(radians), 0, std::cos(radians)};
            const double s_axis[] = {0, 1, 0};
            const double on[] = {1, 0}, off[] = {0, 0};
            check(S4_Simulation_ExcitationPlanewave(simulation, direction, s_axis, on, off),
                  "ExcitationPlanewave");
            const double offset = 0;
            double incoming[4];
            check(S4_Simulation_GetPowerFlux(simulation, incident, &offset, incoming),
                  "GetPowerFlux");
            check(Simulation_GetPoyntingFluxByG(simulation,
                  Simulation_GetLayerByName(simulation, "incident", nullptr),
                  offset, reflected.data()), "Reflected orders");
            check(Simulation_GetPoyntingFluxByG(simulation,
                  Simulation_GetLayerByName(simulation, "exit", nullptr),
                  offset, transmitted.data()), "Transmitted orders");
            for (int i = 0; i < count; ++i) {
                std::cout << angle << ',' << orders[2*i] << ','
                          << transmitted[4*i] / incoming[0] << ','
                          << -reflected[4*i + 1] / incoming[0] << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
