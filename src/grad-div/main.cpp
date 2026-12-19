#include "AMReX.H"
#include "DivGradRHS.hpp"
#include "integrators/RK4Integrator.hpp"
#include "util/ScopedTimer.hpp"

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {
        auto model = get_model<2>();

        treesap::RK4Integrator<decltype(model)> integrator(std::move(model), {128, 128, 128});
        integrator.initialise();
        integrator.configureExporter("raw/grad-div", 8);

        treesap::ScopedTimer::enabled = true;

        for (size_t i = 0; i < 2000; ++i) {
            integrator.step();
        }

        if (treesap::ScopedTimer::enabled) {
            treesap::ScopedTimer::printOverview();
        }
    }
    amrex::Finalize();
}