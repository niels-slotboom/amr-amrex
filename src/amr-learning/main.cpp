#include <AMReX.H>
#include <AMReX_Print.H>

#include <Boxer/Boxer.hpp>

#include "AMRModel.hpp"
#include "AMRStateManager.hpp"

#include "AMReX_AmrMesh.H"
#include "LohnerEstimator.hpp"
#include "NoOpErrorEstimator.hpp"
#include "pde-model/PDEModel.hpp"
#include "pde-model/boundary-conditions/DirichletBC.hpp"
#include "pde-model/initial-conditions/FunctionInit.hpp"
#include "pde-model/rhs-decorators/NoOpRHS.hpp"

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {
        // set up PDE model
        amrex::Box dom_index{{0, 0, 0}, {63, 63, 63}};
        amrex::RealBox dom_coords{{-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0}};
        int is_per[] = {0, 0, 0};

        amrex::Geometry geom(dom_index, &dom_coords, amrex::CoordSys::cartesian, is_per);
        amrex::Real dx = geom.CellSize(0);
        amrex::Real cfl = 1.0;
        amrex::Real dt = cfl * dx;

        using RHSType = treesap::NoOpRHS<1, 1>;
        using InitType = treesap::FunctionInit<RHSType::ncomp>;
        using PDEModelType = treesap::PDEModel<RHSType, InitType>;

        RHSType rhs{};
        InitType init({"exp(-((x-0.2)^2 + y^2 + z^2) / 0.05^2) - exp(-((x+0.2)^2 + y^2 + z^2) / 0.05^2)"});
        PDEModelType pde_model({"f"}, geom, dt, rhs, init);

        // set up AMR model
        using ErrorEstimatorType = LohnerEstimator<RHSType::ncomp>;
        using AMRModelType = AMRModel<ErrorEstimatorType>;
        amrex::AmrInfo amr_info;

        amr_info.max_level = 3;

        amr_info.ref_ratio = {amrex::IntVect(2)};

        amr_info.blocking_factor = {amrex::IntVect(8)};

        amr_info.max_grid_size = {amrex::IntVect(64)};

        amr_info.n_error_buf = {amrex::IntVect(1)};

        amr_info.grid_eff = 0.7;
        amr_info.n_proper = 1;
        amr_info.verbose = 0;
        AMRModelType amr_model(amr_info);

        // set up AMRStateManager
        AMRStateManager<PDEModelType, AMRModelType, 0> state(pde_model, amr_model);

        state.initialise(0, true);
        std::cout << "state.initialise() successful" << std::endl;
        boxer::show(state, RHSType::ngrow);
    }
    amrex::Finalize();
}