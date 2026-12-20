#include <AMReX.H>
#include <AMReX_Print.H>

#include "AMRStateManager.hpp"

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
        InitType init({"exp(-(x^2 + y^2 + z^2) / 0.1^2)"});
        PDEModelType pde_model({"f"}, geom, dt, rhs, init);

        // set up AMR model
        // todo...

        // set up AMRStateManager
        // todo...
        // initialise, use boxer to check if it makes sense...

        amrex::AllPrint() << "Hello, World!" << std::endl;
    }
    amrex::Finalize();
}