#pragma once

#include "AMReX_GpuQualifiers.H"

#include "init/FunctionInit.hpp"
#include "pde-model/PDEModel.hpp"
#include "pde-model/PDEModelConcepts.hpp"
#include "pde-model/tensor-alias/RankNAlias.hpp"
#include "util/tensor_operations.hpp"
#include "util/tensor_stencil.hpp"

template <int ngrow_> struct DivGradRHS {
    static constexpr int ngrow = ngrow_;
    static constexpr int ncomp = 6;

    amrex::Real dx_inv_sq = 0.0;

    template <int comp>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real operator()(int i, int j, int k, amrex::Real time,
                                                                    const amrex::Array4<const amrex::Real>& arr) const {
        using namespace treesap;
        using namespace tensor;
        using namespace stencil;

        VectorAlias<0> u{{arr}};      // {0,1,2}
        VectorAlias<u.next> v{{arr}}; // {3,4,5}
        static_assert(v.next == ncomp);

        if constexpr (u.contains(comp)) {
            constexpr auto restored = u.restore_absolute(comp);
            constexpr int a = restored[0];
            return v(i, j, k, {a});
        } else if constexpr (v.contains(comp)) {
            constexpr auto restored = v.restore_absolute(comp);
            constexpr int a = restored[0];
            return dx_inv_sq * contract([&]<int b>() { return derivative<ngrow, a, b>(i, j, k, u, {b}); });
        } else {
            return NAN;
        }
    }
};

static_assert(treesap::RHSConcept<DivGradRHS<1>>);

template <int ngrow> auto inline get_model() {
    using RHSType = DivGradRHS<ngrow>;
    constexpr int ncomp = RHSType::ncomp;
    using InitType = treesap::FunctionInit<ncomp>;
    using ModelType = treesap::PDEModel<RHSType, InitType>;

    amrex::Box box({0, 0, 0}, {384, 384, 384});
    amrex::RealBox rbox({-2, -2, -2}, {2, 2, 2});
    int is_per[] = {1, 1, 1};
    amrex::Geometry geom(box, &rbox, amrex::CoordSys::cartesian, is_per);
    amrex::Real dx = geom.CellSize(0);
    amrex::Real dt = 0.5 * 4.0 / 3.0 * dx;

    RHSType rhs{1.0 / (dx * dx)};
    InitType init({" 2 * x *exp(-(x^2 + y^2 + z^2)/0.2^2)", "(2 * y + z) * exp(-(x^2 + y^2 + z^2)/0.2^2)",
                   "(2 * z - y) * exp(-(x^2 + y^2 + z^2)/0.2^2)", "0.0", "0.0", "0.0"});

    ModelType model({"u_x", "u_y", "u_z", "v_x", "v_y", "v_z"}, std::move(geom), dt, std::move(rhs), std::move(init));

    return model;
}
