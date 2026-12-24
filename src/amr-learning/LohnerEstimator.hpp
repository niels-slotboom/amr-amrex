#pragma once
#include "AMRModelConcepts.hpp"
#include <AMReX.H>

#include "stencil/stencil.hpp"
#include "tensor/RankNAlias.hpp"
#include "tensor/SymRank2Alias.hpp"
#include "tensor/tensor_operations.hpp"

namespace treesap {

template <int ncomp_> struct LohnerEstimator {
    static constexpr int ncomp = ncomp_;
    static constexpr int ngrow = 1;

    amrex::Real scale = 1;
    amrex::Real threshold = 0.015;

    template <int comp>
    AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE bool operator()(const amrex::IntVect& idx, amrex::Real time,
                                                             const amrex::Array4<const amrex::Real> arr,
                                                             const amrex::GeometryData& geom) const {
        using namespace tensor;
        using namespace stencil;

        SymRank2Alias<>::Temporary hessian;
        VectorAlias<>::Temporary grad;
        static_for<3>([&]<int a> {
            static_for<a>([&]<int b> { hessian({a, b}) = derivative<2, {a, b}, ngrow, false>(arr, comp, idx, geom); });
            grad({a}) = derivative<1, {a}, ngrow, false>(arr, comp, idx, geom);
        });

        amrex::Real hessian_squared = contract<2>([&]<int a, int b> { return hessian({a, b}) * hessian({a, b}); });
        amrex::Real grad_squared = contract([&]<int a> { return grad({a}) * grad({a}); });

        amrex::Real error_est = hessian_squared / (grad_squared + scale * scale);
        return (error_est > threshold * threshold);
    }
};

static_assert(ErrorEstimatorConcept<LohnerEstimator<1>>);
} // namespace treesap