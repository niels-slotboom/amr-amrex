#pragma once

#include "AMRModelConcepts.hpp"
#include <AMReX.H>

namespace treesap {

template <int ncomp_, int ngrow_, bool tag_val = false> struct NoOpErrorEstimator {
    static constexpr int ncomp = ncomp_;
    static constexpr int ngrow = ngrow_;

    template <int comp>
    AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE bool operator()(const amrex::IntVect& idx, amrex::Real time,
                                                             const amrex::Array4<const amrex::Real> arr,
                                                             const amrex::GeometryData& geom) const {
        return tag_val;
    }
};

static_assert(ErrorEstimatorConcept<NoOpErrorEstimator<1, 1>>);

} // namespace treesap