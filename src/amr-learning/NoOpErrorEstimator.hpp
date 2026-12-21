#pragma once

#include "AMRModelConcepts.hpp"
#include <AMReX.H>

template <int ncomp_, int ngrow_> struct NoOpErrorEstimator {
    static constexpr int ncomp = ncomp_;
    static constexpr int ngrow = ngrow_;

    template <int comp>
    AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE bool operator()(const amrex::IntVect& idx, amrex::Real time,
                                                             const amrex::Array4<const amrex::Real> arr,
                                                             const amrex::GeometryData& geom) const {
        return false;
    }
};

static_assert(ErrorEstimatorConcept<NoOpErrorEstimator<1, 1>>);