#pragma once

#include <AMReX_AmrMesh.H>
#include <AMReX_Interpolater.H>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace treesap {

template <typename F>
concept ErrorEstimatorConcept = std::is_trivially_copyable_v<F> && requires {
    typename std::integral_constant<int, F::ncomp>; // must match the PDEModel ncomp
    typename std::integral_constant<int, F::ngrow>; // the ngrow it needs for its error estimation stencils, not
                                                    // necessarily that of the PDE
    requires F::ncomp > 0;
    requires F::ngrow >= 0;
} && []<std::size_t... Is>(std::index_sequence<Is...>) {
    // Check that every component-specific RHS instantiation is valid.
    return (requires(const F & f,
                     const amrex::IntVect & idx,                   ///< Grid index to evaluate RHS at
                     amrex::Real time,                             ///< Current simulation time
                     const amrex::Array4<const amrex::Real> & arr, ///< View into source FAB data buffer
                     const amrex::GeometryData & geom              ///< GPU-safe domain geometry data
            ) {
        { f.template operator()<static_cast<int>(Is)>(idx, time, arr, geom) } -> std::convertible_to<bool>;
    } && ...);
}(std::make_index_sequence<F::ncomp>{});

template <typename M>
concept AMRModelConcept = requires {
    typename M::ErrorEstimatorType;
    typename std::integral_constant<int, M::ncomp>; // must match the PDEModel ncomp
    typename std::integral_constant<int, M::ngrow>; // the ngrow it needs for its error estimation stencils, not
                                                    // necessarily that of the PDE
    requires M::ncomp > 0;
    requires M::ngrow >= 0;
    requires M::ErrorEstimatorType::ncomp == M::ncomp;
    requires M::ErrorEstimatorType::ngrow == M::ngrow;
} && requires(const M& m) {
    requires ErrorEstimatorConcept<typename M::ErrorEstimatorType>;
    { m.get_average_down_at_init() } -> std::same_as<bool>;
    { m.get_regrid_interval() } -> std::same_as<int>;
    { m.get_error_estimator() } -> std::same_as<const typename M::ErrorEstimatorType&>;
    { m.get_amr_info() } -> std::same_as<const amrex::AmrInfo&>;
    { m.get_interpolator() } -> std::same_as<amrex::Interpolater&>;
};

} // namespace treesap