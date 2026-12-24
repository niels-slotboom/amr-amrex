#pragma once

#include "pde-model/PDEModelConcepts.hpp"
#include <AMReX_MultiFab.H>
#include <concepts>

#include <concepts>
#include <functional>
#include <type_traits>

namespace treesap {
/**
 * @brief Callback that fills the ghost cells of a MultiFab at a given time.
 *
 * The arguments are the MultiFab to fill and the time its data represents.
 */
using FillPatchFn = std::function<void(amrex::MultiFab&, amrex::Real)>;

/**
 * @brief Base class for time integration schemes acting on a single level.
 *
 * A scheme advances the data of one level by one time step. It has no knowledge
 * of the AMR hierarchy: ghost cells of intermediate states are filled through
 * the callback supplied at construction.
 *
 * @tparam scratch_count_ Number of scratch MultiFabs the scheme needs per step.
 * @tparam PDEModelType PDE model type.
 */
template <int scratch_count_, PDEModelConcept PDEModelType> class IntegrationScheme {
    static_assert(scratch_count_ >= 0);

  public:
    /** @brief Number of scratch MultiFabs passed to computeNextState(). */
    static constexpr int scratch_count = scratch_count_;

    /**
     * @brief Constructs the scheme.
     *
     * @param pde_model PDE model. Held by reference, so it must outlive the
     *        scheme.
     * @param FillPatch Callback used to fill ghost cells.
     */
    IntegrationScheme(const PDEModelType& pde_model, FillPatchFn FillPatch)
        : pde_model(pde_model), FillPatch(std::move(FillPatch)) {}

    virtual ~IntegrationScheme() = default;

    /**
     * @brief Advances one level from @p time to @p time + @p dt.
     *
     * @pre @p current has already been FillPatched: both its valid and ghost
     *      cells hold data at @p time. Implementations need not (and, as it is
     *      const, cannot) fill it again.
     *
     * @post The valid cells of @p next hold the solution at @p time + @p dt.
     *       Its ghost cells need not be filled; that is left to the caller.
     *
     * @param current State at @p time.
     * @param[out] next Receives the state at @p time + @p dt.
     * @param scratch Workspace, for example for intermediate stages. Its
     *        contents on entry are unspecified. Call FillPatch on a scratch
     *        MultiFab before reading its ghost cells.
     * @param time Time of @p current.
     * @param dt Size of the time step.
     * @param geom Geometry of the level being advanced.
     */
    virtual void computeNextState(const amrex::MultiFab& current, amrex::MultiFab& next,
                                  amrex::Array<amrex::MultiFab, scratch_count> scratch, amrex::Real time,
                                  amrex::Real dt, const amrex::Geometry& geom) = 0;

  protected:
    const PDEModelType& pde_model; ///< PDE model being integrated.
    FillPatchFn FillPatch;         ///< Fills ghost cells of a MultiFab at a given time.
};

/**
 * @brief Satisfied by usable integration schemes for @p PDEModelType.
 *
 * @p S must have a compile-time @c scratch_count, derive from the matching
 * IntegrationScheme specialisation, and be constructible from the PDE model and
 * a FillPatchFn. The last requirement also rejects abstract classes.
 */
template <typename S, typename PDEModelType>
concept IntegrationSchemeFor = requires { typename std::integral_constant<int, S::scratch_count>; } &&
                               std::derived_from<S, IntegrationScheme<S::scratch_count, PDEModelType>> &&
                               std::constructible_from<S, const PDEModelType&, FillPatchFn>;

} // namespace treesap