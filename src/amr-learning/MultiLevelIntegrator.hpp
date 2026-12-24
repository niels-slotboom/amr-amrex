#pragma once

#include "AMRModelConcepts.hpp"
#include "AMRStateManager.hpp"
#include "integrators/Integrator.hpp"
#include "util/cexprmath.hpp"
#include <stdexcept>

#include "IntegrationScheme.hpp"

namespace treesap {

/**
 * @brief Time integrator for a block-structured AMR hierarchy with subcycling.
 *
 * Each level takes several smaller time steps for every step of its next
 * coarser level. The number of substeps is r^p, where r is the refinement
 * ratio and p is the PDE model's CFL exponent.
 *
 * The work is split between two members: the scheme advances a single level by
 * one time step, while this class handles subcycling, synchronisation between
 * levels and regridding. The state buffers are owned by an AMRStateManager.
 *
 * @tparam SchemeType Single-level time integration scheme, derived from
 *         IntegrationScheme. Its @c scratch_count sets the number of scratch
 *         MultiFabs provided to each step.
 * @tparam PDEModelType PDE model type.
 * @tparam AMRModelType AMR model type.
 */
template <typename SchemeType, typename PDEModelType, typename AMRModelType>
    requires(PDEModelConcept<PDEModelType> && AMRModelConcept<AMRModelType> &&
             IntegrationSchemeFor<SchemeType, PDEModelType>)
class MultiLevelIntegrator : public Integrator<PDEModelType> {
    using Base = Integrator<PDEModelType>;
    using Base::model;
    using Base::time;

    static constexpr int scratch_count = SchemeType::scratch_count;

  public:
    /**
     * @brief Constructs the integrator, taking ownership of both models.
     *
     * The scheme is given a callback through which it can fill the ghost cells
     * of a MultiFab at a given time.
     *
     * @throws std::runtime_error if any refinement ratio differs between
     *         directions.
     */
    MultiLevelIntegrator(PDEModelType pde_model_, AMRModelType amr_model_)
        : Base(std::move(pde_model_)), pde_model(model), amr_model(std::move(amr_model_)), state(pde_model, amr_model),
          scheme(pde_model, [&](amrex::MultiFab& mf, amrex::Real time) {
              state.FillPatch(mf, time, State::CoarseSource::Both); // forward to the state manager
          }) {
        for (const auto& ratio : amr_model.get_amr_info().ref_ratio) {
            if (ratio[0] != ratio[1] || ratio[1] != ratio[2] || ratio[2] != ratio[0]) {
                throw std::runtime_error("Refinement ratios must be the same in all directions.");
            }
        }
    }

    /** @brief Read-only access to the AMR mesh. */
    const amrex::AmrMesh& mesh() const { return state.mesh(); }

  protected:
    /** @brief Builds the level hierarchy and fills it with initial data. */
    void initialise_impl() final override { state.initialise(time, amr_model.get_average_down_at_init()); }

    /**
     * @brief Advances the whole hierarchy by one coarse time step.
     *
     * @return The size of the step taken on level 0.
     */
    amrex::Real step_impl() final override {
        amrex::Real dt = pde_model.dt_hint();
        step_level(0, dt, true);
        return dt;
    }

  private:
    /**
     * @brief Advances level @p lev, and all finer levels, by @p dt.
     *
     * @param lev Level to advance.
     * @param dt Time step of this level.
     * @param is_last_step True if this is the final substep within the parent's
     *        step. Such a level (other than level 0) is left uncommitted, so
     *        that its parent can first average it down.
     */
    void step_level(int lev, amrex::Real dt, bool is_last_step) {
        // 1. Let the scheme compute the next state of this level from its current state.
        scheme.computeNextState(state.get_current(lev), state.get_next(lev),
                                state.template make_scratch<scratch_count>(lev), state.get_current_time(lev), dt,
                                state.Geom(lev));
        state.set_next_time(lev, state.get_current_time(lev) + dt);

        if (lev < state.finestLevel()) {
            // 2. Subcycle the finer levels until they reach this level's new time.
            //    Meanwhile, this level keeps both current and next, so the finer
            //    level can interpolate its ghost cells in time.
            int substep_count = std::pow(state.refRatio(lev)[0], pde_model.get_cfl_exponent());
            amrex::Real dt_fine = dt / static_cast<amrex::Real>(substep_count);

            for (int substep = 0; substep < substep_count; ++substep) {
                step_level(lev + 1, dt_fine, substep >= (substep_count - 1));
            }

            // 3. Replace the covered cells of this level with the averaged fine solution.
            state.AverageDown(lev);
            // 4. Refill the finer level's ghost cells from the averaged data, then
            //    commit it. This must happen before this level is committed.
            state.FillPatch(state.get_next(lev + 1), state.get_next_time(lev + 1), State::CoarseSource::Next);
            state.commit_next_to_current(lev + 1);
        }

        // 5. Level 0 and non-final substeps commit themselves. Final substeps
        //    are committed by their parent in step 4.
        if (!is_last_step || lev == 0) {
            // CoarseSource is ignored on level 0.
            state.FillPatch(state.get_next(lev), state.get_next_time(lev), State::CoarseSource::Both);
            state.commit_next_to_current(lev);
            // 6. Levels lev and finer now agree in time, but coarser ones do not
            //    (level 0 has no coarser levels).
            sync_point_callback(lev);
        }
    }

    /**
     * @brief Handles a synchronisation point.
     *
     * To be called when @p coarsest_synced_lev and all finer levels have their
     * @c current states at the same time.
     *
     * @param coarsest_synced_lev Coarsest synchronised level. A regrid from here
     *        keeps this level fixed and may change only finer levels.
     */
    void sync_point_callback(int coarsest_synced_lev) {
        state.SyncAndRegridIfNecessary(coarsest_synced_lev);
        // Maybe allow derived classes to run code here at some point
    }

  private:
    PDEModelType& pde_model; ///< Alias for the PDE model owned by the base class.
    AMRModelType amr_model;  ///< AMR configuration, error estimator and interpolator.

    using State = AMRStateManager<PDEModelType, AMRModelType>; ///< Per-level state storage type.
    State state; ///< Level hierarchy and its data. Declared after both models, as it references them.

    SchemeType scheme; ///< Single-level scheme. Declared after @c state, which its FillPatch callback uses.
};

} // namespace treesap