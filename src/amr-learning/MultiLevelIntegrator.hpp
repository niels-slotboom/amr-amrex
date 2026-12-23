#pragma once

#include "AMRModelConcepts.hpp"
#include "AMRStateManager.hpp"
#include "integrators/Integrator.hpp"
#include "util/cexprmath.hpp"
#include <stdexcept>

/**
 * @brief Time integrator for a block-structured AMR hierarchy with subcycling.
 *
 * Each level takes several smaller time steps for every step of its next
 * coarser level. The number of substeps is r^p, where r is the refinement
 * ratio and p is the PDE model's CFL exponent. The state buffers are owned by
 * an AMRStateManager.
 *
 * @tparam PDEModelType PDE model type.
 * @tparam AMRModelType AMR model type.
 * @tparam scratch_count Number of scratch MultiFabs per level.
 */
template <typename PDEModelType, typename AMRModelType, int scratch_count = 0>
    requires(treesap::PDEModelConcept<PDEModelType> && AMRModelConcept<AMRModelType>)
class MultiLevelIntegrator : public treesap::Integrator<PDEModelType> {
    using Base = treesap::Integrator<PDEModelType>;
    using Base::model;
    using Base::time;

  public:
    /**
     * @brief Constructs the integrator, taking ownership of both models.
     *
     * @throws std::runtime_error if any refinement ratio differs between
     *         directions.
     */
    MultiLevelIntegrator(PDEModelType pde_model_, AMRModelType amr_model_)
        : Base(std::move(pde_model_)), pde_model(model), amr_model(std::move(amr_model_)), state(pde_model, amr_model) {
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

    virtual void computeNextState(amrex::Real time, amrex::Real dt, const amrex::MultiFab& current,
                                  amrex::MultiFab& next, amrex::Array<amrex::MultiFab, scratch_count> scratch) = 0;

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
        // 1. Compute the new state of this level from its current state.
        computeNextState(state.get_current_time(lev), dt, state.get_current(lev), state.get_next(lev),
                         state.template make_scratch<scratch_count>(lev));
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
            // 6. Levels lev and finer now agree in time, but coarser ones do not.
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
    State state; ///< Level hierarchy and its data. Declared last, as it references both models.
};