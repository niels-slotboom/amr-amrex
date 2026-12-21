#pragma once

#include "AMRModelConcepts.hpp"
#include "AMReX_FabArrayUtility.H"
#include "AMReX_MFIter.H"
#include "AMReX_MultiFabUtil.H"
#include "pde-model/PDEModelConcepts.hpp"
#include "util/ScopedTimer.hpp"
#include "util/static_for.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <AMReX_AmrCore.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MultiFab.H>
#include <AMReX_TagBox.H>

/**
 * @brief Manages the per-level state hierarchy used by a MultiLevelIntegrator.
 *
 * AMRStateManager owns the MultiFab state associated with every level of an
 * AMReX AmrCore hierarchy. It provides two state buffers per level, allowing
 * a level to retain its previously committed state while a new state is being
 * constructed.
 *
 * Each level has two state buffers:
 * - @c current: the latest committed state.
 * - @c next: the state currently being constructed by the integrator.
 *
 * The corresponding timestamps determine whether each buffer contains a
 * logically valid state. A buffer may be allocated without containing a
 * valid state.
 *
 * The intended state-update sequence for a level (denoted by \f$\ell\f$) is:
 * 1. Obtain the mutable @c next buffer of level \f$\ell\f$ using get_next().
 * 2. Write the updated state into that buffer, using its @c current state
 *    as input.
 * 3. Set the timestamp of the new state using set_next_time().
 * 4. Advance the finer-level hierarchy as required. Fine-level FillPatch()
 *    operations may use both the @c current and @c next states of level
 *    \f$\ell\f$ as temporal interpolation endpoints. AMReX performs this
 *    interpolation internally.
 * 5. Once level \f$\ell+1\f$ has reached the timestamp of level
 *    \f$\ell\f$'s @c next state, average its @c current state down onto
 *    level \f$\ell\f$'s @c next state. Any still finer levels must already
 *    have been synchronised and averaged down onto level \f$\ell+1\f$.
 * 6. FillPatch() the @c next state of level \f$\ell\f$ to update its
 *    boundary data after averaging down.
 * 7. Commit the @c next state to @c current using commit_next_to_current().
 *
 * Committing swaps the underlying state buffers. The previous @c current
 * buffer becomes the new @c next buffer, but its timestamp is invalidated.
 * Consequently, the committed @c current state is only exposed through a
 * const reference.
 *
 * During subcycling, a coarse level must retain both its @c current and
 * @c next states until finer levels have caught up. Fine-level FillPatch
 * operations may require temporal interpolation between these two coarse
 * states. Conversely, once a fine level has caught up to its next coarser level,
 * it must average down onto the coarser level.
 *
 * New levels are initialised either from the PDE model's initial data or
 * through spatial interpolation from the next coarser level. When a level
 * is remade, existing fine-level data is preserved where the old and new
 * grids overlap, while newly covered regions are interpolated from the
 * coarse level.
 *
 * Regridding is assumed to occur only at synchronisation points of the involved
 * levels, when all active levels have valid @c current states at the same time
 * and no uncommitted @c next states.
 *
 * Scratch MultiFabs provide temporary workspace. They are allocated and
 * cleared alongside the state buffers, but their contents are not preserved
 * when a level is created or remade.
 *
 * @tparam PDEModelType Type of the PDE model providing the state component
 *         count, ghost-cell requirements, initial data and physical boundary
 *         conditions.
 * @tparam AMRModelType AMR model type providing the AMR configuration and
 *         spatial interpolation operator.
 * @tparam scratch_count Number of scratch MultiFabs maintained per level.
 *         Must be non-negative.
 *
 * @pre PDEModelType satisfies treesap::PDEModelConcept.
 * @pre AMRModelType satisfies AMRModelConcept.
 * @pre PDEModelType::ncomp equals AMRModelType::ncomp.
 * @pre PDEModelType::ngrow is greater than or equal to AMRModelType::ngrow.
 *
 * @invariant The model objects referenced by this manager must outlive it.
 * @invariant A finite timestamp indicates that the corresponding state
 *            buffer is logically valid.
 * @invariant A successful commit leaves @c current valid and invalidates
 *            the timestamp of @c next.
 * @invariant The @c current state must not be modified by the integrator.
 *
 * @note This class does not provide thread-safety guarantees for concurrent
 *       operations on its state buffers.
 */
template <typename PDEModelType, typename AMRModelType, int scratch_count = 0>
    requires(treesap::PDEModelConcept<PDEModelType> && AMRModelConcept<AMRModelType>)
class AMRStateManager : public amrex::AmrCore {
    static_assert(scratch_count >= 0);
    static_assert(PDEModelType::ncomp == AMRModelType::ncomp);
    static_assert(PDEModelType::ngrow >= AMRModelType::ngrow);

    /**
     * @brief Sentinel timestamp indicating that a state buffer is invalid.
     *
     * A non-finite timestamp is used so that invalid states can be detected
     * using std::isfinite(). State buffers are invalidated by assigning this
     * value to their associated timestamp.
     */
    constexpr static amrex::Real invalid_time = -std::numeric_limits<amrex::Real>::infinity();

    /** @brief Number of state components in each MultiFab. */
    constexpr static int ncomp = PDEModelType::ncomp;

    /** @brief Number of ghost cells allocated around each state MultiFab. */
    constexpr static int ngrow = PDEModelType::ngrow;

  public:
    /**
     * @brief Constructs the state manager.
     *
     * Initialises the AmrCore base using the geometry supplied by the PDE
     * model and the AMR configuration supplied by the AMR model. Allocates
     * the per-level MultiFab containers for all levels up to maxLevel().
     * The MultiFabs themselves remain undefined until their corresponding
     * levels are created.
     *
     * @param pde_model PDE model supplying the state definition, initial data,
     *        geometry and physical boundary conditions.
     * @param amr_model AMR model supplying the AMR configuration and
     *        interpolation operator.
     *
     * @pre Both model references remain valid for the entire lifetime of
     *      this AMRStateManager.
     *
     * @note The manager stores references to both model objects; it does not
     *       take ownership of them.
     */
    AMRStateManager(const PDEModelType& pde_model, const AMRModelType& amr_model)
        : AmrCore(pde_model.get_geometry(), amr_model.get_amr_info()), pde_model(pde_model), amr_model(amr_model) {
        for (int lev = 0; lev <= maxLevel(); ++lev) {
            state_current.push_back(std::make_unique<amrex::MultiFab>());
            times_current.push_back(invalid_time);
            state_next.push_back(std::make_unique<amrex::MultiFab>());
            times_next.push_back(invalid_time);

            for (int id = 0; id < scratch_count; ++id) {
                scratch[id].push_back(std::make_unique<amrex::MultiFab>());
            }
        }
    }

    /** @brief Copy construction is disabled because the manager owns its state hierarchy. */
    AMRStateManager(const AMRStateManager&) = delete;

    /** @brief Copy assignment is disabled because the manager owns its state hierarchy. */
    AMRStateManager& operator=(const AMRStateManager&) = delete;

    /** @brief Move construction is disabled. */
    AMRStateManager(AMRStateManager&&) = delete;

    /** @brief Move assignment is disabled. */
    AMRStateManager& operator=(AMRStateManager&&) = delete;

    /** @brief Destroys the state manager and releases its owned MultiFabs. */
    virtual ~AMRStateManager() = default;

  public: // state manipulation
    /**
     * @brief Initialises the AMR hierarchy from the PDE model's initial data.
     *
     * Calls AmrCore::InitFromScratch(), which creates the initial level
     * hierarchy and dispatches the relevant AMR level-creation callbacks.
     * The resulting states are initialised at the supplied time.
     *
     * The manager is marked as initialised before the AMReX initialisation
     * begins, allowing the level-creation callbacks to use its public state
     * interface. If an exception derived from std::exception is thrown,
     * the initialised flag is reset before the exception is rethrown.
     *
     * @param time Initial simulation time assigned to the created states.
     *
     * @throws std::runtime_error if the manager has already been successfully
     *         initialised.
     * @throws std::exception if the underlying AMReX initialisation fails.
     *
     * @note This method must be called before using the public state
     *       manipulation and access methods.
     * @note Resetting the initialised flag after an exception does not
     *       explicitly roll back any partially created AMReX hierarchy.
     */
    void initialise(amrex::Real time = 0.0, bool do_average_down = false) {
        if (is_initialised)
            throw std::runtime_error("AMRStateManager::initialise(): Can only initialise once.");
        is_initialised = true;
        try {
            InitFromScratch(time);
        } catch (const std::exception& e) {
            is_initialised = false;
            throw;
        }
        if (!do_average_down)
            return;

        // this technically breaks the "dont modify current" contract but its not user-facing so it gets a pass
        for (int lev = finestLevel() - 1; lev >= 0; --lev) {
            amrex::average_down(*state_current[lev + 1], *state_current[lev], Geom(lev + 1), Geom(lev), 0, ncomp,
                                refRatio(lev));
        }

        for (int lev = 0; lev <= finestLevel(); ++lev) {
            FillPatch(*state_current[lev], time, true);
        }
    }

    /**
     * @brief Assigns the timestamp of the @c next state at a given level.
     *
     * This method does not modify the state data. It only records the time
     * associated with the buffer, which is subsequently used by
     * FillPatch() and commit_next_to_current().
     *
     * @param lev AMR level whose @c next timestamp is to be updated.
     * @param time Time associated with the @c next state.
     *
     * @pre The manager has been initialised.
     * @pre @p lev is an active level in the AMR hierarchy.
     *
     * @note The timestamp is not checked for finiteness here. A non-finite
     *       timestamp will cause commit_next_to_current() to fail.
     * @note The caller is responsible for ensuring that the data in the
     *       @c next buffer actually represents the supplied time.
     *
     * @throws std::runtime_error if the manager has not been initialised.
     * @throws std::invalid_argument if @p lev is not an active level.
     */
    void set_next_time(int lev, amrex::Real time) {
        throw_if_not_initialised();
        throw_if_lev_inactive(lev);
        times_next[lev] = time;
    }

    /**
     * @brief Commits the @c next state at a level, replacing its @c current state.
     *
     * Swaps the state buffers at the requested level and assigns the
     * @c next timestamp to @c current. The timestamp of the new @c next
     * buffer is then invalidated.
     *
     * The old @c current buffer is retained as the new @c next buffer,
     * allowing its allocation to be reused for a subsequent update.
     *
     * @param lev AMR level whose @c next state is to be committed.
     *
     * @pre The manager has been initialised.
     * @pre @p lev is an active level in the AMR hierarchy.
     * @pre The @c next state has been completely constructed.
     * @pre The @c next state has had its boundary data filled, where required.
     * @pre set_next_time() has been called with a finite timestamp for this
     *      level since the previous commit or initialisation of the level.
     *
     * @post @c current contains the state previously stored in @c next.
     * @post @c current has the timestamp previously stored in @c next.
     * @post @c next has the state previously stored in @c current, but its
     *       timestamp is invalid.
     *
     * @note Any mutable reference previously obtained from get_next() must
     *       no longer be used after this call. The underlying MultiFab has
     *       become the @c current state, which must not be modified.
     *
     * @throws std::runtime_error if the manager has not been initialised or
     *         if the @c next timestamp is invalid.
     * @throws std::invalid_argument if @p lev is not an active level.
     */
    void commit_next_to_current(int lev) {
        throw_if_not_initialised();
        throw_if_lev_inactive(lev);
        throw_if_time_invalid(times_next[lev], "Cannot commit invalid state.");
        std::swap(state_current[lev], state_next[lev]);
        times_current[lev] = times_next[lev];
        times_next[lev] = invalid_time; // make new next state invalid so it can no longer be used by FillPatch
    }

    /**
     * @brief Fills the boundary data of a MultiFab using AMReX FillPatch operations.
     *
     * Determines the AMR level associated with @p mf from its BoxArray and
     * DistributionMapping, then fills its boundary data.
     *
     * For level zero, FillPatchSingleLevel() is used to apply the physical
     * boundary conditions.
     *
     * For finer levels, FillPatchTwoLevels() is used. The fine-level data
     * already present in @p mf is used as the fine source, while the coarse
     * source is either:
     * - the coarse @c current state only, when @p use_only_current is true;
     * - both the coarse @c current and @c next states, otherwise.
     *
     * In the latter case, temporal interpolation is performed between the
     * two coarse states to obtain coarse data at the requested time.
     *
     * @param mf MultiFab whose boundary data is to be filled. Its BoxArray and
     *        DistributionMapping must correspond to an active level in this
     *        manager's hierarchy.
     * @param time Time at which the boundary data is required.
     * @param use_only_current If true, use only the coarse @c current state.
     *        Otherwise, use both coarse states for temporal interpolation.
     *
     * @pre The manager has been initialised.
     * @pre @p mf has the BoxArray and DistributionMapping of an active level.
     * @pre The valid-region data in @p mf represents the state at @p time.
     *
     * For a level greater than zero:
     * @pre If @p use_only_current is true, the coarse @c current state must
     *      have a valid timestamp consistent with @p time.
     * @pre If @p use_only_current is false, both coarse states must have
     *      valid timestamps, with the @c current timestamp no later than the
     *      @c next timestamp, and @p time must lie between them.
     *
     * @post The boundary data of @p mf has been filled using the configured
     *       physical boundary conditions and, for fine levels, coarse-level
     *       interpolation.
     *
     * @note For level zero, @p use_only_current is ignored.
     * @note This method does not update the timestamps of any state buffer.
     * @note The caller is responsible for ensuring that @p mf has a
     *       sufficient number of components and ghost cells for the
     *       configured FillPatch operation.
     *
     * @throws std::runtime_error if the manager is not initialised, or if
     *         the required coarse states have invalid timestamps.
     * @throws std::invalid_argument if @p mf does not belong to the hierarchy,
     *         or if the requested time lies outside the interpolation range.
     */
    void FillPatch(amrex::MultiFab& mf, amrex::Real time, bool use_only_current = false) {
        throw_if_not_initialised();

        int lev = find_level(mf);

        // BC setup
        amrex::GpuBndryFuncFab<BCType> gpu_bndry_func(pde_model.get_bc());
        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<BCType>> phys_bc(Geom(lev), pde_model.get_bc_recs(), gpu_bndry_func);

        if (lev == 0) {
            amrex::FillPatchSingleLevel(mf, time, {&mf}, {time}, 0, 0, PDEModelType::ncomp, Geom(lev), phys_bc, 0);
        } else {
            // perform consistency checks for times
            if (use_only_current) {
                if (!are_times_consistent(time, times_current[lev - 1]))
                    throw std::runtime_error(
                        "AMRStateManager::FillPatch: time and times_current[lev - 1] are too far out of sync.");
            } else {
                throw_if_time_outside_interpolation_range(lev, time);
            }

            auto& fine_phys_bc = phys_bc;
            amrex::PhysBCFunct<amrex::GpuBndryFuncFab<BCType>> coarse_phys_bc(Geom(lev - 1), pde_model.get_bc_recs(),
                                                                              gpu_bndry_func);
            amrex::Vector<amrex::MultiFab*> cmf{state_current[lev - 1].get()};
            amrex::Vector<amrex::Real> c_times{times_current[lev - 1]};
            if (!use_only_current) {

                cmf.push_back(state_next[lev - 1].get());
                c_times.push_back(times_next[lev - 1]);
            }
            amrex::FillPatchTwoLevels(mf, time, cmf, c_times, {&mf}, {time}, 0, 0, PDEModelType::ncomp, Geom(lev - 1),
                                      Geom(lev), coarse_phys_bc, 0, fine_phys_bc, 0, refRatio(lev - 1),
                                      &amr_model.get_interpolator(), pde_model.get_bc_recs(), 0);
        }
    }

    /**
     * @brief Interpolates the coarse @c current state onto a fine-level MultiFab.
     *
     * Uses AMReX InterpFromCoarseLevel() to spatially interpolate the
     * @c current state at level \f$\ell-1\f$ onto the grid at level
     * \f$\ell\f$.
     *
     * The interpolation time is taken directly from the coarse @c current
     * state timestamp. The destination MultiFab is not assigned a timestamp
     * by this method.
     *
     * @param mf Fine-level MultiFab to initialise through coarse-level
     *        interpolation. Its BoxArray and DistributionMapping must
     *        correspond to an active level greater than zero.
     *
     * @pre The manager has been initialised.
     * @pre @p mf belongs to an active level with a coarser level.
     * @pre The coarse @c current state is valid.
     *
     * @post @p mf contains the spatially interpolated coarse-level data.
     *
     * @note This method does not fill the fine-level boundary data after
     *       interpolation. FillPatch() should be called separately where
     *       boundary filling is required.
     * @note The timestamp of @p mf is not modified.
     *
     * @throws std::runtime_error if the manager is not initialised or the
     *         coarse @c current state is invalid.
     * @throws std::invalid_argument if @p mf does not belong to an active
     *         fine level, or if it belongs to level zero.
     */
    void InterpFromCoarseLevel(amrex::MultiFab& mf) {
        throw_if_not_initialised();

        int lev = find_level(mf);
        if (lev == 0)
            throw std::invalid_argument("AMRStateManager::InterpFromCoarseLevel: Level 0 has no coarser level.");

        throw_if_time_invalid(times_current[lev - 1], "Coarse-level state is not initialised.");

        // set up BC funtors
        amrex::GpuBndryFuncFab<BCType> gpu_bndry_func(pde_model.get_bc());
        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<BCType>> coarse_phys_bc(Geom(lev - 1), pde_model.get_bc_recs(),
                                                                          gpu_bndry_func);
        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<BCType>> fine_phys_bc(Geom(lev), pde_model.get_bc_recs(),
                                                                        gpu_bndry_func);

        // interpolate from coarse (lev - 1). The time is taken from the state being interpolated from.
        amrex::InterpFromCoarseLevel(mf, times_current[lev - 1], get_current(lev - 1), 0, 0, ncomp, Geom(lev - 1),
                                     Geom(lev), coarse_phys_bc, 0, fine_phys_bc, 0, refRatio(lev - 1),
                                     &amr_model.get_interpolator(), pde_model.get_bc_recs(), 0);
    }

    /**
     * @brief Averages the fine @c current state down onto the coarse @c next state.
     *
     * Uses AMReX average_down() to spatially average the fine-level
     * @c current state at level \f$\ell+1\f$ onto the covered cells of
     * the coarse-level @c next state at level \f$\ell\f$.
     *
     * The averaging is performed only if the fine @c current state and
     * coarse @c next state have consistent timestamps. Neither timestamp
     * is modified by this method.
     *
     * @param coarse_lev Coarse level onto which the fine-level data is
     *        averaged. Must correspond to an active level with a finer
     *        level above it.
     *
     * @pre The manager has been initialised.
     * @pre @p coarse_lev is an active level with a finer level.
     * @pre The fine @c current state is valid.
     * @pre The coarse @c next state is valid.
     * @pre The fine @c current and coarse @c next state timestamps are
     *      consistent.
     *
     * @post The coarse @c next state contains the averaged fine-level data
     *       in cells covered by the fine grid. Uncovered cells are unchanged.
     *
     * @note This method does not fill the coarse-level boundary data after
     *       averaging. FillPatch() should be called separately where
     *       boundary filling is required.
     * @note The coarse @c next state timestamp is not modified.
     *
     * @throws std::runtime_error if the manager is not initialised, either
     *         state is invalid, or their timestamps are inconsistent.
     * @throws std::invalid_argument if @p coarse_lev is not an active level
     *         with a finer level above it.
     */
    void AverageDown(int coarse_lev) {
        throw_if_not_initialised();
        throw_if_lev_inactive(coarse_lev);
        if (coarse_lev == finestLevel())
            throw std::invalid_argument("Cannot average down onto finest level.");
        throw_if_time_invalid(times_current[coarse_lev + 1], "Cannot average down from invalid fine level.");
        throw_if_time_invalid(times_next[coarse_lev], "Cannot average down onto invalid coarse level.");
        if (!are_times_consistent(times_current[coarse_lev + 1], times_next[coarse_lev]))
            throw std::runtime_error("AMRStateManager::AverageDown: times_current[coarse_lev + 1] and "
                                     "times_next[coarse_lev] are too far out of sync.");

        amrex::average_down(*state_current[coarse_lev + 1], *state_next[coarse_lev], Geom(coarse_lev + 1),
                            Geom(coarse_lev), 0, ncomp, refRatio(coarse_lev));
    }

  public: // getters
    /**
     * @brief Returns a mutable reference to the @c next state at a level.
     *
     * The returned MultiFab is the buffer into which the integrator should
     * write a new state.
     *
     * @param lev AMR level whose @c next state is requested.
     * @return Mutable reference to the @c next MultiFab.
     *
     * @pre The manager has been initialised.
     * @pre @p lev is an active level in the AMR hierarchy.
     *
     * @note The returned reference does not carry any information about the
     *       validity of the state. The caller must ensure that the buffer is
     *       appropriately initialised before reading from it.
     * @note The caller must not modify the buffer after it has been
     *       committed using commit_next_to_current(). The underlying buffer
     *       then represents the immutable @c current state.
     *
     * @throws std::runtime_error if the manager has not been initialised.
     * @throws std::invalid_argument if @p lev is not an active level.
     */
    amrex::MultiFab& get_next(int lev) {
        throw_if_not_initialised();
        throw_if_lev_inactive(lev);
        return *state_next[lev];
    }

    /**
     * @brief Returns a const reference to the @c next state at a level.
     *
     * @param lev AMR level whose @c next state is requested.
     * @return Const reference to the @c next MultiFab.
     *
     * @pre The manager has been initialised.
     * @pre @p lev is an active level in the AMR hierarchy.
     *
     * @note The returned reference does not imply that the state is valid.
     *       Check the state-update sequence and timestamp management when
     *       using this buffer.
     *
     * @throws std::runtime_error if the manager has not been initialised.
     * @throws std::invalid_argument if @p lev is not an active level.
     */
    const amrex::MultiFab& get_next(int lev) const {
        throw_if_not_initialised();
        throw_if_lev_inactive(lev);
        return *state_next[lev];
    }

    amrex::Real get_next_time(int lev) const { return times_next[lev]; }

    /**
     * @brief Returns a const reference to the committed @c current state.
     *
     * The @c current state is exposed as const to prevent the integrator
     * from modifying a committed state directly.
     *
     * @param lev AMR level whose @c current state is requested.
     * @return Const reference to the @c current MultiFab.
     *
     * @pre The manager has been initialised.
     * @pre @p lev is an active level in the AMR hierarchy.
     * @pre The @c current state at @p lev has been successfully initialised
     *      or committed.
     *
     * @note This method does not explicitly check the validity of the
     *       corresponding timestamp. A level may be active while its state
     *       is not yet logically valid during level creation or remaking.
     *
     * @throws std::runtime_error if the manager has not been initialised.
     * @throws std::invalid_argument if @p lev is not an active level.
     */
    const amrex::MultiFab& get_current(int lev) const {
        throw_if_not_initialised();
        throw_if_lev_inactive(lev);
        return *state_current[lev];
    }

    amrex::Real get_current_time(int lev) const { return times_current[lev]; }

    /**
     * @brief Returns a mutable reference to a scratch MultiFab.
     *
     * Scratch MultiFabs provide temporary workspace for operations performed
     * by the integrator. Their contents are not managed as time-dependent
     * states and they have no associated timestamps.
     *
     * @param id Index of the scratch buffer, in the range
     *        \f$ [0,\texttt{scratch\_count}) \f$.
     * @param lev AMR level whose scratch buffer is requested.
     * @return Mutable reference to the selected scratch MultiFab.
     *
     * @pre The manager has been initialised.
     * @pre @p id is a valid scratch-buffer index.
     * @pre @p lev is an active level in the AMR hierarchy.
     *
     * @note Scratch contents are not preserved when a level is created or
     *       remade. The caller must initialise scratch data before reading it.
     *
     * @throws std::runtime_error if the manager has not been initialised.
     * @throws std::invalid_argument if @p id or @p lev is invalid.
     */
    amrex::MultiFab& get_scratch(int id, int lev) {
        throw_if_not_initialised();
        throw_if_scratch_id_invalid(id);
        throw_if_lev_inactive(lev);
        return *(scratch[id][lev]);
    }

  protected: // AmrCore virtual interface
    /**
     * @brief Estimates refinement error and tags cells for refinement.
     *
     * Applies the error estimator provided by the AMR model to the committed
     * state at level @p lev.
     *
     * All tags are initially set to amrex::TagBox::CLEAR. The error estimator
     * is then evaluated at each cell in the valid region of the level. A cell
     * is tagged for refinement if at least one state component satisfies the
     * refinement criterion:
     *
     * \f[
     *     \exists c \in [0,n_{\mathrm{comp}}):
     *     \quad \mathcal{E}_c(i,j,k,t) = \mathrm{true}.
     * \f]
     *
     * The estimator receives the cell index, simulation time, read-only
     * access to the committed state and the level's geometry data. Its
     * component-specific evaluations are dispatched at compile time.
     *
     * @param lev Level at which refinement error is to be estimated.
     * @param tags TagBoxArray to which refinement tags are written.
     * @param time Simulation time at which the refinement criterion is
     *        evaluated.
     * @param ngrow Number of tag ghost cells requested by AMReX. Currently
     *        unused; the refinement criterion is evaluated only over the
     *        valid tile regions.
     *
     * @pre The committed state at @p lev is valid and represents the
     *      supplied simulation time.
     *
     * @post Cells satisfying the refinement criterion are tagged with
     *       amrex::TagBox::SET.
     * @post All other cells in the valid tile regions remain tagged with
     *       amrex::TagBox::CLEAR.
     *
     * @note The estimator is evaluated independently for each state
     *       component. A cell is tagged if any component requests refinement.
     * @note This implementation does not grow refinement tags into
     *       neighbouring cells. Tag buffering is left to the AMReX refinement
     *       machinery.
     */
    void ErrorEst(int lev, amrex::TagBoxArray& tags, amrex::Real time, int /*ngrow*/) override {
        tags.setVal(amrex::TagBox::CLEAR);
        auto error_estimator = amr_model.get_error_estimator();
        auto geom = Geom(lev).data();
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
            const amrex::Box& box = mfi.tilebox();
            const auto& tags_arr = tags.array(mfi);
            const auto& arr = state_current[lev]->const_array(mfi);

            amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                amrex::IntVect idx{i, j, k};
                bool refine = false;

                treesap::static_for<ncomp>([&] AMREX_GPU_DEVICE<int comp>() {
                    refine = refine || error_estimator.template operator()<comp>(idx, time, arr, geom);
                });

                if (refine) {
                    tags_arr(idx) = amrex::TagBox::SET;
                }
            });
        }
    }

    /**
     * @brief Creates and initialises a new level from the PDE model's initial data.
     *
     * Defines the @c current, @c next and scratch MultiFabs for the supplied
     * level and grid layout. The @c next state is populated using the initial
     * data function provided by the PDE model.
     *
     * The initial data is evaluated at the cell centres of the valid region.
     * The resulting state is then boundary-filled and committed to @c current.
     *
     * @param lev Level being created.
     * @param time Simulation time assigned to the new level.
     * @param ba BoxArray defining the valid grid layout.
     * @param dm DistributionMapping defining the parallel distribution of
     *        the grids.
     *
     * @pre The manager has been marked as initialised.
     * @pre @p lev is within the maximum level supported by the hierarchy.
     * @pre For @p lev greater than zero, the coarser @c current state must be
     *      valid at a time consistent with @p time.
     *
     * @post All state and scratch MultiFabs at @p lev have been defined using
     *       @p ba and @p dm.
     * @post The @c next state has been populated at @p time.
     */
    void MakeNewLevelFromScratch(int lev, amrex::Real time, const amrex::BoxArray& ba,
                                 const amrex::DistributionMapping& dm) override {
        define_all(lev, time, ba, dm);
        // populate next with initial data
        amrex::MultiFab& state_next_lev = get_next(lev);
        InitType init = pde_model.get_init();

        amrex::Geometry geom = Geom(lev);
        amrex::GpuArray<amrex::Real, 3> lo = geom.ProbLoArray();
        amrex::GpuArray<amrex::Real, 3> dx = geom.CellSizeArray();
        auto domain = geom.Domain();

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(state_next_lev); mfi.isValid(); ++mfi) {
            amrex::Box box = mfi.tilebox();
            const amrex::Array4<amrex::Real>& arr = state_next_lev.array(mfi);
            amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                amrex::Real x = lo[0] + (i - domain.smallEnd(0) + 0.5) * dx[0];
                amrex::Real y = lo[1] + (j - domain.smallEnd(1) + 0.5) * dx[1];
                amrex::Real z = lo[2] + (k - domain.smallEnd(2) + 0.5) * dx[2];

                treesap::static_for<ncomp>(
                    [=] AMREX_GPU_DEVICE<int comp>() { arr(i, j, k, comp) = init.template operator()<comp>(x, y, z); });
            });
        }

        // FillPatch and commit
        FillPatch(state_next_lev, time, true);
        commit_next_to_current(lev);
    }

    /**
     * @brief Creates a new fine level by interpolating from its coarser level.
     *
     * Defines the @c current, @c next and scratch MultiFabs for the supplied
     * level, interpolates the coarse @c current state onto the new fine grid,
     * fills the fine-level boundary data and commits the result.
     *
     * @param lev Fine level being created.
     * @param time Simulation time assigned to the new level.
     * @param ba BoxArray defining the fine-level grid layout.
     * @param dm DistributionMapping defining the parallel distribution of
     *        the fine-level grids.
     *
     * @pre The manager has been marked as initialised.
     * @pre @p lev is greater than zero and within the maximum supported level.
     * @pre The coarse @c current state at @p lev - 1 is valid.
     * @pre @p time is consistent with the timestamp of the coarse
     *      @c current state.
     *
     * @post The new fine-level @c current state has been populated by spatial
     *       interpolation from the coarse @c current state and committed at
     *       @p time.
     * @post The fine-level @c next timestamp is invalid.
     *
     * @note This callback assumes that the coarser level is at the same
     *       simulation time as the level being created.
     */
    void MakeNewLevelFromCoarse(int lev, amrex::Real time, const amrex::BoxArray& ba,
                                const amrex::DistributionMapping& dm) override {

        // check to match time and times_current[lev - 1]
        if (!are_times_consistent(time, times_current[lev - 1]))
            throw std::runtime_error(
                "AMRStateManager::MakeNewLevelFromCoarse: time and times_current[lev - 1] are too far out of sync.");

        define_all(lev, time, ba, dm);
        InterpFromCoarseLevel(get_next(lev));
        // fill boundaries and commit
        FillPatch(get_next(lev), time, true);
        commit_next_to_current(lev);
    }

    /**
     * @brief Rebuilds a level using a new grid layout while preserving existing data.
     *
     * Replaces the MultiFabs at the supplied level with newly defined ones
     * corresponding to @p ba and @p dm.
     *
     * The old fine-level @c current state is temporarily retained. For levels
     * greater than zero, the new @c next state is first populated by
     * interpolation from the coarse @c current state. The old fine-level
     * data is then copied onto the new grid wherever the old and new layouts
     * overlap. This preserves existing fine-level data while initialising
     * newly covered regions from the coarse level.
     *
     * Boundary data is filled and the resulting @c next state is committed
     * to @c current.
     *
     * @param lev Level being remade.
     * @param time Synchronisation time at which the level is being remade.
     * @param ba New BoxArray defining the level's grid layout.
     * @param dm New DistributionMapping defining the parallel distribution
     *        of the grids.
     *
     * @pre The manager has been initialised.
     * @pre @p lev is an active level in the hierarchy.
     * @pre The @c next timestamp at @p lev is invalid; there must be no
     *      uncommitted @c next state.
     * @pre The @c current state at @p lev is valid.
     * @pre @p time is consistent with the @c current timestamp at @p lev.
     * @pre If @p lev is greater than zero, @p time is also consistent with
     *      the coarse @c current timestamp.
     *
     * @post The state at @p lev has been redefined using @p ba and @p dm.
     * @post Existing fine-level data is retained wherever the old and new
     *       grids overlap.
     * @post Newly covered fine-level regions are initialised by interpolation
     *       from the coarse @c current state, if one exists.
     * @post The resulting @c current state is valid at @p time and the
     *       @c next timestamp is invalid.
     *
     * @note Scratch MultiFabs are redefined and their previous contents are
     *       discarded.
     * @note This implementation assumes that regridding takes place at a
     *       synchronisation point, with the relevant coarse and fine
     *       @c current states at the same time.
     *
     * @throws std::runtime_error if the @c next or @c current state is
     *         invalid, or if the supplied time is inconsistent with the
     *         relevant state timestamps.
     */
    void RemakeLevel(int lev, amrex::Real time, const amrex::BoxArray& ba,
                     const amrex::DistributionMapping& dm) override {
        if (times_next[lev] != invalid_time)
            throw std::runtime_error("next at level " + std::to_string(lev) +
                                     " was not committed to current prior to RemakeLevel.");
        throw_if_time_invalid(times_current[lev], "current at level " + std::to_string(lev) + " is invalid.");

        // check to match time and times_current[lev] and times_current[lev - 1]
        if (!are_times_consistent(time, times_current[lev])) {
            throw std::runtime_error("AMRStateManager::RemakeLevel: time and "
                                     "times_current[lev] are too far out of sync.");
        }
        if (lev != 0 && !are_times_consistent(time, times_current[lev - 1])) {
            throw std::runtime_error("AMRStateManager::RemakeLevel: time and "
                                     "times_current[lev - 1] are too far out of sync.");
        }
        // save old fine level
        amrex::MultiFab temp;
        std::swap(*state_current[lev], temp);

        // reset all multifabs at level
        define_all(lev, time, ba, dm);

        // fill with interpolated coarse data if it exists
        if (lev != 0)
            InterpFromCoarseLevel(get_next(lev));

        // copy existing fine data into the new grid
        amrex::ParallelCopy(get_next(lev), temp, 0, 0, ncomp);

        // fill boundaries and commit
        FillPatch(get_next(lev), time, true);
        commit_next_to_current(lev);
    }

    /**
     * @brief Clears all state and scratch MultiFabs at a level.
     *
     * Releases the allocations associated with the @c current, @c next and
     * scratch MultiFabs at the requested level. Both state timestamps are
     * reset to invalid_time.
     *
     * @param lev Level whose data is to be cleared.
     *
     * @post The @c current and @c next MultiFabs at @p lev are cleared.
     * @post Both state timestamps at @p lev are invalid.
     * @post All scratch MultiFabs at @p lev are cleared.
     *
     * @note This method is an AmrCore callback and does not perform an
     *       explicit initialisation or level-range check.
     */
    void ClearLevel(int lev) override { clear_all(lev); }

  private: // AmrCore virtual interface helpers
    /**
     * @brief Defines all MultiFabs associated with a level.
     *
     * Defines the @c current and @c next state MultiFabs, together with all
     * scratch MultiFabs, using the supplied grid layout and distribution.
     *
     * The @c current timestamp is invalidated, while the @c next timestamp
     * is set to @p time. The newly defined state buffers are not populated
     * by this method.
     *
     * @param lev Level whose MultiFabs are to be defined.
     * @param time Timestamp assigned to the newly defined @c next state.
     * @param ba BoxArray defining the grid layout.
     * @param dm DistributionMapping defining the parallel distribution.
     *
     * @post All MultiFabs at @p lev are defined using @p ba and @p dm.
     * @post The @c current timestamp is invalid.
     * @post The @c next timestamp equals @p time.
     *
     * @note This is an internal helper. The caller is responsible for
     *       populating the newly defined state buffers as appropriate.
     */
    void define_all(int lev, amrex::Real time, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm) {
        // register ba and dm so find_level can succeed in init/regrids
        SetBoxArray(lev, ba);
        SetDistributionMap(lev, dm);
        if (lev > finest_level)
            SetFinestLevel(lev);

        // define all multifabs
        state_current[lev]->define(ba, dm, ncomp, ngrow);
        times_current[lev] = invalid_time;
        state_next[lev]->define(ba, dm, ncomp, ngrow);
        times_next[lev] = time;
        for (int id = 0; id < scratch_count; ++id) {
            scratch[id][lev]->define(ba, dm, ncomp, ngrow);
        }
    }

    /**
     * @brief Clears all state and scratch MultiFabs at a level.
     *
     * Clears the MultiFabs associated with the @c current, @c next and
     * scratch state at the requested level, and invalidates both state
     * timestamps.
     *
     * @param lev Level whose MultiFabs are to be cleared.
     *
     * @post Both state MultiFabs at @p lev are cleared.
     * @post Both state timestamps at @p lev are invalid.
     * @post All scratch MultiFabs at @p lev are cleared.
     */
    void clear_all(int lev) {
        throw_if_lev_inactive(lev);
        state_current[lev] = std::make_unique<amrex::MultiFab>();
        times_current[lev] = invalid_time;
        state_next[lev] = std::make_unique<amrex::MultiFab>();
        times_next[lev] = invalid_time;
        for (int id = 0; id < scratch_count; ++id) {
            scratch[id][lev] = std::make_unique<amrex::MultiFab>();
        }
    }

  private: // general helpers
    /**
     * @brief Checks whether the manager has been initialised.
     *
     * @throws std::runtime_error if initialise() has not completed
     *         successfully.
     */
    void throw_if_not_initialised() const {
        if (!is_initialised) {
            throw std::runtime_error(
                "AMRStateManager: Cannot use AMRStateManagerInstance before calling .initialise()");
        }
    }

    /**
     * @brief Checks whether an AMR level is active.
     *
     * @param lev Level index to validate.
     *
     * @throws std::invalid_argument if @p lev is outside the active range
     *         \f$ [0,\texttt{finestLevel()}] \f$.
     */
    void throw_if_lev_inactive(int lev) const {
        if (lev < 0 || lev > finestLevel())
            throw std::invalid_argument("AMRStateManager: Requested level " + std::to_string(lev) +
                                        " does not exist; should be in [0," + std::to_string(finestLevel()) + "].");
    }

    /**
     * @brief Checks whether a scratch-buffer index is valid.
     *
     * @param id Scratch-buffer index to validate.
     *
     * @throws std::invalid_argument if @p id is outside the range
     *         \f$ [0,\texttt{scratch\_count}) \f$.
     *
     * @note If scratch_count is zero, no valid scratch-buffer index exists.
     */
    void throw_if_scratch_id_invalid(int id) const {
        if (id < 0 || id >= scratch_count)
            throw std::invalid_argument("AMRStateManager: Requested scratch id " + std::to_string(id) +
                                        " does not fall within range [0," + std::to_string(scratch_count) + ").");
    }

    /**
     * @brief Checks whether a requested time lies within the coarser-state
     *        interpolation interval.
     *
     * The interpolation interval is defined by the coarse-level timestamps:
     * \f[
     *     t_{\mathrm{current}} \leq t \leq t_{\mathrm{next}}.
     * \f]
     *
     * Both coarse states and the requested time must have finite timestamps.
     * The coarse @c current timestamp must not exceed the coarse @c next
     * timestamp.
     *
     * @param lev Fine level whose coarse level is used for interpolation.
     * @param time Requested interpolation time.
     *
     * @pre @p lev is greater than zero.
     *
     * @throws std::runtime_error if either coarse timestamp is invalid, if
     *         @p time is invalid, or if the coarse timestamps are reversed.
     * @throws std::invalid_argument if @p time lies outside the interpolation
     *         interval.
     */
    void throw_if_time_outside_interpolation_range(int lev, amrex::Real time) const {
        const auto t0 = times_current[lev - 1];
        const auto t1 = times_next[lev - 1];

        throw_if_time_invalid(t0, "AMRStateManager: Coarse-level current state is not initialised.");
        throw_if_time_invalid(t1, "AMRStateManager: Coarse-level next state is not initialised.");
        throw_if_time_invalid(time, "AMRStateManager: Invalid interpolation time was requested.");

        if (t0 > t1)
            throw std::runtime_error("AMRStateManager: times_current[" + std::to_string(lev - 1) + "] > times_next[" +
                                     std::to_string(lev - 1) + "].");

        if (time < t0 || time > t1)
            throw std::invalid_argument("AMRStateManager: Requested time " + std::to_string(time) +
                                        " does not lie within [" + std::to_string(t0) + ", " + std::to_string(t1) +
                                        "].");
    }

    /**
     * @brief Checks whether a timestamp is finite.
     *
     * @param time Timestamp to validate.
     * @param error_string Contextual error message appended to the exception
     *        if the timestamp is invalid.
     *
     * @throws std::runtime_error if @p time is not finite.
     */
    void throw_if_time_invalid(amrex::Real time, const std::string& error_string) const {
        if (!std::isfinite(time))
            throw std::runtime_error("AMRStateManager: Invalid time encountered; " + error_string);
    }

    /**
     * @brief Compares two timestamps using absolute and relative tolerances.
     *
     * The timestamps are considered consistent when
     * \f[
     *     |t_0-t_1|
     *     \leq \epsilon_{\mathrm{abs}}
     *     + \epsilon_{\mathrm{rel}}\max(|t_0|,|t_1|),
     * \f]
     * where the tolerances are defined internally.
     *
     * @param t0 First timestamp.
     * @param t1 Second timestamp.
     * @return True if both timestamps are finite and satisfy the tolerance
     *         condition; false otherwise.
     */
    bool are_times_consistent(amrex::Real t0, amrex::Real t1) const {
        constexpr amrex::Real abs_tol = 1e-12;
        constexpr amrex::Real rel_tol = 1e-10;

        if (!std::isfinite(t0) || !std::isfinite(t1))
            return false;

        return std::abs(t0 - t1) <= abs_tol + rel_tol * std::max(std::abs(t0), std::abs(t1));
    }

    /**
     * @brief Determines which AMR level owns a MultiFab layout.
     *
     * Searches the active hierarchy for a level whose BoxArray and
     * DistributionMapping match those of @p mf. The distribution comparison
     * uses amrex::DistributionMapping::SameRefs().
     *
     * @param mf MultiFab whose level is to be identified.
     * @return Level whose grid layout matches @p mf.
     *
     * @note This method identifies a level by grid layout, not by object
     *       identity. A different MultiFab with the same BoxArray and
     *       DistributionMapping can therefore be associated with that level.
     * @note Component count, ghost-cell count and geometry are not explicitly
     *       checked here.
     *
     * @throws std::invalid_argument if no active level has a matching layout.
     */
    int find_level(const amrex::MultiFab& mf) const {
        treesap::ScopedTimer timer("AMRStateManager::find_level()");
        for (int lev = 0; lev <= finestLevel(); ++lev) {
            if (mf.boxArray() == boxArray(lev) &&
                amrex::DistributionMapping::SameRefs(mf.DistributionMap(), DistributionMap(lev))) {
                return lev;
            }
        }

        throw std::invalid_argument("AMRStateManager: MultiFab does not belong to this AMR hierarchy.");
    }

  private:
    /**
     * @brief Whether the initialisation procedure has completed successfully.
     *
     * Set to true before calling AmrCore::InitFromScratch() so that the
     * level-creation callbacks can use the manager's public interface.
     * Reset to false if initialisation throws an exception.
     */
    bool is_initialised = false;

    /**
     * @brief Reference to the PDE model used by this manager.
     *
     * Provides the PDE state definition, geometry, initial data and physical
     * boundary conditions.
     *
     * @note The referenced object must outlive this manager.
     */
    const PDEModelType& pde_model;

    /**
     * @brief Reference to the AMR model used by this manager.
     *
     * Provides the AMR configuration and spatial interpolation operator.
     *
     * @note The referenced object must outlive this manager.
     */
    const AMRModelType& amr_model;

    /** @brief Type of the physical boundary-condition functor supplied by the PDE model. */
    using BCType = typename PDEModelType::BCType;

    /** @brief Type of the initial data function supplied by the PDE model. */
    using InitType = typename PDEModelType::InitType;

    /** @brief Type of the error estimator supplied by the AMR model. */
    using ErrorEstimatorType = typename AMRModelType::ErrorEstimatorType;

    /**
     * @brief Container type for per-level MultiFab pointers.
     *
     * Each entry owns one MultiFab. The vectors are indexed by AMR level.
     */
    using LevelVector = amrex::Vector<std::unique_ptr<amrex::MultiFab>>;

    /**
     * @brief Container type for per-level state timestamps.
     *
     * Each entry stores the timestamp associated with the corresponding
     * state buffer.
     */
    using TimesVector = amrex::Vector<amrex::Real>;

    /**
     * @brief Committed state buffers, indexed by AMR level.
     *
     * A finite entry in times_current indicates that the corresponding
     * MultiFab contains a valid committed state.
     */
    LevelVector state_current;

    /**
     * @brief Timestamps associated with the committed state buffers.
     *
     * An invalid timestamp indicates that the corresponding @c current
     * buffer has not yet been populated with a valid state.
     */
    TimesVector times_current;

    /**
     * @brief State buffers currently being constructed, indexed by AMR level.
     *
     * The @c next buffer is mutable and is intended to be written by the
     * integrator. Once committed, its underlying MultiFab becomes the
     * @c current buffer.
     */
    LevelVector state_next;

    /**
     * @brief Timestamps associated with the @c next state buffers.
     *
     * A finite timestamp indicates that the corresponding @c next buffer
     * has been assigned a simulation time. The timestamp is invalidated
     * after a successful commit.
     */
    TimesVector times_next;

    /**
     * @brief Scratch MultiFabs, indexed first by scratch ID and then by level.
     *
     * These MultiFabs provide temporary workspace for the integrator. They
     * are allocated alongside the state buffers but are not associated with
     * simulation times and their contents are not preserved across level
     * creation or remaking.
     *
     * The outer array has a compile-time size of scratch_count.
     */
    amrex::Array<LevelVector, scratch_count> scratch;
};