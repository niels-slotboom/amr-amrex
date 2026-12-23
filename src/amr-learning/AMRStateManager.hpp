#pragma once

#include "AMRModelConcepts.hpp"
#include "pde-model/PDEModelConcepts.hpp"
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
#include <AMReX_FabArrayUtility.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_TagBox.H>

/**
 * @brief Manages the per-level state hierarchy used by a MultiLevelIntegrator.
 *
 * AMRStateManager owns the MultiFab state associated with every level of an
 * AMReX AmrCore hierarchy. It provides two state buffers per level, allowing
 * a level to retain its previously committed state while a new state is being
 * constructed.
 *
 * @par State buffers
 * Each level \f$\ell\f$ has two state buffers:
 * - @c current: the latest committed state. Exposed read-only; it is never
 *   modified by the integrator.
 * - @c next: the state currently being constructed. Exposed mutable through
 *   get_next(). It becomes @c current when committed.
 *
 * The corresponding timestamps determine whether each buffer contains a
 * logically valid state. A buffer may be allocated without containing a
 * valid state.
 *
 * @par Terminology used in the data-flow documentation
 * - "Source" / "reads": data that an operation consumes and leaves untouched.
 * - "Destination" / "modifies": data that an operation overwrites.
 * - \f$\ell-1\f$ is the next coarser level and \f$\ell+1\f$ the next finer one.
 * - @c current[l] and @c next[l] denote the state buffers of level \f$l\f$.
 *
 * @par Data-flow summary
 *
 * | Operation                                  | Source (read)                                      | Destination (modified)                    |
 * |--------------------------------------------|----------------------------------------------------|-------------------------------------------|
 * | Integrator update of level \f$\ell\f$      | @c current[l] (and scratch as needed)              | @c next[l]                                |
 * | FillPatch(mf, t, CoarseSource::Current)    | Valid cells of @p mf; @c current[l-1]              | Ghost cells of @p mf                      |
 * | FillPatch(mf, t, CoarseSource::Next)       | Valid cells of @p mf; @c next[l-1]                 | Ghost cells of @p mf                      |
 * | FillPatch(mf, t, CoarseSource::Both)       | Valid cells of @p mf; @c current[l-1] and          | Ghost cells of @p mf                      |
 * |                                            | @c next[l-1] (time-interpolated)                   |                                           |
 * | FillPatch on level 0                       | Valid cells of @p mf; physical boundary conditions | Ghost cells of @p mf                      |
 * | AverageDown(l)                             | @c next[l+1] (valid cells)                         | @c next[l] (cells covered by l+1)         |
 * | InterpFromCoarseLevel(mf)                  | @c current[l-1]                                    | All of @p mf (valid and ghost cells)      |
 * | commit_next_to_current(l)                  | @c next[l]                                         | @c current[l], @c next[l] (swapped)       |
 * |                                            |                                                    | Step counter of l (incremented)           |
 * | ErrorEst(l)                                | @c current[l] if valid, otherwise @c next[l]       | Tag array only                            |
 * | MakeNewLevelFromScratch(l)                 | PDE initial data; @c next[l-1] (ghost fill)        | @c next[l] (left uncommitted)             |
 * | MakeNewLevelFromCoarse(l)                  | @c current[l-1]                                    | @c next[l], then committed                |
 * | RemakeLevel(l)                             | Old @c current[l]; @c current[l-1]                 | @c next[l], then committed                |
 * | SyncAndRegridIfNecessary(l)                | @c current[l] and finer                            | Times, finer grids, step counters         |
 *
 * @par Intended update sequence for a level
 * 1. Obtain the mutable @c next buffer of level \f$\ell\f$ using get_next().
 * 2. Write the updated state into @c next[l], reading @c current[l]. The
 *    integrator must not write to @c current.
 * 3. Set the timestamp of the new state using set_next_time().
 * 4. Advance the finer-level hierarchy as required. Each fine-level
 *    FillPatch() uses CoarseSource::Both: it reads @c current[l] and
 *    @c next[l] as temporal interpolation endpoints and modifies only the
 *    ghost cells of the fine-level buffer. AMReX performs the interpolation.
 * 5. Once the fine level has reached the timestamp of @c next[l], call
 *    AverageDown(l). This reads the fine-level @c next[l+1] and overwrites
 *    the covered cells of @c next[l]. The fine level must therefore still
 *    hold its synchronised state in @c next (it is not yet committed). Any
 *    still finer levels must already have been synchronised, averaged down
 *    onto level \f$\ell+1\f$, and have had their ghost cells refreshed.
 * 6. FillPatch(@c next[l+1], t, CoarseSource::Next) to refresh the fine-level
 *    ghost cells from the averaged @c next[l]. Level \f$\ell\f$'s own ghost
 *    cells are refreshed in the same way once level \f$\ell-1\f$ has been
 *    averaged down (for level 0, FillPatch applies the physical boundary
 *    conditions).
 * 7. Commit with commit_next_to_current(). A level may only be committed
 *    after the FillPatch of its finer neighbour (step 6), because committing
 *    invalidates its @c next buffer, which that FillPatch reads.
 *
 * Committing swaps the underlying state buffers. The previous @c current
 * buffer becomes the new @c next buffer, but its timestamp is invalidated and
 * its contents are stale. Consequently, the committed @c current state is only
 * exposed through a const reference.
 *
 * @par Subcycling
 * During subcycling, a coarse level must retain both its @c current and
 * @c next states until finer levels have caught up. Fine-level FillPatch
 * operations may require temporal interpolation between these two coarse
 * states. Conversely, once a fine level has caught up to its next coarser
 * level, it must average down onto the coarser level (step 5) before either
 * is committed.
 *
 * @par Level creation, initialisation and regridding
 * - Initialisation (initialise()): every level is populated directly from the
 *   PDE model's initial data into its @c next buffer. All levels are committed
 *   afterwards by initialise(), after an optional fine-to-coarse average-down.
 * - Regridding: new levels are populated by spatial interpolation from
 *   @c current of the next coarser level. When a level is remade, existing
 *   fine-level data is preserved where the old and new grids overlap, while
 *   newly covered regions are interpolated from the coarse level. Both
 *   operations commit their result immediately.
 * - Regridding from a base level assumes that it and all finer levels are at a
 *   synchronisation point, with valid @c current states at the same time and no
 *   uncommitted @c next states. Coarser levels may still hold @c next states.
 *
 * @par Scratch buffers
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
class AMRStateManager : private amrex::AmrCore {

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

  public: // re-expose useful public interface (read-only)
    using amrex::AmrCore::boxArray;
    using amrex::AmrCore::DistributionMap;
    using amrex::AmrCore::finestLevel;
    using amrex::AmrCore::maxLevel;
    using amrex::AmrCore::refRatio;

    /** @brief Read-only access to the geometry of level @p lev. */
    const amrex::Geometry& Geom(int lev) const noexcept { return amrex::AmrCore::Geom(lev); }

    /** @brief Read-only access to the geometry of all levels. */
    const amrex::Vector<amrex::Geometry>& Geom() const noexcept { return amrex::AmrCore::Geom(); }

    /**
     * @brief Provides a reference to the mesh for Boxer::show().
     * @return Reference to @c this as a @c amrex::AmrMesh.
     */
    const amrex::AmrMesh& mesh() const { return *this; }

  public:
    /**
     * @brief Selects which coarse-level state(s) FillPatch() reads from.
     * 
     * | Value       | Coarse source(s) read                                  | Required timing                                                   |
     * |-------------|--------------------------------------------------------|-------------------------------------------------------------------|
     * | @c Current  | @c current[l-1] only                                   | Fill time equals @c times_current[l-1]                            |
     * | @c Next     | @c next[l-1] only                                      | Fill time equals @c times_next[l-1]                               |
     * | @c Both     | @c current[l-1] and @c next[l-1], time-interpolated    | @c times_current[l-1] <= fill time <= @c times_next[l-1]          |
     *
     * Typical use: @c Both for fine-level substeps during subcycling,
     * @c Next at synchronisation points and during initialisation, and
     * @c Current when regridding (when no @c next states exist).
     *
     * The value is ignored on level 0, which has no coarser level.
     */
    enum class CoarseSource { Current, Next, Both };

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
            steps_since_regrid.push_back(0);
            state_current.push_back(std::make_unique<amrex::MultiFab>());
            times_current.push_back(invalid_time);
            state_next.push_back(std::make_unique<amrex::MultiFab>());
            times_next.push_back(invalid_time);
            scratch.push_back(amrex::Array<amrex::MultiFab, scratch_count>{});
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
     * hierarchy and calls MakeNewLevelFromScratch() for every level, coarsest
     * first. Each level's initial data is evaluated directly from the PDE
     * model into its @c next buffer (no interpolation between levels), and its
     * ghost cells are filled. No level is committed during that phase.
     *
     * Afterwards this method performs the following, finest to coarsest, for
     * \f$\ell\f$ from <tt>finestLevel()-1</tt> down to 0:
     * 1. If @p do_average_down is true: AverageDown(\f$\ell\f$), i.e. reads
     *    @c next[l+1] and overwrites the covered cells of @c next[l].
     * 2. FillPatch(@c next[l+1], @p time, CoarseSource::Next), i.e. reads
     *    @c next[l] and modifies the ghost cells of @c next[l+1].
     * 3. commit_next_to_current(\f$\ell+1\f$).
     *
     * Finally level 0 has its ghost cells filled (physical boundary
     * conditions) and is committed.
     *
     * The manager is marked as initialised before the AMReX initialisation
     * begins, allowing the level-creation callbacks to use its public state
     * interface. If an exception derived from std::exception is thrown at any
     * point, the initialised flag is reset before the exception is rethrown.
     *
     * @par Data flow
     * Reads: PDE initial data, then @c next of all levels.
     * Modifies: @c next of all levels (valid cells of coarse levels if
     * averaging down, ghost cells of all levels), then commits every level so
     * that @c current is valid and @c next is invalid on all levels.
     *
     * @param time Initial simulation time assigned to the created states.
     * @param do_average_down If true, the fine-level initial data is averaged
     *        onto the coarse levels wherever they overlap, so that the
     *        hierarchy is conservatively consistent. If false, every level
     *        keeps the values obtained by evaluating the initial data
     *        function on its own grid.
     *
     * @post Every active level has a valid @c current state at @p time and an
     *       invalid @c next state.
     * @post All regrid step counters are zero.
     *
     * @throws std::runtime_error if the manager has already been successfully
     *         initialised.
     * @throws std::exception if the underlying AMReX initialisation or any of
     *         the post-processing steps fails.
     *
     * @note This method must be called before using the public state
     *       manipulation and access methods.
     * @note Resetting the initialised flag after an exception does not
     *       explicitly roll back any partially created AMReX hierarchy.
     */
    void initialise(amrex::Real time = 0.0, bool do_average_down = true) {
        if (is_initialised)
            throw std::runtime_error("AMRStateManager::initialise(): Can only initialise once.");
        is_initialised = true;
        try {
            InitFromScratch(time);

            for (int lev = finestLevel() - 1; lev >= 0; --lev) {
                if (do_average_down) {
                    AverageDown(lev);
                }
                FillPatch(get_next(lev + 1), time, CoarseSource::Next);
                commit_next_to_current(lev + 1);
            }
            FillPatch(get_next(0), time, CoarseSource::Next);
            commit_next_to_current(0);
            std::fill(steps_since_regrid.begin(), steps_since_regrid.end(), 0);

        } catch (const std::exception&) {
            is_initialised = false;
            throw;
        }
    }

    /**
     * @brief Assigns the timestamp of the @c next state at a given level.
     *
     * This method does not modify the state data. It only records the time
     * associated with @c next[l], which is subsequently used by FillPatch(),
     * AverageDown() and commit_next_to_current().
     *
     * @par Data flow
     * Reads: nothing. Modifies: @c times_next[l] only.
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
     * allowing its allocation to be reused for a subsequent update. Its
     * contents are stale and must be fully overwritten before use.
     *
     * @par Data flow
     * Reads: @c next[l] and its timestamp.
     * Modifies: both buffers of level @p lev (swapped), both timestamps and the
     * level's regrid step counter. No data is copied.
     *
     * @param lev AMR level whose @c next state is to be committed.
     *
     * @pre The manager has been initialised.
     * @pre @p lev is an active level in the AMR hierarchy.
     * @pre The @c next state has been completely constructed.
     * @pre The @c next state has had its boundary data filled, where required.
     * @pre Any operation that reads @c next[l] as a coarse source (the
     *      FillPatch of level \f$\ell+1\f$ with CoarseSource::Next or
     *      CoarseSource::Both) has already been performed.
     * @pre set_next_time() has been called with a finite timestamp for this
     *      level since the previous commit or initialisation of the level.
     *
     * @post @c current contains the state previously stored in @c next.
     * @post @c current has the timestamp previously stored in @c next.
     * @post @c next has the state previously stored in @c current, but its
     *       timestamp is invalid.
     * @post The level's regrid step counter has been incremented.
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
        ++steps_since_regrid[lev];
    }

    /**
     * @brief Fills the ghost cells of a MultiFab using AMReX FillPatch operations.
     *
     * Determines the AMR level \f$\ell\f$ associated with @p mf from its
     * BoxArray and DistributionMapping, then fills its boundary data.
     *
     * - Level 0: FillPatchSingleLevel() applies the physical boundary
     *   conditions. The valid cells of @p mf are the only source.
     *   @p coarse_source is ignored.
     * - Level > 0: FillPatchTwoLevels() is used. The valid cells already
     *   present in @p mf are the fine-level source; ghost cells that lie
     *   outside the level (physical boundaries) use the boundary conditions,
     *   and the remaining ghost cells are interpolated from the coarse
     *   level. The coarse source is selected by @p coarse_source (see
     *   CoarseSource).
     *
     * @par Data flow
     * Reads: the valid cells of @p mf; for \f$\ell>0\f$, the coarse state(s)
     * selected by @p coarse_source (@c current[l-1], @c next[l-1], or both
     * time-interpolated to @p time).
     * Modifies: the ghost cells of @p mf only. Neither coarse buffer nor any
     * timestamp is modified. @p mf may be a @c next buffer, a scratch buffer,
     * or any other MultiFab with the layout of level \f$\ell\f$.
     *
     * @param mf MultiFab whose ghost cells are to be filled. Its BoxArray and
     *        DistributionMapping must correspond to an active level in this
     *        manager's hierarchy.
     * @param time Time at which the boundary data is required.
     * @param coarse_source Which coarse-level state(s) to read; see
     *        CoarseSource.
     *
     * @pre The manager has been initialised.
     * @pre @p mf has the BoxArray and DistributionMapping of an active level.
     * @pre The valid-region data in @p mf represents the state at @p time.
     *
     * For a level greater than zero:
     * @pre CoarseSource::Current: @c times_current[l-1] is valid and consistent
     *      with @p time.
     * @pre CoarseSource::Next: @c times_next[l-1] is valid and consistent with
     *      @p time.
     * @pre CoarseSource::Both: both coarse timestamps are valid,
     *      @c times_current[l-1] <= @c times_next[l-1], and @p time lies
     *      between them.
     *
     * @post The ghost cells of @p mf have been filled using the configured
     *       physical boundary conditions and, for fine levels, coarse-level
     *       interpolation.
     *
     * @note This method does not update the timestamps of any state buffer.
     * @note The caller is responsible for ensuring that @p mf has a
     *       sufficient number of components and ghost cells for the
     *       configured FillPatch operation.
     *
     * @throws std::runtime_error if the manager is not initialised, or if
     *         the required coarse timestamps are invalid or inconsistent with
     *         @p time.
     * @throws std::invalid_argument if @p mf does not belong to the hierarchy,
     *         or if, for CoarseSource::Both, @p time lies outside the
     *         interpolation range.
     */
    void FillPatch(amrex::MultiFab& mf, amrex::Real time, CoarseSource coarse_source) {
        throw_if_not_initialised();

        int lev = find_level(mf);

        // BC setup
        amrex::GpuBndryFuncFab<BCType> gpu_bndry_func(pde_model.get_bc());
        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<BCType>> phys_bc(Geom(lev), pde_model.get_bc_recs(), gpu_bndry_func);

        if (lev == 0) {
            amrex::FillPatchSingleLevel(mf, time, {&mf}, {time}, 0, 0, ncomp, Geom(lev), phys_bc, 0);
        } else {
            // perform consistency checks for times
            if (coarse_source == CoarseSource::Current) {
                if (!are_times_consistent(time, times_current[lev - 1]))
                    throw std::runtime_error(
                        "AMRStateManager::FillPatch: time and times_current[lev - 1] are too far out of sync.");
            } else if (coarse_source == CoarseSource::Next) {
                if (!are_times_consistent(time, times_next[lev - 1]))
                    throw std::runtime_error(
                        "AMRStateManager::FillPatch: time and times_next[lev - 1] are too far out of sync.");
            } else {
                throw_if_time_outside_interpolation_range(lev, time);
            }

            auto& fine_phys_bc = phys_bc;
            amrex::PhysBCFunct<amrex::GpuBndryFuncFab<BCType>> coarse_phys_bc(Geom(lev - 1), pde_model.get_bc_recs(),
                                                                              gpu_bndry_func);
            amrex::Vector<amrex::MultiFab*> cmf{};
            amrex::Vector<amrex::Real> c_times{};

            if (coarse_source == CoarseSource::Current || coarse_source == CoarseSource::Both) {
                cmf.push_back(state_current[lev - 1].get());
                c_times.push_back(times_current[lev - 1]);
            }
            if (coarse_source == CoarseSource::Next || coarse_source == CoarseSource::Both) {
                cmf.push_back(state_next[lev - 1].get());
                c_times.push_back(times_next[lev - 1]);
            }

            amrex::FillPatchTwoLevels(mf, time, cmf, c_times, {&mf}, {time}, 0, 0, ncomp, Geom(lev - 1), Geom(lev),
                                      coarse_phys_bc, 0, fine_phys_bc, 0, refRatio(lev - 1),
                                      &amr_model.get_interpolator(), pde_model.get_bc_recs(), 0);
        }
    }

    /**
     * @brief Interpolates the coarse @c current state onto a fine-level MultiFab.
     *
     * Uses AMReX InterpFromCoarseLevel() to spatially interpolate the
     * @c current state at level \f$\ell-1\f$ onto the grid at level
     * \f$\ell\f$. This is intended for regridding, when only @c current
     * states exist. (At synchronisation points and during initialisation, the
     * fine level is filled by FillPatch() instead.)
     *
     * The interpolation time is taken directly from the coarse @c current
     * state timestamp. The destination MultiFab is not assigned a timestamp
     * by this method.
     *
     * @par Data flow
     * Reads: @c current[l-1] (valid cells) and its timestamp.
     * Modifies: @p mf only (every cell it covers, overwriting existing
     * contents). @c current[l-1] and all timestamps are unchanged.
     *
     * @param mf Fine-level MultiFab to overwrite through coarse-level
     *        interpolation. Its BoxArray and DistributionMapping must
     *        correspond to an active level greater than zero.
     *
     * @pre The manager has been initialised.
     * @pre @p mf belongs to an active level with a coarser level.
     * @pre The coarse @c current state is valid.
     *
     * @post @p mf contains the spatially interpolated coarse-level data.
     *
     * @note Ghost cells are filled from coarse data and physical boundary
     *       conditions, not from neighbouring fine boxes. Call FillPatch()
     *       afterwards to do that.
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

        throw_if_time_invalid(times_current[lev - 1], "Coarse-level current state is not initialised.");

        // set up BC functors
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
     * @brief Averages the fine @c next state down onto the coarse @c next state.
     *
     * Uses AMReX average_down() to spatially average the fine-level @c next
     * state at level \f$\ell+1\f$ onto the covered cells of the coarse-level
     * @c next state at level \f$\ell\f$. This is the synchronisation step of
     * the update sequence: it happens before either level is committed.
     *
     * The averaging is performed only if both @c next timestamps are valid and
     * consistent. Neither timestamp is modified by this method.
     *
     * @par Data flow
     * Reads: @c next[l+1] (valid cells).
     * Modifies: @c next[l], only the cells covered by level \f$\ell+1\f$.
     * Uncovered cells, all @c current buffers and all timestamps are
     * unchanged.
     *
     * @param coarse_lev Coarse level onto which the fine-level data is
     *        averaged. Must correspond to an active level with a finer
     *        level above it.
     *
     * @pre The manager has been initialised.
     * @pre @p coarse_lev is an active level with a finer level.
     * @pre The fine @c next state at @p coarse_lev + 1 is valid, complete and
     *      itself already averaged down from any still finer level.
     * @pre The coarse @c next state is valid.
     * @pre The two @c next timestamps are consistent.
     *
     * @post The coarse @c next state contains the averaged fine-level data
     *       in cells covered by the fine grid.
     *
     * @note This method does not refill ghost cells. Afterwards, call
     *       FillPatch() on the fine @c next buffer with CoarseSource::Next
     *       (and, for the coarse level itself, once its own coarser level has
     *       been averaged down).
     *
     * @throws std::runtime_error if the manager is not initialised, either
     *         timestamp is invalid, or the timestamps are inconsistent.
     * @throws std::invalid_argument if @p coarse_lev is not an active level
     *         with a finer level above it.
     */
    void AverageDown(int coarse_lev) {
        throw_if_not_initialised();
        throw_if_lev_inactive(coarse_lev);
        if (coarse_lev == finestLevel())
            throw std::invalid_argument("Cannot average down onto finest level.");
        throw_if_time_invalid(times_next[coarse_lev + 1], "Cannot average down from invalid fine level.");
        throw_if_time_invalid(times_next[coarse_lev], "Cannot average down onto invalid coarse level.");
        if (!are_times_consistent(times_next[coarse_lev + 1], times_next[coarse_lev]))
            throw std::runtime_error("AMRStateManager::AverageDown: times_next[coarse_lev + 1] and "
                                     "times_next[coarse_lev] are too far out of sync.");

        amrex::average_down(*state_next[coarse_lev + 1], *state_next[coarse_lev], Geom(coarse_lev + 1),
                            Geom(coarse_lev), 0, ncomp, refRatio(coarse_lev));
    }

    /**
     * @brief Handles a synchronisation point: snaps the level times and
     *        regrids if any synchronised level is due.
     *
     * First calls sync_current_times(). Then searches from
     * @p coarsest_synced_lev towards finer levels for the first level that has
     * taken at least @c get_regrid_interval() steps since its counter was last
     * reset. If one is found, the hierarchy is regridded with that level as the
     * base, and the counters of that level and all finer ones are reset.
     *
     * The base level keeps its grids; only finer levels may be remade, created
     * or removed. At most one regrid happens per call (for an interval of at
     * least 1), since the reset leaves no finer level due.
     *
     * @par Data flow
     * Reads: @c current of the base level and finer, for error estimation and
     * for filling new grids.
     * Modifies: the @c current timestamps of synchronised levels, the grids and
     * buffers of levels finer than the base (if regridding), and the step
     * counters.
     *
     * @param coarsest_synced_lev Coarsest level of the synchronisation point.
     *        It and all finer levels must have reached the same time.
     *
     * @pre The manager has been initialised.
     * @pre All levels from @p coarsest_synced_lev upwards are committed.
     * @pre @c get_regrid_interval() is at least 1.
     *
     * @note A regrid invalidates references to the buffers of any level that is
     *       remade or removed, and may change finestLevel().
     *
     * @throws std::runtime_error if the manager is not initialised or the level
     *         times are invalid or out of sync.
     * @throws std::invalid_argument if @p coarsest_synced_lev is not an active
     *         level.
     */
    void SyncAndRegridIfNecessary(int coarsest_synced_lev) {
        // validates init state, level and times, and snaps finer levels to the same time
        sync_current_times(coarsest_synced_lev);
        for (int lev = coarsest_synced_lev; lev <= finestLevel(); ++lev) {
            if (steps_since_regrid[lev] >= amr_model.get_regrid_interval()) {
                amrex::AmrCore::regrid(lev,
                                       get_current_time(lev)); // may change all levels finer than lev
                std::fill(steps_since_regrid.begin() + lev, steps_since_regrid.end(), 0); // reset affected step counts
            }
        }
    }

  public: // getters
    /**
     * @brief Returns a mutable reference to the @c next state at a level.
     *
     * The returned MultiFab is the buffer into which the integrator should
     * write a new state (the destination of an update step), and the buffer
     * that AverageDown() and FillPatch() read from or modify at
     * synchronisation points. The corresponding source for an update step is
     * get_current().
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
     * @note After commit_next_to_current() the buffer is the stale old
     *       @c current of the level; the returned reference must be
     *       re-obtained and the contents fully overwritten before use.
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
     * Read-only access, e.g. for inspection or for use as a source in
     * operations that must not alter the buffer.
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

    /**
     * @brief Returns the timestamp of the @c next state at a level.
     *
     * @param lev AMR level (not range-checked).
     * @return The timestamp, or a non-finite value if @c next holds no valid
     *         state (before set_next_time(), or after a commit).
     */
    amrex::Real get_next_time(int lev) const { return times_next[lev]; }

    /**
     * @brief Returns a const reference to the committed @c current state.
     *
     * The @c current state is the source for integrator update steps and is
     * exposed as const to prevent the integrator from modifying a committed
     * state directly. The destination of such a step is get_next().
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

    /**
     * @brief Returns the timestamp of the @c current state at a level.
     *
     * @param lev AMR level (not range-checked).
     * @return The timestamp, or a non-finite value if @c current holds no
     *         valid state (only while the level is being created or remade).
     */
    amrex::Real get_current_time(int lev) const { return times_current[lev]; }

    /**
     * @brief Returns a mutable reference to a scratch MultiFab.
     *
     * Scratch MultiFabs provide temporary workspace for operations performed
     * by the integrator. Their contents are not managed as time-dependent
     * states and they have no associated timestamps. They have the layout of
     * level @p lev, so they can be passed to FillPatch() (which then modifies
     * only their ghost cells).
     *
     * @param lev AMR level whose scratch buffer is requested.
     * @param id Index of the scratch buffer, in the range
     *        \f$ [0,\texttt{scratch\_count}) \f$.
     * @return Mutable reference to the selected scratch MultiFab.
     *
     * @pre The manager has been initialised.
     * @pre @p lev is an active level in the AMR hierarchy.
     * @pre @p id is a valid scratch-buffer index.
     *
     * @note Scratch contents are not preserved when a level is created or
     *       remade. The caller must initialise scratch data before reading it.
     *
     * @throws std::runtime_error if the manager has not been initialised.
     * @throws std::invalid_argument if @p lev or @p id is invalid.
     */
    amrex::MultiFab& get_scratch(int lev, int id) {
        throw_if_not_initialised();
        throw_if_scratch_id_invalid(id);
        throw_if_lev_inactive(lev);
        return scratch[lev][id];
    }

    /**
     * @brief Returns a mutable reference to the scratch Multifab array at the given @c lev
     *
     * Scratch MultiFabs provide temporary workspace for operations performed
     * by the integrator. Their contents are not managed as time-dependent
     * states and they have no associated timestamps. They have the layout of
     * level @p lev, so they can be passed to FillPatch() (which then modifies
     * only their ghost cells).
     *
     * @param lev AMR level whose scratch buffer is requested.
     * @return Mutable reference to the selected scratch MultiFab array.
     *
     * @pre The manager has been initialised.
     * @pre @p lev is an active level in the AMR hierarchy.
     *
     * @note Scratch contents are not preserved when a level is created or
     *       remade. The caller must initialise scratch data before reading it.
     *
     * @throws std::runtime_error if the manager has not been initialised.
     * @throws std::invalid_argument if @p lev is invalid.
     */
    amrex::Array<amrex::MultiFab, scratch_count>& get_scratch(int lev) {
        throw_if_not_initialised();
        throw_if_lev_inactive(lev);
        return scratch[lev];
    }

  protected: // AmrCore virtual interface
    /**
     * @brief Estimates refinement error and tags cells for refinement.
     *
     * Applies the error estimator provided by the AMR model to the state at
     * level @p lev.
     *
     * The state that is read depends on when AMReX calls this method:
     * - during initialisation (no state is committed yet), the @c next state
     *   of the level is used, which holds the freshly evaluated and
     *   ghost-filled initial data;
     * - during regridding (@c current is valid), the committed @c current
     *   state is used.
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
     * access to the selected state and the level's geometry data. Its
     * component-specific evaluations are dispatched at compile time.
     *
     * @par Data flow
     * Reads: @c current[l] if its timestamp is valid, otherwise @c next[l].
     * Modifies: @p tags only. No state buffer or timestamp is modified.
     *
     * @param lev Level at which refinement error is to be estimated.
     * @param tags TagBoxArray to which refinement tags are written.
     * @param time Simulation time at which the refinement criterion is
     *        evaluated.
     * @param ngrow Number of tag ghost cells requested by AMReX. Currently
     *        unused; the refinement criterion is evaluated only over the
     *        valid tile regions.
     *
     * @pre The selected state at @p lev is valid, has filled ghost cells, and
     *      represents the supplied simulation time.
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

        const amrex::MultiFab& active_state =
            std::isfinite(times_current[lev]) ? *state_current[lev] : *state_next[lev];

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(tags, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& box = mfi.tilebox();
            const auto& tags_arr = tags.array(mfi);
            const auto& arr = active_state.const_array(mfi);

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
     * @brief Creates a new level from the PDE model's initial data (initialisation only).
     *
     * AMReX calls this for every level during InitFromScratch(), coarsest
     * first. It may be called more than once for the same level if AMReX
     * iterates on the initial grids; a later call discards the result of the
     * earlier one.
     *
     * Defines the @c current, @c next and scratch MultiFabs for the supplied
     * level and grid layout (see define_all()). The @c next state is
     * populated by evaluating the PDE model's initial data function at the
     * cell centres of the valid region of this level. It is not interpolated
     * from the coarser level. The ghost cells of @c next are then filled
     * (physical boundary conditions on level 0; physical boundary conditions
     * and coarse interpolation of @c next[l-1] on finer levels).
     *
     * The state is deliberately NOT committed here: initialise() performs the
     * optional average-down and the final ghost refresh first, and commits
     * every level afterwards.
     *
     * @par Data flow
     * Reads: the PDE model's initial data function; for \f$\ell>0\f$,
     * @c next[l-1] (via FillPatch with CoarseSource::Next).
     * Modifies: @c next[l] (valid and ghost cells) and @c times_next[l].
     * @c current[l] is allocated but left unpopulated and invalid.
     *
     * @param lev Level being created.
     * @param time Simulation time assigned to the new level.
     * @param ba BoxArray defining the valid grid layout.
     * @param dm DistributionMapping defining the parallel distribution of
     *        the grids.
     *
     * @pre The manager has been marked as initialised.
     * @pre @p lev is within the maximum level supported by the hierarchy.
     * @pre For @p lev greater than zero, level @p lev - 1 has already been
     *      created by this callback at the same @p time (so that its @c next
     *      is populated and its @c next timestamp equals @p time).
     *
     * @post All state and scratch MultiFabs at @p lev have been defined using
     *       @p ba and @p dm.
     * @post @c next[l] is populated and ghost-filled, and its timestamp is
     *       @p time.
     * @post @c current[l] is invalid.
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
        for (amrex::MFIter mfi(state_next_lev, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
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

        FillPatch(state_next_lev, time, CoarseSource::Next); // needed here for ErrorEst to work
        // .initialise() handles committing
    }

    /**
     * @brief Creates a new fine level by interpolating from its coarser level (regridding only).
     *
     * AMReX calls this during regridding when a level appears that did not
     * exist before. Defines the @c current, @c next and scratch MultiFabs for
     * the supplied level, interpolates the coarse @c current state onto the
     * new fine grid, fills the fine-level ghost cells and commits the result
     * to @c current.
     *
     * @par Data flow
     * Reads: @c current[l-1] (valid cells, used both for the interpolation
     * and for the ghost-cell fill via CoarseSource::Current).
     * Modifies: @c next[l] (overwritten entirely, then ghost-filled), then
     * commits it so it becomes @c current[l]. No buffer of any other level is
     * modified.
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
            throw std::runtime_error("AMRStateManager::MakeNewLevelFromCoarse: time and times_current[lev - 1] are "
                                     "too far out of sync.");

        define_all(lev, time, ba, dm);
        InterpFromCoarseLevel(get_next(lev));

        // fill boundaries and commit; next time is already set by define_all
        FillPatch(get_next(lev), time, CoarseSource::Current);
        commit_next_to_current(lev);
    }

    /**
     * @brief Rebuilds a level using a new grid layout while preserving existing data (regridding only).
     *
     * AMReX calls this during regridding when the grids of an existing level
     * change. Replaces the MultiFabs at the supplied level with newly defined
     * ones corresponding to @p ba and @p dm.
     *
     * The old fine-level @c current state is temporarily retained. For levels
     * greater than zero, the new @c next state is first populated by
     * interpolation from the coarse @c current state. The old fine-level
     * data is then copied onto the new grid wherever the old and new layouts
     * overlap, overwriting the interpolated values there. This preserves
     * existing fine-level data while initialising newly covered regions from
     * the coarse level.
     *
     * Ghost cells are filled and the resulting @c next state is committed to
     * @c current.
     *
     * @par Data flow
     * Reads: the old @c current[l] (until it is released at the end of this
     * call) and, for \f$\ell>0\f$, @c current[l-1] (for the interpolation and
     * for the ghost-cell fill via CoarseSource::Current).
     * Modifies: the new @c next[l] (interpolated, then overwritten with the
     * old data where grids overlap, then ghost-filled), which is committed to
     * become the new @c current[l]. No other level is modified.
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

        // fill boundaries and commit; next time is already set by define_all
        FillPatch(get_next(lev), time, CoarseSource::Current);
        commit_next_to_current(lev);
    }

    /**
     * @brief Clears all state and scratch MultiFabs at a level.
     *
     * AMReX calls this when a level is removed by regridding. Releases the
     * allocations associated with the @c current, @c next and scratch
     * MultiFabs at the requested level. Both state timestamps are reset to
     * invalid_time.
     *
     * @par Data flow
     * Reads: nothing. Modifies: all buffers and timestamps of level @p lev
     * (released/invalidated). Other levels are unaffected.
     *
     * @param lev Level whose data is to be cleared.
     *
     * @post The @c current and @c next MultiFabs at @p lev are cleared.
     * @post Both state timestamps at @p lev are invalid.
     * @post All scratch MultiFabs at @p lev are cleared.
     *
     * @note This method is an AmrCore callback; clear_all() checks that
     *       @p lev is within the active range.
     */
    void ClearLevel(int lev) override { clear_all(lev); }

  private: // AmrCore virtual interface helpers
    /**
     * @brief Defines all MultiFabs associated with a level.
     *
     * Registers the grid layout with the AmrCore base (so that
     * boxArray(), DistributionMap() and finestLevel() are valid for the level
     * while AMReX is still inside the level-creation callback, which is what
     * allows find_level() to work there), then discards any previous buffers
     * of the level and defines fresh @c current, @c next and scratch
     * MultiFabs using the supplied grid layout and distribution.
     *
     * The @c current timestamp is invalidated, while the @c next timestamp
     * is set to @p time. The newly defined state buffers are not populated
     * by this method.
     *
     * @par Data flow
     * Reads: nothing. Modifies: the AmrCore grid registration of @p lev (and
     * finest level, if @p lev is above it), and all buffers and timestamps of
     * level @p lev. Previous contents of the level are discarded; callers that
     * need them (RemakeLevel()) must move them out first. Pointers or
     * references to the old buffers are invalidated.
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

        // release all previous MultiFabs
        state_current[lev] = std::make_unique<amrex::MultiFab>();
        state_next[lev] = std::make_unique<amrex::MultiFab>();
        scratch[lev] = amrex::Array<amrex::MultiFab, scratch_count>{};

        // define all MultiFabs
        state_current[lev]->define(ba, dm, ncomp, ngrow);
        times_current[lev] = invalid_time;
        state_next[lev]->define(ba, dm, ncomp, ngrow);
        times_next[lev] = time;
        for (int id = 0; id < scratch_count; ++id) {
            scratch[lev][id].define(ba, dm, ncomp, ngrow);
        }
    }

    /**
     * @brief Clears all state and scratch MultiFabs at a level.
     *
     * Replaces the MultiFabs associated with the @c current, @c next and
     * scratch state at the requested level with empty ones, and invalidates
     * both state timestamps.
     *
     * @par Data flow
     * Reads: nothing. Modifies: all buffers and timestamps of level @p lev.
     *
     * @param lev Level whose MultiFabs are to be cleared.
     *
     * @pre @p lev is an active level.
     *
     * @post Both state MultiFabs at @p lev are cleared.
     * @post Both state timestamps at @p lev are invalid.
     * @post All scratch MultiFabs at @p lev are cleared.
     *
     * @throws std::invalid_argument if @p lev is not an active level.
     */
    void clear_all(int lev) {
        throw_if_lev_inactive(lev);
        state_current[lev] = std::make_unique<amrex::MultiFab>();
        times_current[lev] = invalid_time;
        state_next[lev] = std::make_unique<amrex::MultiFab>();
        times_next[lev] = invalid_time;
        scratch[lev] = amrex::Array<amrex::MultiFab, scratch_count>{};
    }

  private: // general helpers
    /**
     * @brief Checks whether the manager has been initialised.
     *
     * @throws std::runtime_error if initialise() has not been called, or did
     *         not complete successfully.
     */
    void throw_if_not_initialised() const {
        if (!is_initialised) {
            throw std::runtime_error(
                "AMRStateManager: Cannot use AMRStateManager instance before calling .initialise()");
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
     *        interpolation interval (used by CoarseSource::Both).
     *
     * The interpolation interval is defined by the timestamps of the two
     * coarse-level source buffers, @c current[l-1] and @c next[l-1]:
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

        throw_if_time_invalid(t0, "Coarse-level current state is not initialised.");
        throw_if_time_invalid(t1, "Coarse-level next state is not initialised.");
        throw_if_time_invalid(time, "Invalid interpolation time was requested.");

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
     * The grid layout of a level is registered with AmrCore by define_all(),
     * so this also works inside the level-creation callbacks, before AMReX has
     * finished its own bookkeeping.
     *
     * @param mf MultiFab whose level is to be identified.
     * @return Level whose grid layout matches @p mf.
     *
     * @note This method identifies a level by grid layout, not by object
     *       identity. A different MultiFab with the same BoxArray and
     *       DistributionMapping can therefore be associated with that level.
     *       In particular, @c current, @c next and scratch MultiFabs of a
     *       level all resolve to that level.
     * @note Component count, ghost-cell count and geometry are not explicitly
     *       checked here.
     *
     * @throws std::invalid_argument if no active level has a matching layout.
     */
    int find_level(const amrex::MultiFab& mf) const {
        for (int lev = 0; lev <= finestLevel(); ++lev) {
            if (mf.boxArray() == boxArray(lev) &&
                amrex::DistributionMapping::SameRefs(mf.DistributionMap(), DistributionMap(lev))) {
                return lev;
            }
        }

        throw std::invalid_argument("AMRStateManager: MultiFab does not belong to this AMR hierarchy.");
    }

    /**
     * @brief Snaps the @c current timestamps of all finer levels to that of a
     *        given level.
     *
     * Subcycled levels reach a synchronisation point by accumulating several
     * smaller time steps, so their timestamps may differ from the coarse one
     * by floating-point round-off. This method removes that drift by assigning
     * @c times_current[coarsest_synced_lev] to every finer level, which keeps
     * it from building up over many steps.
     *
     * This is not a temporal interpolation or a means of synchronising levels
     * that are at genuinely different times. Each finer timestamp must already
     * be consistent with the reference time (see are_times_consistent()).
     *
     * @par Data flow
     * Reads: @c times_current[l] for @c l >= @p coarsest_synced_lev.
     * Modifies: @c times_current[l] for @c l > @p coarsest_synced_lev only.
     * No state data, @c next timestamps or coarser levels are modified.
     *
     * @param coarsest_synced_lev Coarsest level taking part in the
     *        synchronisation. Its @c current timestamp is the reference.
     *
     * @pre The manager has been initialised.
     * @pre @p coarsest_synced_lev is an active level in the AMR hierarchy.
     * @pre This level and all finer levels have been committed and have
     *      reached the same simulation time.
     *
     * @post All levels from @p coarsest_synced_lev to finestLevel() have
     *       identical @c current timestamps.
     *
     * @note If an exception is thrown for a finer level, levels between
     *       @p coarsest_synced_lev and that level have already been updated.
     *
     * @throws std::runtime_error if the manager is not initialised, the
     *         reference timestamp is invalid, or a finer level's timestamp is
     *         invalid or inconsistent with it.
     * @throws std::invalid_argument if @p coarsest_synced_lev is not an active
     *         level.
     */
    void sync_current_times(int coarsest_synced_lev) {
        throw_if_not_initialised();
        throw_if_lev_inactive(coarsest_synced_lev);

        amrex::Real time = get_current_time(coarsest_synced_lev);
        throw_if_time_invalid(time, "sync_current_times(): Current time at coarsest synced level is invalid.");

        for (int lev = coarsest_synced_lev + 1; lev <= finestLevel(); ++lev) {
            if (!are_times_consistent(time, get_current_time(lev)))
                throw std::runtime_error("AMRStateManager::sync_current_times(): Current time at level " +
                                         std::to_string(lev) + " is out of sync with coarsest synced level " +
                                         std::to_string(coarsest_synced_lev) + ".");
            times_current[lev] = time;
        }
    }

  private:
    /**
     * @brief Whether the initialisation procedure has been started and not failed.
     *
     * Set to true before calling AmrCore::InitFromScratch() so that the
     * level-creation callbacks can use the manager's public interface.
     * Reset to false if any part of initialise() throws a std::exception.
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
     * Provides the AMR configuration, error estimator and spatial
     * interpolation operator.
     *
     * @note The referenced object must outlive this manager.
     */
    const AMRModelType& amr_model;

    /** @brief Type of the initial data function supplied by the PDE model. */
    using InitType = typename PDEModelType::InitType;

    /** @brief Type of the physical boundary condition functor supplied by the PDE model. */
    using BCType = typename PDEModelType::BCType;

    /** @brief Type of the error estimator supplied by the AMR model. */
    using ErrorEstimatorType = typename AMRModelType::ErrorEstimatorType;

    /**
     * @brief Container type for per-level MultiFab pointers.
     *
     * Each entry owns one MultiFab. The vectors are indexed by AMR level.
     */
    using LevelVector = amrex::Vector<std::unique_ptr<amrex::MultiFab>>;

    /**
     * @brief Container type for per-level scratch MultiFabs.
     *
     * Each entry owns @c scratch_count MultiFabs. The vectors are indexed by AMR level.
     */
    using ScratchLevelVector = amrex::Vector<amrex::Array<amrex::MultiFab, scratch_count>>;

    /**
     * @brief Container type for per-level state timestamps.
     *
     * Each entry stores the timestamp associated with the corresponding
     * state buffer.
     */
    using TimesVector = amrex::Vector<amrex::Real>;

    /**
     * @brief Container type for per-level state step counting.
     */
    using StepsVector = amrex::Vector<int>;

    StepsVector steps_since_regrid; ///< Commits per level since its counter was last reset.

    /**
     * @brief Committed state buffers, indexed by AMR level.
     *
     * Read-only source for integrator updates and for regridding. A finite
     * entry in times_current indicates that the corresponding MultiFab
     * contains a valid committed state.
     */
    LevelVector state_current;

    /**
     * @brief Timestamps associated with the committed state buffers.
     *
     * An invalid timestamp indicates that the corresponding @c current
     * buffer has not yet been populated with a valid state (only the case
     * while a level is being created or remade).
     */
    TimesVector times_current;

    /**
     * @brief State buffers currently being constructed, indexed by AMR level.
     *
     * Destination of integrator updates, AverageDown() and the ghost-cell
     * fills of the synchronisation step. Once committed, its underlying
     * MultiFab becomes the @c current buffer.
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
     * @brief Scratch MultiFabs, indexed first by level and then by scratch ID.
     *
     * These MultiFabs provide temporary workspace for the integrator. They
     * are allocated alongside the state buffers but are not associated with
     * simulation times and their contents are not preserved across level
     * creation or remaking.
     *
     * The inner array has a compile-time size of scratch_count.
     */
    ScratchLevelVector scratch;
};