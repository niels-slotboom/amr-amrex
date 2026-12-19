
# AMR / AMReX Learning Roadmap

## Phase I — Understanding the Grid Hierarchy

### 1. Grid Representation and Decomposition
- `Geometry`: physical domain, index domain, cell sizes and coordinate systems.
- `Box`: rectangular index-space regions.
- `BoxArray`: collections of boxes.
- `DistributionMapping`: distribution across MPI ranks.
- `MultiFab` and `FArrayBox`: storage and ghost cells.
- Relationship between index spaces on different refinement levels.
- `AmrInfo`, `AmrMesh` and `AmrCore`.

**Learning objective:** Understand how a physical domain is represented at multiple resolutions and how its data is distributed in memory.

**Resources:**
- AMReX Basics: https://amrex-codes.github.io/amrex/docs_html/Basics.html
- AMReX API documentation: https://amrex-codes.github.io/amrex/doxygen/

### 2. Grid Generation and Regridding
- Error estimation and tagging.
- Berger–Rigoutsos clustering.
- Proper nesting.
- `max_grid_size`, `blocking_factor`, `grid_eff`.
- Tag buffering.
- Refinement ratios.
- Regridding and level-management callbacks.

**Learning objective:** Understand how tagged cells become a valid hierarchy of rectangular grids.

**Resources:**
- AmrCore documentation: https://amrex-codes.github.io/amrex/docs_html/AmrCore.html
- Source: `AMReX_AmrMesh.cpp`, `AMReX_AmrCore.cpp`.

## Phase II — Data Consistency Across Levels

### 3. Ghost Cells and Boundary Filling
- Same-level ghost-cell communication.
- `MultiFab::FillBoundary`.
- Physical boundary conditions.
- Coarse-fine interfaces.
- `FillPatchSingleLevel`.
- `FillPatchTwoLevels`.
- Spatial interpolation operators.

**Learning objective:** Understand how every ghost cell is populated, depending on its location relative to the level's grids and the physical domain.

**Resources:**
- AmrCore documentation.
- `AMReX_FillPatchUtil.cpp`.

### 4. Spatial Interpolation and Prolongation
- Point interpolation versus cell-average reconstruction.
- Piecewise constant interpolation.
- Linear reconstruction and slope limiters.
- Polynomial reconstruction.
- Conservative interpolation.
- Cell-centred versus face-centred interpolation.
- Stencil requirements and boundary handling.

**Learning objective:** Derive simple prolongation operators and understand the mathematical properties of AMReX's implementations.

**Operators to study:**
- `PCInterp`
- `CellConservativeLinear`
- `CellConservativeQuartic`

### 5. Temporal Interpolation
- Coarse and fine time levels.
- Old/new state registers.
- Linear temporal interpolation.
- Higher-order temporal interpolation.
- Consistency with the underlying time integrator.
- Interpolation during subcycling.

**Learning objective:** Understand how a fine level obtains coarse-level boundary data at an intermediate time.

## Phase III — Time Integration

### 6. Subcycling and Synchronisation
- CFL conditions on individual levels.
- Spatial versus temporal refinement ratios.
- Recursive advancement of levels.
- Coarse-to-fine advancement ordering.
- Synchronisation points.
- State advancement and register cycling.

**Learning objective:** Implement a two-level subcycling scheme for a hyperbolic PDE.

### 7. Average-Down and Refluxing
- Restriction and prolongation.
- Volume-weighted averaging.
- Coarse-fine consistency.
- Flux registers.
- Refluxing.
- Conservation properties.

**Learning objective:** Understand why fine-level information must be transferred back to the coarse representation, and why this alone isn't sufficient for conservative finite-volume methods.

**Initial priority:** Average-down. Refluxing can be postponed until considering finite-volume methods.

## Phase IV — Dynamic AMR

### 8. Regridding During Evolution
- Regridding frequency.
- Dynamic tagging.
- Buffer regions.
- Moving refinement regions.
- Data preservation during regridding.
- `MakeNewLevelFromScratch`.
- `MakeNewLevelFromCoarse`.
- `RemakeLevel`.
- `ClearLevel`.

**Learning objective:** Follow a propagating feature with refinement while retaining a consistent solution.

## Phase V — Performance and Implementation

### 9. Parallelism and Load Balancing
- MPI distribution of boxes.
- Load balancing.
- Communication overhead.
- Box sizes and ghost-cell overhead.
- GPU execution.
- Memory allocation and temporary `MultiFab`s.

**Learning objective:** Understand how the hierarchy affects actual computational performance.

### 10. Application Architecture
- `AmrCore` versus `AmrMesh`.
- Level data ownership.
- State registers.
- Integrator workspaces.
- Regridding callbacks.
- Checkpointing and plotfile output.
- Separation of PDE logic and AMR infrastructure.

**Learning objective:** Understand how to integrate AMR into TreESaP without coupling the PDE abstractions to AMReX-specific infrastructure.

---

# Practical Project: AMR Scalar Wave Equation

Consider

    u_tt = c² ∇²u

Use a 2D scalar wave equation with Gaussian initial perturbation.

Progress through the following milestones:

1. **Single-level solver:** Implement the wave equation with ordinary MultiFab storage.
2. **Static two-level hierarchy:** Create a fine region and initialise it from the coarse solution.
3. **Ghost-cell filling:** Implement same-level communication and coarse-fine interpolation.
4. **Subcycling:** Advance the coarse level once and the fine level twice.
5. **Temporal interpolation:** Provide intermediate-time coarse boundary data.
6. **Average-down:** Synchronise the coarse representation with the fine solution.
7. **Dynamic regridding:** Tag and refine around the propagating Gaussian.
8. **Convergence testing:** Compare against a uniformly fine reference solution.

## Initial Implementation Constraints

- 2D.
- Two refinement levels.
- Isotropic refinement, ratio 2.
- Second-order spatial discretisation.
- Second-order temporal integration.
- No fluids.
- No refluxing initially.
- Static refinement before dynamic regridding.

## Suggested Starting Resource

Study the `Advection_AmrCore` example in the AMReX tutorials:

https://github.com/AMReX-Codes/amrex-tutorials

Start with hierarchy construction and level-management callbacks, then follow the data through `FillPatchTwoLevels`.