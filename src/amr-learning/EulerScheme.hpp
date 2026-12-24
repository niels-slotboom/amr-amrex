#pragma once

#include "AMReX_Geometry.H"
#include "IntegrationScheme.hpp"
#include "pde-model/PDEModelConcepts.hpp"

namespace treesap {

template <typename PDEModelType>
    requires(PDEModelConcept<PDEModelType>)
class EulerScheme : public IntegrationScheme<0, PDEModelType> {
    using Base = IntegrationScheme<0, PDEModelType>;
    using Base::Base;
    using Base::FillPatch;
    using Base::pde_model;

    using RHSType = typename PDEModelType::RHSType;
    static constexpr int ncomp = PDEModelType::ncomp;

  public:
    void computeNextState(const amrex::MultiFab& current, amrex::MultiFab& next,
                          amrex::Array<amrex::MultiFab, 0> scratch, amrex::Real time, amrex::Real dt,
                          const amrex::Geometry& geom) override {

        RHSType rhs = pde_model.get_rhs();

        amrex::GeometryData geom_data = geom.data();
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {
            for (amrex::MFIter mfi(current, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& box = mfi.tilebox();
                amrex::Array4<const amrex::Real> arr_current = current.const_array(mfi);
                amrex::Array4<amrex::Real> arr_next = next.array(mfi);

                amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    const amrex::IntVect idx{i, j, k};
                    typename RHSType::Workspace workspace{};
                    static_for<ncomp>([=, &workspace] AMREX_GPU_DEVICE<int comp>() {
                        arr_next(idx, comp) =
                            arr_current(idx, comp) +
                            dt * rhs.template operator()<comp>(idx, time, arr_current, geom_data, workspace);
                    });
                });
            }
        }
    }
};

} // namespace treesap