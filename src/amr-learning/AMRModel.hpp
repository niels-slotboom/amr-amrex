#pragma once

#include "AMReX_AmrMesh.H"
#include "AMReX_Interpolater.H"

#include "AMRModelConcepts.hpp"
#include "NoOpErrorEstimator.hpp"

#include <concepts>
#include <utility>

template <typename ErrorEstimatorType_, typename InterpolatorType = amrex::PCInterp>
    requires(ErrorEstimatorConcept<ErrorEstimatorType_> && std::derived_from<InterpolatorType, amrex::Interpolater>)
class AMRModel {
  public:
    using ErrorEstimatorType = ErrorEstimatorType_;

    static constexpr int ncomp = ErrorEstimatorType::ncomp;
    static constexpr int ngrow = ErrorEstimatorType::ngrow;

    explicit AMRModel(amrex::AmrInfo amr_info, ErrorEstimatorType error_estimator = ErrorEstimatorType{},
                      InterpolatorType interpolator = InterpolatorType{})
        : amr_info(std::move(amr_info)), error_estimator(std::move(error_estimator)),
          interpolator(std::move(interpolator)) {}

    const ErrorEstimatorType& get_error_estimator() const { return error_estimator; }
    const amrex::AmrInfo& get_amr_info() const { return amr_info; }
    amrex::Interpolater& get_interpolator() const { return interpolator; }

  private:
    amrex::AmrInfo amr_info;
    ErrorEstimatorType error_estimator;
    mutable InterpolatorType interpolator; // mutable because FillPatch for some reason expects a mutable pointer
};

static_assert(AMRModelConcept<AMRModel<NoOpErrorEstimator<1, 1>>>);