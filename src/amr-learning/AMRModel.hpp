#pragma once

#include "AMReX_AmrMesh.H"
#include "AMReX_Interpolater.H"

#include "AMRModelConcepts.hpp"
#include "NoOpErrorEstimator.hpp"

#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace treesap {

template <typename ErrorEstimatorType_, typename InterpolatorType = amrex::PCInterp>
    requires(ErrorEstimatorConcept<ErrorEstimatorType_> && std::derived_from<InterpolatorType, amrex::Interpolater>)
class AMRModel {
  public:
    using ErrorEstimatorType = ErrorEstimatorType_;

    static constexpr int ncomp = ErrorEstimatorType::ncomp;
    static constexpr int ngrow = ErrorEstimatorType::ngrow;

    explicit AMRModel(amrex::AmrInfo amr_info, int regrid_interval,
                      ErrorEstimatorType error_estimator = ErrorEstimatorType{},
                      InterpolatorType interpolator = InterpolatorType{}, bool average_down_at_init = true)
        : average_down_at_init(average_down_at_init), regrid_interval(regrid_interval), amr_info(std::move(amr_info)),
          error_estimator(std::move(error_estimator)), interpolator(std::move(interpolator)) {
        if (regrid_interval < 1) {
            throw std::invalid_argument("AMRModel::AMRModel(): regrid_interval must be >= 1");
        }
    }

    bool get_average_down_at_init() const { return average_down_at_init; }
    int get_regrid_interval() const { return regrid_interval; }
    const ErrorEstimatorType& get_error_estimator() const { return error_estimator; }
    const amrex::AmrInfo& get_amr_info() const { return amr_info; }
    amrex::Interpolater& get_interpolator() const { return interpolator; }

  private:
    bool average_down_at_init = true;
    int regrid_interval;
    amrex::AmrInfo amr_info;
    ErrorEstimatorType error_estimator;
    mutable InterpolatorType interpolator; // mutable because FillPatch for some reason expects a mutable pointer
};

static_assert(AMRModelConcept<AMRModel<NoOpErrorEstimator<1, 1>>>);

} // namespace treesap