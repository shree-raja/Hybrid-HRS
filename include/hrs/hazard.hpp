#pragma once

#include <cstdint>
#include <vector>

namespace hrs {

// Nonparametric hazard used only to label a past window.
// This is the same estimator HR-Cache ships: Nelson–Aalen increments,
// the final gap treated as censored, then an Epanechnikov kernel.
// It is reimplemented from the paper and the public numerical method.
struct HazardModel {
  std::vector<double> points;
  std::vector<double> increments;
  double bandwidth = 3.0;
  double inv_bandwidth = 1.0 / 3.0;
  double kernel_scale = 0.25;
};

HazardModel fit_hazard(const std::vector<double>& event_times, double horizon, bool discrete = true);

double hazard_at(const HazardModel& model, double age);

}  // namespace hrs
