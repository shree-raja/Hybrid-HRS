#include "hrs/hazard.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hrs {
namespace {

constexpr double kEpanechnikov = 3.0 / 4.0;
constexpr double kEpsilon = std::numeric_limits<double>::min();

void nelson_aalen(std::vector<double>& durations, std::vector<double>& increments, bool discrete) {
  if (durations.empty()) return;
  const double last_duration = durations.back();
  std::sort(durations.begin(), durations.end());
  const int n = static_cast<int>(durations.size());
  increments.assign(n, 0.0);
  double risk = static_cast<double>(n);
  int write = 0;
  int i = 0;
  while (i < n) {
    const double current = durations[i];
    int events = 0;
    int missed = 0;
    while (i < n && durations[i] == current) {
      ++events;
      ++i;
    }
    if (current == last_duration) {
      --events;
      ++missed;
    }
    double hazard = 0.0;
    if (events > 0) {
      if (!discrete && events > 1) {
        for (int k = 0; k < events; ++k) hazard += 1.0 / (risk - k);
      } else {
        hazard = static_cast<double>(events) / risk;
      }
    }
    risk -= static_cast<double>(events + missed);
    durations[write] = current;
    increments[write] = hazard;
    ++write;
  }
  durations.resize(write);
  increments.resize(write);
  durations.insert(durations.begin(), 0.0);
  increments.insert(increments.begin(), 0.0);
}

double stddev(const std::vector<double>& values) {
  if (values.empty()) return 0.0;
  double mean = 0.0;
  for (double v : values) mean += v;
  mean /= static_cast<double>(values.size());
  double sq = 0.0;
  for (double v : values) sq += v * v;
  double var = sq / static_cast<double>(values.size()) - mean * mean;
  if (var < 0) var = 0;
  return std::sqrt(var);
}

}  // namespace

HazardModel fit_hazard(const std::vector<double>& event_times, double horizon, bool discrete) {
  HazardModel model;
  if (event_times.empty()) return model;
  std::vector<double> diffs;
  diffs.reserve(event_times.size());
  double previous = event_times.front();
  // The horizon is appended the way HR-Cache appends the window's last timestamp,
  // so the last gap is censored by nelson_aalen.
  std::vector<double> stamps = event_times;
  stamps.push_back(horizon);
  diffs.reserve(stamps.size());
  previous = stamps.front();
  for (size_t i = 1; i < stamps.size(); ++i) {
    diffs.push_back(stamps[i] - previous);
    previous = stamps[i];
  }
  if (diffs.empty()) return model;
  std::vector<double> increments;
  nelson_aalen(diffs, increments, discrete);
  model.points = std::move(diffs);
  model.increments = std::move(increments);
  const double sd = stddev(model.points);
  const double n = static_cast<double>(model.points.size());
  if (sd < 1e-12 || n < 1) {
    model.bandwidth = 3.0;
  } else {
    model.bandwidth = 3.49 * sd / std::cbrt(n);
    if (model.bandwidth < 1e-9) model.bandwidth = 3.0;
  }
  model.inv_bandwidth = 1.0 / model.bandwidth;
  model.kernel_scale = kEpanechnikov * model.inv_bandwidth;
  return model;
}

double hazard_at(const HazardModel& model, double age) {
  const int n = static_cast<int>(model.points.size());
  if (n == 0 || model.bandwidth <= 0) return 0.0;
  const double lower = age - model.bandwidth;
  const double upper = age + model.bandwidth + kEpsilon;
  const double inv = model.inv_bandwidth;
  const double constant = model.kernel_scale;
  double result = 0.0;
  // Short traces are typical inside a window. A linear scan beats two
  // binary searches when there are only a handful of Nelson–Aalen points.
  if (n <= 16) {
    for (int i = 0; i < n; ++i) {
      const double point = model.points[static_cast<size_t>(i)];
      if (point < lower) continue;
      if (point > upper) break;
      const double u = (age - point) * inv;
      result += constant * (1.0 - u * u) * model.increments[static_cast<size_t>(i)];
    }
    return result;
  }
  const auto begin = model.points.begin();
  const auto end = model.points.end();
  const auto first = std::lower_bound(begin, end, lower);
  if (first == end || *first > upper) return 0.0;
  const auto last = std::upper_bound(first, end, upper);
  for (auto it = first; it != last; ++it) {
    const int index = static_cast<int>(it - begin);
    const double u = (age - *it) * inv;
    result += constant * (1.0 - u * u) * model.increments[index];
  }
  return result;
}

}  // namespace hrs
