#pragma once

#include <array>
#include <climits>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>

namespace hrs {

// Feature layout matches the public HR-Cache code, not the looser sentence
// in the paper. The vector length is 32. The last two slots are object size
// and decayed frequency. The newest inter-request gap is written at slot 29
// and shifted toward slot 0 on later requests. Unobserved gaps stay at 1e8.
constexpr int kFeatures = 32;
constexpr int kCustomFeatures = 2;
constexpr int kNewestDelta = kFeatures - 1 - kCustomFeatures;
constexpr double kMissingDelta = 1.0e8;
constexpr double kDecay = 0.9;
constexpr double kFriendlyThreshold = 0.5;

using FeatureVec = std::array<double, kFeatures>;

struct Decision {
  bool model_ready = false;
  bool friendly = false;
  // True when this object id has been requested before. The feature table
  // already knows this; it is not a ghost of evicted cache metadata.
  bool seen_before = false;
  double score = -1;
  // Decayed request frequency, the same feature the classifier already sees.
  // Residents are kept when a new averse object is less hot than they are.
  double reuse = 0;
};

struct WindowConfig {
  bool adaptive = false;
  int mult = 3;
  int floor_mult = 1;
  int ceil_mult = 8;
  int min_requests = 10000;
  int max_requests = 10000000;
  int label_request_budget = 8000;
  int label_object_budget = 400;
  int trees = 100;
  uint32_t seed = 1;
  // Match the public HR-Cache simulator's training-set cap, per-window
  // sample, rolling row buffer, and circular last-request label.
  bool official_sample = false;
  // Keep the public row cap and sampler, but label with the paper's
  // look-back instead of the in-place overwrite. HR reproduction leaves
  // this off. HRS turns it on.
  bool paper_label = false;
  // Score at or above this is friendly. 0.5 is the HR-Cache hot-ring cut.
  double threshold = 0.5;
  // After each window, replace threshold with that window's positive-label
  // rate. Default HRS keeps the fixed 0.15 cutoff.
  bool adaptive_threshold = false;
  // Multiplier on the public sampler's 10M process cap. Pinned to 1.
  // The public HR-Cache binary still reads hardware_concurrency() in
  // requests.cpp; pass that same integer here when reproducing it.
  // Zero is not a machine lookup. It resolves to this same pin.
  int process_threads = 1;
  bool size_weight = false;
  bool cap_features = false;
  // Score every request, including hits. HR-Cache needs this to move an
  // object between rings. HRS does not: a hit only needs the last miss
  // score, and the queue path is still SIEVE's visited bit. Off for HRS.
  bool score_hits = true;
};

// Row cap from HR-Cache create_hr_model: int(0.03 * cache) / ((32 + 1) * 8),
// clamped to [100000, 1000000]. Each window may contribute half of that,
// and sampled_requests * sampled_objects may not exceed 10M * threads.
struct OfficialBudget {
  int max_rows = 0;
  int sample_requests = 0;
  int64_t max_process = 0;
  int threads = 1;
};

// Official future labeling walks each object's circular request list forward
// and overwrites labels in place. By the time the last request reads the
// first, the first already holds the second request's oracle. A two-request
// object therefore keeps that second oracle on both rows. A one-request
// object stays cache-averse.
inline int official_lookahead_label(const int* oracle, int n, int index) {
  if (n <= 1 || oracle == nullptr || index < 0 || index >= n) return 0;
  if (index + 1 < n) return oracle[index + 1];
  return oracle[1];
}

// The public simulator copies the previous window's last feature vector into
// the first request of the next window and does not append the gap that
// crosses the boundary. Later requests in that window append gaps as usual.
inline bool append_inter_request_gap(bool seen_before, bool official_sample, bool seen_in_this_window) {
  if (!seen_before) return false;
  if (official_sample && !seen_in_this_window) return false;
  return true;
}

// The sampling cap must not follow the machine. An unset or non-positive
// count is the pinned default, not hardware_concurrency().
inline int resolve_process_threads(int configured) {
  return configured > 0 ? configured : 1;
}

// CPU workers for labeling and LightGBM. Zero means hardware_concurrency().
// Callers must also cap this by --process-threads; using every hardware
// thread on a busy box made training slower, not faster.
inline int resolve_compute_threads(int configured) {
  if (configured > 0) return configured;
  const unsigned n = std::thread::hardware_concurrency();
  return n == 0 ? 1 : static_cast<int>(n);
}

inline OfficialBudget official_budget(int64_t cache_bytes, int threads) {
  threads = resolve_process_threads(threads);
  const double raw = static_cast<double>(cache_bytes) * 0.03;
  int capacity = 0;
  if (raw >= static_cast<double>(INT_MAX)) capacity = INT_MAX;
  else if (raw > 0) capacity = static_cast<int>(raw);
  constexpr int stride = (kFeatures + 1) * static_cast<int>(sizeof(double));
  int rows = stride > 0 ? capacity / stride : 0;
  constexpr int kMinRows = 100000;
  constexpr int kMaxRows = 1000000;
  if (rows < kMinRows) rows = kMinRows;
  if (rows > kMaxRows) rows = kMaxRows;
  OfficialBudget budget;
  budget.max_rows = rows;
  budget.sample_requests = rows / 2;
  budget.max_process = static_cast<int64_t>(10000000) * static_cast<int64_t>(threads);
  budget.threads = threads;
  return budget;
}

struct RunStats {
  uint64_t requests = 0;
  uint64_t hits = 0;
  uint64_t bytes = 0;
  uint64_t hit_bytes = 0;
  double wall_seconds = 0;
  double user_seconds = 0;
  double train_seconds = 0;
  double predict_seconds = 0;
  uint64_t predict_calls = 0;
  long peak_rss_kb = 0;
  int trainings = 0;
  int64_t cache_bytes = 0;
  std::string policy;
  uint32_t seed = 1;
};

inline double request_hit_ratio(const RunStats& s) {
  return s.requests == 0 ? 0.0 : static_cast<double>(s.hits) / static_cast<double>(s.requests);
}

inline double byte_hit_ratio(const RunStats& s) {
  return s.bytes == 0 ? 0.0 : static_cast<double>(s.hit_bytes) / static_cast<double>(s.bytes);
}

// Unique-byte target for one labeling window.
// Fixed mode is HR-Cache: mult * cache bytes.
// Adaptive mode keeps the multiplier and changes the base to the last SIEVE
// pass's unique bytes, then clamps it to [floor_mult, ceil_mult] caches.
inline int64_t window_target_bytes(const WindowConfig& cfg, int64_t cache_bytes, int64_t pass_unique) {
  if (cache_bytes < 1) cache_bytes = 1;
  if (!cfg.adaptive) {
    return static_cast<int64_t>(cfg.mult) * cache_bytes;
  }
  int64_t base = pass_unique > 0 ? pass_unique : cache_bytes;
  if (base > (INT64_C(1) << 60) / cfg.mult) base = (INT64_C(1) << 60) / cfg.mult;
  int64_t target = static_cast<int64_t>(cfg.mult) * base;
  int64_t lo = static_cast<int64_t>(cfg.floor_mult) * cache_bytes;
  int64_t hi = static_cast<int64_t>(cfg.ceil_mult) * cache_bytes;
  if (hi < lo) hi = lo;
  if (target < lo) target = lo;
  if (target > hi) target = hi;
  return target;
}

}  // namespace hrs
