#include "hrs/learner.hpp"

#include "hrs/hazard.hpp"

#include <LightGBM/c_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

namespace hrs {
namespace {

struct Fitted {
  int64_t id = 0;
  HazardModel model;
  int64_t size = 0;
  int count = 0;
};

void check_lgbm(int status, const char* what) {
  if (status == 0) return;
  const char* msg = LGBM_GetLastError();
  std::cerr << "LightGBM " << what << " failed: " << (msg ? msg : "") << "\n";
}

int sample_threads(const WindowConfig& cfg) {
  return resolve_process_threads(cfg.process_threads);
}

int compute_threads(const WindowConfig& cfg) {
  const int pin = sample_threads(cfg);
  const int hw = resolve_compute_threads(0);
  return std::min(pin, hw);
}

template <typename Fn>
void parallel_for(int n, int threads, Fn&& body) {
  if (n <= 0) return;
  if (threads < 1) threads = 1;
  if (threads > n) threads = n;
  if (threads <= 1) {
    body(0, n);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(threads));
  const int chunk = (n + threads - 1) / threads;
  for (int t = 0; t < threads; ++t) {
    const int begin = t * chunk;
    const int end = std::min(begin + chunk, n);
    if (begin >= end) break;
    pool.emplace_back(body, begin, end);
  }
  for (auto& worker : pool) worker.join();
}

double unit_coin(uint32_t seed, int index) {
  uint32_t x = seed + static_cast<uint32_t>(index) * 0x9E3779B9u;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return static_cast<double>(x >> 8) * (1.0 / 16777216.0);
}

void label_one(std::vector<Row>& rows, std::vector<int>& oracle, const std::vector<Fitted>& fitted,
               std::vector<double>& last_time, int fit_i, int index, int64_t sampled_cache, std::mt19937* rng,
               uint32_t seed) {
  const Row& row = rows[index];
  const Fitted& self = fitted[static_cast<size_t>(fit_i)];
  if (self.count <= 1) {
    oracle[index] = 0;
    last_time[static_cast<size_t>(fit_i)] = row.time;
    return;
  }
  const double previous = last_time[static_cast<size_t>(fit_i)];
  const double mine = hazard_at(self.model, row.time - previous);
  int64_t higher = 0;
  for (int j = 0; j < static_cast<int>(fitted.size()); ++j) {
    if (j == fit_i) continue;
    if (hazard_at(fitted[static_cast<size_t>(j)].model, row.time - last_time[static_cast<size_t>(j)]) >= mine) {
      higher += fitted[static_cast<size_t>(j)].size;
      // Once higher fills the sampled cache, extra objects cannot change the
      // label: the row is averse, and the fractional remainder is unused.
      if (higher >= sampled_cache) break;
    }
  }
  int label = 0;
  if (higher + row.size <= sampled_cache) {
    label = 1;
  } else if (higher < sampled_cache && row.size > 0) {
    const double remain = static_cast<double>(sampled_cache - higher) / static_cast<double>(row.size);
    double unit = unit_coin(seed, index);
    if (rng != nullptr) {
      std::uniform_real_distribution<double> coin(0.0, 1.0);
      unit = coin(*rng);
    }
    if (unit < remain) label = 1;
  }
  oracle[index] = label;
  last_time[static_cast<size_t>(fit_i)] = row.time;
}

}  // namespace

void label_window(std::vector<Row>& rows, int64_t cache_bytes, const WindowConfig& cfg) {
  if (rows.empty() || cache_bytes < 1) return;
  std::unordered_map<int64_t, std::vector<int>> groups;
  std::unordered_map<int64_t, int64_t> sizes;
  int64_t total_bytes = 0;
  for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
    auto& g = groups[rows[i].id];
    if (g.empty()) {
      sizes[rows[i].id] = rows[i].size;
      total_bytes += rows[i].size;
    }
    g.push_back(i);
  }

  std::vector<int64_t> ids;
  ids.reserve(groups.size());
  for (const auto& [id, _] : groups) ids.push_back(id);
  std::mt19937 rng(cfg.seed + static_cast<uint32_t>(rows.size()));
  std::shuffle(ids.begin(), ids.end(), rng);

  int request_budget = cfg.label_request_budget;
  int64_t process_cap = std::numeric_limits<int64_t>::max();
  if (cfg.official_sample) {
    const OfficialBudget budget = official_budget(cache_bytes, sample_threads(cfg));
    request_budget = std::max(1, budget.sample_requests);
    process_cap = budget.max_process;
  }

  std::unordered_set<int64_t> chosen;
  int sampled_requests = 0;
  int64_t sampled_bytes = 0;
  for (int64_t id : ids) {
    const int count = static_cast<int>(groups[id].size());
    if (!cfg.official_sample && static_cast<int>(chosen.size()) >= cfg.label_object_budget) break;
    if (sampled_requests + count > request_budget) continue;
    const int64_t potential = static_cast<int64_t>(sampled_requests) + count;
    if (potential * static_cast<int64_t>(chosen.size() + 1) > process_cap) continue;
    chosen.insert(id);
    sampled_requests += count;
    sampled_bytes += sizes[id];
  }
  if (chosen.empty()) return;

  const double rate = total_bytes > 0 ? static_cast<double>(sampled_bytes) / static_cast<double>(total_bytes) : 1.0;
  int64_t sampled_cache = static_cast<int64_t>(static_cast<double>(cache_bytes) * rate);
  if (sampled_cache < 1) sampled_cache = 1;

  const double horizon = rows.back().time;
  std::vector<int64_t> chosen_ids;
  chosen_ids.reserve(chosen.size());
  for (int64_t id : chosen) chosen_ids.push_back(id);
  std::vector<Fitted> fitted(chosen_ids.size());
  std::vector<std::vector<double>> times(chosen_ids.size());
  std::unordered_map<int64_t, int> fit_at;
  fit_at.reserve(chosen.size() * 2);
  for (size_t i = 0; i < chosen_ids.size(); ++i) {
    const int64_t id = chosen_ids[i];
    times[i].reserve(groups[id].size());
    for (int index : groups[id]) times[i].push_back(rows[index].time);
    fitted[i].id = id;
    fitted[i].size = sizes[id];
    fitted[i].count = static_cast<int>(groups[id].size());
    fit_at.emplace(id, static_cast<int>(i));
  }
  const int workers = cfg.official_sample ? compute_threads(cfg) : 1;
  parallel_for(static_cast<int>(fitted.size()), workers, [&](int begin, int end) {
    for (int i = begin; i < end; ++i) {
      fitted[static_cast<size_t>(i)].model = fit_hazard(times[static_cast<size_t>(i)], horizon, true);
    }
  });

  std::vector<int> chosen_rows;
  std::vector<int> chosen_fits;
  chosen_rows.reserve(static_cast<size_t>(sampled_requests));
  chosen_fits.reserve(static_cast<size_t>(sampled_requests));
  for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
    const auto at = fit_at.find(rows[i].id);
    if (at == fit_at.end()) continue;
    chosen_rows.push_back(i);
    chosen_fits.push_back(at->second);
  }

  std::vector<int> oracle(rows.size(), 0);
  auto label_span = [&](int begin, int end, std::vector<double> last_time, std::mt19937* rng_ptr) {
    for (int k = begin; k < end; ++k) {
      label_one(rows, oracle, fitted, last_time, chosen_fits[static_cast<size_t>(k)], chosen_rows[static_cast<size_t>(k)],
                sampled_cache, rng_ptr, cfg.seed);
    }
  };

  int thread_count = cfg.official_sample ? compute_threads(cfg) : 1;
  if (thread_count > static_cast<int>(chosen_rows.size())) thread_count = static_cast<int>(chosen_rows.size());
  if (!cfg.official_sample || thread_count <= 1) {
    label_span(0, static_cast<int>(chosen_rows.size()), std::vector<double>(fitted.size(), 0.0),
               cfg.official_sample ? nullptr : &rng);
  } else {
    std::vector<std::thread> pool;
    const int chunk = (static_cast<int>(chosen_rows.size()) + thread_count - 1) / thread_count;
    pool.reserve(static_cast<size_t>(thread_count));
    for (int t = 0; t < thread_count; ++t) {
      const int begin = t * chunk;
      const int end = std::min(begin + chunk, static_cast<int>(chosen_rows.size()));
      if (begin >= end) break;
      std::vector<double> prefix(fitted.size(), 0.0);
      for (int k = 0; k < begin; ++k) {
        prefix[static_cast<size_t>(chosen_fits[static_cast<size_t>(k)])] =
            rows[chosen_rows[static_cast<size_t>(k)]].time;
      }
      pool.emplace_back(label_span, begin, end, std::move(prefix), nullptr);
    }
    for (auto& worker : pool) worker.join();
  }

  // Look back one request. The public walk overwrites labels in place, so the
  // last request reads the second oracle rather than the original first one.
  // The default path leaves that last request cache-averse.
  for (const auto& [id, indexes] : groups) {
    (void)id;
    if (indexes.empty() || !chosen.count(rows[indexes.front()].id)) continue;
    if (!cfg.official_sample || cfg.paper_label) {
      for (size_t k = 0; k + 1 < indexes.size(); ++k) {
        rows[indexes[k]].label = oracle[indexes[k + 1]];
      }
      rows[indexes.back()].label = 0;
      continue;
    }
    std::vector<int> original(indexes.size());
    for (size_t k = 0; k < indexes.size(); ++k) original[k] = oracle[indexes[k]];
    for (size_t k = 0; k < indexes.size(); ++k) {
      rows[indexes[k]].label = official_lookahead_label(original.data(), static_cast<int>(original.size()),
                                                        static_cast<int>(k));
    }
  }
}

std::vector<float> size_instance_weights(const std::vector<double>& sizes, double* cap_bytes) {
  const size_t n = sizes.size();
  if (cap_bytes != nullptr) *cap_bytes = 0;
  if (n == 0) return {};

  // A missing or zero size still has to stay a positive weight. One byte is
  // the smallest object the trace format can describe.
  std::vector<double> clipped(n);
  for (size_t i = 0; i < n; ++i) clipped[i] = sizes[i] > 0 && std::isfinite(sizes[i]) ? sizes[i] : 1.0;
  std::vector<double> ordered = clipped;
  std::sort(ordered.begin(), ordered.end());
  const double median = ordered[n / 2];
  const double cap = 8.0 * median;
  if (cap_bytes != nullptr) *cap_bytes = cap;

  double sum = 0;
  for (size_t i = 0; i < n; ++i) {
    if (clipped[i] > cap) clipped[i] = cap;
    sum += clipped[i];
  }
  std::vector<float> weights(n, 1.f);
  if (!(sum > 0) || !std::isfinite(sum)) return weights;
  const double mean = sum / static_cast<double>(n);
  for (size_t i = 0; i < n; ++i) {
    const double weight = clipped[i] / mean;
    if (std::isfinite(weight) && weight > 0) weights[i] = static_cast<float>(weight);
  }
  return weights;
}

Learner::Learner(int64_t cache_bytes, WindowConfig cfg) : cache_bytes_(cache_bytes), cfg_(cfg) {}

Learner::~Learner() {
  if (fast_config_ != nullptr) {
    LGBM_FastConfigFree(static_cast<FastConfigHandle>(fast_config_));
    fast_config_ = nullptr;
  }
  if (booster_ != nullptr) {
    LGBM_BoosterFree(static_cast<BoosterHandle>(booster_));
  }
  if (dataset_ != nullptr) {
    LGBM_DatasetFree(static_cast<DatasetHandle>(dataset_));
  }
}

void Learner::bind_fast_config() {
  if (fast_config_ != nullptr) {
    LGBM_FastConfigFree(static_cast<FastConfigHandle>(fast_config_));
    fast_config_ = nullptr;
  }
  if (booster_ == nullptr) return;
  FastConfigHandle cfg = nullptr;
  const int status = LGBM_BoosterPredictForMatSingleRowFastInit(
      static_cast<BoosterHandle>(booster_), C_API_PREDICT_NORMAL, 0, -1, C_API_DTYPE_FLOAT64, kFeatures,
      "num_threads=1", &cfg);
  if (status == 0) fast_config_ = cfg;
}

void Learner::touch(Meta& meta, double time, int64_t size) {
  global_decay_ = global_decay_ * kDecay + 1.0;
  meta.decayed = meta.decayed * kDecay + 1.0;
  const bool seen_before = meta.seen;
  const bool seen_in_this_window = meta.epoch == window_epoch_;
  if (!seen_before) {
    meta.features.fill(kMissingDelta);
    meta.seen = true;
  } else if (append_inter_request_gap(seen_before, cfg_.official_sample, seen_in_this_window)) {
    for (int i = 0; i < kNewestDelta; ++i) meta.features[i] = meta.features[i + 1];
    meta.features[kNewestDelta] = time - meta.last_time;
  }
  meta.epoch = window_epoch_;
  meta.last_time = time;
  meta.features[kFeatures - 2] = static_cast<double>(size);
  meta.features[kFeatures - 1] = global_decay_ == 0 ? 0 : meta.decayed / global_decay_;
}

double Learner::predict(const FeatureVec& features) {
  const auto start = std::chrono::steady_clock::now();
  double result = 0;
  int64_t out_len = 0;
  ++predict_calls_;
  int status = -1;
  if (fast_config_ != nullptr) {
    status = LGBM_BoosterPredictForMatSingleRowFast(static_cast<FastConfigHandle>(fast_config_), features.data(),
                                                    &out_len, &result);
  } else {
    status = LGBM_BoosterPredictForMatSingleRow(
        static_cast<BoosterHandle>(booster_), features.data(), C_API_DTYPE_FLOAT64, kFeatures, 1,
        C_API_PREDICT_NORMAL, 0, -1, "", &out_len, &result);
  }
  predict_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (status != 0) {
    check_lgbm(status, "predict");
    return 0;
  }
  return result;
}

void Learner::remember_labeled_rows() {
  const OfficialBudget budget = official_budget(cache_bytes_, sample_threads(cfg_));
  if (static_cast<int>(memory_labels_.size()) != budget.max_rows) {
    memory_features_.assign(static_cast<size_t>(budget.max_rows), FeatureVec{});
    memory_labels_.assign(static_cast<size_t>(budget.max_rows), 0.f);
    memory_pos_ = 0;
    memory_full_ = false;
  }
  // Sizes are stored only for the size-weight experiment. The label buffer
  // above is unchanged when the flag is off.
  if (cfg_.size_weight && static_cast<int>(memory_sizes_.size()) != budget.max_rows) {
    memory_sizes_.assign(static_cast<size_t>(budget.max_rows), 0.0);
  }
  for (const Row& row : rows_) {
    if (row.label < 0) continue;
    memory_features_[static_cast<size_t>(memory_pos_)] = row.features;
    memory_labels_[static_cast<size_t>(memory_pos_)] = static_cast<float>(row.label);
    if (cfg_.size_weight) memory_sizes_[static_cast<size_t>(memory_pos_)] = static_cast<double>(row.size);
    ++memory_pos_;
    if (memory_pos_ == budget.max_rows) {
      memory_pos_ = 0;
      memory_full_ = true;
    }
  }
}

void Learner::train() {
  const auto start = std::chrono::steady_clock::now();
  auto finish_window = [&]() {
    rows_.clear();
    window_sizes_.clear();
    unique_bytes_ = 0;
    if (cfg_.official_sample) ++window_epoch_;
    train_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };

  label_window(rows_, cache_bytes_, cfg_);
  int window_sampled = 0;
  int window_positive = 0;
  for (const Row& row : rows_) {
    if (row.label < 0) continue;
    ++window_sampled;
    if (row.label > 0) ++window_positive;
  }
  if (cfg_.adaptive_threshold && window_sampled > 0) {
    cfg_.threshold = static_cast<double>(window_positive) / static_cast<double>(window_sampled);
  }
  if (cfg_.official_sample) remember_labeled_rows();

  std::vector<double> data;
  std::vector<float> labels;
  std::vector<double> trained_sizes;
  if (cfg_.official_sample) {
    const int actual = memory_full_ ? static_cast<int>(memory_labels_.size()) : memory_pos_;
    data.resize(static_cast<size_t>(actual) * kFeatures);
    labels.resize(static_cast<size_t>(actual));
    if (cfg_.size_weight) trained_sizes.resize(static_cast<size_t>(actual));
    for (int i = 0; i < actual; ++i) {
      std::memcpy(data.data() + static_cast<size_t>(i) * kFeatures, memory_features_[static_cast<size_t>(i)].data(),
                  sizeof(double) * static_cast<size_t>(kFeatures));
      labels[static_cast<size_t>(i)] = memory_labels_[static_cast<size_t>(i)];
      if (cfg_.size_weight) trained_sizes[static_cast<size_t>(i)] = memory_sizes_[static_cast<size_t>(i)];
    }
  } else {
    std::vector<int> use;
    for (int i = 0; i < static_cast<int>(rows_.size()); ++i) {
      if (rows_[i].label >= 0) use.push_back(i);
    }
    data.resize(use.size() * kFeatures);
    labels.resize(use.size());
    if (cfg_.size_weight) trained_sizes.resize(use.size());
    for (size_t r = 0; r < use.size(); ++r) {
      const Row& row = rows_[use[r]];
      for (int c = 0; c < kFeatures; ++c) data[r * kFeatures + c] = row.features[c];
      labels[r] = static_cast<float>(row.label);
      if (cfg_.size_weight) trained_sizes[r] = static_cast<double>(row.size);
    }
  }

  int positives = 0;
  int negatives = 0;
  for (float label : labels) {
    if (label >= 0.5f) ++positives;
    else ++negatives;
  }
  if (labels.size() < 32 || positives == 0 || negatives == 0) {
    if (cfg_.official_sample) {
      std::cerr << "hr skipped training, rows " << labels.size() << " positive " << positives << "\n" << std::flush;
    }
    finish_window();
    return;
  }

  DatasetHandle dataset = nullptr;
  BoosterHandle booster = nullptr;
  const char* dataset_params = cfg_.official_sample ? "max_bin=255" : "max_bin=255 min_data_in_bin=1";
  int status = LGBM_DatasetCreateFromMat(data.data(), C_API_DTYPE_FLOAT64, static_cast<int64_t>(labels.size()),
                                         kFeatures, 1, dataset_params, nullptr, &dataset);
  if (status != 0) {
    check_lgbm(status, "dataset");
    finish_window();
    return;
  }
  status = LGBM_DatasetSetField(dataset, "label", labels.data(), static_cast<int64_t>(labels.size()), C_API_DTYPE_FLOAT32);
  if (status != 0) {
    check_lgbm(status, "labels");
    LGBM_DatasetFree(dataset);
    finish_window();
    return;
  }
  // The weight field is set only for this experiment. Revision 3 never
  // passes it, so those trees stay on LightGBM's default weight of 1.
  double size_cap = 0;
  std::vector<float> weights;
  if (cfg_.size_weight) {
    weights = size_instance_weights(trained_sizes, &size_cap);
    if (weights.size() != labels.size()) {
      std::cerr << "size weights do not match the training rows\n";
      LGBM_DatasetFree(dataset);
      finish_window();
      return;
    }
    status = LGBM_DatasetSetField(dataset, "weight", weights.data(), static_cast<int64_t>(weights.size()),
                                  C_API_DTYPE_FLOAT32);
    if (status != 0) {
      check_lgbm(status, "weights");
      LGBM_DatasetFree(dataset);
      finish_window();
      return;
    }
  }
  const int train_threads = compute_threads(cfg_);
  std::string params =
      "force_row_wise=true boosting_type=gbdt objective=binary learning_rate=0.1 num_leaves=32 "
      "max_depth=50 min_data_in_leaf=0 verbosity=-1 deterministic=true num_threads=" +
      std::to_string(train_threads);
  if (!cfg_.official_sample) params += " seed=" + std::to_string(cfg_.seed);
  status = LGBM_BoosterCreate(dataset, params.c_str(), &booster);
  if (status != 0) {
    check_lgbm(status, "booster");
    LGBM_DatasetFree(dataset);
    finish_window();
    return;
  }
  for (int i = 0; i < cfg_.trees; ++i) {
    int finished = 0;
    status = LGBM_BoosterUpdateOneIter(booster, &finished);
    if (status != 0) {
      check_lgbm(status, "train");
      break;
    }
    if (finished) break;
  }

  if (fast_config_ != nullptr) {
    LGBM_FastConfigFree(static_cast<FastConfigHandle>(fast_config_));
    fast_config_ = nullptr;
  }
  if (booster_ != nullptr) LGBM_BoosterFree(static_cast<BoosterHandle>(booster_));
  if (dataset_ != nullptr) LGBM_DatasetFree(static_cast<DatasetHandle>(dataset_));
  booster_ = booster;
  dataset_ = dataset;
  bind_fast_config();
  ready_ = true;
  ++trainings_;
  if (cfg_.official_sample) {
    std::cerr << "hr trained " << trainings_ << " on " << labels.size() << " rows, " << positives
              << " positive, window " << window_sampled << " sampled, " << window_positive << " positive";
    if (cfg_.size_weight) std::cerr << ", size cap " << static_cast<long long>(std::llround(size_cap));
    if (cfg_.adaptive_threshold) std::cerr << ", threshold " << cfg_.threshold;
    std::cerr << ", " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << "s\n"
              << std::flush;
  }
  finish_window();
}

void Learner::remember_feature_id(int64_t id, bool seen_before) {
  if (seen_before) {
    auto at = recent_at_.find(id);
    if (at != recent_at_.end()) {
      recent_.splice(recent_.begin(), recent_, at->second);
    } else {
      recent_.push_front(id);
      recent_at_[id] = recent_.begin();
    }
  } else {
    recent_.push_front(id);
    recent_at_[id] = recent_.begin();
  }
  const int cap = std::max(1, official_budget(cache_bytes_, sample_threads(cfg_)).max_rows);
  while (static_cast<int>(metas_.size()) > cap && recent_.size() > 1) {
    const int64_t old = recent_.back();
    recent_.pop_back();
    recent_at_.erase(old);
    metas_.erase(old);
  }
}

Decision Learner::observe(int64_t id, double time, int64_t size, int64_t pass_unique, bool resident) {
  if (rows_.empty()) {
    const int hint = std::max(1024, std::min(cfg_.min_requests, 1 << 20));
    rows_.reserve(static_cast<size_t>(hint));
  }
  Meta& meta = metas_[id];
  const bool seen_before = meta.seen;
  touch(meta, time, size);
  if (cfg_.cap_features) remember_feature_id(id, seen_before);

  Row row;
  row.id = id;
  row.time = time;
  row.size = size;
  row.features = meta.features;
  row.label = -1;  // unchosen until label_window rewrites chosen rows
  rows_.push_back(row);
  if (!window_sizes_.count(id)) {
    window_sizes_[id] = size;
    unique_bytes_ += size;
  }

  Decision decision;
  decision.seen_before = seen_before;
  decision.reuse = meta.features[kFeatures - 1];
  if (ready_) {
    double p = meta.last_score;
    // Hits keep SIEVE's bit flip. Re-scoring them does not change admission
    // and is the bulk of HRS CPU. A resident that has never been scored
    // (warmup insert, then the first model appears) is scored once.
    if (cfg_.score_hits || !resident || !meta.has_score) {
      p = predict(meta.features);
      meta.last_score = p;
      meta.has_score = true;
    }
    decision.model_ready = true;
    decision.friendly = p >= cfg_.threshold;
    decision.score = p;
  }

  const int64_t target = window_target_bytes(cfg_, cache_bytes_, pass_unique);
  const bool enough_bytes = unique_bytes_ >= target;
  const bool enough_requests = static_cast<int>(rows_.size()) >= cfg_.min_requests;
  const bool forced = static_cast<int>(rows_.size()) >= cfg_.max_requests;
  if ((enough_requests && enough_bytes) || forced) {
    if (cfg_.official_sample) {
      std::cerr << "hr labeling " << rows_.size() << " requests, " << window_sizes_.size() << " objects\n"
                << std::flush;
    }
    train();
  }
  return decision;
}

}  // namespace hrs
