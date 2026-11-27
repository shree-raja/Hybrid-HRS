#pragma once

#include "hrs/common.hpp"

#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace hrs {

struct Row {
  int64_t id = 0;
  double time = 0;
  int64_t size = 0;
  FeatureVec features{};
  int label = 0;
};

// Online features, labeling window, and LightGBM classifier. Training
// finishes before the next request. official_sample uses the public HR-Cache
// row cap and rolling training buffer.
class Learner {
 public:
  Learner(int64_t cache_bytes, WindowConfig cfg);

  Decision observe(int64_t id, double time, int64_t size, int64_t pass_unique, bool resident = false);
  bool model_ready() const { return ready_; }
  int feature_ids() const { return static_cast<int>(metas_.size()); }
  int trainings() const { return trainings_; }
  double train_seconds() const { return train_seconds_; }
  double predict_seconds() const { return predict_seconds_; }
  uint64_t predict_calls() const { return predict_calls_; }
  const WindowConfig& config() const { return cfg_; }

  ~Learner();
  Learner(const Learner&) = delete;
  Learner& operator=(const Learner&) = delete;

 private:
  struct Meta {
    FeatureVec features{};
    double decayed = 0;
    double last_time = 0;
    double last_score = -1;
    bool seen = false;
    bool has_score = false;
    uint32_t epoch = 0;
  };

  void touch(Meta& meta, double time, int64_t size);
  void remember_feature_id(int64_t id, bool seen_before);
  void train();
  void remember_labeled_rows();
  void bind_fast_config();
  double predict(const FeatureVec& features);

  int64_t cache_bytes_;
  WindowConfig cfg_;
  std::unordered_map<int64_t, Meta> metas_;
  // Most-recently requested id at the front. Used only when cap_features is
  // on, so a revision-3 run does not allocate it.
  std::list<int64_t> recent_;
  std::unordered_map<int64_t, std::list<int64_t>::iterator> recent_at_;
  std::vector<Row> rows_;
  std::unordered_map<int64_t, int64_t> window_sizes_;
  int64_t unique_bytes_ = 0;
  std::vector<FeatureVec> memory_features_;
  std::vector<float> memory_labels_;
  // Raw object sizes aligned with the rolling buffer. Used only when
  // size_weight is on, and only so a later window can recompute weights
  // over the rows that are actually trained.
  std::vector<double> memory_sizes_;
  int memory_pos_ = 0;
  bool memory_full_ = false;
  uint32_t window_epoch_ = 1;
  double global_decay_ = 0;
  bool ready_ = false;
  int trainings_ = 0;
  double train_seconds_ = 0;
  double predict_seconds_ = 0;
  uint64_t predict_calls_ = 0;
  void* booster_ = nullptr;
  void* dataset_ = nullptr;
  void* fast_config_ = nullptr;
};

void label_window(std::vector<Row>& rows, int64_t cache_bytes, const WindowConfig& cfg);

// One LightGBM instance weight per size. A non-positive size counts as one
// byte. The cap is eight times the upper median (sorted[n/2]) of those
// sizes. Each weight is min(size, cap) / mean(clipped sizes), so the mean
// weight is 1 and one huge object cannot outweigh a typical object by more
// than that cap. cap_bytes, when not null, receives the cap. An empty input
// returns an empty vector.
std::vector<float> size_instance_weights(const std::vector<double>& sizes, double* cap_bytes);

}  // namespace hrs
