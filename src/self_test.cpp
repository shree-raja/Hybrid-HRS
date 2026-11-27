#include "hrs/cache.hpp"
#include "hrs/common.hpp"
#include "hrs/hazard.hpp"
#include "hrs/learner.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <string>

namespace {

int failures = 0;

void expect(bool cond, const std::string& message) {
  if (cond) return;
  std::cerr << "FAIL " << message << "\n";
  ++failures;
}

std::set<int64_t> id_set(hrs::Cache& cache) {
  auto ids = cache.ids();
  return std::set<int64_t>(ids.begin(), ids.end());
}

void test_window_math() {
  hrs::WindowConfig cfg;
  cfg.adaptive = false;
  cfg.mult = 3;
  expect(hrs::window_target_bytes(cfg, 1000, 50) == 3000, "fixed window is 3B");
  cfg.adaptive = true;
  cfg.floor_mult = 1;
  cfg.ceil_mult = 8;
  expect(hrs::window_target_bytes(cfg, 1000, 1000) == 3000, "adaptive matches 3B when a pass sees one cache");
  expect(hrs::window_target_bytes(cfg, 1000, 100) == 1000, "adaptive floor is one cache");
  expect(hrs::window_target_bytes(cfg, 1000, 10000) == 8000, "adaptive ceiling is eight caches");
  const hrs::OfficialBudget budget = hrs::official_budget(1073741824, 1);
  expect(budget.max_rows == 122016, "official row cap at 1 GiB is 122016");
  expect(budget.sample_requests == 61008, "official per-window sample is half the row cap");
  expect(budget.max_process == 10000000, "one thread allows 10M hazard products");
  expect(!hrs::append_inter_request_gap(false, true, false), "a first sighting has no gap");
  expect(hrs::append_inter_request_gap(true, true, true), "a repeat inside the window appends a gap");
  expect(!hrs::append_inter_request_gap(true, true, false), "official keeps the prior window's deltas");
  expect(hrs::append_inter_request_gap(true, false, false), "the default path appends the cross-window gap");
}

void test_official_labels() {
  std::vector<hrs::Row> rows;
  for (int i = 0; i < 3; ++i) {
    hrs::Row row;
    row.id = 1;
    row.time = static_cast<double>(i);
    row.size = 1;
    row.label = -1;
    rows.push_back(row);
  }
  hrs::Row once;
  once.id = 2;
  once.time = 3;
  once.size = 1;
  once.label = -1;
  rows.push_back(once);

  hrs::WindowConfig paper = hrs::WindowConfig{};
  paper.label_request_budget = 100;
  paper.label_object_budget = 10;
  paper.seed = 1;
  auto paper_rows = rows;
  hrs::label_window(paper_rows, 10, paper);
  expect(paper_rows[2].label == 0, "paper-style last label is cache-averse");
  expect(paper_rows[3].label == 0, "a one-shot object is cache-averse");

  hrs::WindowConfig official = paper;
  official.official_sample = true;
  official.process_threads = 1;
  auto one = rows;
  auto many = rows;
  hrs::label_window(one, 10, official);
  official.process_threads = 4;
  hrs::label_window(many, 10, official);
  bool same = true;
  for (size_t i = 0; i < one.size(); ++i) same = same && one[i].label == many[i].label;
  expect(same, "official labels do not depend on the thread count");
  expect(one[2].label == 1, "official lookback keeps a friendly label on the last row");
  expect(one[0].label == 1, "lookback keeps the following friendly oracle");
  expect(one[3].label == 0, "official one-shot object stays cache-averse");
  const int pair[] = {0, 1};
  expect(hrs::official_lookahead_label(pair, 2, 0) == 1, "a pair keeps the second oracle on the first row");
  expect(hrs::official_lookahead_label(pair, 2, 1) == 1, "a pair duplicates the second oracle onto the last row");
  const int four[] = {0, 1, 0, 1};
  expect(hrs::official_lookahead_label(four, 4, 0) == 1, "lookback shifts the second oracle forward");
  expect(hrs::official_lookahead_label(four, 4, 1) == 0, "lookback shifts the third oracle forward");
  expect(hrs::official_lookahead_label(four, 4, 2) == 1, "lookback shifts the fourth oracle forward");
  expect(hrs::official_lookahead_label(four, 4, 3) == 1, "the last row reads the overwritten first label");
  const int single[] = {1};
  expect(hrs::official_lookahead_label(single, 1, 0) == 0, "a one-shot official label stays cache-averse");
}

void test_hazard() {
  // Two gaps, 1 and 2, then the estimator's own censoring and kernel.
  hrs::HazardModel model = hrs::fit_hazard({0.0, 1.0}, 3.0, true);
  const double value = hrs::hazard_at(model, 1.0);
  expect(std::isfinite(value) && value >= 0.0, "hazard is finite and non-negative");
  expect(value > 0.05 && value < 1.0, "hazard at the first gap is inside (0.05, 1)");
  expect(std::abs(model.inv_bandwidth * model.bandwidth - 1.0) < 1e-12, "cached inverse matches bandwidth");
  expect(std::abs(model.kernel_scale - 0.75 * model.inv_bandwidth) < 1e-12, "cached kernel scale is 3/4 over bandwidth");
}

void test_sieve_hand() {
  auto cache = hrs::make_cache("sieve", 3);
  hrs::Decision none;
  const int64_t seq[] = {1, 2, 3, 4, 2, 5};
  bool hits[6];
  for (int i = 0; i < 6; ++i) hits[i] = cache->on_request(seq[i], 1, none);
  expect(!hits[0] && !hits[1] && !hits[2] && !hits[3], "first four sieve requests miss");
  expect(hits[4], "B is still cached and hits");
  expect(!hits[5], "E misses");
  auto ids = id_set(*cache);
  expect(ids.count(5) && ids.count(4) && ids.count(2), "sieve keeps E, D, B");
  expect(!ids.count(1) && !ids.count(3), "sieve has evicted A and C");
  expect(cache->consistent(), "sieve stays consistent");
  expect(cache->occupied() == 3, "sieve is full");
}

void test_gate() {
  hrs::CacheOptions opt;
  auto averse = hrs::make_cache("hrs", 3, opt);
  auto friendly = hrs::make_cache("hrs", 3, opt);
  hrs::Decision bad{true, false};
  hrs::Decision good{true, true};
  for (int64_t id = 1; id <= 3; ++id) {
    averse->on_request(id, 1, bad);
    friendly->on_request(id, 1, good);
  }
  averse->on_request(1, 1, bad);
  friendly->on_request(1, 1, good);
  averse->on_request(4, 1, bad);
  friendly->on_request(4, 1, good);
  auto averse_ids = id_set(*averse);
  auto friendly_ids = id_set(*friendly);
  expect(!averse_ids.count(1), "an averse hit does not buy a survival pass");
  expect(friendly_ids.count(1), "a friendly hit keeps the object for one pass");
  expect(!friendly_ids.count(2), "the friendly hand evicts the next clear object");
  expect(averse->consistent() && friendly->consistent(), "gated caches stay consistent");
}

void test_policies_respect_capacity() {
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> id_dist(0, 40);
  std::uniform_int_distribution<int> size_dist(1, 30);
  const char* policies[] = {"lru", "fifo", "lfu", "sieve", "clock", "hr", "hrs", "hr-sieve-q"};
  for (const char* policy : policies) {
    auto cache = hrs::make_cache(policy, 100);
    expect(cache != nullptr, std::string("policy exists: ") + policy);
    hrs::Decision decision{true, false};
    for (int i = 0; i < 1500; ++i) {
      if (i % 5 == 0) decision.friendly = !decision.friendly;
      cache->on_request(id_dist(rng), size_dist(rng), decision);
      if (!cache->consistent() || cache->occupied() > cache->capacity()) {
        expect(false, std::string("capacity broken for ") + policy);
        break;
      }
    }
    cache->on_request(999, 1000, decision);
    expect(cache->consistent(), std::string("oversized request keeps ") + policy + " consistent");
    expect(id_set(*cache).count(999) == 0, std::string("oversized object is not stored by ") + policy);
  }
}

void test_size_weights_clip_a_huge_object() {
  std::vector<double> sizes(100, 10.0);
  sizes.push_back(1.0e12);
  double cap = -1;
  const auto weights = hrs::size_instance_weights(sizes, &cap);
  expect(weights.size() == 101, "one size weight per training row");
  expect(cap == 80.0, "size cap is eight times the upper median");
  double sum = 0;
  bool finite = true;
  for (float weight : weights) {
    finite = finite && std::isfinite(weight) && weight > 0;
    sum += static_cast<double>(weight);
  }
  expect(finite, "size weights are finite and positive");
  expect(std::abs(sum / 101.0 - 1.0) < 1e-5, "mean size weight is 1");
  expect(std::abs(static_cast<double>(weights.back()) / static_cast<double>(weights.front()) - 8.0) < 1e-4,
         "a huge object counts as eight median objects");

  std::vector<double> equal(16, 4096.0);
  double equal_cap = 0;
  const auto flat = hrs::size_instance_weights(equal, &equal_cap);
  bool ones = flat.size() == 16;
  for (float weight : flat) ones = ones && weight == 1.f;
  expect(ones, "equal sizes train at weight 1");
  expect(equal_cap == 8.0 * 4096.0, "equal-size cap is eight times that size");

  std::vector<double> zeros(8, 0.0);
  const auto zero_weights = hrs::size_instance_weights(zeros, nullptr);
  bool unit = zero_weights.size() == 8;
  for (float weight : zero_weights) unit = unit && weight == 1.f;
  expect(unit, "a non-positive size counts as one byte");
  expect(hrs::size_instance_weights({}, nullptr).empty(), "no rows means no weights");
}

void test_size_weighted_learner_trains() {
  hrs::WindowConfig cfg;
  cfg.adaptive = false;
  cfg.mult = 1;
  cfg.min_requests = 40;
  cfg.max_requests = 500;
  cfg.label_request_budget = 500;
  cfg.label_object_budget = 100;
  cfg.seed = 3;
  cfg.size_weight = true;
  hrs::Learner learner(4, cfg);
  hrs::Decision last;
  for (int i = 0; i < 240; ++i) {
    const int64_t id = (i % 2 == 0) ? (i % 3) : (1000 + i);
    const int64_t size = id < 3 ? 100 : 1;
    last = learner.observe(id, static_cast<double>(i), size, 4);
  }
  expect(learner.trainings() >= 1, "size-weighted learner trains at least one window");
  expect(learner.model_ready(), "size-weighted model is ready after a mixed window");
  expect(last.model_ready, "size-weighted requests still receive a score");
}

void test_ghost_reentry_gets_one_pass() {
  hrs::CacheOptions opt;
  opt.gate = false;
  opt.nursery = false;
  opt.friendly_sticks = 1;
  opt.admit = 1;
  opt.ghost = true;
  hrs::Decision good{true, true};
  hrs::Decision bad{true, false};

  auto cache = hrs::make_cache("hrs", 2, opt);
  expect(!cache->on_request(1, 1, good), "ghost A misses");
  expect(!cache->on_request(2, 1, good), "ghost B misses");
  expect(!cache->on_request(3, 1, good), "ghost C misses and needs a slot");
  auto evicted = id_set(*cache);
  expect(!evicted.count(1) && evicted.count(2) && evicted.count(3), "the oldest object is the one remembered");
  expect(!cache->on_request(1, 1, bad), "a remembered object scored below 0.15 is still refused");
  expect(!id_set(*cache).count(1) && cache->occupied() == 2, "a refused re-entry stays out of the byte cache");

  expect(!cache->on_request(1, 1, good), "a friendly re-entry is admitted");
  expect(id_set(*cache).count(1), "the friendly re-entry occupies a slot");
  expect(!cache->on_request(4, 1, good), "the next friendly miss needs a slot");
  expect(id_set(*cache).count(1), "the re-entry's pass survives that eviction");
  expect(!cache->on_request(5, 1, good), "one more miss spends the re-entry pass on someone else");
  expect(id_set(*cache).count(1), "the re-entry is still cached after that miss");
  expect(cache->consistent() && cache->occupied() == 2, "ghost cache stays full");

  hrs::CacheOptions plain = opt;
  plain.ghost = false;
  auto off = hrs::make_cache("hrs", 2, plain);
  off->on_request(1, 1, good);
  off->on_request(2, 1, good);
  off->on_request(3, 1, good);
  off->on_request(1, 1, good);
  off->on_request(4, 1, good);
  off->on_request(5, 1, good);
  expect(!id_set(*off).count(1), "without the ghost the same re-entry is evicted");
  expect(off->consistent() && off->occupied() == 2, "plain cache stays full");
}

void test_score_admit_keeps_the_higher_resident() {
  hrs::CacheOptions opt;
  opt.gate = false;
  opt.nursery = false;
  opt.friendly_sticks = 1;
  opt.admit = 1;
  opt.score_admit = true;
  hrs::Decision high{true, true, false, 0.9};
  hrs::Decision low{true, true, false, 0.2};
  hrs::Decision higher{true, true, false, 0.95};
  hrs::Decision bad{true, false, false, 0.05};
  hrs::Decision cold;

  auto cache = hrs::make_cache("hrs", 2, opt);
  expect(!cache->on_request(1, 1, high), "high A misses");
  expect(!cache->on_request(2, 1, high), "high B misses");
  expect(!cache->on_request(3, 1, low), "a weaker friendly miss does not evict a stronger resident");
  auto ids = id_set(*cache);
  expect(ids.count(1) && ids.count(2) && !ids.count(3), "both higher residents stay");
  expect(!cache->on_request(4, 1, bad), "a miss below 0.15 is still refused");
  expect(!id_set(*cache).count(4), "the refused miss stays out");
  expect(!cache->on_request(5, 1, higher), "a stronger friendly miss is admitted");
  ids = id_set(*cache);
  expect(ids.count(5) && !ids.count(1), "the stronger newcomer replaces the oldest resident");
  expect(cache->consistent() && cache->occupied() == 2, "score-admit cache stays full");

  hrs::CacheOptions plain = opt;
  plain.score_admit = false;
  auto off = hrs::make_cache("hrs", 2, plain);
  off->on_request(1, 1, high);
  off->on_request(2, 1, high);
  expect(!off->on_request(3, 1, low), "without the rule the weaker miss is admitted");
  expect(id_set(*off).count(3), "the weaker object enters when the comparison is off");

  auto unscored = hrs::make_cache("hrs", 2, opt);
  unscored->on_request(1, 1, cold);
  unscored->on_request(2, 1, cold);
  expect(!unscored->on_request(3, 1, low), "an unscored resident does not block a friendly miss");
  expect(id_set(*unscored).count(3), "the friendly miss enters against an unscored victim");
}

void test_feature_cap_drops_the_least_recent_id() {
  hrs::WindowConfig cfg;
  cfg.official_sample = true;
  cfg.process_threads = 1;
  cfg.cap_features = true;
  cfg.min_requests = 100000000;
  cfg.max_requests = 100000000;
  cfg.adaptive = false;
  const int cap = hrs::official_budget(64, 1).max_rows;
  expect(cap == 100000, "small-cache feature cap is the row-cap floor");
  hrs::Learner learner(64, cfg);
  for (int i = 0; i < cap; ++i) learner.observe(i, static_cast<double>(i), 1, 64);
  expect(learner.feature_ids() == cap, "the feature table fills to the cap");
  learner.observe(0, static_cast<double>(cap), 1, 64);
  learner.observe(cap, static_cast<double>(cap + 1), 1, 64);
  expect(learner.feature_ids() == cap, "the feature table stays at the cap");
  hrs::Decision dropped = learner.observe(1, static_cast<double>(cap + 2), 1, 64);
  expect(!dropped.seen_before, "the least-recent id is forgotten");
  hrs::Decision kept = learner.observe(0, static_cast<double>(cap + 3), 1, 64);
  expect(kept.seen_before, "a refreshed id stays in the feature table");
  expect(learner.feature_ids() == cap, "forgetting an id does not grow the table");
}

void test_process_threads_are_pinned() {
  expect(hrs::resolve_process_threads(0) == 1, "an unset thread count is the pin, not the machine");
  expect(hrs::resolve_process_threads(-3) == 1, "a negative thread count is the pin");
  expect(hrs::resolve_process_threads(4) == 4, "an explicit thread count is kept");
  const hrs::OfficialBudget one = hrs::official_budget(1 << 30, 0);
  const hrs::OfficialBudget four = hrs::official_budget(1 << 30, 4);
  expect(one.threads == 1 && one.max_process == 10000000LL, "the default cap is one times 10 million");
  expect(four.threads == 4 && four.max_process == 40000000LL, "four threads quadruple the process cap");
  expect(hrs::resolve_compute_threads(0) >= 1, "compute threads default to the machine");
  expect(hrs::resolve_compute_threads(8) == 8, "an explicit compute thread count is kept");
}

void test_adaptive_threshold_follows_the_window() {
  hrs::WindowConfig cfg;
  cfg.adaptive = false;
  cfg.adaptive_threshold = true;
  cfg.threshold = 0.15;
  cfg.mult = 1;
  cfg.min_requests = 40;
  cfg.max_requests = 500;
  cfg.label_request_budget = 500;
  cfg.label_object_budget = 100;
  cfg.seed = 3;
  hrs::Learner learner(4, cfg);
  expect(learner.config().threshold == 0.15, "the cutoff stays 0.15 until a window closes");
  for (int i = 0; i < 240; ++i) {
    const int64_t id = (i % 2 == 0) ? (i % 3) : (1000 + i);
    learner.observe(id, static_cast<double>(i), 1, 4);
  }
  expect(learner.trainings() >= 1, "adaptive threshold still trains");
  const double cut = learner.config().threshold;
  expect(cut > 0.0 && cut < 1.0 && cut != 0.15, "the cutoff becomes the window positive rate");
}

void test_resident_hits_reuse_the_last_score() {
  hrs::WindowConfig cfg;
  cfg.adaptive = false;
  cfg.score_hits = false;
  cfg.mult = 1;
  cfg.min_requests = 40;
  cfg.max_requests = 500;
  cfg.label_request_budget = 500;
  cfg.label_object_budget = 100;
  cfg.seed = 3;
  hrs::Learner learner(4, cfg);
  hrs::Decision last;
  for (int i = 0; i < 240; ++i) {
    const int64_t id = (i % 2 == 0) ? (i % 3) : (1000 + i);
    last = learner.observe(id, static_cast<double>(i), 1, 4, false);
  }
  expect(last.model_ready, "the cheap path still trains a model");
  const uint64_t before = learner.predict_calls();
  last = learner.observe(0, 1000, 1, 4, false);
  expect(learner.predict_calls() == before + 1, "a miss still scores");
  const double scored = last.score;
  const uint64_t after_miss = learner.predict_calls();
  last = learner.observe(0, 1001, 1, 4, true);
  expect(learner.predict_calls() == after_miss, "a resident hit does not call LightGBM");
  expect(last.model_ready && last.score == scored, "the hit reuses the miss score");
}

void test_learner_trains() {
  hrs::WindowConfig cfg;
  cfg.adaptive = false;
  cfg.mult = 1;
  cfg.min_requests = 40;
  cfg.max_requests = 500;
  cfg.label_request_budget = 500;
  cfg.label_object_budget = 100;
  cfg.seed = 3;
  hrs::Learner learner(4, cfg);
  hrs::Decision last;
  // Three hot objects and a stream of one-shot objects, so the oracle has
  // both friendly and averse labels.
  for (int i = 0; i < 240; ++i) {
    const int64_t id = (i % 2 == 0) ? (i % 3) : (1000 + i);
    last = learner.observe(id, static_cast<double>(i), 1, 4);
  }
  expect(learner.trainings() >= 1, "learner trains at least one window");
  expect(learner.model_ready(), "model is ready after a mixed window");
  expect(last.model_ready, "later requests receive a score");
}

void test_warmup_is_sieve() {
  auto sieve = hrs::make_cache("sieve", 3);
  auto hrs_cache = hrs::make_cache("hrs", 3);
  hrs::Decision cold;
  const int64_t seq[] = {1, 2, 3, 4, 2, 5};
  for (int64_t id : seq) {
    const bool sieve_hit = sieve->on_request(id, 1, cold);
    const bool hrs_hit = hrs_cache->on_request(id, 1, cold);
    expect(sieve_hit == hrs_hit, "pre-model HRS hits match SIEVE");
  }
  expect(id_set(*sieve) == id_set(*hrs_cache), "pre-model HRS keeps the SIEVE residents");
}

void test_nursery_switch_does_not_disable_the_flag() {
  hrs::CacheOptions opt;
  opt.nursery = false;
  auto cache = hrs::make_cache("hrs", 3, opt);
  hrs::Decision good{true, true};
  const int64_t seq[] = {1, 2, 3, 4, 2, 5};
  bool hits[6];
  for (int i = 0; i < 6; ++i) hits[i] = cache->on_request(seq[i], 1, good);
  expect(hits[4], "a friendly hit still buys a pass when the nursery is off");
  auto ids = id_set(*cache);
  expect(ids.count(2) && ids.count(4) && ids.count(5), "nursery-off HRS keeps the SIEVE residents");
  expect(!ids.count(1) && !ids.count(3), "nursery-off HRS still evicts the unvisited objects");
}

void test_pass_counts_hits_between_evictions() {
  // An all-miss stream replaces about one cache of objects per pass, so the
  // unique-byte count stays near the cache size and the nursery stays off.
  // Hits of residents between those evictions are extra distinct ids. That
  // is the signal the nursery uses.
  hrs::CacheOptions opt;
  opt.nursery = true;
  auto cache = hrs::make_cache("hrs", 2, opt);
  hrs::Decision bad{true, false};
  cache->on_request(0, 1, bad);
  cache->on_request(1, 1, bad);
  cache->on_request(0, 1, bad);
  cache->on_request(1, 1, bad);
  cache->on_request(2, 1, bad);
  cache->on_request(3, 1, bad);
  expect(cache->consistent(), "mixed pass stays consistent");
  expect(cache->pass_unique() > 2, "hits between evictions make a pass larger than the cache");
}

void test_reject_does_not_displace() {
  hrs::CacheOptions opt;
  opt.gate = false;
  opt.friendly_sticks = 1;
  opt.admit = 1;
  auto cache = hrs::make_cache("hrs", 2, opt);
  hrs::Decision good{true, true};
  hrs::Decision bad{true, false};
  expect(!cache->on_request(1, 1, good), "first friendly insert misses");
  expect(!cache->on_request(2, 1, good), "second friendly insert misses");
  expect(!cache->on_request(3, 1, bad), "an averse miss is refused");
  auto ids = id_set(*cache);
  expect(ids.count(1) && ids.count(2) && !ids.count(3), "refusing admission leaves the residents");
  expect(cache->on_request(1, 1, bad), "an averse hit still counts and keeps a pass");
  expect(cache->consistent(), "reject cache stays consistent");
  expect(cache->occupied() == 2, "reject cache stays full");
}

void test_worth_keeps_hotter_resident() {
  hrs::CacheOptions opt;
  opt.gate = false;
  opt.nursery = false;
  opt.admit = 3;
  auto cache = hrs::make_cache("hrs", 2, opt);
  hrs::Decision hot{true, false, false, -1, 0.9};
  hrs::Decision cold{true, false, false, -1, 0.1};
  hrs::Decision hotter{true, false, false, -1, 0.95};
  hrs::Decision believed{true, true, false, 0.8, 0.01};
  expect(!cache->on_request(1, 1, hot), "first resident misses");
  expect(!cache->on_request(2, 1, hot), "second resident misses");
  expect(!cache->on_request(3, 1, cold), "a colder averse miss does not displace a hotter resident");
  auto ids = id_set(*cache);
  expect(ids.count(1) && ids.count(2) && !ids.count(3), "hot residents stay when the newcomer is colder");
  expect(!cache->on_request(4, 1, hotter), "a hotter averse miss is admitted");
  ids = id_set(*cache);
  expect(ids.count(4), "the hotter object enters");
  expect(!ids.count(1) || !ids.count(2), "admission evicts one resident");
  expect(!cache->on_request(5, 1, believed), "a friendly miss is admitted even when its frequency is low");
  ids = id_set(*cache);
  expect(ids.count(5), "the model can still give a new object a chance");
  expect(cache->consistent(), "worth cache stays consistent");
  expect(cache->occupied() == 2, "worth cache stays full");
}

void test_prefer_averse_keeps_the_friendly_resident() {
  hrs::CacheOptions opt;
  opt.gate = false;
  opt.nursery = false;
  opt.friendly_sticks = 1;
  // Admit the averse object too, so it is actually resident when the hand runs.
  opt.admit = 0;
  opt.prefer_averse = true;
  auto cache = hrs::make_cache("hrs", 3, opt);
  hrs::Decision good{true, true};
  hrs::Decision bad{true, false};
  expect(!cache->on_request(1, 1, good), "friendly A misses");
  expect(!cache->on_request(2, 1, good), "friendly B misses");
  expect(!cache->on_request(3, 1, bad), "averse C misses");
  expect(!cache->on_request(4, 1, good), "friendly D misses and needs a slot");
  auto ids = id_set(*cache);
  expect(ids.count(1) && ids.count(2), "friendly residents stay when an averse one can go");
  expect(!ids.count(3), "the averse resident is evicted");
  expect(ids.count(4), "the friendly newcomer is admitted");
  expect(cache->consistent() && cache->occupied() == 3, "prefer-averse cache stays full and consistent");

  hrs::CacheOptions off = opt;
  off.prefer_averse = false;
  auto plain = hrs::make_cache("hrs", 3, off);
  plain->on_request(1, 1, good);
  plain->on_request(2, 1, good);
  plain->on_request(3, 1, bad);
  plain->on_request(4, 1, good);
  auto plain_ids = id_set(*plain);
  expect(!plain_ids.count(1) && plain_ids.count(3), "without the rule the hand still evicts the oldest object");

  auto all_friendly = hrs::make_cache("hrs", 3, opt);
  all_friendly->on_request(1, 1, good);
  all_friendly->on_request(2, 1, good);
  all_friendly->on_request(3, 1, good);
  all_friendly->on_request(4, 1, good);
  auto kept = id_set(*all_friendly);
  expect(!kept.count(1) && kept.count(2) && kept.count(3) && kept.count(4),
         "a pass of only friendly objects still evicts the oldest");
}

void test_byte_admit_keeps_the_larger_resident() {
  hrs::CacheOptions opt;
  opt.gate = false;
  opt.nursery = false;
  opt.friendly_sticks = 1;
  opt.admit = 1;
  opt.byte_admit = true;
  auto cache = hrs::make_cache("hrs", 4, opt);
  hrs::Decision good{true, true};
  expect(!cache->on_request(1, 2, good), "large A misses");
  expect(!cache->on_request(2, 2, good), "large B misses");
  expect(!cache->on_request(3, 1, good), "a smaller friendly miss does not evict a larger one");
  auto ids = id_set(*cache);
  expect(ids.count(1) && ids.count(2) && !ids.count(3), "both large residents stay");
  expect(cache->consistent() && cache->occupied() == 4, "byte-admit cache stays full");

  hrs::CacheOptions admit_all = opt;
  admit_all.admit = 0;
  auto cold_victim = hrs::make_cache("hrs", 4, admit_all);
  hrs::Decision bad{true, false};
  expect(!cold_victim->on_request(1, 2, bad), "large averse A misses");
  expect(!cold_victim->on_request(2, 2, good), "large B misses");
  expect(!cold_victim->on_request(3, 1, good), "a small miss may evict a larger averse resident");
  auto kept = id_set(*cold_victim);
  expect(!kept.count(1) && kept.count(3), "the averse resident gives way");
  expect(cold_victim->consistent(), "byte-admit eviction stays consistent");
}

void test_graded_passes_follow_the_score() {
  hrs::CacheOptions opt;
  opt.gate = false;
  opt.nursery = false;
  opt.admit = 0;
  opt.graded = true;
  hrs::Decision mild{true, true, false, 0.2};
  hrs::Decision strong{true, true, false, 0.6};
  hrs::Decision cold{true, false, false, 0.05};

  auto saved = hrs::make_cache("hrs", 2, opt);
  expect(!saved->on_request(1, 1, mild), "a mild newcomer misses");
  expect(!saved->on_request(2, 1, cold), "a cold object misses");
  expect(!saved->on_request(3, 1, mild), "the next mild miss needs a slot");
  auto ids = id_set(*saved);
  expect(ids.count(1) && !ids.count(2) && ids.count(3), "the new friendly object survives the first eviction");
  expect(saved->consistent() && saved->occupied() == 2, "graded cache stays full");

  auto high = hrs::make_cache("hrs", 2, opt);
  high->on_request(1, 1, strong);
  expect(high->on_request(1, 1, strong), "a strong object is hit");
  high->on_request(2, 1, strong);
  expect(!high->on_request(3, 1, mild), "another miss needs a slot");
  auto high_ids = id_set(*high);
  expect(high_ids.count(1) && !high_ids.count(2), "a 0.5-score resident outlasts a newer strong object");

  auto low = hrs::make_cache("hrs", 2, opt);
  low->on_request(1, 1, mild);
  expect(low->on_request(1, 1, mild), "a mild object is hit");
  low->on_request(2, 1, strong);
  expect(!low->on_request(3, 1, mild), "another miss needs a slot");
  auto low_ids = id_set(*low);
  expect(!low_ids.count(1) && low_ids.count(2), "a mild resident does not outlast a stronger newcomer");
}

void test_nursery_terminates() {
  hrs::CacheOptions opt;
  opt.nursery = true;
  opt.nursery_cap = 0.25;
  opt.nursery_rho_lo = 0.25;
  auto cache = hrs::make_cache("hrs", 8, opt);
  hrs::Decision good{true, true};
  for (int64_t id = 0; id < 8; ++id) cache->on_request(id, 1, good);
  for (int64_t id = 0; id < 8; ++id) cache->on_request(id, 1, good);
  for (int64_t id = 8; id < 40; ++id) {
    cache->on_request(id, 1, good);
    if (!cache->consistent() || cache->occupied() > 8) {
      expect(false, "nursery walk failed to terminate");
      return;
    }
  }
  expect(cache->occupied() == 8, "nursery cache stays full");
}

}  // namespace

int main() {
  test_window_math();
  test_hazard();
  test_sieve_hand();
  test_gate();
  test_warmup_is_sieve();
  test_nursery_switch_does_not_disable_the_flag();
  test_pass_counts_hits_between_evictions();
  test_policies_respect_capacity();
  test_reject_does_not_displace();
  test_worth_keeps_hotter_resident();
  test_prefer_averse_keeps_the_friendly_resident();
  test_byte_admit_keeps_the_larger_resident();
  test_graded_passes_follow_the_score();
  test_ghost_reentry_gets_one_pass();
  test_score_admit_keeps_the_higher_resident();
  test_feature_cap_drops_the_least_recent_id();
  test_nursery_terminates();
  test_process_threads_are_pinned();
  test_adaptive_threshold_follows_the_window();
  test_learner_trains();
  test_resident_hits_reuse_the_last_score();
  test_size_weights_clip_a_huge_object();
  test_size_weighted_learner_trains();
  test_official_labels();
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "self-test passed\n";
  return 0;
}
