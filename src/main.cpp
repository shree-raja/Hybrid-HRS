#include "hrs/cache.hpp"
#include "hrs/common.hpp"
#include "hrs/learner.hpp"
#include "hrs/trace.hpp"

#include <sys/resource.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool learned_policy(const std::string& policy) {
  return policy == "hr" || policy == "hrs" || policy == "hr-sieve-q";
}

long peak_rss_kb() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_maxrss;
}

double user_seconds() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  return static_cast<double>(usage.ru_utime.tv_sec) + static_cast<double>(usage.ru_utime.tv_usec) / 1e6;
}

struct Report {
  hrs::RunStats stats;
  int popular_before = -1;
  int popular_after_scan = -1;
  int popular_end = -1;
  double tail_hit_ratio = -1;
  std::string scenario = "trace";
  int gate = 1;
  int sticks = 0;
  int admit = 0;
  int hrs_rev = 1;
  int paper_label = 0;
  int nursery = 1;
  int prefer_averse = 0;
  int byte_admit = 0;
  int graded = 0;
  int size_weight = 0;
  int ghost = 0;
  int score_admit = 0;
  int score_hits = 1;
  int cap_features = 0;
  int feature_ids = 0;
  double nursery_cap = 0.25;
  double nursery_rho = 0.25;
  int force_friendly = 0;
  int adaptive = 0;
  int window_mult = 3;
  int min_requests = 0;
  int label_requests = 0;
  int label_objects = 0;
  int64_t objects = 0;
  double alpha = 0;
  int variable_sizes = 0;
  int official_sample = 0;
  int train_rows = 0;
  int process_threads = 1;
  int adaptive_threshold = 0;
  double threshold = 0.5;
  double final_threshold = 0.5;
  uint64_t requests_after_model = 0;
  uint64_t hits_after_model = 0;
  uint64_t bytes_after_model = 0;
  uint64_t hit_bytes_after_model = 0;
  bool report_open = false;
  uint64_t requests_reported = 0;
  uint64_t hits_reported = 0;
  uint64_t bytes_reported = 0;
  uint64_t hit_bytes_reported = 0;
  uint64_t friendly_requests = 0;
  uint64_t friendly_bytes = 0;
  uint64_t trace_request_limit = 0;
  // Hit ratios on two request ranges. The cache still sees every request.
  // Ranges are 1-based and inclusive. Zero means that range is not scored.
  uint64_t val_from = 0;
  uint64_t val_until = 0;
  uint64_t val_requests = 0;
  uint64_t val_hits = 0;
  uint64_t val_bytes = 0;
  uint64_t val_hit_bytes = 0;
  uint64_t test_from = 0;
  uint64_t test_until = 0;
  uint64_t test_requests = 0;
  uint64_t test_hits = 0;
  uint64_t test_bytes = 0;
  uint64_t test_hit_bytes = 0;
};

void note(hrs::RunStats& stats, bool hit, int64_t size) {
  ++stats.requests;
  stats.bytes += static_cast<uint64_t>(size);
  if (hit) {
    ++stats.hits;
    stats.hit_bytes += static_cast<uint64_t>(size);
  }
}

template <typename Feed>
Report replay_feed(Feed&& feed, const std::string& policy, int64_t cache_bytes, hrs::WindowConfig window,
                   hrs::CacheOptions opt, int64_t popular_n, const std::string& scenario,
                   const std::vector<hrs::Request>* scan, const std::vector<hrs::Request>* tail,
                   bool force_friendly, uint64_t val_from, uint64_t val_until, uint64_t test_from,
                   uint64_t test_until) {
  auto cache = hrs::make_cache(policy, cache_bytes, opt);
  if (!cache) throw std::runtime_error("unknown policy " + policy);
  std::unique_ptr<hrs::Learner> learner;
  if (learned_policy(policy) && !force_friendly) learner = std::make_unique<hrs::Learner>(cache_bytes, window);

  Report report;
  report.scenario = scenario;
  report.stats.policy = policy;
  report.stats.cache_bytes = cache_bytes;
  report.stats.seed = window.seed;
  report.val_from = val_from;
  report.val_until = val_until;
  report.test_from = test_from;
  report.test_until = test_until;
  report.threshold = window.threshold;
  report.final_threshold = window.threshold;
  report.adaptive_threshold = window.adaptive_threshold ? 1 : 0;
  const double cpu_start = user_seconds();
  const auto wall_start = std::chrono::steady_clock::now();

  auto apply = [&](const hrs::Request& req) {
    const int trainings_before = learner ? learner->trainings() : 0;
    hrs::Decision decision;
    if (force_friendly) {
      decision.model_ready = true;
      decision.friendly = true;
    } else if (learner) {
      decision = learner->observe(req.id, req.time, req.size, cache->pass_unique(), cache->contains(req.id));
    }
    const bool hit = cache->on_request(req.id, req.size, decision);
    note(report.stats, hit, req.size);
    auto count_range = [&](uint64_t from, uint64_t until, uint64_t& nreq, uint64_t& nhit, uint64_t& nbytes,
                           uint64_t& nhit_bytes) {
      if (from == 0 || until < from) return;
      const uint64_t n = report.stats.requests;
      if (n < from || n > until) return;
      ++nreq;
      nbytes += static_cast<uint64_t>(req.size);
      if (hit) {
        ++nhit;
        nhit_bytes += static_cast<uint64_t>(req.size);
      }
    };
    count_range(val_from, val_until, report.val_requests, report.val_hits, report.val_bytes, report.val_hit_bytes);
    count_range(test_from, test_until, report.test_requests, report.test_hits, report.test_bytes,
                report.test_hit_bytes);
    if (report.stats.requests % 1000000ULL == 0) {
      const double req_hit = hrs::request_hit_ratio(report.stats);
      const double byte_hit = hrs::byte_hit_ratio(report.stats);
      std::cerr << "progress policy=" << policy << " cache=" << cache_bytes
                << " requests=" << report.stats.requests << " request_hit=" << req_hit
                << " byte_hit=" << byte_hit << " rss_kb=" << peak_rss_kb() << "\n"
                << std::flush;
    }
    if (decision.friendly) {
      ++report.friendly_requests;
      report.friendly_bytes += static_cast<uint64_t>(req.size);
    }
    // The request that closes a window is still scored by the previous model.
    // Counting starts on the next request, which is also when the official
    // binary's "Total bytes miss" line becomes meaningful.
    if (learner && trainings_before > 0) {
      ++report.requests_after_model;
      report.bytes_after_model += static_cast<uint64_t>(req.size);
      if (hit) {
        ++report.hits_after_model;
        report.hit_bytes_after_model += static_cast<uint64_t>(req.size);
      }
      // HR-Cache's "Total bytes miss" starts at the first later request whose
      // 1-based index is 1 mod 1,000,000, then keeps every scored request.
      if (!report.report_open && report.stats.requests % 1000000ULL == 1) report.report_open = true;
      if (report.report_open) {
        ++report.requests_reported;
        report.bytes_reported += static_cast<uint64_t>(req.size);
        if (hit) {
          ++report.hits_reported;
          report.hit_bytes_reported += static_cast<uint64_t>(req.size);
        }
      }
    }
  };

  feed(apply);
  if (scenario != "trace") {
    report.popular_before = cache->count_resident_below(popular_n);
    uint64_t tail_hits = 0;
    uint64_t tail_reqs = 0;
    uint64_t scan_bytes_before = report.stats.hit_bytes;
    uint64_t scan_reqs_before = report.stats.hits;
    (void)scan_bytes_before;
    (void)scan_reqs_before;
    if (scenario == "resident-scan") {
      for (int64_t id : cache->ids()) apply(hrs::Request{0, id, 1});
    } else if (scan) {
      for (const auto& req : *scan) apply(req);
    }
    report.popular_after_scan = cache->count_resident_below(popular_n);
    if (tail) {
      const uint64_t hits_before = report.stats.hits;
      const uint64_t reqs_before = report.stats.requests;
      for (const auto& req : *tail) apply(req);
      tail_hits = report.stats.hits - hits_before;
      tail_reqs = report.stats.requests - reqs_before;
      report.tail_hit_ratio = tail_reqs == 0 ? 0 : static_cast<double>(tail_hits) / static_cast<double>(tail_reqs);
    }
    report.popular_end = cache->count_resident_below(popular_n);
  }

  if (!cache->consistent()) throw std::runtime_error("cache invariant failed for " + policy);

  report.stats.wall_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
  report.stats.user_seconds = user_seconds() - cpu_start;
  report.stats.peak_rss_kb = peak_rss_kb();
  if (learner) {
    report.stats.train_seconds = learner->train_seconds();
    report.stats.predict_seconds = learner->predict_seconds();
    report.stats.predict_calls = learner->predict_calls();
    report.stats.trainings = learner->trainings();
    report.feature_ids = learner->feature_ids();
    report.final_threshold = learner->config().threshold;
    report.adaptive_threshold = learner->config().adaptive_threshold ? 1 : 0;
  }
  return report;
}

double range_ratio(uint64_t part, uint64_t whole) {
  return whole == 0 ? 0.0 : static_cast<double>(part) / static_cast<double>(whole);
}

Report replay(const std::vector<hrs::Request>& requests, const std::string& policy, int64_t cache_bytes,
              hrs::WindowConfig window, hrs::CacheOptions opt, int64_t popular_n, const std::string& scenario,
              const std::vector<hrs::Request>* scan, const std::vector<hrs::Request>* tail, bool force_friendly,
              uint64_t val_from, uint64_t val_until, uint64_t test_from, uint64_t test_until) {
  return replay_feed(
      [&](const auto& apply) {
        for (const auto& req : requests) apply(req);
      },
      policy, cache_bytes, window, opt, popular_n, scenario, scan, tail, force_friendly, val_from, val_until,
      test_from, test_until);
}

void print_report(const Report& report) {
  const hrs::RunStats& s = report.stats;
  const double rhr = hrs::request_hit_ratio(s);
  const double bhr = hrs::byte_hit_ratio(s);
  std::cout.setf(std::ios::fixed);
  std::cout.precision(6);
  std::cout << "{"
            << "\"policy\":\"" << s.policy << "\","
            << "\"scenario\":\"" << report.scenario << "\","
            << "\"cache_bytes\":" << s.cache_bytes << ","
            << "\"seed\":" << s.seed << ","
            << "\"requests\":" << s.requests << ","
            << "\"hits\":" << s.hits << ","
            << "\"bytes\":" << s.bytes << ","
            << "\"hit_bytes\":" << s.hit_bytes << ","
            << "\"trace_request_limit\":" << report.trace_request_limit << ","
            << "\"request_hit_ratio\":" << rhr << ","
            << "\"request_miss_ratio\":" << (1.0 - rhr) << ","
            << "\"byte_hit_ratio\":" << bhr << ","
            << "\"byte_miss_ratio\":" << (1.0 - bhr) << ","
            << "\"wall_seconds\":" << s.wall_seconds << ","
            << "\"user_seconds\":" << s.user_seconds << ","
            << "\"requests_per_second\":" << (s.wall_seconds > 0 ? s.requests / s.wall_seconds : 0) << ","
            << "\"train_seconds\":" << s.train_seconds << ","
            << "\"predict_seconds\":" << s.predict_seconds << ","
            << "\"predict_calls\":" << s.predict_calls << ","
            << "\"trainings\":" << s.trainings << ","
            << "\"peak_rss_kb\":" << s.peak_rss_kb << ","
            << "\"popular_before\":" << report.popular_before << ","
            << "\"popular_after_scan\":" << report.popular_after_scan << ","
            << "\"popular_end\":" << report.popular_end << ","
            << "\"tail_hit_ratio\":" << report.tail_hit_ratio << ","
            << "\"gate\":" << report.gate << ","
            << "\"sticks\":" << report.sticks << ","
            << "\"admit\":" << report.admit << ","
            << "\"paper_label\":" << report.paper_label << ","
            << "\"hrs_rev\":" << report.hrs_rev << ","
            << "\"nursery\":" << report.nursery << ","
            << "\"prefer_averse\":" << report.prefer_averse << ","
            << "\"byte_admit\":" << report.byte_admit << ","
            << "\"graded\":" << report.graded << ","
            << "\"size_weight\":" << report.size_weight << ","
            << "\"ghost\":" << report.ghost << ","
            << "\"score_admit\":" << report.score_admit << ","
            << "\"score_hits\":" << report.score_hits << ","
            << "\"cap_features\":" << report.cap_features << ","
            << "\"feature_ids\":" << report.feature_ids << ","
            << "\"nursery_cap\":" << report.nursery_cap << ","
            << "\"nursery_rho\":" << report.nursery_rho << ","
            << "\"force_friendly\":" << report.force_friendly << ","
            << "\"adaptive\":" << report.adaptive << ","
            << "\"window_mult\":" << report.window_mult << ","
            << "\"min_requests\":" << report.min_requests << ","
            << "\"label_requests\":" << report.label_requests << ","
            << "\"label_objects\":" << report.label_objects << ","
            << "\"objects\":" << report.objects << ","
            << "\"alpha\":" << report.alpha << ","
            << "\"variable_sizes\":" << report.variable_sizes << ","
            << "\"requests_after_model\":" << report.requests_after_model << ","
            << "\"request_hit_ratio_after_model\":"
            << (report.requests_after_model == 0
                    ? 0.0
                    : static_cast<double>(report.hits_after_model) /
                          static_cast<double>(report.requests_after_model))
            << ","
            << "\"byte_hit_ratio_after_model\":"
            << (report.bytes_after_model == 0
                    ? 0.0
                    : static_cast<double>(report.hit_bytes_after_model) /
                          static_cast<double>(report.bytes_after_model))
            << ","
            << "\"official_sample\":" << report.official_sample << ","
            << "\"train_rows\":" << report.train_rows << ","
            << "\"process_threads\":" << report.process_threads << ","
            << "\"adaptive_threshold\":" << report.adaptive_threshold << ","
            << "\"threshold\":" << report.threshold << ","
            << "\"final_threshold\":" << report.final_threshold << ","
            << "\"requests_reported\":" << report.requests_reported << ","
            << "\"request_hit_ratio_reported\":"
            << (report.requests_reported == 0
                    ? 0.0
                    : static_cast<double>(report.hits_reported) / static_cast<double>(report.requests_reported))
            << ","
            << "\"byte_hit_ratio_reported\":"
            << (report.bytes_reported == 0
                    ? 0.0
                    : static_cast<double>(report.hit_bytes_reported) / static_cast<double>(report.bytes_reported))
            << ","
            << "\"friendly_request_ratio\":"
            << (s.requests == 0 ? 0.0
                                : static_cast<double>(report.friendly_requests) / static_cast<double>(s.requests))
            << ","
            << "\"friendly_byte_ratio\":"
            << (s.bytes == 0 ? 0.0
                             : static_cast<double>(report.friendly_bytes) / static_cast<double>(s.bytes))
            << ","
            << "\"val_from\":" << report.val_from << ","
            << "\"val_until\":" << report.val_until << ","
            << "\"val_requests\":" << report.val_requests << ","
            << "\"val_request_hit_ratio\":" << range_ratio(report.val_hits, report.val_requests) << ","
            << "\"val_byte_hit_ratio\":" << range_ratio(report.val_hit_bytes, report.val_bytes) << ","
            << "\"test_from\":" << report.test_from << ","
            << "\"test_until\":" << report.test_until << ","
            << "\"test_requests\":" << report.test_requests << ","
            << "\"test_request_hit_ratio\":" << range_ratio(report.test_hits, report.test_requests) << ","
            << "\"test_byte_hit_ratio\":" << range_ratio(report.test_hit_bytes, report.test_bytes)
            << "}\n";
}

void usage() {
  std::cerr << "hrs_sim --stats --trace FILE\n"
            << "hrs_sim --trace FILE --policy lru|fifo|lfu|sieve|hr|hrs|hr-sieve-q --cache-bytes N\n"
            << "  [--seed N] [--window adaptive|fixed] [--window-mult N]\n"
            << "  [--min-requests N] [--max-requests N] [--label-requests N] [--label-objects N]\n"
            << "  [--official-sample 0|1] [--paper-label 0|1] [--threshold F]\n"
            << "  [--process-threads N] [--adaptive-threshold 0|1]\n"
            << "  [--floor-mult N] [--ceil-mult N]\n"
            << "  [--gate 0|1] [--sticks N] [--admit always|reject|return|worth]\n"
            << "  [--place head|hand] [--freq-cap N]\n"
            << "  [--nursery 0|1] [--nursery-cap F] [--nursery-rho F]\n"
            << "  [--prefer-averse 0|1] [--byte-admit 0|1] [--graded 0|1] [--size-weight 0|1]\n"
            << "  [--ghost 0|1] [--score-admit 0|1] [--score-hits 0|1] [--cap-features 0|1]\n"
            << "  [--force-friendly 0|1] [--variable-sizes 0|1] [--max-trace-requests N]\n"
            << "  [--val-from N --val-until N --test-from N --test-until N]\n"
            << "  [--format text|oracle] oracle keeps size 4294967295\n"
            << "  [--scenario zipf|resident-scan|cold-scan --objects N --requests N --alpha F]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string trace;
  std::string format = "text";
  std::string policy = "hrs";
  std::string window_mode;
  std::string scenario = "trace";
  int64_t cache_bytes = 0;
  int64_t objects = 8000;
  uint64_t requests = 60000;
  double alpha = 0.8;
  hrs::WindowConfig window;
  hrs::CacheOptions opt;
  bool window_set = false;
  bool gate_set = false;
  bool sticks_set = false;
  bool admit_set = false;
  bool paper_set = false;
  bool threshold_set = false;
  bool score_hits_set = false;
  bool force_friendly = false;
  bool variable_sizes = false;
  bool stats_only = false;
  uint64_t max_trace_requests = 0;
  uint64_t val_from = 0;
  uint64_t val_until = 0;
  uint64_t test_from = 0;
  uint64_t test_until = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const std::string& flag) {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + flag);
      return std::string(argv[++i]);
    };
    if (arg == "--stats") stats_only = true;
    else if (arg == "--trace") trace = need(arg);
    else if (arg == "--format") {
      format = need(arg);
      if (format != "text" && format != "oracle") throw std::runtime_error("format must be text or oracle");
    }
    else if (arg == "--policy") policy = need(arg);
    else if (arg == "--cache-bytes") cache_bytes = std::stoll(need(arg));
    else if (arg == "--seed") window.seed = static_cast<uint32_t>(std::stoul(need(arg)));
    else if (arg == "--window") {
      window_mode = need(arg);
      window_set = true;
    } else if (arg == "--window-mult") window.mult = std::stoi(need(arg));
    else if (arg == "--min-requests") window.min_requests = std::stoi(need(arg));
    else if (arg == "--max-requests") window.max_requests = std::stoi(need(arg));
    else if (arg == "--label-requests") window.label_request_budget = std::stoi(need(arg));
    else if (arg == "--label-objects") window.label_object_budget = std::stoi(need(arg));
    else if (arg == "--official-sample") window.official_sample = std::stoi(need(arg)) != 0;
    else if (arg == "--threshold") {
      window.threshold = std::stod(need(arg));
      threshold_set = true;
    }
    else if (arg == "--process-threads") {
      window.process_threads = std::stoi(need(arg));
      if (window.process_threads < 1) throw std::runtime_error("process-threads must be a positive integer");
    }
    else if (arg == "--adaptive-threshold") window.adaptive_threshold = std::stoi(need(arg)) != 0;
    else if (arg == "--floor-mult") window.floor_mult = std::stoi(need(arg));
    else if (arg == "--ceil-mult") window.ceil_mult = std::stoi(need(arg));
    else if (arg == "--paper-label") {
      window.paper_label = std::stoi(need(arg)) != 0;
      paper_set = true;
    }
    else if (arg == "--gate") {
      opt.gate = std::stoi(need(arg)) != 0;
      gate_set = true;
    } else if (arg == "--sticks") {
      opt.friendly_sticks = std::stoi(need(arg));
      sticks_set = true;
    }
    else if (arg == "--admit") {
      const std::string mode = need(arg);
      if (mode == "always") opt.admit = 0;
      else if (mode == "reject") opt.admit = 1;
      else if (mode == "return") opt.admit = 2;
      else if (mode == "worth") opt.admit = 3;
      else throw std::runtime_error("admit must be always, reject, return, or worth");
      admit_set = true;
    } else if (arg == "--place") {
      const std::string mode = need(arg);
      if (mode == "head") opt.place = 0;
      else if (mode == "hand") opt.place = 1;
      else throw std::runtime_error("place must be head or hand");
    } else if (arg == "--freq-cap") opt.freq_cap = std::stoi(need(arg));
    else if (arg == "--nursery") opt.nursery = std::stoi(need(arg)) != 0;
    else if (arg == "--prefer-averse") opt.prefer_averse = std::stoi(need(arg)) != 0;
    else if (arg == "--byte-admit") opt.byte_admit = std::stoi(need(arg)) != 0;
    else if (arg == "--graded") opt.graded = std::stoi(need(arg)) != 0;
    else if (arg == "--size-weight") window.size_weight = std::stoi(need(arg)) != 0;
    else if (arg == "--ghost") opt.ghost = std::stoi(need(arg)) != 0;
    else if (arg == "--score-admit") opt.score_admit = std::stoi(need(arg)) != 0;
    else if (arg == "--score-hits") {
      window.score_hits = std::stoi(need(arg)) != 0;
      score_hits_set = true;
    }
    else if (arg == "--cap-features") window.cap_features = std::stoi(need(arg)) != 0;
    else if (arg == "--nursery-cap") opt.nursery_cap = std::stod(need(arg));
    else if (arg == "--nursery-rho") opt.nursery_rho_lo = std::stod(need(arg));
    else if (arg == "--force-friendly") force_friendly = std::stoi(need(arg)) != 0;
    else if (arg == "--variable-sizes") variable_sizes = std::stoi(need(arg)) != 0;
    else if (arg == "--scenario") scenario = need(arg);
    else if (arg == "--objects") objects = std::stoll(need(arg));
    else if (arg == "--requests") requests = std::stoull(need(arg));
    else if (arg == "--alpha") alpha = std::stod(need(arg));
    else if (arg == "--max-trace-requests") max_trace_requests = std::stoull(need(arg));
    else if (arg == "--val-from") val_from = std::stoull(need(arg));
    else if (arg == "--val-until") val_until = std::stoull(need(arg));
    else if (arg == "--test-from") test_from = std::stoull(need(arg));
    else if (arg == "--test-until") test_until = std::stoull(need(arg));
    else if (arg == "--help") {
      usage();
      return 0;
    } else {
      usage();
      std::cerr << "unknown argument " << arg << "\n";
      return 2;
    }
  }

  if (!window_set) window.adaptive = policy == "hrs";
  else window.adaptive = window_mode == "adaptive";
  // Default HRS: SIEVE's pass on every hit, one extra pass if friendly,
  // refuse a miss scored below 0.15. Explicit flags above override this.
  if (policy == "hrs" && !gate_set && !sticks_set && !admit_set) {
    opt.gate = false;
    opt.friendly_sticks = 1;
    opt.admit = 1;
  }
  if (policy == "hrs" && !paper_set) window.paper_label = true;
  if (policy == "hrs" && !threshold_set) window.threshold = 0.15;
  if (policy == "hrs" && !score_hits_set) window.score_hits = false;

  try {
    if (stats_only) {
      if (trace.empty()) throw std::runtime_error("--trace is required");
      std::string error;
      const hrs::TraceSummary summary = hrs::summarize_trace(trace, &error, format == "oracle", max_trace_requests);
      if (!error.empty() && summary.requests == 0) throw std::runtime_error(error);
      std::cout.setf(std::ios::fixed);
      std::cout.precision(0);
      std::cout << "{"
                << "\"requests\":" << summary.requests << ","
                << "\"request_bytes\":" << summary.request_bytes << ","
                << "\"unique_objects\":" << summary.unique_objects << ","
                << "\"unique_bytes\":" << summary.unique_bytes << ","
                << "\"max_id\":" << summary.max_id << ","
                << "\"min_size\":" << summary.min_size << ","
                << "\"max_size\":" << summary.max_size << ","
                << "\"id_fits_in_int32\":" << (summary.id_fits_in_int32 ? 1 : 0)
                << "}\n";
      return 0;
    }
    if (cache_bytes <= 0) throw std::runtime_error("--cache-bytes is required");
    auto stamp = [&](Report& report) {
      report.gate = opt.gate ? 1 : 0;
      report.sticks = opt.friendly_sticks;
      report.admit = opt.admit;
      report.paper_label = window.paper_label ? 1 : 0;
      const bool rev_body = !opt.gate && opt.friendly_sticks == 1 && opt.admit == 1 && window.paper_label &&
                            !opt.prefer_averse && !opt.byte_admit && !opt.graded && !window.size_weight &&
                            !opt.ghost && !opt.score_admit && !window.cap_features && !window.adaptive_threshold;
      const bool soft_cut = window.threshold > 0.149 && window.threshold < 0.151;
      report.hrs_rev = rev_body && soft_cut ? 3 : (rev_body ? 2 : 1);
      report.nursery = opt.nursery ? 1 : 0;
      report.prefer_averse = opt.prefer_averse ? 1 : 0;
      report.byte_admit = opt.byte_admit ? 1 : 0;
      report.graded = opt.graded ? 1 : 0;
      report.size_weight = window.size_weight ? 1 : 0;
      report.ghost = opt.ghost ? 1 : 0;
      report.score_admit = opt.score_admit ? 1 : 0;
      report.score_hits = window.score_hits ? 1 : 0;
      report.cap_features = window.cap_features ? 1 : 0;
      report.nursery_cap = opt.nursery_cap;
      report.nursery_rho = opt.nursery_rho_lo;
      report.force_friendly = force_friendly ? 1 : 0;
      report.adaptive = window.adaptive ? 1 : 0;
      report.window_mult = window.mult;
      report.min_requests = window.min_requests;
      report.label_requests = window.label_request_budget;
      report.label_objects = window.label_object_budget;
      report.official_sample = window.official_sample ? 1 : 0;
      report.process_threads = hrs::resolve_process_threads(window.process_threads);
      report.adaptive_threshold = window.adaptive_threshold ? 1 : 0;
      report.threshold = window.threshold;
      if (window.official_sample) {
        const hrs::OfficialBudget budget = hrs::official_budget(cache_bytes, report.process_threads);
        report.label_requests = budget.sample_requests;
        report.label_objects = -1;
        report.train_rows = budget.max_rows;
        report.process_threads = budget.threads;
      }
      report.objects = objects;
      report.alpha = alpha;
      report.variable_sizes = variable_sizes ? 1 : 0;
    };
    Report report;
    if (scenario == "trace") {
      if (trace.empty()) throw std::runtime_error("--trace is required");
      std::string error;
      report = replay_feed(
          [&](const auto& apply) {
            uint64_t seen = 0;
            const auto read = [&](const auto& on_req) {
              return format == "oracle" ? hrs::for_each_oracle_general(trace, on_req, &error)
                                        : hrs::for_each_request(trace, on_req, &error);
            };
            const bool ok = read([&](const hrs::Request& req) {
              apply(req);
              ++seen;
              return max_trace_requests == 0 || seen < max_trace_requests;
            });
            if (!ok) throw std::runtime_error(error.empty() ? "cannot read trace" : error);
          },
          policy, cache_bytes, window, opt, 0, "trace", nullptr, nullptr, force_friendly, val_from, val_until,
          test_from, test_until);
      report.trace_request_limit = max_trace_requests;
    } else if (scenario == "zipf") {
      auto reqs = hrs::make_zipf(requests, objects, alpha, window.seed, variable_sizes, 0);
      report = replay(reqs, policy, cache_bytes, window, opt, 0, "zipf", nullptr, nullptr, force_friendly, val_from,
                      val_until, test_from, test_until);
    } else if (scenario == "resident-scan" || scenario == "cold-scan") {
      if (variable_sizes) throw std::runtime_error("scan scenarios use equal sizes");
      const uint64_t warm = requests / 2;
      const uint64_t tail_n = requests - warm;
      auto warm_reqs = hrs::make_zipf(warm, objects, alpha, window.seed, false, 0);
      auto tail = hrs::make_zipf(tail_n, objects, alpha, window.seed + 99, false, warm + objects + 10);
      std::vector<hrs::Request> cold;
      if (scenario == "cold-scan") {
        const int64_t scan_n = std::min<int64_t>(objects, 2000);
        cold.reserve(static_cast<size_t>(scan_n));
        for (int64_t i = 0; i < scan_n; ++i) {
          cold.push_back(hrs::Request{static_cast<double>(warm + i), objects + i, 1});
        }
      }
      const int64_t popular_n = std::min(objects, cache_bytes);
      report = replay(warm_reqs, policy, cache_bytes, window, opt, popular_n, scenario,
                      scenario == "cold-scan" ? &cold : nullptr, &tail, force_friendly, val_from, val_until,
                      test_from, test_until);
    } else {
      throw std::runtime_error("unknown scenario " + scenario);
    }
    stamp(report);
    print_report(report);
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
  return 0;
}
