#pragma once

#include "hrs/common.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hrs {

struct CacheOptions {
  // If true, an averse hit clears remain. Default HRS leaves this off so a
  // hit always keeps SIEVE's one pass.
  bool gate = true;
  bool nursery = false;
  double nursery_cap = 0.25;
  double nursery_rho_lo = 0.25;
  // Extra hand examinations on a friendly hit, on top of SIEVE's one pass.
  int friendly_sticks = 0;
  // 0 admit every miss; 1 refuse an averse miss; 2 refuse only a first-time
  // averse miss; 3 admit an averse miss only if it is at least as hot as the
  // unprotected victim. A friendly miss is always admitted.
  int admit = 0;
  // 0 insert at the head; 1 insert an averse miss under the hand.
  int place = 0;
  int freq_cap = 0;
  bool prefer_averse = false;
  bool byte_admit = false;
  bool graded = false;
  bool ghost = false;
  bool score_admit = false;
};

class Cache {
 public:
  explicit Cache(int64_t capacity) : capacity_(capacity) {}
  virtual ~Cache() = default;

  // Returns true on a hit. A miss larger than the cache is ignored.
  virtual bool on_request(int64_t id, int64_t size, const Decision& decision) = 0;
  virtual int64_t occupied() const = 0;
  virtual int64_t n_objects() const = 0;
  virtual int count_resident_below(int64_t n) const = 0;
  virtual bool consistent() const = 0;
  virtual std::vector<int64_t> ids() const = 0;
  virtual bool contains(int64_t id) const = 0;

  // Unique request-bytes of the last completed SIEVE pass. Policies without
  // a hand report capacity, so an adaptive window falls back to 3× cache.
  virtual int64_t pass_unique() const { return capacity_; }

  int64_t capacity() const { return capacity_; }

 protected:
  int64_t capacity_;
};

std::unique_ptr<Cache> make_cache(const std::string& policy, int64_t capacity, CacheOptions opt = {});

}  // namespace hrs
