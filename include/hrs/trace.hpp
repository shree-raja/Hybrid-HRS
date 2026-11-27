#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace hrs {

struct Request {
  double time = 0;
  int64_t id = 0;
  int64_t size = 0;
};

struct TraceSummary {
  uint64_t requests = 0;
  uint64_t skipped = 0;
  uint64_t request_bytes = 0;
  uint64_t unique_objects = 0;
  uint64_t unique_bytes = 0;
  int64_t max_id = 0;
  int64_t min_size = 0;
  int64_t max_size = 0;
  bool id_fits_in_int32 = true;
};

// Whitespace or comma separated: timestamp id size. A header or a bad line
// is skipped. This is the text format used by the public HR-Cache binary.
bool for_each_request(const std::string& path, const std::function<bool(const Request&)>& fn,
                      std::string* error);

// libCacheSim oracleGeneral: 24-byte little-endian records of timestamp,
// object id, size, and next-access time. The next-access field is ignored.
// A zero size is skipped. Size 4294967295 is kept, matching libCacheSim.
bool for_each_oracle_general(const std::string& path, const std::function<bool(const Request&)>& fn,
                             std::string* error);

// One streaming pass. Unique bytes are the sum of each id's first positive size.
// oracle selects the 24-byte format.
// limit 0 reads the whole file. A positive limit stops after that many parsed requests.
TraceSummary summarize_trace(const std::string& path, std::string* error, bool oracle = false,
                             uint64_t limit = 0);

void write_zipf_trace(const std::string& path, uint64_t requests, int64_t objects, double alpha,
                      uint32_t seed, bool variable_sizes);

std::vector<Request> make_zipf(uint64_t requests, int64_t objects, double alpha, uint32_t seed,
                               bool variable_sizes, uint64_t time_offset = 0);

}  // namespace hrs
