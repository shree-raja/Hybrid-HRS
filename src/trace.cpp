#include "hrs/trace.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace hrs {

bool for_each_request(const std::string& path, const std::function<bool(const Request&)>& fn,
                      std::string* error) {
  std::ifstream in(path);
  if (!in) {
    if (error) *error = "cannot open " + path;
    return false;
  }
  std::vector<char> buffer(1 << 20);
  in.rdbuf()->pubsetbuf(buffer.data(), static_cast<std::streamsize>(buffer.size()));
  std::string line;
  uint64_t line_no = 0;
  uint64_t bad = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (line.empty() || line[0] == '#') continue;
    for (char& c : line) {
      if (c == ',') c = ' ';
    }
    const char* cursor = line.c_str();
    char* end = nullptr;
    Request req;
    req.time = std::strtod(cursor, &end);
    bool parsed = end != cursor;
    if (parsed) {
      cursor = end;
      req.id = std::strtoll(cursor, &end, 10);
      parsed = end != cursor;
    }
    if (parsed) {
      cursor = end;
      errno = 0;
      req.size = std::strtoll(cursor, &end, 10);
      parsed = end != cursor && req.size > 0;
    }
    if (!parsed) {
      ++bad;
      if (bad > 8 && line_no < 20) {
        if (error) *error = "trace does not look like 'timestamp id size'";
        return false;
      }
      continue;
    }
    if (!fn(req)) return true;
  }
  return true;
}

bool for_each_oracle_general(const std::string& path, const std::function<bool(const Request&)>& fn,
                             std::string* error) {
  std::FILE* in = std::fopen(path.c_str(), "rb");
  if (in == nullptr) {
    if (error) *error = "cannot open " + path;
    return false;
  }
  constexpr std::size_t kRecord = 24;
  unsigned char buffer[kRecord * 4096];
  while (true) {
    const std::size_t n = std::fread(buffer, kRecord, 4096, in);
    for (std::size_t i = 0; i < n; ++i) {
      const unsigned char* p = buffer + i * kRecord;
      uint32_t timestamp = 0;
      uint64_t object_id = 0;
      uint32_t object_size = 0;
      std::memcpy(&timestamp, p, 4);
      std::memcpy(&object_id, p + 4, 8);
      std::memcpy(&object_size, p + 12, 4);
      // libCacheSim drops only a zero size. 2^32-1 is kept as a 4 GiB object.
      if (object_size == 0) continue;
      Request req;
      req.time = static_cast<double>(timestamp);
      req.id = static_cast<int64_t>(object_id);
      req.size = static_cast<int64_t>(object_size);
      if (!fn(req)) {
        std::fclose(in);
        return true;
      }
    }
    if (n < 4096) break;
  }
  const bool failed = std::ferror(in) != 0;
  std::fclose(in);
  if (failed) {
    if (error) *error = "read failed " + path;
    return false;
  }
  return true;
}

TraceSummary summarize_trace(const std::string& path, std::string* error, bool oracle, uint64_t limit) {
  TraceSummary summary;
  std::unordered_map<int64_t, int64_t> first_size;
  const auto visit = [&](const Request& req) {
    ++summary.requests;
    summary.request_bytes += static_cast<uint64_t>(req.size);
    if (summary.requests == 1 || req.size < summary.min_size) summary.min_size = req.size;
    if (req.size > summary.max_size) summary.max_size = req.size;
    if (req.id > summary.max_id) summary.max_id = req.id;
    if (req.id > static_cast<int64_t>(std::numeric_limits<int>::max())) summary.id_fits_in_int32 = false;
    if (!first_size.count(req.id)) {
      first_size.emplace(req.id, req.size);
      summary.unique_bytes += static_cast<uint64_t>(req.size);
    }
    return limit == 0 || summary.requests < limit;
  };
  const bool ok = oracle ? for_each_oracle_general(path, visit, error) : for_each_request(path, visit, error);
  if (!ok) return summary;
  summary.unique_objects = first_size.size();
  return summary;
}

std::vector<Request> make_zipf(uint64_t requests, int64_t objects, double alpha, uint32_t seed,
                               bool variable_sizes, uint64_t time_offset) {
  if (objects < 1) objects = 1;
  std::vector<double> cum(static_cast<size_t>(objects));
  double sum = 0;
  for (int64_t i = 0; i < objects; ++i) {
    sum += std::pow(static_cast<double>(i + 1), -alpha);
    cum[static_cast<size_t>(i)] = sum;
  }
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> uni(0.0, sum);
  std::vector<Request> out;
  out.reserve(static_cast<size_t>(requests));
  for (uint64_t n = 0; n < requests; ++n) {
    const double draw = uni(rng);
    auto it = std::lower_bound(cum.begin(), cum.end(), draw);
    int64_t rank = static_cast<int64_t>(it - cum.begin());
    if (rank >= objects) rank = objects - 1;
    int64_t size = 1;
    if (variable_sizes) size = 1024 + ((rank * 97) % 64) * 1024;
    out.push_back(Request{static_cast<double>(time_offset + n), rank, size});
  }
  return out;
}

void write_zipf_trace(const std::string& path, uint64_t requests, int64_t objects, double alpha,
                      uint32_t seed, bool variable_sizes) {
  std::ofstream out(path);
  out.setf(std::ios::fixed);
  out.precision(0);
  for (const Request& req : make_zipf(requests, objects, alpha, seed, variable_sizes, 0)) {
    out << req.time << ' ' << req.id << ' ' << req.size << '\n';
  }
}

}  // namespace hrs
