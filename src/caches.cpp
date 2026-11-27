#include "hrs/cache.hpp"

#include <list>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace hrs {
namespace {

struct Node {
  int64_t id = 0;
  int64_t size = 0;
  bool visited = false;
  bool friendly = false;
  bool deferred = false;
  int remain = 0;
  int64_t inserted_at = 0;
  int64_t freq = 1;
  double reuse = 0;
  // Last classifier probability seen for this resident. -1 means none.
  double score = -1;
};

using List = std::list<Node>;
using Index = std::unordered_map<int64_t, List::iterator>;

int64_t sum_list(const List& list) {
  int64_t bytes = 0;
  for (const Node& node : list) bytes += node.size;
  return bytes;
}

int count_below(const Index& index, int64_t n) {
  int count = 0;
  for (const auto& entry : index) {
    if (entry.first >= 0 && entry.first < n) ++count;
  }
  return count;
}

std::vector<int64_t> ids_of(const Index& index) {
  std::vector<int64_t> out;
  out.reserve(index.size());
  for (const auto& entry : index) out.push_back(entry.first);
  return out;
}

class LruCache final : public Cache {
 public:
  using Cache::Cache;

  bool on_request(int64_t id, int64_t size, const Decision&) override {
    auto found = index_.find(id);
    if (found != index_.end()) {
      order_.splice(order_.begin(), order_, found->second);
      return true;
    }
    if (!admit(id, size)) return false;
    return false;
  }
  int64_t occupied() const override { return occupied_; }
  int64_t n_objects() const override { return static_cast<int64_t>(index_.size()); }
  int count_resident_below(int64_t n) const override { return count_below(index_, n); }
  std::vector<int64_t> ids() const override { return ids_of(index_); }
  bool contains(int64_t id) const override { return index_.count(id) != 0; }
  bool consistent() const override {
    return sum_list(order_) == occupied_ && index_.size() == order_.size() && occupied_ <= capacity_;
  }

 private:
  bool admit(int64_t id, int64_t size) {
    if (size > capacity_) return false;
    while (occupied_ + size > capacity_ && !order_.empty()) evict();
    if (occupied_ + size > capacity_) return false;
    order_.push_front(Node{id, size});
    index_[id] = order_.begin();
    occupied_ += size;
    return true;
  }
  void evict() {
    occupied_ -= order_.back().size;
    index_.erase(order_.back().id);
    order_.pop_back();
  }
  List order_;
  Index index_;
  int64_t occupied_ = 0;
};

class FifoCache final : public Cache {
 public:
  using Cache::Cache;
  bool on_request(int64_t id, int64_t size, const Decision&) override {
    if (index_.count(id)) return true;
    if (size > capacity_) return false;
    while (occupied_ + size > capacity_ && !order_.empty()) {
      occupied_ -= order_.back().size;
      index_.erase(order_.back().id);
      order_.pop_back();
    }
    if (occupied_ + size > capacity_) return false;
    order_.push_front(Node{id, size});
    index_[id] = order_.begin();
    occupied_ += size;
    return false;
  }
  int64_t occupied() const override { return occupied_; }
  int64_t n_objects() const override { return static_cast<int64_t>(index_.size()); }
  int count_resident_below(int64_t n) const override { return count_below(index_, n); }
  std::vector<int64_t> ids() const override { return ids_of(index_); }
  bool contains(int64_t id) const override { return index_.count(id) != 0; }
  bool consistent() const override {
    return sum_list(order_) == occupied_ && index_.size() == order_.size() && occupied_ <= capacity_;
  }

 private:
  List order_;
  Index index_;
  int64_t occupied_ = 0;
};

class LfuCache final : public Cache {
 public:
  using Cache::Cache;
  bool on_request(int64_t id, int64_t size, const Decision&) override {
    auto found = index_.find(id);
    if (found != index_.end()) {
      Node node = *found->second;
      auto& bucket = buckets_[node.freq];
      bucket.erase(found->second);
      if (bucket.empty()) buckets_.erase(node.freq);
      ++node.freq;
      buckets_[node.freq].push_back(node);
      index_[id] = std::prev(buckets_[node.freq].end());
      return true;
    }
    if (size > capacity_) return false;
    while (occupied_ + size > capacity_ && !buckets_.empty()) evict();
    if (occupied_ + size > capacity_) return false;
    Node node;
    node.id = id;
    node.size = size;
    buckets_[1].push_back(node);
    index_[id] = std::prev(buckets_[1].end());
    occupied_ += size;
    return false;
  }
  int64_t occupied() const override { return occupied_; }
  int64_t n_objects() const override { return static_cast<int64_t>(index_.size()); }
  int count_resident_below(int64_t n) const override { return count_below(index_, n); }
  std::vector<int64_t> ids() const override { return ids_of(index_); }
  bool contains(int64_t id) const override { return index_.count(id) != 0; }
  bool consistent() const override {
    int64_t bytes = 0;
    size_t n = 0;
    for (const auto& entry : buckets_) {
      bytes += sum_list(entry.second);
      n += entry.second.size();
    }
    return bytes == occupied_ && n == index_.size() && occupied_ <= capacity_;
  }

 private:
  void evict() {
    auto bucket = buckets_.begin();
    const Node victim = bucket->second.front();
    bucket->second.pop_front();
    if (bucket->second.empty()) buckets_.erase(bucket);
    occupied_ -= victim.size;
    index_.erase(victim.id);
  }
  std::map<int64_t, List> buckets_;
  Index index_;
  int64_t occupied_ = 0;
};

// Insertion-ordered queue. begin() is the head (newest). The hand walks toward
// the head and wraps from the head back to the tail.
class SieveQueue {
 public:
  explicit SieveQueue(int64_t initial_pass) : pass_unique_(initial_pass) {}

  bool contains(int64_t id) const { return index_.count(id) != 0; }
  Node& at(int64_t id) { return *index_.at(id); }
  bool empty() const { return order_.empty(); }
  int64_t occupied() const { return occupied_; }
  const Index& index() const { return index_; }
  const List& order() const { return order_; }
  int64_t pass_unique() const { return pass_unique_; }

  void note(int64_t id, int64_t size) {
    if (pass_seen_.insert(id).second) pass_bytes_ += size;
  }

  void insert_head(Node node) {
    const int64_t id = node.id;
    const int64_t size = node.size;
    order_.push_front(std::move(node));
    index_[id] = order_.begin();
    occupied_ += size;
  }

  void erase(int64_t id) {
    auto found = index_.find(id);
    if (found == index_.end()) return;
    if (hand_valid_ && hand_ == found->second) {
      hand_valid_ = found->second != order_.begin();
      if (hand_valid_) hand_ = std::prev(found->second);
    }
    occupied_ -= found->second->size;
    order_.erase(found->second);
    index_.erase(found);
    if (order_.empty()) hand_valid_ = false;
  }

  bool evict_sieve() {
    if (order_.empty()) return false;
    park_hand();
    int guard = static_cast<int>(order_.size()) + 2;
    while (guard-- > 0 && !order_.empty()) {
      if (hand_->visited) {
        hand_->visited = false;
        step();
        continue;
      }
      drop_hand();
      return true;
    }
    return false;
  }

 private:
  void park_hand() {
    if (!hand_valid_) {
      hand_ = std::prev(order_.end());
      hand_valid_ = true;
    }
  }

  void close_pass() {
    for (Node& node : order_) node.deferred = false;
    if (pass_bytes_ > 0) pass_unique_ = pass_bytes_;
    pass_bytes_ = 0;
    pass_seen_.clear();
  }

  void step() {
    if (!hand_valid_ || order_.empty()) return;
    if (hand_ == order_.begin()) {
      // The hand walked off the newest object. That object stays.
      close_pass();
      hand_ = std::prev(order_.end());
    } else {
      hand_ = std::prev(hand_);
    }
  }

  void drop_hand() {
    auto victim = hand_;
    const bool at_head = victim == order_.begin();
    if (at_head) hand_valid_ = false;
    else {
      hand_ = std::prev(victim);
      hand_valid_ = true;
    }
    occupied_ -= victim->size;
    index_.erase(victim->id);
    order_.erase(victim);
    if (order_.empty()) hand_valid_ = false;
    // Evicting the newest object also ends the pass. Leaving this
    // uncounted keeps U_last pinned at the cache size whenever the
    // head is a one-time insert, which is the usual case.
    if (at_head) close_pass();
  }

  List order_;
  Index index_;
  List::iterator hand_{};
  bool hand_valid_ = false;
  int64_t occupied_ = 0;
  int64_t pass_bytes_ = 0;
  int64_t pass_unique_ = 0;
  std::unordered_set<int64_t> pass_seen_;
};

class SieveCache final : public Cache {
 public:
  explicit SieveCache(int64_t capacity) : Cache(capacity), queue_(capacity) {}
  bool on_request(int64_t id, int64_t size, const Decision&) override {
    queue_.note(id, size);
    if (queue_.contains(id)) {
      queue_.at(id).visited = true;
      return true;
    }
    if (size > capacity_) return false;
    while (queue_.occupied() + size > capacity_ && !queue_.empty()) queue_.evict_sieve();
    if (queue_.occupied() + size > capacity_) return false;
    Node node;
    node.id = id;
    node.size = size;
    queue_.insert_head(node);
    return false;
  }
  int64_t occupied() const override { return queue_.occupied(); }
  int64_t n_objects() const override { return static_cast<int64_t>(queue_.index().size()); }
  int count_resident_below(int64_t n) const override { return count_below(queue_.index(), n); }
  std::vector<int64_t> ids() const override { return ids_of(queue_.index()); }
  bool contains(int64_t id) const override { return queue_.contains(id); }
  int64_t pass_unique() const override { return queue_.pass_unique(); }
  bool consistent() const override {
    return sum_list(queue_.order()) == queue_.occupied() && queue_.index().size() == queue_.order().size() &&
           queue_.occupied() <= capacity_;
  }

 private:
  SieveQueue queue_;
};

class HrsCache final : public Cache {
 public:
  HrsCache(int64_t capacity, CacheOptions opt) : Cache(capacity), opt_(opt), pass_unique_(capacity) {}

  bool on_request(int64_t id, int64_t size, const Decision& decision) override {
    if (pass_seen_.insert(id).second) pass_bytes_ += size;
    recompute_nursery();
    const bool known = decision.model_ready;
    const bool friendly = known && decision.friendly;
    auto found = index_.find(id);
    if (found != index_.end()) {
      Node& node = *found->second;
      // A hit keeps at least the one pass SIEVE would give it. The original
      // gate can still clear that pass. A friendly hit may be given extra
      // passes. Before a model exists this is SIEVE.
      ++node.freq;
      int sticks = 1;
      if (opt_.graded && known) {
        // 0.5 is HR-Cache's protected-ring cut, used here only as a second
        // pass and not as a second queue.
        if (friendly) sticks = 2;
        if (decision.score >= 0.5) sticks = 3;
      } else if (known && friendly) sticks += opt_.friendly_sticks;
      if (known && friendly && opt_.freq_cap > 1) {
        const int from_hits = node.freq > 1000 ? 1000 : static_cast<int>(node.freq);
        if (from_hits > sticks) sticks = from_hits;
        if (sticks > opt_.freq_cap) sticks = opt_.freq_cap;
      }
      if (opt_.gate && known && !friendly) sticks = 0;
      node.remain = sticks;
      node.visited = sticks > 0;
      node.friendly = friendly;
      node.reuse = decision.reuse;
      if (known) node.score = decision.score;
      return true;
    }
    if (opt_.admit == 3 && known && !friendly && occupied_ + size > capacity_) {
      const Node* victim = next_unprotected();
      if (victim != nullptr && decision.reuse < victim->reuse) return false;
    }
    if (known && !friendly &&
        (opt_.admit == 1 || (opt_.admit == 2 && !decision.seen_before))) {
      return false;
    }
    // Byte hit: a small friendly newcomer must not push out a larger
    // resident that the model still marks friendly. Look at most 64 objects,
    // the same bound that keeps eviction from walking the whole cache.
    if (opt_.byte_admit && known && friendly && occupied_ + size > capacity_) {
      const Node* victim = peek_victim();
      if (victim != nullptr && victim->friendly && victim->size > size) return false;
    }
    // The victim keeps its slot when its stored score is strictly higher.
    // An unscored resident does not block the newcomer. The look stops at
    // 64 objects, and a miss below 0.15 was already refused above.
    if (opt_.score_admit && known && friendly && occupied_ + size > capacity_) {
      const Node* victim = peek_victim();
      if (victim != nullptr && victim->score >= 0 && victim->score > decision.score) return false;
    }
    if (size > capacity_) return false;
    while (occupied_ + size > capacity_ && !order_.empty()) {
      if (!evict_one()) break;
    }
    if (occupied_ + size > capacity_) return false;
    // Checked after admission, so a refused miss stays in the ghost.
    const bool reentry = opt_.ghost && known && friendly && ghost_index_.count(id) != 0;
    Node node;
    node.id = id;
    node.size = size;
    node.friendly = friendly;
    node.freq = 1;
    node.reuse = decision.reuse;
    node.score = known ? decision.score : -1;
    node.inserted_at = insert_clock_;
    if (opt_.graded && known && friendly) {
      node.remain = decision.score >= 0.5 ? 2 : 1;
      node.visited = true;
    } else if (reentry) {
      node.remain = 1;
      node.visited = true;
    }
    if (reentry) forget_ghost(id);
    insert_node(std::move(node), opt_.place == 1 && known && !friendly);
    return false;
  }

  int64_t occupied() const override { return occupied_; }
  int64_t n_objects() const override { return static_cast<int64_t>(index_.size()); }
  int count_resident_below(int64_t n) const override { return count_below(index_, n); }
  std::vector<int64_t> ids() const override { return ids_of(index_); }
  bool contains(int64_t id) const override { return index_.count(id) != 0; }
  int64_t pass_unique() const override { return pass_unique_; }
  bool consistent() const override {
    return sum_list(order_) == occupied_ && index_.size() == order_.size() && occupied_ <= capacity_;
  }

 private:
  // First remain-0 object the hand would consider, without moving the hand
  // or spending a pass. Stops after 64 objects.
  const Node* peek_victim() {
    if (order_.empty()) return nullptr;
    auto it = hand_valid_ ? hand_ : std::prev(order_.end());
    for (int looked = 0; looked < 64; ++looked) {
      if (it->remain == 0 && !(it->friendly && in_nursery(*it))) return &*it;
      if (it == order_.begin()) break;
      it = std::prev(it);
    }
    return nullptr;
  }

  // The object the hand would evict, without clearing any survival passes.
  // Parking an idle hand matches evict_one, so a rejected miss and a later
  // admission look at the same tail.
  const Node* next_unprotected() {
    if (order_.empty()) return nullptr;
    if (!hand_valid_) {
      hand_ = std::prev(order_.end());
      hand_valid_ = true;
    }
    auto it = hand_;
    int guard = static_cast<int>(order_.size());
    while (guard-- > 0) {
      if (it->remain == 0 && !(it->friendly && in_nursery(*it))) return &*it;
      if (it == order_.begin()) it = std::prev(order_.end());
      else it = std::prev(it);
    }
    return nullptr;
  }

  void insert_node(Node node, bool under_hand) {
    const int64_t id = node.id;
    const int64_t size = node.size;
    if (!under_hand || order_.empty() || !hand_valid_) {
      if (under_hand && !order_.empty()) {
        order_.push_back(std::move(node));
        hand_ = std::prev(order_.end());
        hand_valid_ = true;
        index_[id] = hand_;
      } else if (under_hand && order_.empty()) {
        order_.push_back(std::move(node));
        hand_ = order_.begin();
        hand_valid_ = true;
        index_[id] = hand_;
      } else {
        order_.push_front(std::move(node));
        index_[id] = order_.begin();
      }
    } else {
      auto it = order_.insert(hand_, std::move(node));
      hand_ = it;
      index_[id] = it;
    }
    occupied_ += size;
    insert_clock_ += size;
  }

  bool in_nursery(const Node& node) const {
    if (!opt_.nursery || !node.friendly || nursery_bytes_ <= 0) return false;
    return insert_clock_ - node.inserted_at < nursery_bytes_;
  }

  void recompute_nursery() {
    nursery_bytes_ = 0;
    if (!opt_.nursery || pass_unique_ <= 0 || opt_.nursery_rho_lo >= 1.0) return;
    const double rho = static_cast<double>(capacity_) / static_cast<double>(pass_unique_);
    double fraction = 0;
    if (rho >= 1.0) fraction = 0;
    else if (rho <= opt_.nursery_rho_lo) fraction = opt_.nursery_cap;
    else fraction = opt_.nursery_cap * (1.0 - rho) / (1.0 - opt_.nursery_rho_lo);
    if (fraction < 0) fraction = 0;
    nursery_bytes_ = static_cast<int64_t>(fraction * static_cast<double>(capacity_));
  }

  void remember_ghost(int64_t id, size_t limit) {
    auto found = ghost_index_.find(id);
    if (found != ghost_index_.end()) {
      ghost_order_.erase(found->second);
      ghost_index_.erase(found);
    }
    if (limit == 0) return;
    ghost_order_.push_front(id);
    ghost_index_[id] = ghost_order_.begin();
    while (ghost_order_.size() > limit) {
      ghost_index_.erase(ghost_order_.back());
      ghost_order_.pop_back();
    }
  }

  void forget_ghost(int64_t id) {
    auto found = ghost_index_.find(id);
    if (found == ghost_index_.end()) return;
    ghost_order_.erase(found->second);
    ghost_index_.erase(found);
  }

  void close_pass() {
    for (Node& node : order_) node.deferred = false;
    if (pass_bytes_ > 0) pass_unique_ = pass_bytes_;
    pass_bytes_ = 0;
    pass_seen_.clear();
    examined_ = 0;
    pass_span_ = 0;
    no_averse_ahead_ = false;
    recompute_nursery();
  }

  void step(bool* wrapped) {
    if (!hand_valid_ || order_.empty()) return;
    if (hand_ == order_.begin()) {
      close_pass();
      hand_ = std::prev(order_.end());
      if (wrapped) *wrapped = true;
    } else {
      hand_ = std::prev(hand_);
    }
  }

  // A pass also ends after the hand has looked at as many objects as the
  // queue held when the pass started. New inserts at the head otherwise
  // keep the head one step ahead of an always-evicting hand, the wrap
  // never happens, and the nursery stays at its initial width of zero.
  // That is the small-cache regime the nursery is for.
  bool note_examination(bool* post_wrap) {
    if (pass_span_ == 0) pass_span_ = std::max(1, static_cast<int>(order_.size()));
    ++examined_;
    if (examined_ < pass_span_) return false;
    if (post_wrap && *post_wrap) {
      examined_ = 0;
      pass_span_ = 0;
      return true;
    }
    close_pass();
    if (post_wrap) *post_wrap = true;
    return true;
  }

  bool evict_one() {
    if (order_.empty()) return false;
    if (!hand_valid_) {
      hand_ = std::prev(order_.end());
      hand_valid_ = true;
    }
    bool post_wrap = false;
    int guard = static_cast<int>(order_.size()) * 3 + 3;
    while (guard-- > 0 && !order_.empty()) {
      Node& node = *hand_;
      if (node.remain > 0) {
        --node.remain;
        node.visited = node.remain > 0;
        step(&post_wrap);
        note_examination(&post_wrap);
        continue;
      }
      if (!post_wrap && node.friendly && !node.deferred && in_nursery(node)) {
        node.deferred = true;
        step(&post_wrap);
        note_examination(&post_wrap);
        continue;
      }
      // The one-bit gap at eviction time: a friendly object and a one-time
      // object can both have no passes left. Prefer an averse victim within
      // the next 64 objects. A longer walk made a full cache stall for tens
      // of minutes between progress lines. If those 64 contain none, and the
      // pass has already been checked to the head, do not walk again.
      if (opt_.prefer_averse && !no_averse_ahead_ && node.friendly && hand_ != order_.begin()) {
        bool found = false;
        int looked = 0;
        for (auto it = std::prev(hand_); ; it = std::prev(it)) {
          ++looked;
          if (it->remain == 0 && !it->friendly) {
            hand_ = it;
            found = true;
            break;
          }
          if (it == order_.begin() || looked >= 64) break;
        }
        if (!found && looked < 64) no_averse_ahead_ = true;
      }
      note_examination(&post_wrap);
      auto victim = hand_;
      const bool at_head = victim == order_.begin();
      const int64_t victim_id = victim->id;
      const size_t ghost_limit = index_.size();
      if (at_head) hand_valid_ = false;
      else {
        hand_ = std::prev(victim);
        hand_valid_ = true;
      }
      occupied_ -= victim->size;
      index_.erase(victim_id);
      order_.erase(victim);
      if (opt_.ghost) remember_ghost(victim_id, ghost_limit);
      if (order_.empty()) hand_valid_ = false;
      if (at_head) close_pass();
      return true;
    }
    return false;
  }

  CacheOptions opt_;
  List order_;
  Index index_;
  List::iterator hand_{};
  bool hand_valid_ = false;
  bool no_averse_ahead_ = false;
  int64_t occupied_ = 0;
  int64_t insert_clock_ = 0;
  int64_t nursery_bytes_ = 0;
  int64_t pass_bytes_ = 0;
  int64_t pass_unique_ = 0;
  int examined_ = 0;
  int pass_span_ = 0;
  std::unordered_set<int64_t> pass_seen_;
  // Newest evicted id at the front. Ids only: nothing here is added to
  // occupied_. The length is capped at the cache's object count.
  std::list<int64_t> ghost_order_;
  std::unordered_map<int64_t, std::list<int64_t>::iterator> ghost_index_;
};

// Two LRU rings. Cold is evicted first. Before the model exists every object
// is cold, which is what the public HR-Cache binary does with a probability
// that is still zero.
class RingCache final : public Cache {
 public:
  using Cache::Cache;
  bool on_request(int64_t id, int64_t size, const Decision& decision) override {
    const bool friendly = decision.model_ready && decision.friendly;
    if (relocate(id, friendly)) return true;
    if (size > capacity_) return false;
    while (occupied_ + size > capacity_ && occupied_ > 0) {
      if (!evict_one()) break;
    }
    if (occupied_ + size > capacity_) return false;
    Node node;
    node.id = id;
    node.size = size;
    node.friendly = friendly;
    List& dest = friendly ? hot_ : cold_;
    dest.push_front(node);
    index_[id] = {friendly, dest.begin()};
    occupied_ += size;
    return false;
  }
  int64_t occupied() const override { return occupied_; }
  int64_t n_objects() const override { return static_cast<int64_t>(index_.size()); }
  int count_resident_below(int64_t n) const override {
    int count = 0;
    for (const auto& entry : index_) {
      if (entry.first >= 0 && entry.first < n) ++count;
    }
    return count;
  }
  std::vector<int64_t> ids() const override {
    std::vector<int64_t> out;
    out.reserve(index_.size());
    for (const auto& entry : index_) out.push_back(entry.first);
    return out;
  }
  bool contains(int64_t id) const override { return index_.count(id) != 0; }
  bool consistent() const override {
    return sum_list(hot_) + sum_list(cold_) == occupied_ && occupied_ <= capacity_ &&
           index_.size() == hot_.size() + cold_.size();
  }

 private:
  struct Where {
    bool hot = false;
    List::iterator it{};
  };

  bool relocate(int64_t id, bool friendly) {
    auto found = index_.find(id);
    if (found == index_.end()) return false;
    List& src = found->second.hot ? hot_ : cold_;
    Node node = *found->second.it;
    src.erase(found->second.it);
    node.friendly = friendly;
    List& dest = friendly ? hot_ : cold_;
    dest.push_front(node);
    found->second = Where{friendly, dest.begin()};
    return true;
  }

  bool evict_one() {
    List* src = !cold_.empty() ? &cold_ : (!hot_.empty() ? &hot_ : nullptr);
    if (src == nullptr) return false;
    const bool hot = src == &hot_;
    const Node victim = src->back();
    src->pop_back();
    index_.erase(victim.id);
    occupied_ -= victim.size;
    (void)hot;
    return true;
  }

  List hot_;
  List cold_;
  std::unordered_map<int64_t, Where> index_;
  int64_t occupied_ = 0;
};

// Ablation: HR-Cache's two classes, with the protected class stored in a
// SIEVE queue instead of an LRU ring. Cold objects are still evicted first.
class HrSieveQ final : public Cache {
 public:
  explicit HrSieveQ(int64_t capacity) : Cache(capacity), hot_(capacity) {}

  bool on_request(int64_t id, int64_t size, const Decision& decision) override {
    hot_.note(id, size);
    const bool friendly = decision.model_ready && decision.friendly;
    if (hot_.contains(id)) {
      if (friendly) {
        hot_.at(id).visited = true;
        hot_.at(id).friendly = true;
      } else {
        Node node = hot_.at(id);
        hot_.erase(id);
        node.visited = false;
        node.friendly = false;
        cold_.push_front(node);
        cold_index_[id] = cold_.begin();
        cold_bytes_ += node.size;
      }
      return true;
    }
    auto cold = cold_index_.find(id);
    if (cold != cold_index_.end()) {
      if (friendly) {
        Node node = *cold->second;
        cold_bytes_ -= node.size;
        cold_.erase(cold->second);
        cold_index_.erase(cold);
        node.visited = true;
        node.friendly = true;
        hot_.insert_head(node);
      } else {
        cold_.splice(cold_.begin(), cold_, cold->second);
      }
      return true;
    }
    if (size > capacity_) return false;
    while (hot_.occupied() + cold_bytes_ + size > capacity_ && (!cold_.empty() || !hot_.empty())) {
      if (!cold_.empty()) {
        cold_bytes_ -= cold_.back().size;
        cold_index_.erase(cold_.back().id);
        cold_.pop_back();
      } else if (!hot_.evict_sieve()) {
        break;
      }
    }
    if (hot_.occupied() + cold_bytes_ + size > capacity_) return false;
    Node node;
    node.id = id;
    node.size = size;
    node.friendly = friendly;
    if (friendly) {
      hot_.insert_head(node);
    } else {
      cold_.push_front(node);
      cold_index_[id] = cold_.begin();
      cold_bytes_ += size;
    }
    return false;
  }

  int64_t occupied() const override { return hot_.occupied() + cold_bytes_; }
  int64_t n_objects() const override {
    return static_cast<int64_t>(hot_.index().size() + cold_index_.size());
  }
  int count_resident_below(int64_t n) const override {
    return count_below(hot_.index(), n) + count_below(cold_index_, n);
  }
  std::vector<int64_t> ids() const override {
    auto out = ids_of(hot_.index());
    auto cold = ids_of(cold_index_);
    out.insert(out.end(), cold.begin(), cold.end());
    return out;
  }
  bool contains(int64_t id) const override { return hot_.contains(id) || cold_index_.count(id) != 0; }
  int64_t pass_unique() const override { return hot_.pass_unique(); }
  bool consistent() const override {
    return sum_list(hot_.order()) == hot_.occupied() && sum_list(cold_) == cold_bytes_ &&
           occupied() <= capacity_;
  }

 private:
  SieveQueue hot_;
  List cold_;
  Index cold_index_;
  int64_t cold_bytes_ = 0;
};

}  // namespace

// CLOCK: a hit sets the reference bit and does not move the object.
// The hand walks a circle, clears a set bit, and replaces the first clear one.
// A newcomer is written into the vacated slot, so it does not jump the queue
// the way a SIEVE insert at the head does.
class ClockCache final : public Cache {
 public:
  using Cache::Cache;

  bool on_request(int64_t id, int64_t size, const Decision&) override {
    auto found = index_.find(id);
    if (found != index_.end()) {
      found->second->visited = true;
      return true;
    }
    if (size > capacity_) return false;
    bool evicted = false;
    while (occupied_ + size > capacity_ && !order_.empty()) {
      if (!evict_one()) break;
      evicted = true;
    }
    if (occupied_ + size > capacity_) return false;
    Node node;
    node.id = id;
    node.size = size;
    // Until the cache is full, append. After a replacement, the newcomer
    // occupies the slot the hand just cleared.
    if (evicted && hand_valid_ && !order_.empty()) {
      auto it = order_.insert(hand_, node);
      index_[id] = it;
    } else {
      order_.push_back(node);
      index_[id] = std::prev(order_.end());
      if (!hand_valid_) {
        hand_ = order_.begin();
        hand_valid_ = true;
      }
    }
    occupied_ += size;
    return false;
  }

  int64_t occupied() const override { return occupied_; }
  int64_t n_objects() const override { return static_cast<int64_t>(index_.size()); }
  int count_resident_below(int64_t n) const override { return count_below(index_, n); }
  std::vector<int64_t> ids() const override { return ids_of(index_); }
  bool contains(int64_t id) const override { return index_.count(id) != 0; }
  bool consistent() const override {
    return sum_list(order_) == occupied_ && index_.size() == order_.size() && occupied_ <= capacity_;
  }

 private:
  bool evict_one() {
    if (order_.empty()) return false;
    if (!hand_valid_) {
      hand_ = order_.begin();
      hand_valid_ = true;
    }
    int guard = static_cast<int>(order_.size()) * 2 + 2;
    while (guard-- > 0 && !order_.empty()) {
      if (hand_->visited) {
        hand_->visited = false;
        ++hand_;
        if (hand_ == order_.end()) hand_ = order_.begin();
        continue;
      }
      auto victim = hand_;
      auto next = std::next(victim);
      occupied_ -= victim->size;
      index_.erase(victim->id);
      order_.erase(victim);
      if (order_.empty()) {
        hand_valid_ = false;
      } else if (next == order_.end()) {
        hand_ = order_.begin();
        hand_valid_ = true;
      } else {
        hand_ = next;
        hand_valid_ = true;
      }
      return true;
    }
    return false;
  }

  List order_;
  Index index_;
  List::iterator hand_{};
  bool hand_valid_ = false;
  int64_t occupied_ = 0;
};

std::unique_ptr<Cache> make_cache(const std::string& policy, int64_t capacity, CacheOptions opt) {
  if (policy == "lru") return std::make_unique<LruCache>(capacity);
  if (policy == "fifo") return std::make_unique<FifoCache>(capacity);
  if (policy == "lfu") return std::make_unique<LfuCache>(capacity);
  if (policy == "sieve") return std::make_unique<SieveCache>(capacity);
  if (policy == "clock") return std::make_unique<ClockCache>(capacity);
  if (policy == "hr") return std::make_unique<RingCache>(capacity);
  if (policy == "hr-sieve-q") return std::make_unique<HrSieveQ>(capacity);
  if (policy == "hrs") return std::make_unique<HrsCache>(capacity, opt);
  return nullptr;
}

}  // namespace hrs
