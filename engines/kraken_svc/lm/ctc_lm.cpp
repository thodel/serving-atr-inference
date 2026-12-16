// CTC prefix beam search with a character n-gram, for kraken's recognisers (#309).
//
// A reading is scored as  log P(image) + alpha * log P(text) + beta * length.
// P(text) comes from one or two character n-grams (interpolated Witten-Bell,
// mixed linearly) over the recogniser's own classes: class 0 is the CTC blank
// and, for the language model, the end of a line.
//
// The search and its settings are the ones measured in agentic_historian#962
// and on the St. Gallen letters (#309). What is new here is the way back from
// the text to the image: kraken wants (class, start, end, confidence) for every
// character, so the winning text is aligned to the frames afterwards (Viterbi).
//
// C interface only, called through ctypes. Nothing here keeps global state; an
// `Lm` is read-only once built, so any number of threads may decode with it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef ATR_SOURCE_HASH
#define ATR_SOURCE_HASH "unknown"
#endif

namespace {

using u64 = uint64_t;
constexpr double kNegInf = -1e300;
constexpr int kHistory = 14;       // characters of context handed to the n-gram
constexpr int kMaxClasses = 24;    // classes kept per frame, as in the measurement
constexpr float kMinProb = 1e-5f;

inline u64 mix(u64 x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27; x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// The key of a context, extended by the character before it.
inline u64 extend(u64 h, int c) { return mix(h * 0x9E3779B97F4A7C15ULL + static_cast<u64>(c) + 1) | 1; }
inline u64 ngram_key(u64 context, int w) {
  return mix(context ^ (static_cast<u64>(w) * 0xD6E8FEB86659FD93ULL + 0x1234567)) | 1;
}

// Open addressing, two counters per key. Key 0 means an empty slot.
struct Table {
  std::vector<u64> key;
  std::vector<uint32_t> a, b;
  u64 mask = 0, used = 0;

  void init(u64 size) {
    key.assign(size, 0); a.assign(size, 0); b.assign(size, 0);
    mask = size - 1; used = 0;
  }
  u64 slot(u64 h) const {
    u64 i = mix(h) & mask;
    while (key[i] && key[i] != h) i = (i + 1) & mask;
    return i;
  }
  u64 add(u64 h) {
    if (used * 10 > mask * 6) grow();
    u64 i = slot(h);
    if (!key[i]) { key[i] = h; used++; }
    return i;
  }
  void grow() {
    Table t;
    t.init((mask + 1) * 2);
    for (u64 i = 0; i <= mask; i++)
      if (key[i]) {
        u64 j = t.slot(key[i]);
        t.key[j] = key[i]; t.a[j] = a[i]; t.b[j] = b[i]; t.used++;
      }
    std::swap(*this, t);
  }
};

struct Lm {
  int order = 0, classes = 0;
  Table grams;     // a = how often the character followed this context
  Table contexts;  // a = how often the context occurred, b = distinct followers

  void build(const int16_t* t, size_t n, int order_, int classes_) {
    order = order_; classes = classes_;
    grams.init(1 << 16); contexts.init(1 << 16);
    for (size_t i = 1; i < n; i++) {
      u64 h = 7;
      for (int o = 0; o < order; o++) {          // context t[i-o .. i-1], never across a line end
        if (o) {
          if (i < static_cast<size_t>(o)) break;
          h = extend(h, t[i - o]);
        }
        u64 j = grams.add(ngram_key(h, t[i]));
        u64 k = contexts.add(h | 1);
        if (!grams.a[j]++) contexts.b[k]++;
        contexts.a[k]++;
        if (o && t[i - o] == 0) break;
      }
    }
  }

  double p(const int16_t* ctx, int len, int w) const {
    double r = 1.0 / classes;
    u64 h = 7;
    for (int o = 0; o < order; o++) {
      if (o) {
        if (o > len) break;
        h = extend(h, ctx[len - o]);
      }
      u64 k = contexts.slot(h | 1);
      if (!contexts.key[k]) break;
      double types = contexts.b[k], total = contexts.a[k];
      u64 j = grams.slot(ngram_key(h, w));
      double count = grams.key[j] ? grams.a[j] : 0;
      r = (count + types * r) / (total + types);
      if (o && ctx[len - o] == 0) break;
    }
    return r;
  }
};

struct Mixture {
  const Lm* first;
  const Lm* second;    // may be null
  double weight;       // of the first
  double p(const int16_t* ctx, int len, int w) const {
    if (!second) return first->p(ctx, len, w);
    return weight * first->p(ctx, len, w) + (1 - weight) * second->p(ctx, len, w);
  }
};

using Frame = std::vector<std::pair<int16_t, float>>;

inline double log_add(double x, double y) {
  if (x < y) std::swap(x, y);
  return y <= kNegInf ? x : x + std::log1p(std::exp(y - x));
}

std::vector<Frame> frames_of(const float* probs, int classes, int stride, int length) {
  std::vector<Frame> out(length);
  std::vector<std::pair<float, int>> c;
  for (int t = 0; t < length; t++) {
    c.clear();
    for (int k = 0; k < classes; k++) {
      float p = probs[static_cast<size_t>(k) * stride + t];
      if (p >= kMinProb) c.emplace_back(-p, k);
    }
    std::sort(c.begin(), c.end());
    if (static_cast<int>(c.size()) > kMaxClasses) c.resize(kMaxClasses);
    for (auto& x : c) out[t].emplace_back(static_cast<int16_t>(x.second), -x.first);
  }
  return out;
}

struct Node {
  int parent;
  int16_t c;
  int length;
  double lm;
  std::vector<std::pair<int16_t, int>> children;
};

struct Hypothesis { int node; double blank, label, score; };

std::vector<int16_t> search(const std::vector<Frame>& frames, const Mixture& lm, double alpha,
                            double beta, int beam_size) {
  std::vector<Node> tree;
  tree.reserve(4096);
  tree.push_back({-1, 0, 0, 0.0, {}});
  std::vector<Hypothesis> beam{{0, 0.0, kNegInf, 0.0}}, next;
  std::unordered_map<int, int> index;

  // log P(c | the text at node)
  auto lm_log = [&](int node, int c) {
    int16_t back[kHistory], ctx[kHistory];
    int m = 0, q = node;
    while (m < kHistory) {
      back[m++] = tree[q].c;
      if (tree[q].parent < 0) break;
      q = tree[q].parent;
    }
    for (int i = 0; i < m; i++) ctx[i] = back[m - 1 - i];
    return std::log(lm.p(ctx, m, c));
  };
  auto child = [&](int node, int16_t c) {
    for (auto& k : tree[node].children) if (k.first == c) return k.second;
    double l = alpha != 0 ? lm_log(node, c) : 0.0;
    int id = static_cast<int>(tree.size());
    int length = tree[node].length + 1;
    double sum = tree[node].lm + l;
    tree.push_back({node, c, length, sum, {}});
    tree[node].children.push_back({c, id});
    return id;
  };

  for (auto& f : frames) {
    next.clear(); index.clear();
    auto get = [&](int node) -> Hypothesis& {
      auto i = index.find(node);
      if (i != index.end()) return next[i->second];
      index[node] = static_cast<int>(next.size());
      next.push_back({node, kNegInf, kNegInf, 0.0});
      return next.back();
    };
    double log_blank = kNegInf;
    for (auto& x : f) if (x.first == 0) log_blank = std::log(static_cast<double>(x.second));
    for (auto& h : beam) {
      double total = log_add(h.blank, h.label);
      if (log_blank > kNegInf) { Hypothesis& g = get(h.node); g.blank = log_add(g.blank, total + log_blank); }
      for (auto& x : f) {
        int16_t c = x.first;
        if (!c) continue;
        double lp = std::log(static_cast<double>(x.second));
        if (c == tree[h.node].c && tree[h.node].parent >= 0) {
          { Hypothesis& g = get(h.node); g.label = log_add(g.label, h.label + lp); }
          if (h.blank > kNegInf) { Hypothesis& g = get(child(h.node, c)); g.label = log_add(g.label, h.blank + lp); }
        } else {
          Hypothesis& g = get(child(h.node, c));
          g.label = log_add(g.label, total + lp);
        }
      }
    }
    for (auto& h : next)
      h.score = log_add(h.blank, h.label) + alpha * tree[h.node].lm + beta * tree[h.node].length;
    if (static_cast<int>(next.size()) > beam_size) {
      std::nth_element(next.begin(), next.begin() + beam_size, next.end(),
                       [](const Hypothesis& x, const Hypothesis& y) { return x.score > y.score; });
      next.resize(beam_size);
    }
    if (next.empty()) continue;
    std::swap(beam, next);
  }

  double best = kNegInf * 10;
  int node = 0;
  for (auto& h : beam) {
    double s = log_add(h.blank, h.label) + alpha * tree[h.node].lm + beta * tree[h.node].length;
    if (alpha != 0) s += alpha * lm_log(h.node, 0);       // the line ends here
    if (s > best) { best = s; node = h.node; }
  }
  std::vector<int16_t> out;
  for (int q = node; tree[q].parent >= 0; q = tree[q].parent) out.push_back(tree[q].c);
  std::reverse(out.begin(), out.end());
  return out;
}

// The most probable way of writing `text` onto the frames. State 2i is the gap
// before character i, state 2i+1 the character itself.
bool align(const std::vector<Frame>& frames, const std::vector<int16_t>& text, int32_t* start,
           int32_t* end, float* confidence) {
  const int n = static_cast<int>(text.size()), states = 2 * n + 1, length = static_cast<int>(frames.size());
  if (!n) return true;
  std::vector<double> score(states, kNegInf), now(states);
  std::vector<int8_t> step(static_cast<size_t>(length) * states, 0);
  auto prob = [&](int t, int c) -> float {
    for (auto& x : frames[t]) if (x.first == c) return x.second;
    return 0.0f;
  };
  for (int t = 0; t < length; t++) {
    for (int s = 0; s < states; s++) {
      double best = kNegInf; int from = 0;
      if (t == 0) {
        if (s <= 1) best = 0;
      } else {
        best = score[s];
        if (s >= 1 && score[s - 1] > best) { best = score[s - 1]; from = 1; }
        // from one character straight to the next, unless CTC needs a blank between them
        if (s >= 3 && (s & 1) && text[s / 2] != text[s / 2 - 1] && score[s - 2] > best) { best = score[s - 2]; from = 2; }
      }
      float p = prob(t, (s & 1) ? text[s / 2] : 0);
      now[s] = (best <= kNegInf || p <= 0) ? kNegInf : best + std::log(static_cast<double>(p));
      step[static_cast<size_t>(t) * states + s] = static_cast<int8_t>(from);
    }
    std::swap(score, now);
  }
  int s = score[states - 1] >= score[states - 2] ? states - 1 : states - 2;
  if (score[s] <= kNegInf) return false;
  for (int i = 0; i < n; i++) { start[i] = -1; end[i] = -1; confidence[i] = 0; }
  for (int t = length - 1; t >= 0; t--) {
    if (s & 1) {
      int i = s / 2;
      if (end[i] < 0) end[i] = t;
      start[i] = t;
      confidence[i] = std::max(confidence[i], prob(t, text[i]));
    }
    s -= step[static_cast<size_t>(t) * states + s];
  }
  return true;
}

}  // namespace

extern "C" {

const char* atr_source_hash() { return ATR_SOURCE_HASH; }

// tokens: classes of the training lines, each line followed by 0, with one 0 in front.
void* atr_lm_build(const int16_t* tokens, int64_t n, int order, int classes) {
  if (n < 2 || order < 1 || order > kHistory || classes < 2) return nullptr;
  for (int64_t i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= classes) return nullptr;
  try {
    Lm* lm = new Lm;
    try { lm->build(tokens, static_cast<size_t>(n), order, classes); } catch (...) { delete lm; throw; }
    return lm;
  } catch (const std::bad_alloc&) { return nullptr; }
}

void atr_lm_free(void* lm) { delete static_cast<Lm*>(lm); }

int64_t atr_lm_bytes(const void* p) {
  const Lm* lm = static_cast<const Lm*>(p);
  return static_cast<int64_t>((lm->grams.mask + 1 + lm->contexts.mask + 1) * 16);
}

double atr_lm_log_prob(const void* lm, const int16_t* context, int length, int w) {
  return std::log(static_cast<const Lm*>(lm)->p(context, length, w));
}

// probs: classes x stride, row-major; the first `length` columns are the line.
// The output arrays hold `length` entries: CTC cannot write more characters than frames.
// Returns the number of characters, -1 for bad arguments or memory, -2 when no alignment exists.
int atr_decode(const float* probs, int classes, int stride, int length, const void* first, const void* second,
               double weight, double alpha, double beta, int beam, int32_t* label, int32_t* start, int32_t* end,
               float* confidence) {
  const Lm* a = static_cast<const Lm*>(first);
  const Lm* b = static_cast<const Lm*>(second);
  if (!a || a->classes != classes || (b && b->classes != classes) || length < 0 || length > stride || beam < 1) return -1;
  try {
    std::vector<Frame> frames = frames_of(probs, classes, stride, length);
    std::vector<int16_t> text = search(frames, Mixture{a, b, weight}, alpha, beta, beam);
    if (!align(frames, text, start, end, confidence)) return -2;
    for (size_t i = 0; i < text.size(); i++) label[i] = text[i];
    return static_cast<int>(text.size());
  } catch (const std::bad_alloc&) { return -1; }
}

}  // extern "C"
