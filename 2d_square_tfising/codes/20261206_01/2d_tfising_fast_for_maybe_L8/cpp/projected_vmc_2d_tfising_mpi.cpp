// Projected generalized-Pfaffian VMC for the 2D transverse-field Ising model.
//
// This code is a TFIM fork of the user's 2D Heisenberg projected-Pfaffian VMC.
// The Pfaffian/MPI/SR infrastructure is retained, while the physics is changed to
//
//   H = -J sum_<ij> X_i X_j - Gamma sum_i Z_i
//
// with the same multi-twist direct OrbitalGeneral parameterization used by
// mvmc/generate_multiflux_defs.py in the companion clean release:
//
//   f^{ss'}_{ij} = (-1)^(x_i * dy) A^{ss'}_{dx,dy,wx,wy},
//
// including same-spin antisymmetry and all four torus winding/twist sectors.
// For even L the number of real classes is 8 L (L-1) + 1.
//
// Physical projections:
//   * P_{k=(0,0)} P_{A1(C4v)}: exact sum over translations x C4v.
//   * P_{Z2,+}: the Monte Carlo Hilbert space is restricted to even N_down and
//     every proposal flips two spins, exactly matching the parity-sector logic
//     of the supplied mVMC pair-flip patch.
//
// IMPORTANT convention note:
// mVMC's TransSym file contains the global site-permutation sign because its
// fermionic implementation needs that sign to realize a physical spin-space
// permutation.  Here the projector is applied directly to spin configurations,
// so no extra fermionic permutation sign is inserted in the group average.
// These are the same physical k=0, A1(C4v) projector in the two conventions.
//
// The SR optimizer fixes one OrbitalGeneral class to remove the physically
// irrelevant overall scale of F.  Parameter files use the same indexed direct
// class coordinates as the mVMC generator.

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef VMC_SERIAL
#include <mpi.h>
#endif

namespace tfim2d {

using cdouble = std::complex<double>;
using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;
using CVec = Eigen::VectorXcd;
using CMat = Eigen::MatrixXcd;

constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
constexpr int MAX_WORDS = 4; // up to 256 sites

// -----------------------------------------------------------------------------
// MPI portability layer
// -----------------------------------------------------------------------------
struct MpiContext {
  int rank = 0, size = 1;
  bool owner = false;
  MpiContext(int *argc, char ***argv) {
#ifndef VMC_SERIAL
    int init = 0;
    MPI_Initialized(&init);
    if (!init) {
      MPI_Init(argc, argv);
      owner = true;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#else
    (void)argc;
    (void)argv;
#endif
  }
  ~MpiContext() {
#ifndef VMC_SERIAL
    int fin = 0;
    MPI_Finalized(&fin);
    if (owner && !fin)
      MPI_Finalize();
#endif
  }
  double sum(double x) const {
#ifndef VMC_SERIAL
    double y = 0;
    MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return y;
#else
    return x;
#endif
  }
  long long sum(long long x) const {
#ifndef VMC_SERIAL
    long long y = 0;
    MPI_Allreduce(&x, &y, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return y;
#else
    return x;
#endif
  }
  double max(double x) const {
#ifndef VMC_SERIAL
    double y = 0;
    MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return y;
#else
    return x;
#endif
  }
  Vec sum(const Vec &x) const {
#ifndef VMC_SERIAL
    Vec y(x.size());
    MPI_Allreduce(x.data(), y.data(), (int)x.size(), MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    return y;
#else
    return x;
#endif
  }
  void bcast_int(int &x, int root = 0) const {
#ifndef VMC_SERIAL
    MPI_Bcast(&x, 1, MPI_INT, root, MPI_COMM_WORLD);
#else
    (void)x;
    (void)root;
#endif
  }
  void bcast_double(double &x, int root = 0) const {
#ifndef VMC_SERIAL
    MPI_Bcast(&x, 1, MPI_DOUBLE, root, MPI_COMM_WORLD);
#else
    (void)x;
    (void)root;
#endif
  }
  void bcast_vec(Vec &x, int root = 0) const {
#ifndef VMC_SERIAL
    int n = (int)x.size();
    MPI_Bcast(&n, 1, MPI_INT, root, MPI_COMM_WORLD);
    if (rank != root)
      x.resize(n);
    MPI_Bcast(x.data(), n, MPI_DOUBLE, root, MPI_COMM_WORLD);
#else
    (void)x;
    (void)root;
#endif
  }
};

// -----------------------------------------------------------------------------
// Fixed bit configuration. bit=1 => spin 0/up (Z=+1); bit=0 => spin 1/down.
// -----------------------------------------------------------------------------
struct Config {
  std::array<uint64_t, MAX_WORDS> w{{0, 0, 0, 0}};
  bool operator==(const Config &o) const noexcept { return w == o.w; }
  bool operator!=(const Config &o) const noexcept { return !(*this == o); }
};
struct ConfigHash {
  std::size_t operator()(const Config &c) const noexcept {
    std::size_t h = 0xcbf29ce484222325ULL;
    for (uint64_t x : c.w) {
      std::size_t z = std::hash<uint64_t>{}(x);
      h ^= z + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};
inline bool config_less(const Config &a, const Config &b) {
  for (int k = MAX_WORDS - 1; k >= 0; --k) {
    if (a.w[k] != b.w[k])
      return a.w[k] < b.w[k];
  }
  return false;
}
inline bool getbit(const Config &c, int i) {
  return (c.w[i >> 6] >> (i & 63)) & 1ULL;
}
inline void setbit(Config &c, int i) { c.w[i >> 6] |= 1ULL << (i & 63); }
inline void togglebit(Config &c, int i) { c.w[i >> 6] ^= 1ULL << (i & 63); }
inline Config flip_two(Config c, int i, int j) {
  if (i == j)
    throw std::runtime_error("flip_two requires distinct sites");
  togglebit(c, i);
  togglebit(c, j);
  return c;
}
inline int popcount(const Config &c) {
  int n = 0;
  for (uint64_t x : c.w) {
#if defined(__GNUG__) || defined(__clang__)
    n += __builtin_popcountll(x);
#else
    while (x) {
      x &= x - 1;
      ++n;
    }
#endif
  }
  return n;
}
inline bool even_ndown(const Config &c, int N) {
  return ((N - popcount(c)) & 1) == 0;
}
inline int site_index(int x, int y, int L) {
  x %= L;
  y %= L;
  if (x < 0)
    x += L;
  if (y < 0)
    y += L;
  return x + L * y;
}
inline std::pair<int, int> coords(int i, int L) { return {i % L, i / L}; }
inline Config all_up_config(int N) {
  Config c;
  for (int i = 0; i < N; ++i)
    setbit(c, i);
  return c;
}
inline Config config_from_u64(uint64_t x, int N) {
  Config c;
  c.w[0] = x;
  if (N < 64)
    c.w[0] &= ((1ULL << N) - 1ULL);
  return c;
}
inline std::string config_hex(const Config &c) {
  std::ostringstream os;
  os << std::hex << std::setfill('0');
  bool started = false;
  for (int k = MAX_WORDS - 1; k >= 0; --k) {
    if (c.w[k] || started) {
      if (started)
        os << std::setw(16);
      os << c.w[k];
      started = true;
    }
  }
  if (!started)
    os << 0;
  return os.str();
}

// -----------------------------------------------------------------------------
// LRU cache
// -----------------------------------------------------------------------------
template <class Key, class Value, class Hash = std::hash<Key>> class LRUCache {
  using LI = typename std::list<Key>::iterator;
  struct Entry {
    Value value;
    LI it;
  };
  std::size_t maxsize_;
  std::list<Key> order_;
  std::unordered_map<Key, Entry, Hash> map_;

public:
  explicit LRUCache(std::size_t n = 0) : maxsize_(n) {}
  void clear() {
    map_.clear();
    order_.clear();
  }
  bool get(const Key &k, Value &v) {
    auto it = map_.find(k);
    if (it == map_.end())
      return false;
    order_.splice(order_.end(), order_, it->second.it);
    v = it->second.value;
    return true;
  }
  void put(const Key &k, const Value &v) {
    if (maxsize_ == 0)
      return;
    auto it = map_.find(k);
    if (it != map_.end()) {
      it->second.value = v;
      order_.splice(order_.end(), order_, it->second.it);
      return;
    }
    order_.push_back(k);
    auto li = std::prev(order_.end());
    map_.emplace(k, Entry{v, li});
    if (map_.size() > maxsize_) {
      Key old = order_.front();
      order_.pop_front();
      map_.erase(old);
    }
  }
};

// -----------------------------------------------------------------------------
// Log-Pfaffian routines copied from the Heisenberg implementation.
// -----------------------------------------------------------------------------
struct LogPf {
  double logabs = NEG_INF;
  cdouble phase{0, 0};
  bool ok = false;
};

LogPf logpfaffian_inplace(CMat &A, double pivot_tol = 1e-300) {
  const int n = static_cast<int>(A.rows());
  if (n % 2)
    return {};
  double logabs = 0.0;
  cdouble phase(1.0, 0.0);
  for (int k = 0; k < n - 1; k += 2) {
    Eigen::Index r = 0;
    double mx2 = A.col(k).segment(k + 1, n - k - 1).cwiseAbs2().maxCoeff(&r);
    int p = k + 1 + static_cast<int>(r);
    if (!(std::sqrt(mx2) >= pivot_tol))
      return {};
    if (p != k + 1) {
      const int a = k + 1, b = p;
      std::swap(A(a, k), A(b, k));
      for (int c = a + 1; c < b; ++c) {
        cdouble t = A(c, a);
        A(c, a) = -A(b, c);
        A(b, c) = -t;
      }
      A(b, a) = -A(b, a);
      if (b + 1 < n)
        A.col(a)
            .segment(b + 1, n - b - 1)
            .swap(A.col(b).segment(b + 1, n - b - 1));
      phase = -phase;
    }
    const cdouble piv = -A(k + 1, k);
    const double ap = std::abs(piv);
    if (ap < pivot_tol)
      return {};
    logabs += std::log(ap);
    phase *= piv / ap;
    const int m = n - k - 2;
    if (m > 0) {
      const cdouble ipiv = 1.0 / piv;
      for (int jj = 0; jj < m; ++jj) {
        const int j = k + 2 + jj, len = n - j - 1;
        if (len <= 0)
          break;
        const cdouble s0 = A(j, k) * ipiv, s1 = A(j, k + 1) * ipiv;
        A.col(j).segment(j + 1, len) += s0 * A.col(k + 1).segment(j + 1, len) -
                                        s1 * A.col(k).segment(j + 1, len);
      }
    }
  }
  double aph = std::abs(phase);
  if (aph == 0.0)
    return {};
  return {logabs, phase / aph, true};
}

LogPf logpf_and_inverse(const CMat &M, CMat &X, double &pivratio,
                        double pivot_tol = 1e-300) {
  const int n = static_cast<int>(M.rows());
  pivratio = 0.0;
  if (n % 2)
    return {};
  CMat A = M;
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::vector<cdouble> pivs(n / 2);
  double logabs = 0.0;
  cdouble phase(1.0, 0.0);
  double pmin = std::numeric_limits<double>::infinity(), pmax = 0.0;
  for (int k = 0; k < n - 1; k += 2) {
    Eigen::Index r = 0;
    double mx2 = A.col(k).segment(k + 1, n - k - 1).cwiseAbs2().maxCoeff(&r);
    int p = k + 1 + static_cast<int>(r);
    if (!(std::sqrt(mx2) >= pivot_tol))
      return {};
    if (p != k + 1) {
      const int a = k + 1, b = p;
      for (int c = 0; c <= k; ++c)
        std::swap(A(a, c), A(b, c));
      for (int c = a + 1; c < b; ++c) {
        cdouble t = A(c, a);
        A(c, a) = -A(b, c);
        A(b, c) = -t;
      }
      A(b, a) = -A(b, a);
      if (b + 1 < n)
        A.col(a)
            .segment(b + 1, n - b - 1)
            .swap(A.col(b).segment(b + 1, n - b - 1));
      std::swap(perm[a], perm[b]);
      phase = -phase;
    }
    const cdouble piv = -A(k + 1, k);
    const double ap = std::abs(piv);
    if (ap < pivot_tol)
      return {};
    pivs[k / 2] = piv;
    pmin = std::min(pmin, ap);
    pmax = std::max(pmax, ap);
    logabs += std::log(ap);
    phase *= piv / ap;
    const int m = n - k - 2;
    if (m > 0) {
      const cdouble ipiv = 1.0 / piv;
      for (int jj = 0; jj < m; ++jj) {
        const int j = k + 2 + jj, len = n - j - 1;
        if (len <= 0)
          break;
        const cdouble s0 = A(j, k) * ipiv, s1 = A(j, k + 1) * ipiv;
        A.col(j).segment(j + 1, len) += s0 * A.col(k + 1).segment(j + 1, len) -
                                        s1 * A.col(k).segment(j + 1, len);
      }
    }
  }
  double aph = std::abs(phase);
  if (aph == 0.0)
    return {};
  pivratio = pmax > 0 ? pmin / pmax : 0.0;

  CMat Lm = CMat::Identity(n, n);
  for (int k = 0; k < n - 1; k += 2) {
    const int m = n - k - 2;
    if (m <= 0)
      continue;
    const cdouble ipiv = 1.0 / pivs[k / 2];
    Lm.col(k).tail(m) = A.col(k + 1).tail(m) * ipiv;
    Lm.col(k + 1).tail(m) = -A.col(k).tail(m) * ipiv;
  }
  CMat W = CMat::Identity(n, n);
  Lm.triangularView<Eigen::UnitLower>().solveInPlace(W);
  CMat Y(n, n);
  for (int k = 0; k < n - 1; k += 2) {
    const cdouble ipiv = 1.0 / pivs[k / 2];
    Y.row(k) = -W.row(k + 1) * ipiv;
    Y.row(k + 1) = W.row(k) * ipiv;
  }
  CMat Xt;
  Xt.noalias() = W.transpose().triangularView<Eigen::Upper>() * Y;
  X.resize(n, n);
  for (int c = 0; c < n; ++c)
    for (int r2 = 0; r2 < n; ++r2)
      X(perm[r2], perm[c]) = Xt(r2, c);
  return {logabs, phase / aph, true};
}

inline cdouble ratio_from_log(double ln, cdouble pn, double ld, cdouble pd) {
  if (!std::isfinite(ln))
    return {0, 0};
  if (!std::isfinite(ld) || std::abs(pd) == 0)
    return {std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity()};
  double d = ln - ld;
  if (d > 700)
    return {std::numeric_limits<double>::infinity(), 0};
  if (d < -745)
    return {0, 0};
  return std::exp(d) * pn / pd;
}

// -----------------------------------------------------------------------------
// Exact direct multi-twist OrbitalGeneral class mapping.
// Channel order dd < ud < uu matches Python tuple sorting.
// -----------------------------------------------------------------------------
struct Desc {
  int dx = 0, dy = 0, wx = 0, wy = 0;
  bool operator<(const Desc &o) const {
    return std::tie(dx, dy, wx, wy) < std::tie(o.dx, o.dy, o.wx, o.wy);
  }
  bool operator==(const Desc &o) const {
    return std::tie(dx, dy, wx, wy) == std::tie(o.dx, o.dy, o.wx, o.wy);
  }
};
struct ClassKey {
  int ch = 0; // 0 dd, 1 ud, 2 uu
  Desc d;
  bool operator<(const ClassKey &o) const {
    return std::tie(ch, d.dx, d.dy, d.wx, d.wy) <
           std::tie(o.ch, o.d.dx, o.d.dy, o.d.wx, o.d.wy);
  }
  bool operator==(const ClassKey &o) const {
    return ch == o.ch && d == o.d;
  }
};
struct PairRef {
  int p = -1;
  double sign = 0.0;
};

inline std::pair<Desc, int> descriptor(int i, int j, int L) {
  auto [xi, yi] = coords(i, L);
  auto [xj, yj] = coords(j, L);
  int dx = (xj - xi + L) % L;
  int dy = (yj - yi + L) % L;
  int wx = (xi + dx >= L) ? 1 : 0;
  int wy = (yi + dy >= L) ? 1 : 0;
  int g = ((xi * dy) & 1) ? -1 : 1;
  return {{dx, dy, wx, wy}, g};
}

inline std::pair<ClassKey, int> pair_class_independent(int i, int si, int j,
                                                        int sj, int L) {
  if (si != sj) {
    if (!(si == 0 && sj == 1))
      throw std::runtime_error("spin-major independent-pair assumption violated");
    auto dg = descriptor(i, j, L);
    return {{1, dg.first}, dg.second};
  }
  auto a = descriptor(i, j, L);
  auto b = descriptor(j, i, L);
  int ch = (si == 0) ? 2 : 0;
  if (a.first < b.first || a.first == b.first)
    return {{ch, a.first}, a.second};
  return {{ch, b.first}, -b.second};
}

struct DirectBasis {
  int L = 0, N = 0, P = 0;
  std::vector<ClassKey> keys;
  std::map<ClassKey, int> k2p;
  // for site pairs i<j and spin combination si*2+sj
  std::vector<std::array<PairRef, 4>> sitepair;
  std::vector<int> pi, pj;

  explicit DirectBasis(int L_ = 0) { if (L_ > 0) build(L_); }

  PairRef ref_orbitals(int i, int si, int j, int sj) const {
    int a = i + si * N, b = j + sj * N;
    if (a == b)
      return {-1, 0.0};
    double anti = 1.0;
    if (a > b) {
      std::swap(a, b);
      std::swap(i, j);
      std::swap(si, sj);
      anti = -1.0;
    }
    auto kc = pair_class_independent(i, si, j, sj, L);
    auto it = k2p.find(kc.first);
    if (it == k2p.end())
      throw std::runtime_error("internal class lookup failed");
    return {it->second, anti * kc.second};
  }

  void build(int L_) {
    L = L_;
    if (L < 2 || (L & 1))
      throw std::runtime_error("multi-twist direct basis requires even L>=2");
    N = L * L;
    std::set<ClassKey> ks;
    for (int a = 0; a < 2 * N; ++a) {
      int i = a % N, si = a / N;
      for (int b = a + 1; b < 2 * N; ++b) {
        int j = b % N, sj = b / N;
        ks.insert(pair_class_independent(i, si, j, sj, L).first);
      }
    }
    keys.assign(ks.begin(), ks.end());
    P = (int)keys.size();
    for (int p = 0; p < P; ++p)
      k2p[keys[p]] = p;
    int expected = 8 * L * (L - 1) + 1;
    if (P != expected)
      throw std::runtime_error("class-count mismatch: got " +
                               std::to_string(P) + ", expected " +
                               std::to_string(expected));

    int npair = N * (N - 1) / 2;
    sitepair.resize(npair);
    pi.resize(npair);
    pj.resize(npair);
    int pp = 0;
    for (int i = 0; i < N; ++i)
      for (int j = i + 1; j < N; ++j) {
        pi[pp] = i;
        pj[pp] = j;
        for (int si = 0; si < 2; ++si)
          for (int sj = 0; sj < 2; ++sj)
            sitepair[pp][2 * si + sj] = ref_orbitals(i, si, j, sj);
        ++pp;
      }
  }

  double f_value(const Vec &theta, int i, int si, int j, int sj) const {
    PairRef r = ref_orbitals(i, si, j, sj);
    return r.p < 0 ? 0.0 : r.sign * theta[r.p];
  }

  std::string channel_name(int ch) const {
    if (ch == 0) return "dd";
    if (ch == 1) return "ud";
    return "uu";
  }
};

std::vector<std::pair<int, int>> square_bonds(int L) {
  std::vector<std::pair<int, int>> b;
  for (int y = 0; y < L; ++y)
    for (int x = 0; x < L; ++x) {
      int i = site_index(x, y, L);
      b.push_back({i, site_index(x + 1, y, L)});
      b.push_back({i, site_index(x, y + 1, L)});
    }
  return b;
}

// -----------------------------------------------------------------------------
// k=0 and A1(C4v) physical spin-space projector.
// -----------------------------------------------------------------------------
using Perm = std::vector<uint16_t>;
Perm compose_perm(const Perm &p, const Perm &q) {
  Perm r(q.size());
  for (std::size_t i = 0; i < q.size(); ++i)
    r[i] = p[q[i]];
  return r;
}
std::vector<Perm> translations(int L) {
  int N = L * L;
  std::vector<Perm> out;
  for (int dy = 0; dy < L; ++dy)
    for (int dx = 0; dx < L; ++dx) {
      Perm p(N);
      for (int i = 0; i < N; ++i) {
        auto [x, y] = coords(i, L);
        p[i] = (uint16_t)site_index(x + dx, y + dy, L);
      }
      out.push_back(std::move(p));
    }
  return out;
}
std::vector<Perm> point_group(int L) {
  int N = L * L;
  auto make = [&](auto fn) {
    Perm p(N);
    for (int i = 0; i < N; ++i) {
      auto [x, y] = coords(i, L);
      auto z = fn(x, y);
      p[i] = (uint16_t)site_index(z.first, z.second, L);
    }
    return p;
  };
  Perm id = make([](int x, int y) { return std::make_pair(x, y); });
  Perm c4 = make([](int x, int y) { return std::make_pair(-y, x); });
  Perm mir = make([](int x, int y) { return std::make_pair(-x, y); });
  std::vector<Perm> out;
  Perm r = id;
  for (int k = 0; k < 4; ++k) {
    out.push_back(r);
    out.push_back(compose_perm(r, mir));
    r = compose_perm(c4, r);
  }
  return out;
}
std::vector<Perm> full_space_group(int L) {
  auto tr = translations(L);
  auto pg = point_group(L);
  std::vector<Perm> out;
  out.reserve(tr.size() * pg.size());
  // Same set as Python generator: translations composed with point operations.
  for (auto &g : pg)
    for (auto &t : tr)
      out.push_back(compose_perm(t, g));
  return out;
}
Config permute_config(const Config &c, const Perm &p, int N) {
  Config o;
  for (int i = 0; i < N; ++i)
    if (getbit(c, i))
      setbit(o, p[i]);
  return o;
}

// -----------------------------------------------------------------------------
// Projected Pfaffian wavefunction.
// -----------------------------------------------------------------------------
struct AmpOnly {
  double logabs = NEG_INF;
  cdouble phase{0, 0};
  double cancel = 0;
};
struct AmpO {
  double logabs = NEG_INF;
  cdouble phase{0, 0};
  CVec O;
  double cancel = 0;
};

struct ProjectedWavefunction {
  int L, N, P;
  Vec theta;
  DirectBasis basis;
  std::vector<Perm> full_group, group;
  std::vector<std::pair<int, int>> bonds;
  std::vector<std::array<double, 4>> pair_values;
  std::vector<int> pidx;
  double rcond_tol = 1e-8;
  mutable long long local_fast_fallbacks = 0;
  std::size_t cache_size;
  LRUCache<Config, AmpOnly, ConfigHash> acache;
  LRUCache<Config, AmpO, ConfigHash> ocache;
  LRUCache<Config, Config, ConfigHash> ccache;

  ProjectedWavefunction(int L_, const Vec &t, std::size_t cache = 100000)
      : L(L_), N(L_ * L_), P((int)t.size()), theta(t), basis(L_),
        full_group(full_space_group(L_)), group(full_group), bonds(square_bonds(L_)),
        cache_size(cache), acache(cache), ocache(cache / 4), ccache(cache) {
    if (basis.P != P)
      throw std::runtime_error("parameter count does not match direct basis");
    if (N > 64 * MAX_WORDS)
      throw std::runtime_error("N>256 unsupported");
    pidx.assign(N * N, -1);
    for (int pp = 0; pp < (int)basis.pi.size(); ++pp) {
      int i = basis.pi[pp], j = basis.pj[pp];
      pidx[i * N + j] = pidx[j * N + i] = pp;
    }
    rebuild_pair_values();
  }

  void set_projection(const std::string &mode) {
    if (mode == "full") {
      group = full_group;
    } else if (mode == "k") {
      group = translations(L);
    } else if (mode == "none") {
      Perm id(N);
      std::iota(id.begin(), id.end(), 0);
      group = {id};
    } else {
      throw std::runtime_error("projection must be full|k|none");
    }
    clear();
  }
  void rebuild_pair_values() {
    pair_values.resize(basis.sitepair.size());
    for (std::size_t pp = 0; pp < basis.sitepair.size(); ++pp)
      for (int ab = 0; ab < 4; ++ab) {
        auto r = basis.sitepair[pp][ab];
        pair_values[pp][ab] = r.sign * theta[r.p];
      }
  }
  void set_theta(const Vec &t) {
    if (t.size() != P)
      throw std::runtime_error("theta size mismatch");
    theta = t;
    rebuild_pair_values();
    clear();
  }
  void clear() {
    acache.clear();
    ocache.clear();
    ccache.clear();
  }

  void build_matrix(const Config &bits, CMat &M) const {
    M = CMat::Zero(N, N);
    int pp = 0;
    for (int i = 0; i < N; ++i) {
      int si = getbit(bits, i) ? 0 : 1;
      for (int j = i + 1; j < N; ++j) {
        int sj = getbit(bits, j) ? 0 : 1;
        double v = pair_values[pp][2 * si + sj];
        M(i, j) = v;
        M(j, i) = -v;
        ++pp;
      }
    }
  }

  // M(k,l)=f_{k s_k,l s_l}.  Nm(k,:) is row k with only spin k flipped.
  // This is the discrete-spin (no spin-projection node) version of the
  // Heisenberg fast evaluator's build_MN().
  void build_MN(const Config &bits, CMat &M, CMat *Nm) const {
    M = CMat::Zero(N, N);
    if (Nm)
      *Nm = CMat::Zero(N, N);
    for (int pp = 0; pp < (int)basis.pi.size(); ++pp) {
      int i = basis.pi[pp], j = basis.pj[pp];
      int si = getbit(bits, i) ? 0 : 1;
      int sj = getbit(bits, j) ? 0 : 1;
      const auto &fv = pair_values[pp];
      double m = fv[2 * si + sj];
      M(i, j) = m;
      M(j, i) = -m;
      if (Nm) {
        (*Nm)(i, j) = fv[2 * (1 - si) + sj];
        (*Nm)(j, i) = -fv[2 * si + (1 - sj)];
      }
    }
  }

  CVec O_from_inverse(const Config &bits, const CMat &X) const {
    CVec O = CVec::Zero(P);
    for (int pp = 0; pp < (int)basis.pi.size(); ++pp) {
      int i = basis.pi[pp], j = basis.pj[pp];
      int si = getbit(bits, i) ? 0 : 1;
      int sj = getbit(bits, j) ? 0 : 1;
      auto r = basis.sitepair[pp][2 * si + sj];
      // d log Pf(M) = 1/2 Tr(M^{-1} dM) = -X_ij dM_ij, i<j.
      O[r.p] += -X(i, j) * r.sign;
    }
    return O;
  }

  AmpOnly intrinsic(const Config &bits) const {
    CMat M;
    build_matrix(bits, M);
    auto lp = logpfaffian_inplace(M);
    if (!lp.ok)
      return {};
    return {lp.logabs, lp.phase, 1.0};
  }

  AmpO intrinsic_O(const Config &bits) const {
    CMat M;
    build_matrix(bits, M);
    CMat X;
    double pivratio = 0;
    auto lp = logpf_and_inverse(M, X, pivratio);
    if (!lp.ok || !X.allFinite())
      return {};
    CVec O = O_from_inverse(bits, X);
    return {lp.logabs, lp.phase, std::move(O), 1.0};
  }

  Config canonical(const Config &bits) {
    Config out;
    if (ccache.get(bits, out))
      return out;
    out = bits;
    for (auto &p : group) {
      Config y = permute_config(bits, p, N);
      if (config_less(y, out))
        out = y;
    }
    ccache.put(bits, out);
    return out;
  }

  std::vector<std::pair<Config, double>> orbit(const Config &bits) const {
    std::unordered_map<Config, int, ConfigHash> cnt;
    for (auto &p : group)
      ++cnt[permute_config(bits, p, N)];
    std::vector<std::pair<Config, double>> out;
    out.reserve(cnt.size());
    for (auto &kv : cnt)
      out.push_back({kv.first, double(kv.second) / double(group.size())});
    return out;
  }

  AmpOnly projected_rep(const Config &rep) {
    AmpOnly c;
    if (acache.get(rep, c))
      return c;
    auto orb = orbit(rep);
    double m = NEG_INF;
    std::vector<AmpOnly> av;
    av.reserve(orb.size());
    for (auto &bw : orb) {
      AmpOnly a = intrinsic(bw.first);
      av.push_back(a);
      if (std::isfinite(a.logabs) && bw.second > 0)
        m = std::max(m, a.logabs + std::log(bw.second));
    }
    if (!std::isfinite(m))
      return {};
    cdouble z = 0;
    double asum = 0;
    for (std::size_t k = 0; k < orb.size(); ++k) {
      if (!std::isfinite(av[k].logabs))
        continue;
      double a = std::exp(av[k].logabs + std::log(orb[k].second) - m);
      z += a * av[k].phase;
      asum += a;
    }
    double az = std::abs(z);
    if (az == 0)
      return {};
    c = {m + std::log(az), z / az, az / std::max(asum, 1e-300)};
    acache.put(rep, c);
    return c;
  }

  AmpO projected_rep_O(const Config &rep) {
    AmpO c;
    if (ocache.get(rep, c))
      return c;
    auto orb = orbit(rep);
    double m = NEG_INF;
    std::vector<AmpO> av;
    av.reserve(orb.size());
    for (auto &bw : orb) {
      AmpO a = intrinsic_O(bw.first);
      av.push_back(a);
      if (std::isfinite(a.logabs) && bw.second > 0)
        m = std::max(m, a.logabs + std::log(bw.second));
    }
    if (!std::isfinite(m))
      return {};
    cdouble z = 0;
    CVec num = CVec::Zero(P);
    double asum = 0;
    for (std::size_t k = 0; k < orb.size(); ++k) {
      if (!std::isfinite(av[k].logabs) || av[k].O.size() != P)
        continue;
      double a = std::exp(av[k].logabs + std::log(orb[k].second) - m);
      cdouble zk = a * av[k].phase;
      z += zk;
      num += zk * av[k].O;
      asum += a;
    }
    double az = std::abs(z);
    if (az == 0)
      return {};
    c = {m + std::log(az), z / az, num / z,
         az / std::max(asum, 1e-300)};
    ocache.put(rep, c);
    acache.put(rep, {c.logabs, c.phase, c.cancel});
    return c;
  }

  struct LocalFused {
    bool ok = false;
    AmpOnly amp;
    CVec O;
    cdouble flip_sum{0, 0}; // sum_<ij> Psi(x^ij)/Psi(x)
    int fallbacks = 0;
  };

  // Fused projected local evaluator.
  //
  // For each distinct spatial image y=gx, factor M(y) only once.  Every
  // nearest-neighbour X_i X_j term changes only two rows/columns of M, so its
  // Pfaffian ratio is obtained by the same rank-4 update algebra used in the
  // Heisenberg local_fused() path.  If the pivot-ratio conditioning test fails,
  // that image falls back to direct neighbour Pfaffians for numerical safety.
  LocalFused local_fused(const Config &bits, bool need_O) const {
    LocalFused out;
    if (!even_ndown(bits, N))
      return out;

    auto orb = orbit(bits);
    double mpsi = NEG_INF, asum = 0.0;
    cdouble zpsi(0, 0);
    CVec Onum = CVec::Zero(need_O ? P : 0);

    double mflip = NEG_INF, aflip = 0.0;
    cdouble zflip(0, 0);

    auto add_scalar = [](double logabs, cdouble phase, double &m,
                         cdouble &z, double &as) {
      if (!std::isfinite(logabs) || std::abs(phase) == 0)
        return;
      if (logabs > m) {
        if (std::isfinite(m)) {
          double r = std::exp(m - logabs);
          z *= r;
          as *= r;
        }
        m = logabs;
      }
      double a = std::exp(logabs - m);
      z += a * phase;
      as += a;
    };

    auto add_base = [&](double logabs, cdouble phase, double w,
                        const CVec *Oy) {
      if (!(w > 0.0) || !std::isfinite(logabs) || std::abs(phase) == 0)
        return;
      double l = logabs + std::log(w);
      if (l > mpsi) {
        if (std::isfinite(mpsi)) {
          double r = std::exp(mpsi - l);
          zpsi *= r;
          asum *= r;
          if (need_O)
            Onum *= r;
        }
        mpsi = l;
      }
      double a = std::exp(l - mpsi);
      cdouble zk = a * phase;
      zpsi += zk;
      asum += a;
      if (need_O && Oy)
        Onum += zk * (*Oy);
    };

    auto add_neighbour = [&](double logabs, cdouble phase, double w) {
      if (!(w > 0.0) || !std::isfinite(logabs) || std::abs(phase) == 0)
        return;
      add_scalar(logabs + std::log(w), phase, mflip, zflip, aflip);
    };

    for (const auto &yw : orb) {
      const Config &y = yw.first;
      const double w = yw.second;
      CMat M, Nm, X;
      build_MN(y, M, &Nm);
      double pivratio = 0.0;
      LogPf lp = logpf_and_inverse(M, X, pivratio);

      CVec Oy;
      if (lp.ok && X.allFinite() && need_O)
        Oy = O_from_inverse(y, X);
      add_base(lp.logabs, lp.phase, w,
               (lp.ok && X.allFinite() && need_O) ? &Oy : nullptr);

      const bool fast = lp.ok && X.allFinite() && pivratio > rcond_tol;
      if (fast) {
        // Z = M^{-1} Nm^T is shared by every bond of this spatial image.
        CMat Z;
        Z.noalias() = X * Nm.transpose();
        for (auto e : bonds) {
          int i = e.first, j = e.second;
          if (i > j)
            std::swap(i, j);
          const int pp = pidx[i * N + j];
          const int si = getbit(y, i) ? 0 : 1;
          const int sj = getbit(y, j) ? 0 : 1;
          const auto &fv = pair_values[pp];

          const cdouble Dd = fv[2 * (1 - si) + (1 - sj)];
          const cdouble delta = Dd - M(i, j);
          const cdouble ci = 0.5 * delta - (Nm(i, j) - M(i, j));
          const cdouble cj = -0.5 * delta - (Nm(j, i) - M(j, i));

          CVec wi = Z.col(i) + ci * X.col(j);
          wi[i] += 1.0;
          CVec wj = Z.col(j) + cj * X.col(i);
          wj[j] += 1.0;

          cdouble q23 = ci * wj[j];
          for (int k = 0; k < N; ++k)
            q23 += (Nm(i, k) - M(i, k)) * wj[k];
          const cdouble q01 = X(i, j);
          const cdouble q02 = wi[i] - 1.0;
          const cdouble q03 = wj[i];
          const cdouble q12 = wi[j];
          const cdouble q13 = wj[j] - 1.0;
          const cdouble ratio =
              -(q01 * q23 - q02 * q13 + q03 * q12);
          const double ar = std::abs(ratio);
          if (ar > 0.0 && std::isfinite(ar))
            add_neighbour(lp.logabs + std::log(ar),
                          lp.phase * ratio / ar, w);
        }
      } else {
        ++out.fallbacks;
        ++local_fast_fallbacks;
        // Safe reference path for a singular/poorly conditioned base matrix.
        for (auto e : bonds) {
          Config y2 = flip_two(y, e.first, e.second);
          CMat M2;
          build_matrix(y2, M2);
          LogPf l2 = logpfaffian_inplace(M2);
          if (l2.ok)
            add_neighbour(l2.logabs, l2.phase, w);
        }
      }
    }

    if (!std::isfinite(mpsi))
      return out;
    const double az = std::abs(zpsi);
    if (!(az > 0.0))
      return out;
    out.amp = {mpsi + std::log(az), zpsi / az,
               az / std::max(asum, 1e-300)};
    if (need_O)
      out.O = Onum / zpsi;

    if (std::isfinite(mflip)) {
      const double af = std::abs(zflip);
      if (af > 0.0) {
        AmpOnly num{mflip + std::log(af), zflip / af,
                    af / std::max(aflip, 1e-300)};
        out.flip_sum = ratio_from_log(num.logabs, num.phase,
                                      out.amp.logabs, out.amp.phase);
      }
    }
    out.ok = true;
    return out;
  }

  AmpOnly amplitude(const Config &bits) {
    if (!even_ndown(bits, N))
      return {}; // explicit P_Z2,+ sector
    return projected_rep(canonical(bits));
  }
  AmpO amplitude_O(const Config &bits) {
    if (!even_ndown(bits, N))
      return {};
    return projected_rep_O(canonical(bits));
  }
};

// -----------------------------------------------------------------------------
// TFIM local energy and Monte Carlo sampler.
// -----------------------------------------------------------------------------
inline double real_checked(cdouble z, double tol, const char *name) {
  if (std::abs(z.imag()) > tol * std::max(1.0, std::abs(z.real())))
    throw std::runtime_error(std::string(name) + " has a large imaginary part");
  return z.real();
}

// Slow reference implementation retained for validation of the fused path.
bool local_energy_reference(ProjectedWavefunction &wf, const Config &b, double J,
                            double Gamma, double imag_tol, bool need_O, Vec &O,
                            double &E) {
  auto a = need_O ? wf.amplitude_O(b) : AmpO{};
  AmpOnly aa;
  if (need_O) {
    if (!std::isfinite(a.logabs) || a.O.size() != wf.P)
      return false;
    aa = {a.logabs, a.phase, a.cancel};
    O.resize(wf.P);
    for (int p = 0; p < wf.P; ++p)
      O[p] = real_checked(a.O[p], imag_tol, "O(reference)");
  } else {
    aa = wf.amplitude(b);
    if (!std::isfinite(aa.logabs))
      return false;
  }

  int mz = 0;
  for (int i = 0; i < wf.N; ++i)
    mz += getbit(b, i) ? 1 : -1;
  E = -Gamma * mz;
  for (auto ij : wf.bonds) {
    Config b2 = flip_two(b, ij.first, ij.second);
    auto a2 = wf.amplitude(b2);
    if (!std::isfinite(a2.logabs))
      continue;
    double r = real_checked(
        ratio_from_log(a2.logabs, a2.phase, aa.logabs, aa.phase), imag_tol,
        "TFIM pair-flip ratio(reference)");
    E += -J * r;
  }
  return std::isfinite(E);
}

// Production implementation: one Pfaffian/inverse per spatial image, with all
// X_i X_j neighbours evaluated by rank-4 Pfaffian updates.
bool local_energy(ProjectedWavefunction &wf, const Config &b, double J,
                  double Gamma, double imag_tol, bool need_O, Vec &O,
                  double &E) {
  auto f = wf.local_fused(b, need_O);
  if (!f.ok || !std::isfinite(f.amp.logabs))
    return false;
  if (need_O) {
    if (f.O.size() != wf.P)
      return false;
    O.resize(wf.P);
    for (int p = 0; p < wf.P; ++p)
      O[p] = real_checked(f.O[p], imag_tol, "O(fused)");
  }

  int mz = 0;
  for (int i = 0; i < wf.N; ++i)
    mz += getbit(b, i) ? 1 : -1;
  const double off = real_checked(f.flip_sum, imag_tol,
                                  "TFIM fused pair-flip sum");
  E = -Gamma * mz - J * off;
  return std::isfinite(E);
}

struct DirectSampler {
  ProjectedWavefunction &wf;
  std::mt19937_64 rng;
  double local_prob;
  std::vector<std::pair<int, int>> bonds;
  Config bits;
  AmpOnly cur;

  DirectSampler(ProjectedWavefunction &w, uint64_t seed, double lp,
          const Config *start = nullptr)
      : wf(w), rng(seed), local_prob(lp), bonds(square_bonds(w.L)) {
    bits = start ? *start : all_up_config(w.N);
    refresh();
  }

  void refresh() {
    if (!even_ndown(bits, wf.N))
      throw std::runtime_error("sampler start configuration is not even parity");
    cur = wf.amplitude(bits);
    if (std::isfinite(cur.logabs))
      return;
    std::uniform_int_distribution<int> ds(0, wf.N - 1);
    for (int t = 0; t < 5000; ++t) {
      Config c = all_up_config(wf.N);
      int npairs = ds(rng) % (wf.N / 2 + 1);
      for (int q = 0; q < npairs; ++q) {
        int i = ds(rng), j = ds(rng);
        if (i == j) {
          --q;
          continue;
        }
        c = flip_two(c, i, j);
      }
      if (!even_ndown(c, wf.N))
        continue;
      auto a = wf.amplitude(c);
      if (std::isfinite(a.logabs)) {
        bits = c;
        cur = a;
        return;
      }
    }
    throw std::runtime_error("failed to find a nonzero even-parity start configuration");
  }

  bool step() {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int i, j;
    if (u(rng) < local_prob) {
      std::uniform_int_distribution<int> d(0, (int)bonds.size() - 1);
      auto e = bonds[d(rng)];
      i = e.first;
      j = e.second;
    } else {
      std::uniform_int_distribution<int> d1(0, wf.N - 1);
      i = d1(rng);
      std::uniform_int_distribution<int> d2(0, wf.N - 2);
      j = d2(rng);
      if (j >= i)
        ++j;
    }
    Config nb = flip_two(bits, i, j);
    auto na = wf.amplitude(nb);
    if (!std::isfinite(na.logabs))
      return false;
    double lr = 2.0 * (na.logabs - cur.logabs);
    double lu = std::log(std::max(u(rng), 1e-300));
    if (lr >= 0.0 || lu < lr) {
      bits = nb;
      cur = na;
      return true;
    }
    return false;
  }

  std::pair<std::vector<Config>, double> sample(int ns, int burn, int skip) {
    long long att = 0, acc = 0;
    for (int k = 0; k < burn; ++k) {
      ++att;
      if (step())
        ++acc;
    }
    std::vector<Config> out;
    out.reserve(ns);
    for (int s = 0; s < ns; ++s) {
      for (int k = 0; k < skip; ++k) {
        ++att;
        if (step())
          ++acc;
      }
      out.push_back(bits);
    }
    return {out, att ? double(acc) / double(att) : 0.0};
  }
};


// Stateful Metropolis sampler for projected Pfaffian amplitudes.
//
// Each spatial-projector component keeps its current Pfaffian and inverse.
// A two-spin proposal changes only two rows/columns in every component, so the
// proposed component Pfaffian is obtained from a rank-4 skew update.  On an
// accepted move the inverse is advanced with the corresponding Woodbury update.
// The complete state is rebuilt periodically (and on any conditioning/cancellation
// warning) to prevent update drift from accumulating along the Markov chain.
struct StatefulSampler {
  using Mat4c = Eigen::Matrix<cdouble, 4, 4>;
  using MatN4c = Eigen::Matrix<cdouble, Eigen::Dynamic, 4>;

  struct Component {
    Config y;
    AmpOnly amp;
    CMat X;      // M^{-1}
    CMat Zcache; // selected columns of X Nm^T, filled lazily
    std::vector<unsigned char> zvalid;
    bool fast = false;
  };

  ProjectedWavefunction &wf;
  std::mt19937_64 rng;
  double local_prob;
  std::vector<std::pair<int, int>> bonds;
  Config bits;
  AmpOnly cur;
  std::vector<Component> comp;
  int rebuild_accepts = 64;
  double cancel_tol = 1e-12;
  int accepts_since_rebuild = 0;
  long long proposal_fallbacks = 0;
  long long full_rebuilds = 0;
  long long accepted_updates = 0;
  long long component_rebuilds = 0;

  StatefulSampler(ProjectedWavefunction &w, uint64_t seed, double lp,
                  int rebuild_every = 64, double cancel_threshold = 1e-12,
                  const Config *start = nullptr)
      : wf(w), rng(seed), local_prob(lp), bonds(square_bonds(w.L)),
        rebuild_accepts(std::max(1, rebuild_every)),
        cancel_tol(std::max(0.0, cancel_threshold)) {
    bits = start ? *start : all_up_config(w.N);
    refresh();
  }

  cdouble f_elem(int i, int si, int j, int sj) const {
    if (i == j)
      return 0.0;
    const int pp = wf.pidx[i * wf.N + j];
    if (pp < 0)
      return 0.0;
    if (i < j)
      return wf.pair_values[pp][2 * si + sj];
    return -wf.pair_values[pp][2 * sj + si];
  }

  static cdouble pf4(const Mat4c &A) {
    return A(0, 1) * A(2, 3) - A(0, 2) * A(1, 3) +
           A(0, 3) * A(1, 2);
  }

  AmpOnly combine_components(const std::vector<AmpOnly> &a) const {
    double m = NEG_INF;
    for (const auto &x : a)
      if (std::isfinite(x.logabs) && std::abs(x.phase) > 0)
        m = std::max(m, x.logabs);
    if (!std::isfinite(m))
      return {};
    cdouble z(0, 0);
    double asum = 0.0;
    for (const auto &x : a) {
      if (!std::isfinite(x.logabs) || std::abs(x.phase) == 0)
        continue;
      const double q = std::exp(x.logabs - m);
      z += q * x.phase;
      asum += q;
    }
    const double az = std::abs(z);
    if (!(az > 0.0))
      return {};
    return {m + std::log(az) - std::log(double(std::max<std::size_t>(1, a.size()))),
            z / az, az / std::max(asum, 1e-300)};
  }

  bool factor_component(Component &c, const Config &y) const {
    c.y = y;
    CMat M;
    wf.build_matrix(y, M);
    double pivratio = 0.0;
    c.amp = {};
    LogPf lp = logpf_and_inverse(M, c.X, pivratio);
    if (!lp.ok) {
      c.fast = false;
      return false;
    }
    c.amp = {lp.logabs, lp.phase, 1.0};
    c.fast = c.X.allFinite() && pivratio > wf.rcond_tol;
    c.Zcache = CMat::Zero(wf.N, wf.N);
    c.zvalid.assign(wf.N, 0);
    return c.fast;
  }

  bool rebuild() {
    if (!even_ndown(bits, wf.N))
      throw std::runtime_error("stateful sampler configuration is not even parity");
    comp.resize(wf.group.size());
    std::vector<AmpOnly> terms(comp.size());
    bool allfast = true;
    for (std::size_t g = 0; g < wf.group.size(); ++g) {
      const Config y = permute_config(bits, wf.group[g], wf.N);
      const bool f = factor_component(comp[g], y);
      allfast = allfast && f;
      terms[g] = comp[g].amp;
    }
    cur = combine_components(terms);
    ++full_rebuilds;
    accepts_since_rebuild = 0;
    return allfast && std::isfinite(cur.logabs);
  }

  void refresh() {
    if (rebuild() && std::isfinite(cur.logabs))
      return;
    if (std::isfinite(cur.logabs))
      return;
    std::uniform_int_distribution<int> ds(0, wf.N - 1);
    for (int t = 0; t < 5000; ++t) {
      Config c = all_up_config(wf.N);
      const int npairs = ds(rng) % (wf.N / 2 + 1);
      for (int q = 0; q < npairs; ++q) {
        int i = ds(rng), j = ds(rng);
        if (i == j) {
          --q;
          continue;
        }
        c = flip_two(c, i, j);
      }
      bits = c;
      if (rebuild() && std::isfinite(cur.logabs))
        return;
      if (std::isfinite(cur.logabs))
        return;
    }
    throw std::runtime_error("failed to find a nonzero even-parity start configuration");
  }

  // Lazily form one column Z[:,s]=X*Nm[s,:]^T.  Between accepted moves X and
  // the configuration are unchanged, so rejected proposals can reuse columns.
  bool ensure_zcol(Component &c, int s) const {
    if (c.zvalid[s])
      return true;
    const int ss = getbit(c.y, s) ? 0 : 1;
    CVec nrow = CVec::Zero(wf.N);
    for (int k = 0; k < wf.N; ++k) {
      if (k == s)
        continue;
      const int sk = getbit(c.y, k) ? 0 : 1;
      nrow[k] = f_elem(s, 1 - ss, k, sk);
    }
    c.Zcache.col(s).noalias() = c.X * nrow;
    if (!c.Zcache.col(s).allFinite())
      return false;
    c.zvalid[s] = 1;
    return true;
  }

  // O(N) rank-4 Pfaffian ratio once the two required Z columns are cached.
  bool pair_ratio(Component &c, int i, int j, cdouble &ratio) const {
    if (!c.fast || !std::isfinite(c.amp.logabs))
      return false;
    if (i == j)
      return false;
    if (i > j)
      std::swap(i, j);
    if (!ensure_zcol(c, i) || !ensure_zcol(c, j))
      return false;

    const int si = getbit(c.y, i) ? 0 : 1;
    const int sj = getbit(c.y, j) ? 0 : 1;
    const cdouble mij = f_elem(i, si, j, sj);
    const cdouble Dd = f_elem(i, 1 - si, j, 1 - sj);
    const cdouble delta = Dd - mij;
    const cdouble dij = f_elem(i, 1 - si, j, sj) - mij;
    const cdouble dji = f_elem(j, 1 - sj, i, si) - f_elem(j, sj, i, si);
    const cdouble ci = 0.5 * delta - dij;
    const cdouble cj = -0.5 * delta - dji;

    auto wj = [&](int k) -> cdouble {
      return c.Zcache(k, j) + cj * c.X(k, i) +
             (k == j ? cdouble(1.0, 0.0) : cdouble(0.0, 0.0));
    };
    cdouble q23 = ci * wj(j);
    for (int k = 0; k < wf.N; ++k) {
      if (k == i)
        continue;
      const int sk = getbit(c.y, k) ? 0 : 1;
      const cdouble dik = f_elem(i, 1 - si, k, sk) - f_elem(i, si, k, sk);
      q23 += dik * wj(k);
    }

    const cdouble q01 = c.X(i, j);
    const cdouble q02 = c.Zcache(i, i) + ci * c.X(i, j);
    const cdouble q03 = c.Zcache(i, j);
    const cdouble q12 = c.Zcache(j, i);
    const cdouble q13 = c.Zcache(j, j) + cj * c.X(j, i);
    ratio = -(q01 * q23 - q02 * q13 + q03 * q12);
    const double ar = std::abs(ratio);
    return ar > 1e-14 && std::isfinite(ar);
  }

  // Accepted move: update M^{-1} by the generic rank-4 skew Woodbury identity.
  // This path is only O(N^2) and is called at the acceptance rate, not for every
  // proposal.  Z columns are invalidated and rebuilt lazily afterwards.
  bool apply_woodbury(Component &c, int i, int j, cdouble expected_ratio) const {
    if (!c.fast)
      return false;
    if (i > j)
      std::swap(i, j);
    const int si = getbit(c.y, i) ? 0 : 1;
    const int sj = getbit(c.y, j) ? 0 : 1;
    CVec ui = CVec::Zero(wf.N), uj = CVec::Zero(wf.N);
    for (int k = 0; k < wf.N; ++k) {
      if (k != i && k != j) {
        const int sk = getbit(c.y, k) ? 0 : 1;
        ui[k] = f_elem(i, 1 - si, k, sk) - f_elem(i, si, k, sk);
        uj[k] = f_elem(j, 1 - sj, k, sk) - f_elem(j, sj, k, sk);
      }
    }
    const cdouble dij = f_elem(i, 1 - si, j, 1 - sj) - f_elem(i, si, j, sj);
    ui[j] = 0.5 * dij;
    uj[i] = -0.5 * dij;

    MatN4c XB(wf.N, 4);
    XB.col(0) = c.X.col(i);
    XB.col(1).noalias() = c.X * ui;
    XB.col(2) = c.X.col(j);
    XB.col(3).noalias() = c.X * uj;
    Mat4c Q = Mat4c::Zero();
    Q(0, 1) = -1.0; Q(1, 0) = 1.0;
    Q(2, 3) = -1.0; Q(3, 2) = 1.0;
    Q.row(0) += XB.row(i);
    Q.row(2) += XB.row(j);
    Q.row(1).noalias() += ui.transpose() * XB;
    Q.row(3).noalias() += uj.transpose() * XB;
    Q = 0.5 * (Q - Q.transpose());
    const cdouble r = pf4(Q);
    const double ar = std::abs(r);
    if (!(ar > 1e-14) || !std::isfinite(ar))
      return false;
    if (std::abs(r - expected_ratio) > 2e-8 * std::max(1.0, ar))
      return false;

    Eigen::FullPivLU<Mat4c> lu(Q);
    if (!lu.isInvertible() || !(lu.rcond() > 1e-12))
      return false;
    CMat Xnew = c.X + XB * lu.inverse() * XB.transpose();
    Xnew = 0.5 * (Xnew - Xnew.transpose());
    if (!Xnew.allFinite())
      return false;
    c.X.swap(Xnew);
    c.amp = {c.amp.logabs + std::log(ar), c.amp.phase * r / ar, 1.0};
    c.y = flip_two(c.y, i, j);
    std::fill(c.zvalid.begin(), c.zvalid.end(), 0);
    return true;
  }

  bool step() {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int i, j;
    if (u(rng) < local_prob) {
      std::uniform_int_distribution<int> d(0, (int)bonds.size() - 1);
      auto e = bonds[d(rng)];
      i = e.first;
      j = e.second;
    } else {
      std::uniform_int_distribution<int> d1(0, wf.N - 1);
      i = d1(rng);
      std::uniform_int_distribution<int> d2(0, wf.N - 2);
      j = d2(rng);
      if (j >= i)
        ++j;
    }
    const Config nb = flip_two(bits, i, j);

    bool fast = true;
    std::vector<AmpOnly> proposed(comp.size());
    std::vector<cdouble> ratios(comp.size());
    for (std::size_t g = 0; g < comp.size(); ++g) {
      const int gi = wf.group[g][i], gj = wf.group[g][j];
      cdouble r;
      if (!pair_ratio(comp[g], gi, gj, r)) {
        fast = false;
        break;
      }
      ratios[g] = r;
      const double ar = std::abs(r);
      proposed[g] = {comp[g].amp.logabs + std::log(ar),
                     comp[g].amp.phase * r / ar, 1.0};
    }

    AmpOnly na;
    if (fast)
      na = combine_components(proposed);
    if (!fast || !std::isfinite(na.logabs) || na.cancel < cancel_tol) {
      ++proposal_fallbacks;
      na = wf.amplitude(nb);
      fast = false;
    }
    if (!std::isfinite(na.logabs))
      return false;

    const double lr = 2.0 * (na.logabs - cur.logabs);
    const double lu = std::log(std::max(u(rng), 1e-300));
    if (!(lr >= 0.0 || lu < lr))
      return false;

    bits = nb;
    ++accepted_updates;
    if (!fast) {
      rebuild();
      cur = na;
      return true;
    }

    bool update_ok = true;
    for (std::size_t g = 0; g < comp.size(); ++g) {
      const int gi = wf.group[g][i], gj = wf.group[g][j];
      if (!apply_woodbury(comp[g], gi, gj, ratios[g])) {
        // Re-factor just this component at the accepted new configuration.
        const Config ynew = permute_config(bits, wf.group[g], wf.N);
        if (!factor_component(comp[g], ynew))
          update_ok = false;
        ++component_rebuilds;
      }
    }
    ++accepts_since_rebuild;
    cur = na;
    if (!update_ok || accepts_since_rebuild >= rebuild_accepts)
      rebuild();
    return true;
  }

  std::pair<std::vector<Config>, double> sample(int ns, int burn, int skip) {
    long long att = 0, acc = 0;
    for (int k = 0; k < burn; ++k) {
      ++att;
      if (step())
        ++acc;
    }
    std::vector<Config> out;
    out.reserve(ns);
    for (int s = 0; s < ns; ++s) {
      for (int k = 0; k < skip; ++k) {
        ++att;
        if (step())
          ++acc;
      }
      out.push_back(bits);
    }
    return {out, att ? double(acc) / double(att) : 0.0};
  }
};

// -----------------------------------------------------------------------------
// VMC statistics and SR.
// -----------------------------------------------------------------------------
struct Metrics {
  double E = 0, Eerr = 0, variance = 0, variance_per_site = 0,
         acceptance = 0;
  long long valid = 0;
};
struct SampleStats {
  Mat dO;
  Vec g, Sdiag;
  Metrics m;
  long long Mglobal = 0;
};

SampleStats build_stats(ProjectedWavefunction &wf,
                        const std::vector<Config> &samples,
                        const std::vector<int> &active, double J, double Gamma,
                        double imag_tol, const MpiContext &mpi) {
  int Pa = (int)active.size();
  Mat O(samples.size(), Pa);
  Vec E(samples.size());
  int nvalid = 0;
  for (auto &b : samples) {
    Vec Ofull;
    double e = 0;
    if (!local_energy(wf, b, J, Gamma, imag_tol, true, Ofull, e))
      continue;
    for (int q = 0; q < Pa; ++q)
      O(nvalid, q) = Ofull[active[q]];
    E[nvalid] = e;
    ++nvalid;
  }
  if (nvalid == 0)
    throw std::runtime_error("no valid VMC samples");
  O.conservativeResize(nvalid, Pa);
  E.conservativeResize(nvalid);

  long long M = mpi.sum((long long)nvalid);
  Vec Om = mpi.sum(O.colwise().sum().transpose()) / double(M);
  double Eg = mpi.sum(E.sum()) / double(M);
  Mat dO = O.rowwise() - Om.transpose();
  Vec dE = E.array() - Eg;
  Vec g = mpi.sum(dO.transpose() * dE) / double(M);
  Vec sd = mpi.sum((dO.array() * dO.array()).colwise().sum().matrix().transpose()) /
           double(M);
  double e2 = mpi.sum(E.squaredNorm()) / double(M);
  double var = std::max(0.0, e2 - Eg * Eg);

  // Conservative rank-level SEM estimate.
  double local_mean = E.mean();
  double local_var = 0.0;
  if (E.size() > 1)
    local_var = (E.array() - local_mean).square().sum() / (E.size() - 1.0);
  double local_sem2 = local_var / std::max(1, (int)E.size());
  double sem2 = mpi.sum(local_sem2) / double(mpi.size * mpi.size);

  Metrics mt;
  mt.E = Eg;
  mt.Eerr = std::sqrt(std::max(0.0, sem2));
  mt.variance = var;
  mt.variance_per_site = var / wf.N;
  mt.valid = M;
  return {dO, g, sd, mt, M};
}

struct DistS {
  const SampleStats &st;
  const MpiContext &mpi;
  double shift;
  Vec apply(const Vec &v) const {
    Vec Sv = mpi.sum(st.dO.transpose() * (st.dO * v)) / double(st.Mglobal);
    Vec reg = st.Sdiag.cwiseMax(1e-10).cwiseProduct(v);
    return Sv + shift * reg;
  }
};
std::pair<Vec, int> cg_solve(const DistS &A, const Vec &b, double rtol,
                             int maxit) {
  Vec x = Vec::Zero(b.size()), r = b, p = r;
  double rs = r.squaredNorm();
  double tol2 = rtol * rtol * std::max(1.0, b.squaredNorm());
  if (rs <= tol2)
    return {x, 0};
  for (int it = 0; it < maxit; ++it) {
    Vec Ap = A.apply(p);
    double den = p.dot(Ap);
    if (std::abs(den) < 1e-30)
      return {x, it + 1};
    double a = rs / den;
    x += a * p;
    r -= a * Ap;
    double rn = r.squaredNorm();
    if (rn <= tol2)
      return {x, 0};
    p = r + (rn / rs) * p;
    rs = rn;
  }
  return {x, maxit};
}

// -----------------------------------------------------------------------------
// Parameter I/O, analytic seed, diagnostics.
// -----------------------------------------------------------------------------
Vec load_indexed_params(const std::string &path, int P) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("cannot open parameter file " + path);
  std::map<int, double> vals;
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string a, b;
    if (!(is >> a >> b))
      continue;
    if (!a.empty() && a[0] == '#')
      continue;
    try {
      std::size_t pos = 0;
      int idx = std::stoi(a, &pos);
      if (pos != a.size())
        continue;
      for (char &c : b)
        if (c == 'D' || c == 'd')
          c = 'E';
      double v = std::stod(b);
      if (idx >= 0 && idx < P)
        vals[idx] = v;
    } catch (...) {
      continue;
    }
  }
  if ((int)vals.size() != P)
    throw std::runtime_error("parameter file does not contain all indices 0.." +
                             std::to_string(P - 1));
  Vec t(P);
  for (int p = 0; p < P; ++p)
    t[p] = vals[p];
  return t;
}
void save_indexed_params(const std::string &path, const Vec &t) {
  std::ofstream f(path);
  if (!f)
    throw std::runtime_error("cannot write " + path);
  f << "# index value\n" << std::setprecision(18) << std::scientific;
  for (int p = 0; p < t.size(); ++p)
    f << p << " " << t[p] << "\n";
}

Vec kasteleyn_seed(const DirectBasis &bd, double J, double Gamma) {
  int L = bd.L, N = bd.N;
  double z = (J == 0.0) ? 0.0 : std::sqrt(J / (J + 4.0 * Gamma));
  double v[2] = {1.0, z};
  Mat S = Mat::Zero(N, N);
  double tau = -1.0;
  for (int y = 0; y < L; ++y)
    for (int x = 0; x < L; ++x) {
      int i = site_index(x, y, L);
      int j = site_index(x + 1, y, L);
      double a = (x == L - 1) ? tau : 1.0;
      S(i, j) = a;
      S(j, i) = -a;
      j = site_index(x, y + 1, L);
      a = ((x & 1) ? -1.0 : 1.0) * ((y == L - 1) ? tau : 1.0);
      S(i, j) = a;
      S(j, i) = -a;
    }
  Vec vals = Vec::Zero(bd.P);
  std::vector<char> seen(bd.P, 0);
  for (int a = 0; a < 2 * N; ++a) {
    int i = a % N, si = a / N;
    for (int b = a + 1; b < 2 * N; ++b) {
      int j = b % N, sj = b / N;
      auto kc = pair_class_independent(i, si, j, sj, L);
      int p = bd.k2p.at(kc.first);
      double target = v[si] * v[sj] * S(i, j);
      double x = target / double(kc.second);
      if (!seen[p]) {
        vals[p] = x;
        seen[p] = 1;
      } else if (std::abs(vals[p] - x) > 1e-11) {
        throw std::runtime_error("analytic seed is inconsistent inside a class");
      }
    }
  }
  return vals;
}

void dump_fij(const std::string &path, const DirectBasis &bd, const Vec &theta) {
  std::ofstream f(path);
  if (!f)
    throw std::runtime_error("cannot write " + path);
  f << "# a b i si j sj class sign fij channel dx dy wx wy\n";
  f << std::setprecision(18) << std::scientific;
  int N = bd.N;
  for (int a = 0; a < 2 * N; ++a) {
    int i = a % N, si = a / N;
    for (int b = a + 1; b < 2 * N; ++b) {
      int j = b % N, sj = b / N;
      auto kc = pair_class_independent(i, si, j, sj, bd.L);
      int p = bd.k2p.at(kc.first);
      double val = kc.second * theta[p];
      f << a << " " << b << " " << i << " " << si << " " << j << " " << sj
        << " " << p << " " << kc.second << " " << val << " "
        << bd.channel_name(kc.first.ch) << " " << kc.first.d.dx << " "
        << kc.first.d.dy << " " << kc.first.d.wx << " " << kc.first.d.wy
        << "\n";
    }
  }
}

void ensure_dir(const std::string &d) {
  std::string c = "mkdir -p '" + d + "'";
  if (std::system(c.c_str()) != 0)
    throw std::runtime_error("mkdir failed for " + d);
}

// -----------------------------------------------------------------------------
// Exact small-L evaluation (useful for L=4 validation).
// -----------------------------------------------------------------------------
Metrics exact_eval(ProjectedWavefunction &wf, double J, double Gamma,
                   double imag_tol) {
  if (wf.N > 20)
    throw std::runtime_error("--exact-eval is restricted to N<=20");
  const uint64_t dim = 1ULL << wf.N;
  std::vector<std::pair<Config, AmpOnly>> states;
  states.reserve(dim / 2);
  double maxlog = NEG_INF;
  for (uint64_t x = 0; x < dim; ++x) {
    Config c = config_from_u64(x, wf.N);
    if (!even_ndown(c, wf.N))
      continue;
    auto a = wf.amplitude(c);
    if (!std::isfinite(a.logabs))
      continue;
    maxlog = std::max(maxlog, a.logabs);
    states.push_back({c, a});
  }
  if (!std::isfinite(maxlog))
    throw std::runtime_error("exact evaluation found no nonzero amplitudes");
  long double Z = 0, E1 = 0, E2 = 0;
  for (auto &ca : states) {
    Vec dummy;
    double e = 0;
    // Exact enumeration pre-populates the amplitude cache for every state, so
    // the reference local-energy path is faster here than re-factorising every
    // projected image.  It is algebraically identical to the fused VMC path.
    if (!local_energy_reference(wf, ca.first, J, Gamma, imag_tol, false, dummy, e))
      continue;
    long double w = std::exp(2.0L * ((long double)ca.second.logabs - maxlog));
    Z += w;
    E1 += w * e;
    E2 += w * e * e;
  }
  Metrics m;
  m.E = double(E1 / Z);
  m.variance = std::max(0.0, double(E2 / Z) - m.E * m.E);
  m.variance_per_site = m.variance / wf.N;
  m.valid = (long long)states.size();
  return m;
}

// -----------------------------------------------------------------------------
// CLI
// -----------------------------------------------------------------------------
struct Args {
  int L = 4;
  double J = 1.0, Gamma = 3.04438;
  std::string params = "", outdir = "tfim2d_cpp", projection = "full";
  std::string fix_index = "auto", dump_f = "", probe_hex = "", sampler = "direct";
  int max_iters = 20, samples_per_rank = 100, final_samples_per_rank = 400;
  int burnin = 300, burnin_between = 80, skip = 2;
  int walker_rebuild_accepts = 64;
  double local_move_prob = 0.8, sr_dt = 0.01, diag_shift = 0.02,
         max_step = 0.08, solver_rtol = 1e-5, imag_tol = 1e-7,
         rcond_tol = 1e-8, walker_cancel_tol = 1e-12;
  int solver_maxiter = 300;
  uint64_t seed = 941330;
  std::size_t cache_size = 100000;
  bool self_test = false, exact = false, no_opt = false, profile_timing = false;
};
void usage() {
  std::cout
      << "projected_vmc_2d_tfising_mpi [options]\n"
      << "  --L 4 --J 1 --Gamma 3.04438\n"
      << "  --params indexed_params.txt   (same class coordinates as mVMC)\n"
      << "  --projection full|k|none      (default full = k=0 and A1(C4v))\n"
      << "  --fix-index auto|none|N       (default auto; fixes overall F scale)\n"
      << "  --max-iters N --samples-per-rank N --final-samples-per-rank N\n"
      << "  --sr-dt X --diag-shift X --max-step X\n"
      << "  --burnin N --burnin-between N --skip N --local-move-prob X\n"
      << "  --sampler direct|stateful     (default direct; stateful is experimental)\n"
      << "  --walker-rebuild-accepts N    (periodic exact rebuild; default 64 accepts)\n"
      << "  --walker-cancel-tol X         (direct fallback threshold; default 1e-12)\n"
      << "  --profile-timing              (report sampling/local/SR wall-time split)\n"
      << "  --rcond-tol X                 (fast rank-4 fallback threshold; default 1e-8)\n"
      << "  --outdir DIR --dump-f FILE --probe-hex HEX --exact-eval --no-opt\n"
      << "  --self-test\n";
}
Args parse_args(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto need = [&]() {
      if (i + 1 >= argc)
        throw std::runtime_error("missing value after " + s);
      return std::string(argv[++i]);
    };
    if (s == "-h" || s == "--help") {
      usage();
      std::exit(0);
    } else if (s == "--L")
      a.L = std::stoi(need());
    else if (s == "--J")
      a.J = std::stod(need());
    else if (s == "--Gamma" || s == "--gamma")
      a.Gamma = std::stod(need());
    else if (s == "--params" || s == "--init-theta")
      a.params = need();
    else if (s == "--outdir")
      a.outdir = need();
    else if (s == "--projection")
      a.projection = need();
    else if (s == "--fix-index")
      a.fix_index = need();
    else if (s == "--max-iters")
      a.max_iters = std::stoi(need());
    else if (s == "--samples-per-rank")
      a.samples_per_rank = std::stoi(need());
    else if (s == "--final-samples-per-rank")
      a.final_samples_per_rank = std::stoi(need());
    else if (s == "--burnin")
      a.burnin = std::stoi(need());
    else if (s == "--burnin-between")
      a.burnin_between = std::stoi(need());
    else if (s == "--skip")
      a.skip = std::stoi(need());
    else if (s == "--local-move-prob")
      a.local_move_prob = std::stod(need());
    else if (s == "--sampler")
      a.sampler = need();
    else if (s == "--walker-rebuild-accepts")
      a.walker_rebuild_accepts = std::stoi(need());
    else if (s == "--walker-cancel-tol")
      a.walker_cancel_tol = std::stod(need());
    else if (s == "--sr-dt")
      a.sr_dt = std::stod(need());
    else if (s == "--diag-shift")
      a.diag_shift = std::stod(need());
    else if (s == "--max-step")
      a.max_step = std::stod(need());
    else if (s == "--solver-rtol")
      a.solver_rtol = std::stod(need());
    else if (s == "--solver-maxiter")
      a.solver_maxiter = std::stoi(need());
    else if (s == "--imag-tol")
      a.imag_tol = std::stod(need());
    else if (s == "--rcond-tol")
      a.rcond_tol = std::stod(need());
    else if (s == "--seed")
      a.seed = std::stoull(need());
    else if (s == "--cache-size")
      a.cache_size = std::stoull(need());
    else if (s == "--dump-f")
      a.dump_f = need();
    else if (s == "--probe-hex")
      a.probe_hex = need();
    else if (s == "--exact-eval")
      a.exact = true;
    else if (s == "--no-opt")
      a.no_opt = true;
    else if (s == "--self-test")
      a.self_test = true;
    else if (s == "--profile-timing")
      a.profile_timing = true;
    else
      throw std::runtime_error("unknown option " + s);
  }
  return a;
}

Config parse_hex_config(const std::string &s, int N) {
  if (N > 64)
    throw std::runtime_error("--probe-hex currently supports N<=64");
  std::string t = s;
  if (t.rfind("0x", 0) == 0 || t.rfind("0X", 0) == 0)
    t = t.substr(2);
  return config_from_u64(std::stoull(t, nullptr, 16), N);
}

int self_test(const MpiContext &mpi) {
  bool ok = true;
  for (auto pr : std::vector<std::pair<int, int>>{{4, 97}, {6, 241}, {8, 449}, {10, 721}}) {
    DirectBasis b(pr.first);
    if (b.P != pr.second)
      ok = false;
  }
  // Finite-difference check of one intrinsic log derivative at L=2.
  DirectBasis bd(2);
  Vec t = Vec::LinSpaced(bd.P, 0.11, 0.11 + 0.013 * (bd.P - 1));
  ProjectedWavefunction wf(2, t, 1000);
  wf.set_projection("none");
  Config c = all_up_config(4);
  c = flip_two(c, 0, 1);
  auto ao = wf.amplitude_O(c);
  if (!std::isfinite(ao.logabs))
    ok = false;
  else {
    int p = bd.sitepair[0][0].p; // an uu class that is present in this configuration
    double eps = 1e-7;
    Vec tp = t, tm = t;
    tp[p] += eps;
    tm[p] -= eps;
    wf.set_theta(tp);
    auto ap = wf.amplitude(c);
    wf.set_theta(tm);
    auto am = wf.amplitude(c);
    wf.set_theta(t);
    if (std::isfinite(ap.logabs) && std::isfinite(am.logabs)) {
      double fd = (ap.logabs - am.logabs) / (2 * eps);
      double an = ao.O[p].real();
      if (std::abs(fd - an) > 5e-5 * std::max(1.0, std::abs(an)))
        ok = false;
      if (mpi.rank == 0)
        std::cout << "[self-test] derivative analytic=" << an << " fd=" << fd << "\n";
    }
  }
  // Cross-check the new fused rank-4 local evaluator against the retained
  // reference implementation for none, k=0, and full spatial projection.
  {
    DirectBasis b4(4);
    Vec t4 = kasteleyn_seed(b4, 1.0, 3.04438);
    for (int p = 0; p < t4.size(); ++p)
      t4[p] += 2e-3 * std::sin(0.371 * (p + 1));
    ProjectedWavefunction w4(4, t4, 20000);
    std::vector<Config> cfgs = {config_from_u64(0xa5a5ULL, 16),
                                config_from_u64(0xff00ULL, 16)};
    double max_dE = 0.0, max_dO = 0.0;
    for (const std::string mode : {std::string("none"), std::string("k"),
                                   std::string("full")}) {
      w4.set_projection(mode);
      for (const Config &cc : cfgs) {
        Vec Or, Of;
        double Er = 0.0, Ef = 0.0;
        bool kr = local_energy_reference(w4, cc, 1.0, 3.04438, 1e-7, true,
                                         Or, Er);
        bool kf = local_energy(w4, cc, 1.0, 3.04438, 1e-7, true, Of, Ef);
        if (kr != kf || !kr) {
          ok = false;
          continue;
        }
        max_dE = std::max(max_dE, std::abs(Er - Ef));
        max_dO = std::max(max_dO, (Or - Of).cwiseAbs().maxCoeff());
      }
    }
    // Force the numerical-safety fallback once as a separate check.
    w4.set_projection("full");
    w4.rcond_tol = 2.0; // pivot ratio <=1, so every image must fall back
    Vec Or, Of;
    double Er = 0.0, Ef = 0.0;
    bool kr = local_energy_reference(w4, cfgs[0], 1.0, 3.04438, 1e-7, true,
                                     Or, Er);
    long long fb0 = w4.local_fast_fallbacks;
    bool kf = local_energy(w4, cfgs[0], 1.0, 3.04438, 1e-7, true, Of, Ef);
    if (kr != kf || !kr || std::abs(Er - Ef) > 2e-9 ||
        (Or - Of).cwiseAbs().maxCoeff() > 2e-9 ||
        w4.local_fast_fallbacks == fb0)
      ok = false;
    if (max_dE > 2e-9 || max_dO > 2e-9)
      ok = false;
    if (mpi.rank == 0)
      std::cout << std::setprecision(6)
                << "[self-test] fused/reference max|dE|=" << max_dE
                << " max|dO|=" << max_dO << " (fallback checked)\n";
  }

  // Stateful Metropolis walker cross-check: same seed and proposal stream as
  // the direct sampler must give the same accept/reject decisions and configs.
  {
    DirectBasis b4(4);
    Vec t4 = kasteleyn_seed(b4, 1.0, 3.04438);
    for (int p = 0; p < t4.size(); ++p)
      t4[p] += 1e-3 * std::cos(0.217 * (p + 3));
    ProjectedWavefunction wd(4, t4, 50000), ws(4, t4, 50000);
    wd.set_projection("full");
    ws.set_projection("full");
    const uint64_t seed = 123456789ULL;
    DirectSampler ds(wd, seed, 0.8);
    StatefulSampler ss(ws, seed, 0.8, 7, 1e-13);
    double max_dlog = 0.0, max_dphase = 0.0;
    bool same_chain = true;
    for (int t = 0; t < 400; ++t) {
      auto ad = wd.amplitude(ss.bits);
      if (!std::isfinite(ad.logabs) || !std::isfinite(ss.cur.logabs)) {
        same_chain = false;
        break;
      }
      max_dlog = std::max(max_dlog, std::abs(ad.logabs - ss.cur.logabs));
      max_dphase = std::max(max_dphase, std::abs(ad.phase - ss.cur.phase));
      bool xd = ds.step();
      bool xs = ss.step();
      if (xd != xs || ds.bits != ss.bits) {
        same_chain = false;
        break;
      }
    }
    if (!same_chain || max_dlog > 2e-8 || max_dphase > 2e-8)
      ok = false;
    if (mpi.rank == 0)
      std::cout << std::setprecision(6)
                << "[self-test] stateful/direct chain=" << (same_chain ? "MATCH" : "MISMATCH")
                << " max|dlogPsi|=" << max_dlog
                << " max|dphase|=" << max_dphase
                << " fallbacks=" << ss.proposal_fallbacks
                << " rebuilds=" << ss.full_rebuilds << "\n";
  }

  if (mpi.rank == 0)
    std::cout << "[self-test] class counts + derivative + fused local + stateful walker: "
              << (ok ? "PASS" : "FAIL") << "\n";
  return ok ? 0 : 2;
}

int run(const Args &a, const MpiContext &mpi) {
  if (a.L < 2 || (a.L & 1) || a.L > 16)
    throw std::runtime_error("L must be even, 2..16");
  if (a.sampler != "stateful" && a.sampler != "direct")
    throw std::runtime_error("--sampler must be stateful|direct");
  DirectBasis bd(a.L);
  Vec theta;
  if (mpi.rank == 0) {
    theta = a.params.empty() ? kasteleyn_seed(bd, a.J, a.Gamma)
                             : load_indexed_params(a.params, bd.P);
  }
  mpi.bcast_vec(theta);

  int fixed = -1;
  if (a.fix_index == "none") {
    fixed = -1;
  } else if (a.fix_index == "auto") {
    double mx = -1;
    for (int p = 0; p < theta.size(); ++p)
      if (std::abs(theta[p]) > mx) {
        mx = std::abs(theta[p]);
        fixed = p;
      }
  } else {
    fixed = std::stoi(a.fix_index);
    if (fixed < 0 || fixed >= bd.P)
      throw std::runtime_error("--fix-index is out of range");
  }
  std::vector<int> active;
  for (int p = 0; p < bd.P; ++p)
    if (p != fixed)
      active.push_back(p);

  ProjectedWavefunction wf(a.L, theta, a.cache_size);
  wf.set_projection(a.projection);
  wf.rcond_tol = a.rcond_tol;

  if (mpi.rank == 0) {
    ensure_dir(a.outdir);
    std::cout << "[setup] L=" << a.L << " N=" << bd.N << " P=" << bd.P
              << " active=" << active.size() << " fixed=" << fixed
              << " group=" << wf.group.size() << " parity=even-N_down"
              << " J=" << a.J << " Gamma=" << a.Gamma
              << " local_eval=rank4-fused rcond_tol=" << wf.rcond_tol
              << " sampler=" << a.sampler
              << " walker_rebuild_accepts=" << a.walker_rebuild_accepts << "\n";
    if (!a.dump_f.empty()) {
      dump_fij(a.dump_f, bd, theta);
      std::cout << "[dump-f] " << a.dump_f << "\n";
    }
  }

  if (!a.probe_hex.empty()) {
    Config c = parse_hex_config(a.probe_hex, bd.N);
    if (!even_ndown(c, bd.N))
      throw std::runtime_error("probe configuration is odd parity");
    Vec O;
    double e = 0;
    auto amp = wf.amplitude_O(c);
    bool lok = local_energy(wf, c, a.J, a.Gamma, a.imag_tol, true, O, e);
    if (mpi.rank == 0) {
      std::cout << std::setprecision(17) << "[probe] config=0x" << config_hex(c)
                << " logabs=" << amp.logabs << " phase=" << amp.phase
                << " cancel=" << amp.cancel << " Eloc=" << (lok ? e : NAN)
                << " Onorm=" << (lok ? O.norm() : NAN) << "\n";
    }
    return lok ? 0 : 3;
  }

  if (a.exact) {
    auto m = exact_eval(wf, a.J, a.Gamma, a.imag_tol);
    if (mpi.rank == 0)
      std::cout << std::setprecision(17) << "[exact] E=" << m.E
                << " variance=" << m.variance
                << " variance/N=" << m.variance_per_site
                << " nonzero_even_states=" << m.valid << "\n";
    if (a.no_opt)
      return 0;
  }

  if (a.no_opt)
    return 0;

  std::ofstream hist;
  if (mpi.rank == 0) {
    hist.open(a.outdir + "/history.csv");
    hist << "iter,E,Eerr,variance_per_site,acceptance,step_norm,solver_info\n";
  }

  Config chain = all_up_config(bd.N);
  bool have_chain = false;
  for (int it = 0; it < a.max_iters; ++it) {
    wf.set_theta(theta);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<Config> iter_samples;
    double iter_acc = 0.0;
    long long walker_fb = 0, walker_rebuild = 0;
    const uint64_t iter_seed = a.seed + 100003ULL * (it + 1) + 1000003ULL * mpi.rank;
    const int iter_burn = (it == 0 || !have_chain) ? a.burnin : a.burnin_between;
    if (a.sampler == "stateful") {
      StatefulSampler sm(wf, iter_seed, a.local_move_prob,
                         a.walker_rebuild_accepts, a.walker_cancel_tol,
                         have_chain ? &chain : nullptr);
      auto ss = sm.sample(a.samples_per_rank, iter_burn, a.skip);
      iter_samples = std::move(ss.first);
      iter_acc = ss.second;
      chain = sm.bits;
      walker_fb = sm.proposal_fallbacks;
      walker_rebuild = sm.full_rebuilds;
    } else {
      DirectSampler sm(wf, iter_seed, a.local_move_prob,
                       have_chain ? &chain : nullptr);
      auto ss = sm.sample(a.samples_per_rank, iter_burn, a.skip);
      iter_samples = std::move(ss.first);
      iter_acc = ss.second;
      chain = sm.bits;
    }
    have_chain = true;
    auto t1 = std::chrono::steady_clock::now();
    auto st = build_stats(wf, iter_samples, active, a.J, a.Gamma, a.imag_tol, mpi);
    st.m.acceptance = iter_acc;
    auto t2 = std::chrono::steady_clock::now();

    DistS op{st, mpi, a.diag_shift};
    auto sol = cg_solve(op, -a.sr_dt * st.g, a.solver_rtol, a.solver_maxiter);
    auto t3 = std::chrono::steady_clock::now();
    const double ts = mpi.max(std::chrono::duration<double>(t1-t0).count());
    const double tl = mpi.max(std::chrono::duration<double>(t2-t1).count());
    const double tc = mpi.max(std::chrono::duration<double>(t3-t2).count());
    if (a.profile_timing && mpi.rank == 0)
      std::cout << "[timing] sample=" << ts << " local_stats=" << tl
                << " cg=" << tc << " total_core=" << (ts+tl+tc)
                << " walker_fallbacks=" << walker_fb
                << " walker_rebuilds=" << walker_rebuild << "\n";
    Vec pa = sol.first;
    if (pa.norm() > a.max_step)
      pa *= a.max_step / pa.norm();
    Vec p = Vec::Zero(bd.P);
    for (int q = 0; q < (int)active.size(); ++q)
      p[active[q]] = pa[q];
    theta += p;
    // fixed parameter is untouched exactly.

    if (mpi.rank == 0) {
      std::cout << std::setprecision(11) << "[sr] it=" << std::setw(4) << it
                << " E=" << st.m.E << " +/-" << st.m.Eerr
                << " Var/N=" << st.m.variance_per_site
                << " acc=" << st.m.acceptance << " |dtheta|=" << p.norm()
                << " cg=" << sol.second << "\n";
      hist << it << "," << std::setprecision(17) << st.m.E << "," << st.m.Eerr
           << "," << st.m.variance_per_site << "," << st.m.acceptance << ","
           << p.norm() << "," << sol.second << "\n";
      hist.flush();
      save_indexed_params(a.outdir + "/params_latest.txt", theta);
    }
  }

  wf.set_theta(theta);
  std::vector<Config> final_samples;
  double final_acc = 0.0;
  long long final_walker_fb = 0, final_walker_rebuild = 0;
  const uint64_t final_seed = a.seed + 900000ULL + 1000003ULL * mpi.rank;
  if (a.sampler == "stateful") {
    StatefulSampler fs(wf, final_seed, a.local_move_prob,
                       a.walker_rebuild_accepts, a.walker_cancel_tol,
                       have_chain ? &chain : nullptr);
    auto ss = fs.sample(a.final_samples_per_rank, a.burnin_between, a.skip);
    final_samples = std::move(ss.first);
    final_acc = ss.second;
    final_walker_fb = fs.proposal_fallbacks;
    final_walker_rebuild = fs.full_rebuilds;
  } else {
    DirectSampler fs(wf, final_seed, a.local_move_prob,
                     have_chain ? &chain : nullptr);
    auto ss = fs.sample(a.final_samples_per_rank, a.burnin_between, a.skip);
    final_samples = std::move(ss.first);
    final_acc = ss.second;
  }
  auto st = build_stats(wf, final_samples, active, a.J, a.Gamma, a.imag_tol, mpi);
  st.m.acceptance = final_acc;
  if (mpi.rank == 0) {
    save_indexed_params(a.outdir + "/params_final.txt", theta);
    std::ofstream s(a.outdir + "/summary.txt");
    s << std::setprecision(17) << "L " << a.L << "\nN " << bd.N << "\nP "
      << bd.P << "\nfixed_index " << fixed << "\nprojection " << a.projection
      << "\nparity even_N_down\nJ " << a.J << "\nGamma " << a.Gamma << "\nE "
      << st.m.E << "\nEerr " << st.m.Eerr << "\nvariance " << st.m.variance
      << "\nvariance_per_site " << st.m.variance_per_site << "\nacceptance "
      << st.m.acceptance << "\nrank4_fallbacks_local " << wf.local_fast_fallbacks
      << "\nrcond_tol " << wf.rcond_tol
      << "\nsampler " << a.sampler
      << "\nwalker_rebuild_accepts " << a.walker_rebuild_accepts
      << "\nwalker_cancel_tol " << a.walker_cancel_tol
      << "\nwalker_fallbacks_final " << final_walker_fb
      << "\nwalker_rebuilds_final " << final_walker_rebuild << "\n";
    std::cout << "[final] E=" << st.m.E << " +/-" << st.m.Eerr
              << " Var/N=" << st.m.variance_per_site
              << " rank4_fallbacks_local=" << wf.local_fast_fallbacks << "\n";
  }
  return 0;
}

} // namespace tfim2d

int main(int argc, char **argv) {
  std::cout << std::unitbuf;
  std::cerr << std::unitbuf;
  try {
    tfim2d::MpiContext mpi(&argc, &argv);
    auto a = tfim2d::parse_args(argc, argv);
    if (a.self_test)
      return tfim2d::self_test(mpi);
    return tfim2d::run(a, mpi);
  } catch (const std::exception &e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
