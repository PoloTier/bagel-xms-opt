#pragma once
// Lossless algebraic IR for SeQuant/SMITH3 v2 DAG compiler.
// Uses exact __int128 rationals, symbolic scalar atoms (e0, diag eig, rank-0 scalars),
// guard predicates, and structured contraction/sum/opaque-boundary nodes.

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace smith_v2 {

enum class Space : uint8_t { Closed = 0, Active = 1, Virt = 2 };

inline char space_char(Space s) {
  switch (s) {
    case Space::Closed: return 'c';
    case Space::Active: return 'x';
    case Space::Virt:   return 'a';
  }
  return '?';
}

inline Space parse_space(const std::string& s) {
  if (s == "c") return Space::Closed;
  if (s == "x") return Space::Active;
  if (s == "a") return Space::Virt;
  throw std::runtime_error("Unknown space: " + s);
}

// 4-bit truth-table masks:
//   bit 3 (8) = diagonal &&  has_weight
//   bit 2 (4) = diagonal && !has_weight
//   bit 1 (2) = !diagonal &&  has_weight
//   bit 0 (1) = !diagonal && !has_weight
enum class Guard : uint8_t {
  Always          = 0b1111,  // 15
  DiagonalOnly    = 0b1100,  // 12
  WeightOnly      = 0b1010,  // 10
  NoWeightOnly    = 0b0101,  // 5
  DiagAndWeight   = 0b1000,  // 8
  DiagAndNoWeight = 0b0100   // 4
};

inline bool is_valid_guard_mask(uint8_t m) {
  return m == 15 || m == 12 || m == 10 || m == 5 || m == 8 || m == 4;
}

inline const char* guard_name(Guard g) {
  switch (g) {
    case Guard::Always:          return "always";
    case Guard::DiagonalOnly:    return "diagonal_only";
    case Guard::WeightOnly:      return "weight_only";
    case Guard::NoWeightOnly:    return "noweight_only";
    case Guard::DiagAndWeight:   return "diag_and_weight";
    case Guard::DiagAndNoWeight: return "diag_and_noweight";
  }
  return "always";
}

inline Guard parse_guard(const std::string& s) {
  if (s == "always")            return Guard::Always;
  if (s == "diagonal_only")     return Guard::DiagonalOnly;
  if (s == "weight_only")       return Guard::WeightOnly;
  if (s == "noweight_only")     return Guard::NoWeightOnly;
  if (s == "diag_and_weight")   return Guard::DiagAndWeight;
  if (s == "diag_and_noweight") return Guard::DiagAndNoWeight;
  throw std::runtime_error("Unknown guard: " + s);
}

inline std::pair<bool, Guard> intersect_guard(Guard a, Guard b) {
  const uint8_t m = static_cast<uint8_t>(a) & static_cast<uint8_t>(b);
  if (m == 0) return {false, Guard::Always};
  return {true, static_cast<Guard>(m)};
}

inline bool guard_restricts_diagonal(Guard g) {
  return (static_cast<uint8_t>(g) & 0b0011) == 0;
}

// Exact rational arithmetic backed by 128-bit integers.
struct Rational {
  __int128 num = 0;
  __int128 den = 1;

  Rational() = default;
  Rational(int64_t n) : num(n), den(1) {}
  Rational(__int128 n, __int128 d) : num(n), den(d) { normalize(); }

  static __int128 iabs(__int128 x) { return x < 0 ? -x : x; }

  static __int128 igcd(__int128 a, __int128 b) {
    a = iabs(a);
    b = iabs(b);
    while (b != 0) {
      __int128 t = a % b;
      a = b;
      b = t;
    }
    return a == 0 ? 1 : a;
  }

  void normalize() {
    if (den == 0) throw std::runtime_error("Zero denominator in Rational");
    if (den < 0) {
      num = -num;
      den = -den;
    }
    if (num == 0) {
      den = 1;
      return;
    }
    __int128 g = igcd(num, den);
    num /= g;
    den /= g;
  }

  bool is_zero() const { return num == 0; }
  bool is_one() const { return num == 1 && den == 1; }
  bool is_minus_one() const { return num == -1 && den == 1; }
  Rational abs() const { return Rational(iabs(num), den); }
  Rational operator-() const { return Rational(-num, den); }

  Rational operator+(const Rational& o) const {
    __int128 g = igcd(den, o.den);
    __int128 n = num * (o.den / g) + o.num * (den / g);
    __int128 d = (den / g) * o.den;
    return Rational(n, d);
  }
  Rational operator-(const Rational& o) const { return *this + (-o); }
  Rational operator*(const Rational& o) const {
    __int128 g1 = igcd(num, o.den);
    __int128 g2 = igcd(o.num, den);
    return Rational((num / g1) * (o.num / g2), (den / g2) * (o.den / g1));
  }
  Rational operator/(const Rational& o) const {
    if (o.num == 0) throw std::runtime_error("Division by zero Rational");
    return *this * Rational(o.den, o.num);
  }

  bool operator==(const Rational& o) const { return num == o.num && den == o.den; }
  bool operator!=(const Rational& o) const { return !(*this == o); }
  bool operator<(const Rational& o) const {
    return num * o.den < o.num * den;
  }

  double to_double() const { return static_cast<double>(num) / static_cast<double>(den); }

  std::string to_string() const {
    auto i128_str = [](__int128 v) {
      if (v == 0) return std::string("0");
      bool neg = v < 0;
      if (neg) v = -v;
      std::string s;
      while (v > 0) {
        s.push_back(static_cast<char>('0' + static_cast<int>(v % 10)));
        v /= 10;
      }
      if (neg) s.push_back('-');
      std::reverse(s.begin(), s.end());
      return s;
    };
    if (den == 1) return i128_str(num);
    return i128_str(num) + "/" + i128_str(den);
  }
};

// Symbolic scalar multiplier atom attached to a tensor contribution.
struct Atom {
  enum class Kind : uint8_t { E0 = 0, Eig = 1, ScalarRef = 2 };
  Kind kind = Kind::E0;
  Space space = Space::Closed;  // For Eig
  uint32_t id = 0;              // Axis index for Eig (in caller coords), or scalar ValueNode id

  bool operator==(const Atom& o) const {
    return kind == o.kind && space == o.space && id == o.id;
  }
  bool operator!=(const Atom& o) const { return !(*this == o); }
  bool operator<(const Atom& o) const {
    if (kind != o.kind) return kind < o.kind;
    if (space != o.space) return space < o.space;
    return id < o.id;
  }
};

struct Monomial {
  Rational coeff{1};
  std::vector<Atom> atoms;  // Sorted, multiplicity allowed (e.g. eig[c] * e0_)

  void canonicalize() {
    if (coeff.is_zero()) {
      atoms.clear();
      return;
    }
    std::sort(atoms.begin(), atoms.end());
  }

  bool same_atoms(const Monomial& o) const { return atoms == o.atoms; }
  bool operator==(const Monomial& o) const { return coeff == o.coeff && atoms == o.atoms; }
  bool operator<(const Monomial& o) const {
    if (atoms != o.atoms) return atoms < o.atoms;
    return coeff < o.coeff;
  }
};

struct Weight {
  std::vector<Monomial> terms;  // Canonical: sorted by atoms, nonzero coeffs, unique atoms

  Weight() = default;
  explicit Weight(std::vector<Monomial> ts) : terms(std::move(ts)) { normalize(); }

  static Weight zero() { return Weight{}; }
  static Weight constant(Rational r) {
    Weight w;
    if (!r.is_zero()) w.terms.push_back(Monomial{r, {}});
    return w;
  }
  static Weight e0(Rational r = Rational(1)) {
    return Weight({Monomial{r, {Atom{Atom::Kind::E0, Space::Closed, 0}}}});
  }
  static Weight eig(Space sp, uint32_t axis, Rational r = Rational(1)) {
    return Weight({Monomial{r, {Atom{Atom::Kind::Eig, sp, axis}}}});
  }
  static Weight scalar(uint32_t scalar_node, Rational r = Rational(1)) {
    return Weight({Monomial{r, {Atom{Atom::Kind::ScalarRef, Space::Closed, scalar_node}}}});
  }

  void normalize() {
    for (auto& m : terms) m.canonicalize();
    terms.erase(std::remove_if(terms.begin(), terms.end(),
                               [](const Monomial& m) { return m.coeff.is_zero(); }),
                terms.end());
    std::sort(terms.begin(), terms.end(), [](const Monomial& a, const Monomial& b) {
      return a.atoms < b.atoms;
    });
    std::vector<Monomial> merged;
    for (auto& m : terms) {
      if (!merged.empty() && merged.back().atoms == m.atoms) {
        merged.back().coeff = merged.back().coeff + m.coeff;
      } else {
        merged.push_back(std::move(m));
      }
    }
    merged.erase(std::remove_if(merged.begin(), merged.end(),
                                [](const Monomial& m) { return m.coeff.is_zero(); }),
                 merged.end());
    terms = std::move(merged);
  }

  bool is_zero() const { return terms.empty(); }
  bool is_constant() const {
    return terms.empty() || (terms.size() == 1 && terms[0].atoms.empty());
  }
  Rational constant_val() const {
    if (terms.empty()) return Rational(0);
    if (terms.size() == 1 && terms[0].atoms.empty()) return terms[0].coeff;
    throw std::runtime_error("Weight is not constant");
  }
  bool is_one() const { return is_constant() && constant_val().is_one(); }
  bool is_minus_one() const { return is_constant() && constant_val().is_minus_one(); }

  bool has_atoms() const {
    for (const auto& t : terms) {
      if (!t.atoms.empty()) return true;
    }
    return false;
  }

  Weight operator-() const {
    Weight r = *this;
    for (auto& m : r.terms) m.coeff = -m.coeff;
    return r;
  }

  Weight operator+(const Weight& o) const {
    std::vector<Monomial> all = terms;
    all.insert(all.end(), o.terms.begin(), o.terms.end());
    return Weight(std::move(all));
  }

  Weight operator-(const Weight& o) const { return *this + (-o); }

  Weight operator*(const Weight& o) const {
    std::vector<Monomial> prod;
    prod.reserve(terms.size() * o.terms.size());
    for (const auto& a : terms) {
      for (const auto& b : o.terms) {
        Monomial m;
        m.coeff = a.coeff * b.coeff;
        m.atoms = a.atoms;
        m.atoms.insert(m.atoms.end(), b.atoms.begin(), b.atoms.end());
        prod.push_back(std::move(m));
      }
    }
    return Weight(std::move(prod));
  }

  Weight scaled(Rational r) const { return (*this) * Weight::constant(r); }

  // Remaps Eig axis ids through axis_map[old_axis] -> new_axis.
  Weight remap_eig_axes(const std::vector<int>& old_to_new) const {
    Weight w = *this;
    for (auto& m : w.terms) {
      for (auto& a : m.atoms) {
        if (a.kind == Atom::Kind::Eig) {
          if (a.id >= old_to_new.size() || old_to_new[a.id] < 0) {
            throw std::runtime_error("Eig axis mapped out of output space unexpectedly");
          }
          a.id = static_cast<uint32_t>(old_to_new[a.id]);
        }
      }
    }
    w.normalize();
    return w;
  }

  // Factor out canonical positive-leading scalar rational gcd, returning {factor, normalized}.
  std::pair<Rational, Weight> extract_rational_gcd() const {
    if (is_zero()) return {Rational(0), Weight::zero()};
    // LCM of denominators and GCD of numerators
    __int128 g_num = 0;
    __int128 l_den = 1;
    for (const auto& m : terms) {
      __int128 an = Rational::iabs(m.coeff.num);
      g_num = (g_num == 0) ? an : Rational::igcd(g_num, an);
      __int128 gd = Rational::igcd(l_den, m.coeff.den);
      l_den = (l_den / gd) * m.coeff.den;
    }
    Rational fac(g_num, l_den);
    if (terms.front().coeff.num < 0) fac = -fac;
    Weight norm = scaled(Rational(1) / fac);
    return {fac, norm};
  }

  bool operator==(const Weight& o) const { return terms == o.terms; }
  bool operator!=(const Weight& o) const { return !(*this == o); }
  bool operator<(const Weight& o) const { return terms < o.terms; }

  std::string to_string() const {
    if (is_zero()) return "0";
    std::ostringstream os;
    for (size_t i = 0; i < terms.size(); ++i) {
      const auto& m = terms[i];
      if (i > 0 && m.coeff.num > 0) os << "+";
      if (m.atoms.empty()) {
        os << m.coeff.to_string();
      } else {
        if (m.coeff.is_minus_one()) os << "-";
        else if (!m.coeff.is_one()) os << m.coeff.to_string() << "*";
        for (size_t j = 0; j < m.atoms.size(); ++j) {
          if (j > 0) os << "*";
          const auto& a = m.atoms[j];
          if (a.kind == Atom::Kind::E0) os << "e0";
          else if (a.kind == Atom::Kind::Eig) os << "eig[" << space_char(a.space) << "@" << a.id << "]";
          else os << "S#" << a.id;
        }
      }
    }
    return os.str();
  }
};

// A reference to a ValueNode with an axis permutation and symbolic weight.
// out[i] reads node[perm[i]] multiplied by weight (where Eig axes are in *out* coords).
struct Ref {
  uint32_t node = 0;
  std::vector<uint8_t> perm;
  Weight weight = Weight::constant(Rational(1));

  bool operator==(const Ref& o) const {
    return node == o.node && perm == o.perm && weight == o.weight;
  }
  bool operator<(const Ref& o) const {
    if (node != o.node) return node < o.node;
    if (perm != o.perm) return perm < o.perm;
    return weight < o.weight;
  }
};

struct Contribution {
  Ref ref;
  Guard guard = Guard::Always;

  bool operator==(const Contribution& o) const {
    return guard == o.guard && ref == o.ref;
  }
  bool operator<(const Contribution& o) const {
    if (guard != o.guard) return guard < o.guard;
    return ref < o.ref;
  }
};

struct KDiagEig {
  uint8_t k_idx = 0;
  Space space = Space::Closed;
  bool operator==(const KDiagEig& o) const { return k_idx == o.k_idx && space == o.space; }
  bool operator<(const KDiagEig& o) const {
    if (k_idx != o.k_idx) return k_idx < o.k_idx;
    return space < o.space;
  }
};

struct Gamma6Info {
  bool is_gamma6 = false;
  bool gamma_is_lhs = true;
  int orig_tid = -1;
  std::string gamma_tensor;
  std::vector<uint8_t> out_perm;
  std::vector<uint8_t> gamma_perm;
  std::vector<uint8_t> rhs_perm;
};

struct ContractData {
  std::vector<Space> out_spaces;
  std::vector<Space> k_spaces;
  uint32_t lhs_node = 0;
  uint32_t rhs_node = 0;
  // Axis tags: >= 0 => output axis in [0..out_spaces.size()-1];
  //            <  0 => contracted axis (-1 - k_idx) in k_spaces.
  std::vector<int8_t> lhs_axes;
  std::vector<int8_t> rhs_axes;
  std::vector<KDiagEig> k_eigs;
  Gamma6Info gamma6;
};

struct OpaqueBoundaryData {
  std::string op_kind;           // "contract_density" | "subtask_merged"
  std::string instance_id;
  int orig_tid = -1;
  Guard guard = Guard::Always;
  std::vector<uint32_t> input_nodes;
  std::vector<std::string> input_names;
  std::vector<std::string> bound_outputs;
  std::vector<std::string> written_outputs;
  std::vector<int> written_slots;
};

struct ValueNode {
  enum class Kind : uint8_t {
    Input = 0,
    Sum = 1,
    Contract = 2,
    ScalarDdot = 3,
    OpaqueBoundary = 4
  };

  uint32_t id = 0;
  Kind kind = Kind::Input;
  std::string name;              // Original tensor/task debug label
  std::vector<Space> spaces;     // Output shape signature

  // Sum payload
  std::vector<Contribution> terms;

  // Contract / ScalarDdot payload
  ContractData contract;

  // OpaqueBoundary payload
  OpaqueBoundaryData opaque;
};

struct OutputSector {
  std::vector<Space> spaces;
  uint32_t root_sum = 0;         // ValueNode(Kind::Sum) representing all non-opaque writes to this sector
  bool pair_exchange_proved = false;
  std::vector<uint8_t> pair_perm;  // When pair_exchange_proved, e.g. {2,3,0,1}
};

struct OutputTarget {
  std::string name;
  std::vector<OutputSector> sectors;
};

struct Arena {
  std::string queue_name;
  std::string class_prefix;
  bool diag_fock_mode = true;
  int reset_tid = -1;

  std::vector<ValueNode> nodes;
  std::vector<OutputTarget> outputs;
  std::vector<uint32_t> opaque_sinks;  // SubTask_Merged sinks ordered topologically
  std::vector<std::pair<std::string, uint32_t>> named_nodes;

  uint32_t make_input(const std::string& name, const std::vector<Space>& spaces) {
    for (const auto& n : nodes) {
      if (n.kind == ValueNode::Kind::Input && n.name == name && n.spaces == spaces) return n.id;
    }
    ValueNode vn;
    vn.id = static_cast<uint32_t>(nodes.size());
    vn.kind = ValueNode::Kind::Input;
    vn.name = name;
    vn.spaces = spaces;
    nodes.push_back(std::move(vn));
    return nodes.back().id;
  }

  uint32_t make_sum(const std::string& name, const std::vector<Space>& spaces,
                    std::vector<Contribution> terms = {}) {
    ValueNode vn;
    vn.id = static_cast<uint32_t>(nodes.size());
    vn.kind = ValueNode::Kind::Sum;
    vn.name = name;
    vn.spaces = spaces;
    vn.terms = std::move(terms);
    nodes.push_back(std::move(vn));
    return nodes.back().id;
  }

  uint32_t make_contract(const std::string& name, ContractData c, bool is_ddot = false) {
    ValueNode vn;
    vn.id = static_cast<uint32_t>(nodes.size());
    vn.kind = is_ddot ? ValueNode::Kind::ScalarDdot : ValueNode::Kind::Contract;
    vn.name = name;
    vn.spaces = c.out_spaces;
    vn.contract = std::move(c);
    nodes.push_back(std::move(vn));
    return nodes.back().id;
  }

  uint32_t make_opaque(const std::string& name, const std::vector<Space>& spaces,
                       OpaqueBoundaryData op) {
    ValueNode vn;
    vn.id = static_cast<uint32_t>(nodes.size());
    vn.kind = ValueNode::Kind::OpaqueBoundary;
    vn.name = name;
    vn.spaces = spaces;
    vn.opaque = std::move(op);
    nodes.push_back(std::move(vn));
    return nodes.back().id;
  }

  ValueNode& node(uint32_t id) { return nodes.at(id); }
  const ValueNode& node(uint32_t id) const { return nodes.at(id); }
};

inline std::vector<uint8_t> identity_perm(size_t rank) {
  std::vector<uint8_t> p(rank);
  std::iota(p.begin(), p.end(), uint8_t{0});
  return p;
}

// Compose outer perm over inner perm: result[i] = inner[outer[i]]
inline std::vector<uint8_t> compose_perm(const std::vector<uint8_t>& outer,
                                         const std::vector<uint8_t>& inner) {
  std::vector<uint8_t> res(outer.size());
  for (size_t i = 0; i < outer.size(); ++i) res[i] = inner[outer[i]];
  return res;
}

inline std::vector<int> invert_perm(const std::vector<uint8_t>& p) {
  std::vector<int> inv(p.size(), -1);
  for (size_t i = 0; i < p.size(); ++i) inv[p[i]] = static_cast<int>(i);
  return inv;
}

}  // namespace smith_v2
