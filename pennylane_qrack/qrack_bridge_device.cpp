// Catalyst (qjit) runtime device for Qrack's QBridge ("qrack.bridge").
//
// QBridge splits the register into contiguous state-vector patches, joined by "bond" qubits: a matrix-product state
// whose sites are entire Qrack simulators. Its width is fixed at construction, so all qubits are allocated at once.
//
// By (Anthropic) Claude and Dan Strano.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <QuantumDevice.hpp>

#define CL_HPP_TARGET_OPENCL_VERSION 300
#include "qrack/qbridge.hpp"

namespace {

typedef std::complex<double> cplx;
typedef std::array<cplx, 4U> Mtrx2;
typedef std::vector<bitLenInt> Wires;

const cplx I1(0.0, 1.0);
const Mtrx2 PAULI_X{ 0.0, 1.0, 1.0, 0.0 };
const Mtrx2 PAULI_Y{ 0.0, -I1, I1, 0.0 };
const Mtrx2 PAULI_Z{ 1.0, 0.0, 0.0, -1.0 };
const Mtrx2 HADAMARD{ M_SQRT1_2, M_SQRT1_2, M_SQRT1_2, -M_SQRT1_2 };

inline Mtrx2 phaseMtrx(double phi) { return Mtrx2{ 1.0, 0.0, 0.0, std::exp(I1 * phi) }; }

inline Mtrx2 dagger(const Mtrx2& m)
{
    return Mtrx2{ std::conj(m[0U]), std::conj(m[2U]), std::conj(m[1U]), std::conj(m[3U]) };
}

/// Principal-branch-free square root of a 2x2 unitary (the sign of sqrt(det) is chosen to avoid cancellation).
inline Mtrx2 sqrtMtrx(const Mtrx2& m)
{
    const cplx tr = m[0U] + m[3U];
    cplx s = std::sqrt(m[0U] * m[3U] - m[1U] * m[2U]);
    if (std::abs(tr + 2.0 * s) < std::abs(tr - 2.0 * s)) {
        s = -s;
    }
    const cplx d = 1.0 / std::sqrt(tr + 2.0 * s);
    return Mtrx2{ (m[0U] + s) * d, m[1U] * d, m[2U] * d, (m[3U] + s) * d };
}

/// Matrix of a named one-qubit gate (forward direction). Returns false if "name" isn't a one-qubit gate.
bool oneQubitMtrx(const std::string& name, const std::vector<double>& p, Mtrx2& m)
{
    if (name == "PauliX") {
        m = PAULI_X;
    } else if (name == "PauliY") {
        m = PAULI_Y;
    } else if (name == "PauliZ") {
        m = PAULI_Z;
    } else if (name == "Hadamard") {
        m = HADAMARD;
    } else if (name == "S") {
        m = Mtrx2{ 1.0, 0.0, 0.0, I1 };
    } else if (name == "T") {
        m = phaseMtrx(M_PI_4);
    } else if (name == "SX") {
        m = Mtrx2{ cplx(0.5, 0.5), cplx(0.5, -0.5), cplx(0.5, -0.5), cplx(0.5, 0.5) };
    } else if (name == "PhaseShift") {
        m = phaseMtrx(p.at(0U));
    } else if (name == "RX") {
        const double c = std::cos(p.at(0U) / 2), s = std::sin(p.at(0U) / 2);
        m = Mtrx2{ c, -I1 * s, -I1 * s, c };
    } else if (name == "RY") {
        const double c = std::cos(p.at(0U) / 2), s = std::sin(p.at(0U) / 2);
        m = Mtrx2{ c, -s, s, c };
    } else if (name == "RZ") {
        m = Mtrx2{ std::exp(-I1 * (p.at(0U) / 2)), 0.0, 0.0, std::exp(I1 * (p.at(0U) / 2)) };
    } else if (name == "Rot") {
        const double phi = p.at(0U), theta = p.at(1U), omega = p.at(2U);
        const double c = std::cos(theta / 2), s = std::sin(theta / 2);
        m = Mtrx2{ std::exp(-I1 * ((phi + omega) / 2)) * c, -std::exp(I1 * ((phi - omega) / 2)) * s,
            std::exp(-I1 * ((phi - omega) / 2)) * s, std::exp(I1 * ((phi + omega) / 2)) * c };
    } else if (name == "U3") {
        const double theta = p.at(0U), phi = p.at(1U), delta = p.at(2U);
        const double c = std::cos(theta / 2), s = std::sin(theta / 2);
        m = Mtrx2{ c, -std::exp(I1 * delta) * s, std::exp(I1 * phi) * s, std::exp(I1 * (phi + delta)) * c };
    } else {
        return false;
    }
    return true;
}

/// An observable, as a linear combination of Pauli words (identity factors are left out of a word).
typedef std::map<bitLenInt, Qrack::Pauli> PauliWord;
typedef std::map<PauliWord, cplx> PauliSentence;

/// Single-qubit Pauli product a * b = phase * result
inline cplx mulPauli(Qrack::Pauli a, Qrack::Pauli b, Qrack::Pauli& r)
{
    if (a == b) {
        r = Qrack::PauliI;
        return 1.0;
    }
    // Neither factor is the identity, here.
    const auto idx = [](Qrack::Pauli p) { return (p == Qrack::PauliX) ? 0 : ((p == Qrack::PauliY) ? 1 : 2); };
    static const Qrack::Pauli xyz[3U]{ Qrack::PauliX, Qrack::PauliY, Qrack::PauliZ };
    const int i = idx(a), j = idx(b);
    r = xyz[3 - i - j];
    return (((i + 1) % 3) == j) ? I1 : -I1;
}

PauliSentence mulSentence(const PauliSentence& a, const PauliSentence& b)
{
    PauliSentence out;
    for (const auto& ta : a) {
        for (const auto& tb : b) {
            PauliWord w(ta.first);
            cplx c = ta.second * tb.second;
            for (const auto& f : tb.first) {
                const auto it = w.find(f.first);
                if (it == w.end()) {
                    w.insert(f);
                    continue;
                }
                Qrack::Pauli r;
                c *= mulPauli(it->second, f.second, r);
                if (r == Qrack::PauliI) {
                    w.erase(it);
                } else {
                    it->second = r;
                }
            }
            out[w] += c;
        }
    }
    return out;
}

} // namespace

struct QrackBridgeDevice final : public Catalyst::Runtime::QuantumDevice {
    // A partial probability vector on up to this many wires is read from Pauli-Z products, without the dense state.
    static constexpr size_t MAX_MARGINAL_WIRES = 10U;
    static constexpr size_t MAX_SMALL_WIRES = 16U;

    // Patch engine options
    bool tn, sd, md, sh, bdt, pg, hy, oc;
    // QBridge options (patches == 0: two patches, or one for a single qubit)
    size_t patches, max_bonds, lazy_bonds, max_patch_qubits;
    bool wrap, born, has_seed;
    uint64_t seed;

    size_t shots;
    size_t qubit_count;
    std::mt19937* prng;
    std::vector<size_t> patch_start;
    Qrack::QBridgePtr bridge;
    std::vector<PauliSentence> obs_cache;

    QrackBridgeDevice(std::string kwargs = "{}")
        : tn(true)
        , sd(true)
        , md(false)
        , sh(false)
        , bdt(false)
        , pg(true)
        , hy(true)
        , oc(true)
        , patches(0U)
        , max_bonds(6U)
        , lazy_bonds(0U)
        , max_patch_qubits(0U)
        , wrap(false)
        , born(false)
        , has_seed(false)
        , seed(0U)
        , shots(0U)
        , qubit_count(0U)
        , prng(nullptr)
        , bridge(nullptr)
    {
        for (const auto& kv : parseKwargs(kwargs)) {
            const std::string& k = kv.first;
            const std::string& v = kv.second;
            if (v == "None") {
                continue;
            }
            const bool b = (v == "True") || (v == "true");
            if (k == "is_tensor_network") {
                tn = b;
            } else if (k == "is_schmidt_decompose") {
                sd = b;
            } else if (k == "is_schmidt_decompose_multi") {
                md = b;
            } else if (k == "is_stabilizer_hybrid") {
                sh = b;
            } else if (k == "is_binary_decision_tree") {
                bdt = b;
            } else if (k == "is_paged") {
                pg = b;
            } else if (k == "is_cpu_gpu_hybrid") {
                hy = b;
            } else if (k == "is_gpu") {
                oc = b;
            } else if (k == "patches") {
                patches = std::stoull(v);
            } else if (k == "max_bonds") {
                max_bonds = std::stoull(v);
            } else if (k == "lazy_bonds") {
                lazy_bonds = std::stoull(v);
            } else if (k == "max_patch_qubits") {
                max_patch_qubits = std::stoull(v);
            } else if (k == "wrap") {
                wrap = b;
            } else if (k == "truncation") {
                born = (v == "born");
            } else if (k == "seed") {
                has_seed = true;
                seed = std::stoull(v);
            }
        }
    }

    QrackBridgeDevice& operator=(const QuantumDevice&) = delete;
    QrackBridgeDevice(const QrackBridgeDevice&) = delete;
    QrackBridgeDevice(QrackBridgeDevice&&) = delete;
    QrackBridgeDevice& operator=(QuantumDevice&&) = delete;

    /// Split the text of a flat Python dictionary into (unquoted) keys and values.
    static std::map<std::string, std::string> parseKwargs(const std::string& s)
    {
        const auto clean = [](const std::string& t) {
            const char* junk = " \t\n'\"{}";
            const size_t b = t.find_first_not_of(junk);
            return (b == std::string::npos) ? std::string() : t.substr(b, t.find_last_not_of(junk) - b + 1U);
        };
        std::map<std::string, std::string> out;
        size_t pos = 0U;
        while (pos < s.size()) {
            size_t end = s.find(',', pos);
            if (end == std::string::npos) {
                end = s.size();
            }
            const std::string item = s.substr(pos, end - pos);
            const size_t colon = item.find(':');
            if (colon != std::string::npos) {
                out[clean(item.substr(0U, colon))] = clean(item.substr(colon + 1U));
            }
            pos = end + 1U;
        }
        return out;
    }

    // --- qubits ------------------------------------------------------------------

    void makeBridge()
    {
#if ENABLE_OPENCL || ENABLE_CUDA
#if ENABLE_OPENCL
        const size_t deviceCount = Qrack::OCLEngine::Instance().GetDeviceCount();
#else
        const size_t deviceCount = Qrack::CUDAEngine::Instance().GetDeviceCount();
#endif
        const bool isOcl = oc && (deviceCount > 0U);
        const bool isOclMulti = isOcl && md && (deviceCount > 1U);
#else
        const bool isOcl = false;
        const bool isOclMulti = false;
#endif
        // Same patch engine stack as PyQrack's QrackBridge, outermost layer first
        std::vector<Qrack::QInterfaceEngine> stack;
        if (tn) {
            stack.push_back(Qrack::QINTERFACE_TENSOR_NETWORK);
        }
        if (sd) {
            stack.push_back(isOclMulti ? Qrack::QINTERFACE_QUNIT_MULTI : Qrack::QINTERFACE_QUNIT);
        }
        if (sh) {
            stack.push_back(Qrack::QINTERFACE_STABILIZER_HYBRID);
        }
        if (bdt) {
            stack.push_back(Qrack::QINTERFACE_BDT);
        }
        if (pg && isOcl && !hy) {
            stack.push_back(Qrack::QINTERFACE_QPAGER);
        }
        stack.push_back(
            isOcl ? (hy ? Qrack::QINTERFACE_HYBRID : Qrack::QINTERFACE_OPENCL) : Qrack::QINTERFACE_CPU);

        uint64_t s = seed;
        if (prng) {
            // qjit(seed=...)
            s = ((uint64_t)(*prng)() << 32U) | (uint64_t)(*prng)();
        } else if (!has_seed) {
            std::random_device rd;
            s = ((uint64_t)rd() << 32U) | (uint64_t)rd();
        }

        const size_t p = patches ? patches : std::min((size_t)2U, qubit_count);
        bridge = std::make_shared<Qrack::QBridge>(stack, (bitLenInt)qubit_count, (bitLenInt)max_bonds, (bitLenInt)p,
            wrap, born, (bitLenInt)lazy_bonds, (bitLenInt)max_patch_qubits, nullptr, s);

        // Same partition as QBridge
        const size_t base = qubit_count / p, rem = qubit_count % p;
        patch_start.clear();
        for (size_t i = 0U, start = 0U; i < p; ++i) {
            patch_start.push_back(start);
            start += base + ((i >= (p - rem)) ? 1U : 0U);
        }
    }

    auto AllocateQubits(size_t num_qubits) -> std::vector<QubitIdType> override
    {
        if (!num_qubits) {
            return {};
        }
        RT_FAIL_IF(bridge, "The width of a qrack.bridge device is fixed: allocate all qubits at once");
        qubit_count = num_qubits;
        obs_cache.clear();
        makeBridge();
        std::vector<QubitIdType> ids(num_qubits);
        std::iota(ids.begin(), ids.end(), 0);
        return ids;
    }
    void ReleaseQubits(const std::vector<QubitIdType>& qubits) override
    {
        RT_FAIL_IF(qubits.size() != qubit_count,
            "The width of a qrack.bridge device is fixed: release all qubits at once");
        bridge = nullptr;
        qubit_count = 0U;
        obs_cache.clear();
    }
    [[nodiscard]] auto GetNumQubits() const -> size_t override { return qubit_count; }
    void SetDeviceShots(size_t s) override { shots = s; }
    [[nodiscard]] auto GetDeviceShots() const -> size_t override { return shots; }
    void SetDevicePRNG(std::mt19937* gen) override { prng = gen; }
    void StartTapeRecording() override {}
    void StopTapeRecording() override {}

    Wires deviceWires(const std::vector<QubitIdType>& wires) const
    {
        Wires res;
        res.reserve(wires.size());
        for (const QubitIdType& w : wires) {
            if ((w < 0) || ((size_t)w >= qubit_count)) {
                throw std::invalid_argument("Qubit ID not allocated: " + std::to_string(w));
            }
            res.push_back((bitLenInt)w);
        }
        return res;
    }
    size_t patchOf(bitLenInt q) const
    {
        return (std::upper_bound(patch_start.begin(), patch_start.end(), (size_t)q) - patch_start.begin()) - 1U;
    }

    // --- gates -------------------------------------------------------------------

    void apply(const Mtrx2& m, bitLenInt t)
    {
        const Qrack::complex mtrx[4U]{ (Qrack::complex)m[0U], (Qrack::complex)m[1U], (Qrack::complex)m[2U],
            (Qrack::complex)m[3U] };
        bridge->Mtrx(mtrx, t);
    }
    /// All controls are |1>. QBridge takes one control across patches, or any number inside a patch. Everything else
    /// is lowered to those, exactly (Barenco et al., Lemma 7.5), without ancillae.
    void applyControlled(Wires c, const Mtrx2& m, bitLenInt t)
    {
        if (c.empty()) {
            apply(m, t);
            return;
        }
        const size_t p = patchOf(t);
        if ((c.size() == 1U) || std::all_of(c.begin(), c.end(), [&](bitLenInt q) { return patchOf(q) == p; })) {
            const Qrack::complex mtrx[4U]{ (Qrack::complex)m[0U], (Qrack::complex)m[1U], (Qrack::complex)m[2U],
                (Qrack::complex)m[3U] };
            bridge->MCMtrx(c, mtrx, t);
            return;
        }
        // Pivot on a control in the target's patch, if there is one: its two controlled roots are then local.
        auto it = std::find_if(c.begin(), c.end(), [&](bitLenInt q) { return patchOf(q) == p; });
        if (it == c.end()) {
            it = c.end() - 1U;
        }
        const bitLenInt pivot = *it;
        c.erase(it);
        const Mtrx2 v = sqrtMtrx(m);
        applyControlled({ pivot }, v, t);
        applyControlled(c, PAULI_X, pivot);
        applyControlled({ pivot }, dagger(v), t);
        applyControlled(c, PAULI_X, pivot);
        applyControlled(c, v, t);
    }

    /// [1, d, d, 1] with d = exp(i phi), on the subspace where all controls are |1>
    void applyOddPhase(const Wires& c, double phi, bitLenInt a, bitLenInt b)
    {
        applyControlled(c, phaseMtrx(phi), a);
        applyControlled(c, phaseMtrx(phi), b);
        Wires ca(c);
        ca.push_back(a);
        applyControlled(ca, phaseMtrx(-2 * phi), b);
    }
    void applyZZ(const Wires& c, double theta, bitLenInt a, bitLenInt b)
    {
        applyOddPhase(c, theta, a, b);
        applyGlobalPhase(c, theta / 2);
    }
    void applyGlobalPhase(Wires c, double phi)
    {
        const cplx f = std::exp(-I1 * phi);
        if (c.empty()) {
            if (qubit_count) {
                apply(Mtrx2{ f, 0.0, 0.0, f }, 0U);
            }
            return;
        }
        const bitLenInt t = c.back();
        c.pop_back();
        applyControlled(c, Mtrx2{ 1.0, 0.0, 0.0, f }, t);
    }
    void applySwap(const Wires& c, bitLenInt a, bitLenInt b)
    {
        if (c.empty()) {
            bridge->Swap(a, b);
            return;
        }
        Wires ca(c);
        ca.push_back(a);
        applyControlled({ b }, PAULI_X, a);
        applyControlled(ca, PAULI_X, b);
        applyControlled({ b }, PAULI_X, a);
    }
    void applyMultiRZ(const Wires& c, double theta, Wires w)
    {
        RT_FAIL_IF(w.empty(), "MultiRZ needs at least one wire");
        if (w.size() == 2U) {
            applyZZ(c, theta, w[0U], w[1U]);
            return;
        }
        // Parity ladder in register order, so that each cut is crossed only once in each direction
        std::sort(w.begin(), w.end());
        for (size_t i = 0U; (i + 1U) < w.size(); ++i) {
            applyControlled({ w[i] }, PAULI_X, w[i + 1U]);
        }
        applyControlled(c, Mtrx2{ std::exp(-I1 * (theta / 2)), 0.0, 0.0, std::exp(I1 * (theta / 2)) }, w.back());
        for (size_t i = w.size() - 1U; i > 0U; --i) {
            applyControlled({ w[i - 1U] }, PAULI_X, w[i]);
        }
    }

    void NamedOperation(const std::string& name, const std::vector<double>& params,
        const std::vector<QubitIdType>& wires, bool inverse, const std::vector<QubitIdType>& controlled_wires,
        const std::vector<bool>& controlled_values, const std::vector<std::string>& /*optional_params*/ = {}) override
    {
        RT_FAIL_IF(controlled_wires.size() != controlled_values.size(), "Controlled wires/values size mismatch");

        Wires w = deviceWires(wires);
        Wires c = deviceWires(controlled_wires);

        // Reduce gates with built-in controls to their base gate.
        static const std::map<std::string, std::pair<std::string, size_t>> controlledNames{
            { "CNOT", { "PauliX", 1U } },
            { "Toffoli", { "PauliX", 1U } },
            { "MultiControlledX", { "PauliX", 1U } },
            { "CY", { "PauliY", 1U } },
            { "CZ", { "PauliZ", 1U } },
            { "CH", { "Hadamard", 1U } },
            { "CCZ", { "PauliZ", 1U } },
            { "ControlledPhaseShift", { "PhaseShift", 1U } },
            { "CPhase", { "PhaseShift", 1U } },
            { "CRX", { "RX", 1U } },
            { "CRY", { "RY", 1U } },
            { "CRZ", { "RZ", 1U } },
            { "CRot", { "Rot", 1U } },
            { "CSWAP", { "SWAP", 2U } },
        };
        std::string base = name;
        const auto cn = controlledNames.find(name);
        if (cn != controlledNames.end()) {
            base = cn->second.first;
            RT_FAIL_IF(w.size() <= cn->second.second, "Too few wires for a controlled gate");
            const auto split = w.end() - cn->second.second;
            c.insert(c.end(), w.begin(), split);
            w.erase(w.begin(), split);
        }

        Wires zeros;
        for (size_t i = 0U; i < controlled_values.size(); ++i) {
            if (!controlled_values[i]) {
                zeros.push_back(c[i]);
            }
        }
        for (const bitLenInt& q : zeros) {
            apply(PAULI_X, q);
        }
        applyBase(base, params, w, inverse, c);
        for (const bitLenInt& q : zeros) {
            apply(PAULI_X, q);
        }
    }

    void applyBase(const std::string& name, const std::vector<double>& params, const Wires& w, bool inverse,
        const Wires& c)
    {
        Mtrx2 m;
        if (oneQubitMtrx(name, params, m)) {
            if (inverse) {
                m = dagger(m);
            }
            for (const bitLenInt& t : w) {
                applyControlled(c, m, t);
            }
            return;
        }
        if (name == "Identity") {
            return;
        }

        const double sign = inverse ? -1.0 : 1.0;
        if (name == "GlobalPhase") {
            applyGlobalPhase(c, sign * params.at(0U));
            return;
        }
        if (name == "MultiRZ") {
            applyMultiRZ(c, sign * params.at(0U), w);
            return;
        }

        static const std::set<std::string> pairGates{ "SWAP", "ISWAP", "PSWAP", "IsingXX", "IsingYY", "IsingZZ",
            "IsingXY", "SingleExcitation" };
        if (pairGates.find(name) == pairGates.end()) {
            throw std::domain_error("Unrecognized gate name: " + name);
        }
        RT_FAIL_IF(w.size() != 2U, "A two-qubit gate must have exactly two target wires");
        const bitLenInt a = w[0U], b = w[1U];
        if (name == "SWAP") {
            applySwap(c, a, b);
        } else if (name == "ISWAP") {
            if (!c.empty()) {
                applyOddPhase(c, sign * M_PI_2, a, b);
                applySwap(c, a, b);
            } else if (inverse) {
                bridge->IISwap(a, b);
            } else {
                bridge->ISwap(a, b);
            }
        } else if (name == "PSWAP") {
            const double phi = sign * params.at(0U);
            if (!c.empty()) {
                applyOddPhase(c, phi, a, b);
                applySwap(c, a, b);
            } else {
                // One bridged gate: FSim(-pi/2, 2x) is ISWAP with exp(-2ix) on |11>, and P(x) on both wires supplies
                // exp(ix) on |01> and |10>, and exp(2ix) on |11>.
                const double x = phi - M_PI_2;
                apply(phaseMtrx(x), a);
                apply(phaseMtrx(x), b);
                bridge->FSim((Qrack::real1_f)(-M_PI_2), (Qrack::real1_f)(2 * x), a, b);
            }
        } else if (name == "IsingZZ") {
            applyZZ(c, sign * params.at(0U), a, b);
        } else if (name == "IsingXX") {
            apply(HADAMARD, a);
            apply(HADAMARD, b);
            applyZZ(c, sign * params.at(0U), a, b);
            apply(HADAMARD, a);
            apply(HADAMARD, b);
        } else if (name == "IsingYY") {
            // V Z V^dagger = Y (up to sign, which cancels in the pair)
            const Mtrx2 v{ M_SQRT1_2, I1 * M_SQRT1_2, I1 * M_SQRT1_2, M_SQRT1_2 };
            apply(dagger(v), a);
            apply(dagger(v), b);
            applyZZ(c, sign * params.at(0U), a, b);
            apply(v, a);
            apply(v, b);
        } else {
            // IsingXY(phi) = FSim(-phi / 2, 0); SingleExcitation is the same rotation, conjugated by S on one wire.
            RT_FAIL_IF(!c.empty(), "Controlled IsingXY and SingleExcitation are unsupported by qrack.bridge");
            const bool isSE = (name == "SingleExcitation");
            const Mtrx2 s = phaseMtrx(-M_PI_2);
            if (isSE) {
                apply(dagger(s), a);
            }
            bridge->FSim((Qrack::real1_f)(-sign * params.at(0U) / 2), (Qrack::real1_f)0, a, b);
            if (isSE) {
                apply(s, a);
            }
        }
    }

    void MatrixOperation(const std::vector<std::complex<double>>& matrix, const std::vector<QubitIdType>& wires,
        bool inverse, const std::vector<QubitIdType>& controlled_wires,
        const std::vector<bool>& controlled_values) override
    {
        RT_FAIL_IF(controlled_wires.size() != controlled_values.size(), "Controlled wires/values size mismatch");
        RT_FAIL_IF((wires.size() != 1U) || (matrix.size() != 4U), "Matrix operation can only have one target qubit!");

        const Wires w = deviceWires(wires);
        const Wires c = deviceWires(controlled_wires);
        Mtrx2 m{ matrix[0U], matrix[1U], matrix[2U], matrix[3U] };
        if (inverse) {
            m = dagger(m);
        }
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) {
                applyControlled(c, m, w[0U]);
            }
            for (size_t i = 0U; i < c.size(); ++i) {
                if (!controlled_values[i]) {
                    apply(PAULI_X, c[i]);
                }
            }
        }
    }

    void SetBasisState(DataView<int8_t, 1>& n, std::vector<QubitIdType>& wires) override
    {
        RT_FAIL_IF(n.size() != wires.size(), "Basis state and wires must have the same length");
        const Wires w = deviceWires(wires);
        size_t i = 0U;
        for (auto it = n.begin(); it != n.end(); ++it, ++i) {
            if (bridge->M(w[i]) != ((*it) != 0)) {
                apply(PAULI_X, w[i]);
            }
        }
    }

    auto Measure(QubitIdType id, std::optional<int32_t> postselect) -> Result override
    {
        static bool results[2U]{ false, true };
        const bitLenInt q = deviceWires({ id })[0U];
        const bool r = postselect.has_value() ? bridge->ForceM(q, postselect.value() != 0) : bridge->M(q);
        return &(results[r ? 1U : 0U]);
    }

    // --- observables ---------------------------------------------------------------

    auto addObservable(PauliSentence o) -> ObsIdType
    {
        obs_cache.push_back(std::move(o));
        return (ObsIdType)(obs_cache.size() - 1U);
    }
    const PauliSentence& getObservable(ObsIdType id) const
    {
        if ((id < 0) || ((size_t)id >= obs_cache.size())) {
            throw std::invalid_argument("Observable ID not in device cache: " + std::to_string(id));
        }
        return obs_cache[(size_t)id];
    }

    auto Observable(ObsId id, const std::vector<std::complex<double>>& matrix, const std::vector<QubitIdType>& wires)
        -> ObsIdType override
    {
        const Wires w = deviceWires(wires);
        PauliSentence o;
        if (id == ObsId::Identity) {
            o[PauliWord()] = 1.0;
            return addObservable(o);
        }
        if (id == ObsId::Hermitian) {
            return addObservable(fromMatrix(matrix, w));
        }
        RT_FAIL_IF(w.size() != 1U, "A named observable must have exactly one wire");
        switch (id) {
        case ObsId::PauliX:
            o[PauliWord{ { w[0U], Qrack::PauliX } }] = 1.0;
            break;
        case ObsId::PauliY:
            o[PauliWord{ { w[0U], Qrack::PauliY } }] = 1.0;
            break;
        case ObsId::PauliZ:
            o[PauliWord{ { w[0U], Qrack::PauliZ } }] = 1.0;
            break;
        case ObsId::Hadamard:
            o[PauliWord{ { w[0U], Qrack::PauliX } }] = M_SQRT1_2;
            o[PauliWord{ { w[0U], Qrack::PauliZ } }] = M_SQRT1_2;
            break;
        default:
            RT_FAIL("Unsupported observable");
        }
        return addObservable(o);
    }
    /// Pauli decomposition of a Hermitian matrix; the first wire is the most significant index bit.
    static PauliSentence fromMatrix(const std::vector<std::complex<double>>& matrix, const Wires& w)
    {
        const size_t n = w.size();
        const size_t dim = (size_t)1U << n;
        RT_FAIL_IF(matrix.size() != (dim * dim), "Hermitian matrix has the wrong size for its wires");
        PauliSentence o;
        // x marks bit flips and z marks signs: the word has X (x), Z (z), or Y (both) on each wire.
        for (size_t x = 0U; x < dim; ++x) {
            for (size_t z = 0U; z < dim; ++z) {
                cplx tr = 0.0;
                for (size_t col = 0U; col < dim; ++col) {
                    // <col ^ x| P |col> = i^{#Y} (-1)^{popcount(col & z)}; tr(P M) = sum_col P[col ^ x, col] M[col, col ^ x]
                    const cplx v = matrix[col * dim + (col ^ x)];
                    tr += (__builtin_popcountll(col & z) & 1) ? -v : v;
                }
                tr *= std::pow(I1, __builtin_popcountll(x & z)) / (double)dim;
                if (std::abs(tr) < 1e-14) {
                    continue;
                }
                PauliWord word;
                for (size_t i = 0U; i < n; ++i) {
                    const size_t bit = (size_t)1U << (n - (i + 1U));
                    if (x & bit) {
                        word[w[i]] = (z & bit) ? Qrack::PauliY : Qrack::PauliX;
                    } else if (z & bit) {
                        word[w[i]] = Qrack::PauliZ;
                    }
                }
                o[word] += tr;
            }
        }
        return o;
    }
    auto TensorObservable(const std::vector<ObsIdType>& obs) -> ObsIdType override
    {
        PauliSentence o{ { PauliWord(), 1.0 } };
        for (const ObsIdType& id : obs) {
            o = mulSentence(o, getObservable(id));
        }
        return addObservable(o);
    }
    auto HamiltonianObservable(const std::vector<double>& coeffs, const std::vector<ObsIdType>& obs)
        -> ObsIdType override
    {
        RT_FAIL_IF(coeffs.size() != obs.size(), "Hamiltonian coefficients and terms must have the same length");
        PauliSentence o;
        for (size_t i = 0U; i < obs.size(); ++i) {
            for (const auto& t : getObservable(obs[i])) {
                o[t.first] += coeffs[i] * t.second;
            }
        }
        return addObservable(o);
    }

    // --- measurement processes -------------------------------------------------------

    double wordExpval(const PauliWord& word)
    {
        if (word.empty()) {
            return 1.0;
        }
        Wires q;
        std::vector<Qrack::Pauli> b;
        for (const auto& f : word) {
            q.push_back(f.first);
            b.push_back(f.second);
        }
        return (double)bridge->ExpectationPauliAll(q, b);
    }
    double sentenceExpval(const PauliSentence& o)
    {
        double e = 0.0;
        for (const auto& t : o) {
            // Expectation values of Hermitian operators are real, and so are those of Pauli words.
            if (std::abs(t.second.real()) > 1e-14) {
                e += t.second.real() * wordExpval(t.first);
            }
        }
        return e;
    }
    auto Expval(ObsIdType id) -> double override { return sentenceExpval(getObservable(id)); }
    auto Var(ObsIdType id) -> double override
    {
        const PauliSentence o = getObservable(id);
        const double e = sentenceExpval(o);
        return std::max(0.0, sentenceExpval(mulSentence(o, o)) - (e * e));
    }

    /// Dense state, in Qrack (little-endian) order
    std::vector<Qrack::complex> denseState()
    {
        RT_FAIL_IF(qubit_count > 30U, "The dense state is limited to 30 wires: use expectation values or samples");
        std::vector<Qrack::complex> sv((size_t)1U << qubit_count);
        bridge->GetQuantumState(sv.data());
        return sv;
    }
    /// Index of a Qrack basis state among the (big-endian) basis states of "w"
    static size_t outcome(size_t perm, const Wires& w)
    {
        size_t k = 0U;
        for (const bitLenInt& q : w) {
            k = (k << 1U) | ((perm >> q) & 1U);
        }
        return k;
    }
    Wires allWires() const
    {
        Wires w(qubit_count);
        std::iota(w.begin(), w.end(), 0U);
        return w;
    }

    void State(DataView<std::complex<double>, 1>& state) override
    {
        const std::vector<Qrack::complex> sv = denseState();
        RT_FAIL_IF(state.size() != sv.size(), "Invalid size for the pre-allocated state vector");
        const Wires w = allWires();
        for (size_t i = 0U; i < sv.size(); ++i) {
            state(outcome(i, w)) = cplx((double)real(sv[i]), (double)imag(sv[i]));
        }
    }

    void fillProbs(DataView<double, 1>& probs, const Wires& w)
    {
        const size_t dim = (size_t)1U << w.size();
        RT_FAIL_IF(probs.size() != dim, "Invalid size for the pre-allocated probabilities vector");
        std::vector<double> p(dim, 0.0);
        if ((qubit_count > MAX_SMALL_WIRES) && (w.size() <= MAX_MARGINAL_WIRES)) {
            // Walsh-Hadamard transform of the 2^k expectation values of Pauli-Z products
            for (size_t k = 0U; k < dim; ++k) {
                PauliWord word;
                for (size_t i = 0U; i < w.size(); ++i) {
                    if ((k >> (w.size() - (i + 1U))) & 1U) {
                        word[w[i]] = Qrack::PauliZ;
                    }
                }
                p[k] = wordExpval(word);
            }
            for (size_t h = 1U; h < dim; h <<= 1U) {
                for (size_t i = 0U; i < dim; ++i) {
                    if (!(i & h)) {
                        const double x = p[i], y = p[i | h];
                        p[i] = x + y;
                        p[i | h] = x - y;
                    }
                }
            }
        } else {
            const std::vector<Qrack::complex> sv = denseState();
            for (size_t i = 0U; i < sv.size(); ++i) {
                p[outcome(i, w)] += std::norm(cplx((double)real(sv[i]), (double)imag(sv[i])));
            }
        }
        double tot = 0.0;
        for (double& x : p) {
            x = std::max(0.0, x);
            tot += x;
        }
        for (size_t k = 0U; k < dim; ++k) {
            probs(k) = p[k] / tot;
        }
    }
    void Probs(DataView<double, 1>& probs) override { fillProbs(probs, allWires()); }
    void PartialProbs(DataView<double, 1>& probs, const std::vector<QubitIdType>& wires) override
    {
        fillProbs(probs, deviceWires(wires));
    }

    void fillSamples(DataView<double, 2>& samples, const Wires& w)
    {
        RT_FAIL_IF(samples.size() != (shots * w.size()), "Invalid size for the pre-allocated samples");
        const size_t words = (w.size() + 63U) >> 6U;
        const std::vector<uint64_t> s = bridge->MeasureShotsWords(w, (unsigned)shots);
        auto it = samples.begin();
        for (size_t i = 0U; i < shots; ++i) {
            for (size_t j = 0U; j < w.size(); ++j) {
                *(it++) = (double)((s[i * words + (j >> 6U)] >> (j & 63U)) & 1U);
            }
        }
    }
    void Sample(DataView<double, 2>& samples) override { fillSamples(samples, allWires()); }
    void PartialSample(DataView<double, 2>& samples, const std::vector<QubitIdType>& wires) override
    {
        fillSamples(samples, deviceWires(wires));
    }

    void fillCounts(DataView<double, 1>& eigvals, DataView<int64_t, 1>& counts, Wires w)
    {
        RT_FAIL_IF(w.size() > 30U, "Counts are limited to 30 wires: use samples");
        const size_t dim = (size_t)1U << w.size();
        RT_FAIL_IF((eigvals.size() != dim) || (counts.size() != dim), "Invalid size for the pre-allocated counts");
        std::iota(eigvals.begin(), eigvals.end(), 0);
        std::fill(counts.begin(), counts.end(), 0);
        // The first wire is the most significant bit of the outcome.
        std::reverse(w.begin(), w.end());
        for (const uint64_t& s : bridge->MeasureShotsWords(w, (unsigned)shots)) {
            ++counts((size_t)s);
        }
    }
    void Counts(DataView<double, 1>& eigvals, DataView<int64_t, 1>& counts) override
    {
        fillCounts(eigvals, counts, allWires());
    }
    void PartialCounts(DataView<double, 1>& eigvals, DataView<int64_t, 1>& counts,
        const std::vector<QubitIdType>& wires) override
    {
        fillCounts(eigvals, counts, deviceWires(wires));
    }

    void Gradient(std::vector<DataView<double, 1>>&, const std::vector<size_t>&) override
    {
        RT_FAIL("qrack.bridge has no device gradient: use finite differences or parameter shift");
    }
};

GENERATE_DEVICE_FACTORY(QrackBridgeDevice, QrackBridgeDevice);
