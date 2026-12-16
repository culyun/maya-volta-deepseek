// SPDX-License-Identifier: MIT
#pragma once
// The Unbound runtime adapter (--unbound FILE): nokeep labs' DeepSeek-V4.1-Flash-1214 Unbound v2 overlay applied to the
// unedited weights as the model runs, instead of baked into them (a low-bit expert cannot hold the edit: an IQ2_S
// expert requantized with it lands farther from the edited weights than the unedited one).
//
// The overlay edits, in each layer it lists, the writers into the residual stream - the attention output (wo_b), the
// shared expert's down projection and the listed routed experts' down projections - as
//     W' = normpreserve(W - B^T diag(s) B W) + U V
// with B [3][5120] orthonormal rows, s the writer's strengths, normpreserve rescaling each input column back to W's
// norm (D = |W col| / |P W col|, P = I - B^T diag(s) B) and U V a rank-32 delta (wo_b, shared expert; some layers).
// At run time, for an input x:  W' x = P (W (D o x)) + U (V x)  - every term linear in the writer's output, so a
// tensor-parallel member's partial sum takes it as the whole one does.  It also adds a delta to the router's selection
// bias (exp_probs_b; not the vision one).
//
// The file (tools/unbound/make_adapter.py writes it from the overlay and the original FP8 / MXFP4 weights, which the
// norm-preserve scales need): GGUF, general.type "adapter", adapter.type "unbound", F32 tensors unbound.<L>.<name>:
//   B [3][5120], s_attn / s_shared / s_routed [3], experts [64] (ids as floats), d_attn [8192], d_shared [2304],
//   d_routed [64][2304] (experts' order), wob_u [5120][32], wob_v [32][8192], sh_u [5120][32], sh_v [32][2304],
//   gate_bias [384] - the d_* only where that strength is not zero, the deltas and the bias where the overlay has them.
//
// Credit (the overlay's license, nokeep Unbound Attribution License 1.0): a derivative keeps "Unbound" in its name and
// credits "DeepSeek-V4.1-Flash-1214 Unbound by nokeep labs (https://nokeep.ai)".

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"

namespace strata::ds4::unbound {

struct LayerEdit {
    int layer = -1;
    std::vector<float> B;                                  // [3][dim]
    float s_attn[3] = {}, s_shared[3] = {}, s_routed[3] = {};
    std::vector<int> experts;                              // the routed experts edited
    std::vector<float> d_attn, d_shared, d_routed;         // norm-preserve scales (empty: none)
    std::vector<float> wob_u, wob_v, sh_u, sh_v;           // rank-r deltas (empty: none)
    int wob_rank = 0, sh_rank = 0;
    std::vector<float> gate_bias;                          // [n_exp] (empty: none)
    // the writer's weight replaced by the file's (the edit baked in): no edit at run time
    bool baked_attn = false, baked_shared = false;
    bool attn() const {
        return !baked_attn && (s_attn[0] != 0.0f || s_attn[1] != 0.0f || s_attn[2] != 0.0f || !wob_u.empty());
    }
    bool shared() const {
        return !baked_shared && (s_shared[0] != 0.0f || s_shared[1] != 0.0f || s_shared[2] != 0.0f || !sh_u.empty());
    }
    bool routed() const {
        return !experts.empty() && (s_routed[0] != 0.0f || s_routed[1] != 0.0f || s_routed[2] != 0.0f);
    }
};

// a weight of the pack the file replaces: its pack name, type, dims (GGUF order), and its bytes' place in the file
struct Replacement {
    std::string name, type;
    std::vector<uint64_t> dims;
    uint64_t off = 0, bytes = 0;
};

struct Adapter {
    std::vector<LayerEdit> layers;
    std::vector<Replacement> replaced;
    std::string credit, source;
};

namespace detail {
inline const strata::TensorInfo* f32_tensor(const GgufFile& g, const std::string& path, const std::string& name,
                                            std::vector<uint64_t>& shape, std::string& err) {
    const strata::TensorInfo* t = g.find(name);
    if (t == nullptr) return nullptr;
    if (t->type != 0) { err = path + ": " + name + " is not F32"; return nullptr; }
    uint64_t n = 1;
    for (uint64_t d : t->shape) {
        if (d == 0 || d > (1u << 24) || n > (1ull << 26) / d) { err = path + ": " + name + " has an odd size"; return nullptr; }
        n *= d;
    }
    const uint64_t size = g.file_size(), data = g.data_start(), bytes = n * 4;
    if (data > size || t->offset > size - data || bytes > size - data - t->offset) {
        err = path + ": " + name + " lies outside the file";
        return nullptr;
    }
    shape = t->shape;
    return t;
}
// the F32 tensor `name`, its shape (GGUF order, innermost first) `want` exactly; absent: true and `out` empty
inline bool get(const GgufFile& g, const std::string& path, const std::string& name, std::vector<uint64_t> want,
                std::vector<float>& out, std::string& err) {
    out.clear();
    std::vector<uint64_t> shape;
    const strata::TensorInfo* t = f32_tensor(g, path, name, shape, err);
    if (t == nullptr) return err.empty();
    if (shape != want) {
        std::string s;
        for (uint64_t d : shape) s += (s.empty() ? "" : ",") + std::to_string(d);
        err = path + ": " + name + " has shape [" + s + "]";
        return false;
    }
    out.resize((size_t) t->elements());
    std::memcpy(out.data(), g.tensor_data(*t), out.size() * 4);
    for (float v : out)
        if (!std::isfinite(v)) { err = path + ": " + name + " holds a value that is not finite"; return false; }
    return true;
}
inline std::string meta_str(const GgufFile& g, const char* key) {
    const MetaValue* v = g.get(key);
    return v != nullptr && v->type == MetaType::STRING ? v->s : std::string();
}
}  // namespace detail

/// The adapter of `path` for a model of `n_layer` blocks, `dim` wide, `n_exp` routed experts of `n_ff` each, its
/// attention output `o_in` wide (wo_b's input) and its shared expert `sh_ff` wide.
inline bool load(const std::string& path, int n_layer, int dim, int n_exp, int n_ff, int o_in, int sh_ff, Adapter& a,
                 std::string& err) {
    try {
        GgufFile g(path);
        if (detail::meta_str(g, "adapter.type") != "unbound") {
            err = path + ": not an Unbound adapter (adapter.type is not \"unbound\")";
            return false;
        }
        a.credit = detail::meta_str(g, "unbound.credit");
        a.source = detail::meta_str(g, "unbound.source");
        const uint64_t D = (uint64_t) dim;
        // the replacement weights: layers.L.attn.wo_b.weight / layers.L.ffn.shared_experts.w2.weight in their own type
        std::vector<char> rep_attn((size_t) n_layer, 0), rep_sh((size_t) n_layer, 0);
        for (const strata::TensorInfo& t : g.tensors()) {
            if (t.name.rfind("layers.", 0) != 0) continue;
            const size_t dot = t.name.find('.', 7);
            const int L = dot == std::string::npos ? -1 : std::atoi(t.name.substr(7, dot - 7).c_str());
            const std::string rest = dot == std::string::npos ? "" : t.name.substr(dot + 1);
            if (L < 0 || L >= n_layer || (rest != "attn.wo_b.weight" && rest != "ffn.shared_experts.w2.weight")) {
                err = path + ": " + t.name + " is not a weight the adapter may replace";
                return false;
            }
            const uint64_t want_in = rest[0] == 'a' ? (uint64_t) o_in : (uint64_t) sh_ff;
            if (t.shape.size() != 2 || t.shape[0] != want_in || t.shape[1] != D) {
                err = path + ": " + t.name + " has another shape than the model's";
                return false;
            }
            // (its bytes: up to the next tensor's start or the file's end - the engine checks them against the pack's)
            uint64_t end = g.file_size() - g.data_start();
            for (const strata::TensorInfo& u : g.tensors())
                if (u.offset > t.offset && u.offset < end) end = u.offset;
            Replacement r;
            r.name = t.name;
            r.type = t.type_name();
            r.dims = t.shape;
            r.off = g.data_start() + t.offset;
            r.bytes = end - t.offset;   // (an upper bound: padding included - trimmed to the pack's size below)
            (rest[0] == 'a' ? rep_attn : rep_sh)[(size_t) L] = 1;
            a.replaced.push_back(std::move(r));
        }
        for (int L = 0; L < n_layer; ++L) {
            const std::string p = "unbound." + std::to_string(L) + ".";
            if (g.find(p + "B") == nullptr) continue;
            LayerEdit e;
            e.layer = L;
            e.baked_attn = rep_attn[(size_t) L] != 0;
            e.baked_shared = rep_sh[(size_t) L] != 0;
            std::vector<float> v;
            if (!detail::get(g, path, p + "B", {D, 3}, e.B, err) || e.B.empty()) {
                if (err.empty()) err = path + ": no " + p + "B";
                return false;
            }
            for (int r = 0; r < 3; ++r)   // (rows orthonormal: the projection's form assumes it)
                for (int q = 0; q <= r; ++q) {
                    double s = 0.0;
                    for (int c = 0; c < dim; ++c) s += (double) e.B[(size_t) r * dim + c] * e.B[(size_t) q * dim + c];
                    if (std::fabs(s - (r == q ? 1.0 : 0.0)) > 1e-3) {
                        err = path + ": " + p + "B's rows are not orthonormal";
                        return false;
                    }
                }
            const char* sn[3] = {"s_attn", "s_shared", "s_routed"};
            float* sv[3] = {e.s_attn, e.s_shared, e.s_routed};
            for (int k = 0; k < 3; ++k) {
                if (!detail::get(g, path, p + sn[k], {3}, v, err)) return false;
                if (!v.empty()) std::memcpy(sv[k], v.data(), 12);
            }
            v.clear();
            if (g.find(p + "experts") != nullptr) {
                std::vector<uint64_t> sh;
                if (detail::f32_tensor(g, path, p + "experts", sh, err) == nullptr || sh.size() != 1) {
                    if (err.empty()) err = path + ": " + p + "experts is not a vector";
                    return false;
                }
                if (!detail::get(g, path, p + "experts", sh, v, err)) return false;
            }
            for (float x : v) {
                const int id = (int) x;
                if ((float) id != x || id < 0 || id >= n_exp) {
                    err = path + ": " + p + "experts holds " + std::to_string(x) + ", not an expert";
                    return false;
                }
                e.experts.push_back(id);
            }
            const uint64_t ne = (uint64_t) e.experts.size();
            if (!detail::get(g, path, p + "d_attn", {(uint64_t) o_in}, e.d_attn, err) ||
                !detail::get(g, path, p + "d_shared", {(uint64_t) sh_ff}, e.d_shared, err) ||
                (ne > 0 && !detail::get(g, path, p + "d_routed", {(uint64_t) n_ff, ne}, e.d_routed, err)) ||
                !detail::get(g, path, p + "gate_bias", {(uint64_t) n_exp}, e.gate_bias, err))
                return false;
            // the deltas: U [dim][r], V [r][in] (GGUF order: {r, dim} and {in, r})
            auto lora = [&](const char* un, const char* vn, uint64_t in, std::vector<float>& U, std::vector<float>& V,
                            int& rank) {
                std::vector<uint64_t> su, svv;
                if (g.find(p + un) == nullptr && g.find(p + vn) == nullptr) return true;
                if (detail::f32_tensor(g, path, p + un, su, err) == nullptr || su.size() != 2 || su[1] != D) {
                    if (err.empty()) err = path + ": " + p + un + " is not [" + std::to_string(dim) + "][r]";
                    return false;
                }
                rank = (int) su[0];
                if (rank < 1 || rank > 256) { err = path + ": " + p + un + "'s rank " + std::to_string(rank); return false; }
                return detail::get(g, path, p + un, {(uint64_t) rank, D}, U, err) &&
                       detail::get(g, path, p + vn, {in, (uint64_t) rank}, V, err) && !V.empty();
            };
            if (!lora("wob_u", "wob_v", (uint64_t) o_in, e.wob_u, e.wob_v, e.wob_rank) ||
                !lora("sh_u", "sh_v", (uint64_t) sh_ff, e.sh_u, e.sh_v, e.sh_rank)) {
                if (err.empty()) err = path + ": " + p + " delta incomplete";
                return false;
            }
            a.layers.push_back(std::move(e));
        }
        if (a.layers.empty()) {
            err = path + ": no layer of the model's " + std::to_string(n_layer) + " is edited";
            return false;
        }
        return true;
    } catch (const std::exception& ex) {
        err = path + ": " + ex.what();
        return false;
    }
}

}  // namespace strata::ds4::unbound
