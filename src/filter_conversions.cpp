// src/filter_conversions.cpp — cell2sos, ctf2zp, scaleFilterSections, tf2sos, zp2sos, sos2tf, sos2zp.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <stem/signal.h>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

keel::Array<keel::c64> readZpkCoeffs(const Value &v, keel::StringRef fn, keel::Allocator *mr)
{
    if (v.isEmpty()) return keel::Array<keel::c64>(mr);
    if (v.type() != ValueType::COMPLEX && v.type() != ValueType::COMPLEX_SINGLE &&
        v.type() != ValueType::DOUBLE && v.type() != ValueType::SINGLE)
        throw Error(keel::format("{}: zeros/poles must be double, single, or complex vectors", fn),
                    0, 0, fn, "", keel::format("numkit:{}:inputType", fn));
    return coerce::toComplexArray(v, mr);
}

keel::Array<keel::c64> readTfCoeffs(const Value &v, keel::Allocator *mr)
{
    if ((v.type() != ValueType::DOUBLE && v.type() != ValueType::SINGLE &&
         v.type() != ValueType::COMPLEX && v.type() != ValueType::COMPLEX_SINGLE)
        || !v.dims().isVector())
        throw Error("tf2sos: b/a must be DOUBLE, SINGLE, or COMPLEX row/column vectors",
                    0, 0, "tf2sos", "", "numkit:tf2sos:type");
    return coerce::toComplexArray(v, mr);
}

void foldGainIntoFirstSection(Value &sos, keel::f64 g)
{
    const keel::usize L = sos.dims().rows();
    if (L == 0u) return;
    if (sos.type() == ValueType::SINGLE) {
        keel::f32 *p = sos.dataMut<keel::f32>();
        const keel::f32 gf = keel::as<keel::f32>(g);
        p[0] *= gf; p[L] *= gf; p[2u * L] *= gf;
    } else {
        keel::f64 *p = sos.dataMut<keel::f64>();
        p[0] *= g; p[L] *= g; p[2u * L] *= g;
    }
}

void requireSos(const Value &sos, keel::StringRef fn)
{
    if (sos.dims().cols() != 6u || sos.dims().rows() == 0u)
        throw Error(keel::format("{}: sos must be an Lx6 matrix", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badShape", fn));
}

Value complexColOrReal(keel::ArrayRef<keel::c64> v, keel::Allocator *mr)
{
    if (keel::vmath::max_abs_imag(v.data(), v.size()) > 1e-12)
        return fromBuffer(Dims{v.size(), 1u}, v, ValueType::COMPLEX, mr);
    Value out = Value::matrix(v.size(), 1u, ValueType::DOUBLE, mr);
    keel::vmath::real(v.data(), out.dataMut<keel::f64>(), v.size());
    return out;
}

stem::signal::SosOrder parseSosOrder(const Value &v, keel::StringRef fn)
{
    if (v.isUnset() || v.isEmpty()) return stem::signal::SosOrder::Up;
    if (!v.isText())
        throw Error(keel::format("{}: order must be 'up' or 'down'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidOrder", fn));
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s == "up") return stem::signal::SosOrder::Up;
    if (s == "down") return stem::signal::SosOrder::Down;
    throw Error(keel::format("{}: order must be 'up' or 'down'", fn),
                0, 0, fn, "", keel::format("numkit:{}:invalidOrder", fn));
}

stem::signal::SosScale parseSosScale(const Value &v, keel::StringRef fn)
{
    if (v.isUnset() || v.isEmpty()) return stem::signal::SosScale::None;
    if (!v.isText())
        throw Error(keel::format("{}: scale must be 'none', 'inf', or 'two'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidScale", fn));
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s == "none") return stem::signal::SosScale::None;
    if (s == "inf")  return stem::signal::SosScale::Inf;
    if (s == "two")  return stem::signal::SosScale::Two;
    throw Error(keel::format("{}: scale must be 'none', 'inf', or 'two'", fn),
                0, 0, fn, "", keel::format("numkit:{}:invalidScale", fn));
}

} // namespace

void cell2sos(const Value &c, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!c.isCell())
        throw Error("cell2sos: input must be a cell array", 0, 0, "cell2sos", "", "numkit:cell2sos:NotCell");
    const keel::usize L = c.numel();
    if (L == 0u) {
        if (!outs.empty()) outs[0] = Value::matrix(0u, 6u, ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(1.0, mr);
        return;
    }

    keel::f64 g = 1.0;
    keel::usize startIdx = 0u;
    const Value &first = cells::at(c, 0u);
    if (first.isCell() && first.numel() == 2u) {
        const Value &b0 = cells::at(first, 0u), &a0 = cells::at(first, 1u);
        if (b0.numel() == 1u && a0.numel() == 1u && a0.toScalar() != 0.0) {
            g = b0.toScalar() / a0.toScalar();
            startIdx = 1u;
        }
    }

    const keel::usize outRows = L - startIdx;
    Value S = Value::matrix(outRows, 6u, ValueType::DOUBLE, mr);
    if (outRows > 0u) {
        keel::f64 *sd = S.dataMut<keel::f64>();
        keel::fill(sd, sd + outRows * 6u, 0.0);
        keel::MutMatRef<keel::f64> sosRef({sd, outRows * 6u}, outRows, 6u);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        cells::forEach(c, [&](keel::usize idx, const Value &pair) {
            if (idx < startIdx) return;
            if (!pair.isCell() || pair.numel() != 2u)
                throw Error("cell2sos: each cell must be {B, A} pair", 0, 0, "cell2sos", "", "numkit:cell2sos:BadPair");
            const Value &bv = cells::at(pair, 0u), &av = cells::at(pair, 1u);
            if (bv.numel() > 3u || av.numel() > 3u)
                throw Error("cell2sos: each B/A must have at most 3 elements", 0, 0, "cell2sos", "", "numkit:cell2sos:OrderTooHigh");
            stem::signal::pack_sos_row(coerce::viewDouble(bv, scratch), coerce::viewDouble(av, scratch), idx - startIdx, sosRef);
        });
    }
    if (!outs.empty()) outs[0] = keel::move(S);
    if (outs.size() > 1u) outs[1] = Value::scalar(g, mr);
}

void ctf2zp(const Value &num, const Value &denArg, const Value &svArg,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value den = (denArg.isUnset() || denArg.isEmpty()) ? Value::scalar(1.0, mr) : denArg;
    const keel::usize kNum = (num.dims().rows() == 1u && num.dims().cols() > 1u) ? 1u : num.dims().rows();
    const keel::usize kDen = (den.dims().rows() == 1u && den.dims().cols() > 1u) ? 1u : den.dims().rows();
    const keel::usize K = keel::max(kNum, kDen);
    if (K == 0u)
        throw Error("ctf2zp: NUM/DEN must be non-empty", 0, 0, "ctf2zp", "", "numkit:ctf2zp:Empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> sv(scratch.allocator());
    if (svArg.isUnset() || svArg.isEmpty()) {
        sv.assign(K + 1u, 1.0);
    } else if (svArg.numel() == 1u) {
        sv.assign(K + 1u, 1.0);
        sv[0] = svArg.toScalar();
    } else if (svArg.numel() == K + 1u) {
        sv.resize(K + 1u);
        coerce::copyAsDouble(svArg, sv.as_mut_ref());
    } else {
        throw Error("ctf2zp: SV must be scalar or K+1 vector", 0, 0, "ctf2zp", "", "numkit:ctf2zp:invalidSVDims");
    }

    const keel::usize qNum = (num.dims().rows() == 1u && num.dims().cols() > 1u) ? num.numel() : num.dims().cols();
    const keel::usize qDen = (den.dims().rows() == 1u && den.dims().cols() > 1u) ? den.numel() : den.dims().cols();
    const auto numView = coerce::viewDouble(num, scratch);
    const auto denView = coerce::viewDouble(den, scratch);
    const auto res = stem::signal::ctf2zp(
        keel::MatRef<keel::f64>(numView, kNum, qNum),
        keel::MatRef<keel::f64>(denView, kDen, qDen),
        sv.as_ref(), scratch.allocator());

    const keel::usize nz = res.is_ok() ? res->z.size() : 0u;
    const keel::usize np = res.is_ok() ? res->p.size() : 0u;
    Value Z = (nz == 0u) ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
                         : complexColOrReal(res->z.as_ref(), mr);
    Value P = (np == 0u) ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
                         : complexColOrReal(res->p.as_ref(), mr);
    if (!outs.empty()) outs[0] = keel::move(Z);
    if (outs.size() > 1u) outs[1] = keel::move(P);
    if (outs.size() > 2u) outs[2] = Value::scalar(res.is_ok() ? res->k : 1.0, mr);
}

Value scaleFilterSections(const Value &num, const Value &sv, keel::Allocator *mr)
{
    const keel::usize K = num.dims().rows(), Q = num.dims().cols(), nsv = sv.numel();
    if (nsv != 1u && nsv != K + 1u) {
        throw Error("Invalid number of scale values. Specify either a scalar or a vector of length equal to the number of sections + 1.",
                    0, 0, "scaleFilterSections", "", "numkit:scaleFilterSections:invalidNumberOfScaleValues");
    }
    const bool resComplex = num.isComplex() || sv.isComplex();
    Value out = Value::matrix(K, Q, resComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (resComplex) {
        keel::discard(stem::signal::scale_filter_sections(
            keel::MatRef<keel::c64>(coerce::viewComplex(num, scratch), K, Q), coerce::viewComplex(sv, scratch),
            keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), K * Q}, K, Q)));
    } else {
        keel::discard(stem::signal::scale_filter_sections(
            keel::MatRef<keel::f64>(coerce::viewDouble(num, scratch), K, Q), coerce::viewDouble(sv, scratch),
            keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), K * Q}, K, Q)));
    }
    return out;
}

void tf2sos(const Value &b, const Value &a, const Value &order, const Value &scale,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const auto sosOrder = parseSosOrder(order, "tf2sos");
    const auto sosScale = parseSosScale(scale, "tf2sos");
    const bool anySingle = (b.type() == ValueType::SINGLE) || (a.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto bv = readTfCoeffs(b, scratch.allocator());
    auto av = readTfCoeffs(a, scratch.allocator());
    if (av.empty() || av[0] == keel::c64(0.0, 0.0))
        throw Error("tf2sos: a(1) must be nonzero", 0, 0, "tf2sos", "", "numkit:tf2sos:zeroLead");
    if (bv.empty())
        throw Error("tf2sos: b is empty", 0, 0, "tf2sos", "", "numkit:tf2sos:emptyB");

    const auto res = stem::signal::tf2sos(bv.as_ref(), av.as_ref(), sosOrder, sosScale,
                                          scratch.allocator());
    if (!res.is_ok())
        throw Error("zp2sos: complex root has no conjugate in input", 0, 0, "zp2sos", "", "numkit:zp2sos:noConj");

    Value sos = fromBuffer(Dims{res->num_sections, 6u}, res->sos.as_ref(), ValueType::DOUBLE, mr);
    sos = numkit::coerce::narrowDoubleToSingleIf(keel::move(sos), anySingle, mr);
    if (outs.size() > 1u) {
        outs[0] = keel::move(sos);
        outs[1] = numkit::coerce::narrowDoubleToSingleIf(Value::scalar(res->gain, mr), anySingle, mr);
        return;
    }
    foldGainIntoFirstSection(sos, res->gain);
    if (!outs.empty()) outs[0] = keel::move(sos);
}

void zp2sos(const Value &z, const Value &p, const Value &kArg, const Value &order,
            const Value &scale, const Value &zeroflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const auto sosOrder = parseSosOrder(order, "zp2sos");
    const auto sosScale = parseSosScale(scale, "zp2sos");
    const keel::f64 gain = (!kArg.isUnset() && !kArg.isEmpty() && !kArg.isText()) ? kArg.toScalar() : 1.0;
    const bool surplusAtOrigin = !(!zeroflag.isUnset() && zeroflag.isText());
    if (p.isEmpty())
        throw Error("zp2sos: at least one pole is required", 0, 0, "zp2sos", "", "numkit:zp2sos:noPoles");

    const bool anySingle = (z.type() == ValueType::SINGLE) || (p.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto zeros = readZpkCoeffs(z, "zp2sos", scratch.allocator());
    auto poles = readZpkCoeffs(p, "zp2sos", scratch.allocator());
    if (zeros.size() > poles.size())
        throw Error("zp2sos: more zeros than poles is not supported", 0, 0, "zp2sos", "", "numkit:zp2sos:moreZeros");

    const auto res = stem::signal::zp2sos(zeros.as_ref(), poles.as_ref(), gain, sosOrder, sosScale,
                                          surplusAtOrigin, scratch.allocator());
    if (!res.is_ok())
        throw Error("zp2sos: complex root has no conjugate in input", 0, 0, "zp2sos", "", "numkit:zp2sos:noConj");

    Value sos = fromBuffer(Dims{res->num_sections, 6u}, res->sos.as_ref(), ValueType::DOUBLE, mr);
    sos = numkit::coerce::narrowDoubleToSingleIf(keel::move(sos), anySingle, mr);
    if (outs.size() > 1u) {
        outs[0] = keel::move(sos);
        outs[1] = numkit::coerce::narrowDoubleToSingleIf(Value::scalar(res->gain, mr), anySingle, mr);
        return;
    }
    foldGainIntoFirstSection(sos, res->gain);
    if (!outs.empty()) outs[0] = keel::move(sos);
}

void sos2tf(const Value &sos, const Value &gArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    requireSos(sos, "sos2tf");
    const keel::f64 g = (!gArg.isUnset() && !gArg.isEmpty()) ? gArg.toScalar() : 1.0;
    const keel::usize L = sos.dims().rows();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::sos2tf(keel::MatRef<keel::f64>(coerce::viewDouble(sos, scratch), L, 6u), g, scratch.allocator());
    if (!outs.empty()) outs[0] = res.is_ok() ? fromBuffer(Dims{1u, res->b.size()}, res->b.as_ref(), ValueType::DOUBLE, mr) : Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
    if (outs.size() > 1u) outs[1] = res.is_ok() ? fromBuffer(Dims{1u, res->a.size()}, res->a.as_ref(), ValueType::DOUBLE, mr) : Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
}

void sos2zp(const Value &sos, const Value &gArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    requireSos(sos, "sos2zp");
    const keel::f64 g = (!gArg.isUnset() && !gArg.isEmpty()) ? gArg.toScalar() : 1.0;
    const keel::usize L = sos.dims().rows();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::sos2zp(keel::MatRef<keel::f64>(coerce::viewDouble(sos, scratch), L, 6u), g, scratch.allocator());
    if (!outs.empty()) outs[0] = res.is_ok() ? complexColOrReal(res->z.as_ref(), mr) : Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    if (outs.size() > 1u) outs[1] = res.is_ok() ? complexColOrReal(res->p.as_ref(), mr) : Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(res.is_ok() ? res->k : 1.0, mr);
}

stem::signal::SosOrder parseSosOrder(const Value &v, keel::StringRef fn)
{
    if (v.isUnset() || v.isEmpty()) return stem::signal::SosOrder::Up;
    if (!v.isText())
        throw Error(keel::format("{}: order must be 'up' or 'down'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidOrder", fn));
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s == "up") return stem::signal::SosOrder::Up;
    if (s == "down") return stem::signal::SosOrder::Down;
    throw Error(keel::format("{}: order must be 'up' or 'down'", fn),
                0, 0, fn, "", keel::format("numkit:{}:invalidOrder", fn));
}

stem::signal::SosScale parseSosScale(const Value &v, keel::StringRef fn)
{
    if (v.isUnset() || v.isEmpty()) return stem::signal::SosScale::None;
    if (!v.isText())
        throw Error(keel::format("{}: scale must be 'none', 'inf', or 'two'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidScale", fn));
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s == "none") return stem::signal::SosScale::None;
    if (s == "inf")  return stem::signal::SosScale::Inf;
    if (s == "two")  return stem::signal::SosScale::Two;
    throw Error(keel::format("{}: scale must be 'none', 'inf', or 'two'", fn),
                0, 0, fn, "", keel::format("numkit:{}:invalidScale", fn));
}

} // namespace numkit::signal
