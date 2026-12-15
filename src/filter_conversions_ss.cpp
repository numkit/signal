// src/filter_conversions_ss.cpp — tf2zpk, tf2ss, ss2tf, ss2zp, zp2ss, sos2ss, ss2sos.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

Value rightPadPolyRow(const Value &v, keel::usize targetLen, keel::Allocator *mr)
{
    if (v.numel() >= targetLen) return v;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> buf(targetLen, 0.0, scratch.allocator());
    if (v.numel() > 0u) {
        coerce::copyAsDouble(v, keel::MutArrayRef<keel::f64>(buf.data(), v.numel()));
    }
    return fromRow(buf.as_ref(), mr);
}

} // namespace

void tf2zpk(const Value &b, const Value &aArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value a = detail::defaultDen(aArg, mr);
    const keel::usize maxLen = keel::max(b.numel(), a.numel());
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value bPad = rightPadPolyRow(b, maxLen, scratch.allocator());
    const Value aPad = rightPadPolyRow(a, maxLen, scratch.allocator());
    auto [z, p, k] = detail::polyTf2Zp(bPad, aPad, mr);
    if (!outs.empty()) outs[0] = keel::move(z);
    if (outs.size() > 1u) outs[1] = keel::move(p);
    if (outs.size() > 2u) outs[2] = Value::scalar((k.numel() == 0u) ? 0.0 : k.toScalar(), mr);
}

void tf2ss(const Value &b, const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (a.numel() == 0u)
        throw Error("tf2ss: denominator a must be non-empty", 0, 0, "tf2ss", "", "numkit:tf2ss:badArg");
    if (a.numel() < 2u)
        throw Error("tf2ss: order must be >= 1 (denominator length >= 2)", 0, 0, "tf2ss", "", "numkit:tf2ss:badArg");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bv = coerce::viewDouble(b, scratch);
    const auto av = coerce::viewDouble(a, scratch);
    if (keel::abs(av[0]) < 1e-15)
        throw Error("tf2ss: a(1) must be non-zero", 0, 0, "tf2ss", "", "numkit:tf2ss:badArg");

    if (b.dims().ndim() == 2u && b.dims().rows() > 1u && b.dims().cols() > 1u) {
        const keel::usize M = b.dims().rows();
        const keel::usize nb = b.dims().cols();
        const auto simo = stem::signal::tf2ss_simo(keel::MatRef<keel::f64>(bv, M, nb), av, scratch.allocator());
        if (!simo.is_ok())
            throw Error("tf2ss: transfer function is improper or invalid", 0, 0, "tf2ss", "", "numkit:tf2ss:badArg");
        const keel::usize N = simo->order;
        if (!outs.empty()) outs[0] = fromBuffer(Dims{N, N}, simo->a.as_ref(), ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = fromBuffer(Dims{N, 1u}, simo->b.as_ref(), ValueType::DOUBLE, mr);
        if (outs.size() > 2u) outs[2] = fromBuffer(Dims{M, N}, simo->c.as_ref(), ValueType::DOUBLE, mr);
        if (outs.size() > 3u) outs[3] = fromBuffer(Dims{M, 1u}, simo->d.as_ref(), ValueType::DOUBLE, mr);
        return;
    }

    auto ssOpt = stem::signal::tf2ss(bv, av, scratch.allocator());
    if (!ssOpt.is_ok())
        throw Error("tf2ss: transfer function is improper or invalid", 0, 0, "tf2ss", "", "numkit:tf2ss:badArg");
    const stem::signal::StateSpaceResult &ss = *ssOpt;
    const keel::usize N = ss.order;
    if (!outs.empty()) outs[0] = fromBuffer(Dims{N, N}, ss.a.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 1u) outs[1] = fromBuffer(Dims{N, 1u}, ss.b.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 2u) outs[2] = fromBuffer(Dims{1u, N}, ss.c.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(ss.d, mr);
}

void ss2tf(const Value &a, const Value &b, const Value &c, const Value &dArg,
           const Value &iu, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(iu);
    if (a.dims().rows() != a.dims().cols())
        throw Error("ss2tf: A must be square", 0, 0, "ss2tf", "", "numkit:ss2tf:badShape");
    const keel::usize N = a.dims().rows();
    if (b.dims().rows() != N || b.dims().cols() != 1u)
        throw Error("ss2tf: B must be Nx1", 0, 0, "ss2tf", "", "numkit:ss2tf:badShape");
    if (c.dims().rows() != 1u || c.dims().cols() != N)
        throw Error("ss2tf: C must be 1xN", 0, 0, "ss2tf", "", "numkit:ss2tf:badShape");

    const keel::f64 d = dArg.toScalar();
    if (N == 0u) {
        const keel::f64 b1[1] = {d};
        const keel::f64 a1[1] = {1.0};
        if (!outs.empty()) outs[0] = fromRow(keel::ArrayRef<keel::f64>(b1, 1u), mr);
        if (outs.size() > 1u) outs[1] = fromRow(keel::ArrayRef<keel::f64>(a1, 1u), mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::ss2tf(
        keel::MatRef<keel::f64>(coerce::viewDouble(a, scratch), N, N),
        coerce::viewDouble(b, scratch), coerce::viewDouble(c, scratch), d, scratch.allocator());
    if (!outs.empty()) outs[0] = res.is_ok() ? fromRow(res->b.as_ref(), mr) : fromRow<keel::f64>({}, mr);
    if (outs.size() > 1u) outs[1] = res.is_ok() ? fromRow(res->a.as_ref(), mr) : fromRow<keel::f64>({}, mr);
}

void ss2zp(const Value &a, const Value &b, const Value &c, const Value &d,
           const Value &iu, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto [num, den] = ss2tf<2>(a, b, c, d, iu, mr);
    tf2zpk(num, den, outs, mr);
}

void zp2ss(const Value &z, const Value &p, const Value &kArg,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto zv = detail::readVecAsComplex(z, "zp2ss", scratch.allocator());
    const auto pv = detail::readVecAsComplex(p, "zp2ss", scratch.allocator());
    const keel::f64 k = kArg.toScalar();
    const auto res = stem::signal::zp2ss_cascade(zv.as_ref(), pv.as_ref(), k, scratch.allocator());
    if (!res.is_ok())
        throw Error("zp2ss: invalid zero-pole-gain specification", 0, 0, "zp2ss", "", "numkit:zp2ss:badArg");
    const keel::usize N = res->order;
    if (!outs.empty()) outs[0] = fromBuffer(Dims{N, N}, res->a.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 1u) outs[1] = fromBuffer(Dims{N, 1u}, res->b.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 2u) outs[2] = fromBuffer(Dims{1u, N}, res->c.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(res->d, mr);
}

void sos2ss(const Value &sos, const Value &g, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto [b, a] = sos2tf<2>(sos, g, mr);
    tf2ss(b, a, outs, mr);
}

void ss2sos(const Value &a, const Value &b, const Value &c, const Value &dArg,
            const Value &iu, const Value &order, const Value &scale,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "ss2sos");
    const Value d = dArg.isEmpty() ? Value::scalar(0.0, mr) : dArg;
    if (!d.isNumeric() || d.isComplex())
        throw Error("ss2sos: D must be a real numeric scalar or matrix",
                    0, 0, "ss2sos", "", "numkit:ss2sos:invalidD");
    const bool iuIsOpt = !iu.isUnset() && iu.isText();
    const Value &effIu = iuIsOpt ? Value() : iu;
    const Value &effOrder = iuIsOpt ? iu : order;
    const Value &effScale = iuIsOpt ? order : scale;
    auto [num, den] = ss2tf<2>(a, b, c, d, effIu, mr);
    tf2sos(num, den, effOrder, effScale, outs, mr);
}

} // namespace numkit::signal
