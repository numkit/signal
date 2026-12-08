// src/filter_conversions_ss.cpp — tf2zpk, tf2ss, ss2tf, ss2zp, zp2ss, sos2ss, ss2sos.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/builtin/polyfun.hpp>
#include <stem/signal.h>

namespace numkit::signal {

void tf2zpk(const Value &b, const Value &aArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value a = detail::defaultDen(aArg, mr);
    auto [z, p, k] = numkit::builtin::tf2zp(b, a, mr);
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
    const auto bv = b.viewDouble(scratch);
    const auto av = a.viewDouble(scratch);
    if (keel::abs(av[0]) < 1e-15)
        throw Error("tf2ss: a(1) must be non-zero", 0, 0, "tf2ss", "", "numkit:tf2ss:badArg");

    auto ssOpt = stem::signal::tf2ss(bv, av, scratch.allocator());
    const stem::signal::StateSpaceResult ss =
        ssOpt.is_ok() ? keel::move(*ssOpt) : stem::signal::StateSpaceResult(scratch.allocator());
    const keel::usize N = ss.order;
    if (!outs.empty()) outs[0] = Value::fromBuffer(Dims{N, N}, ss.a.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 1u) outs[1] = Value::fromBuffer(Dims{N, 1u}, ss.b.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 2u) outs[2] = Value::fromBuffer(Dims{1u, N}, ss.c.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(ss.d, mr);
}

void ss2tf(const Value &a, const Value &b, const Value &c, const Value &dArg,
           const Value &iu, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)iu;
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
        if (!outs.empty()) outs[0] = Value::fromRow(keel::ArrayRef<keel::f64>(b1, 1u), mr);
        if (outs.size() > 1u) outs[1] = Value::fromRow(keel::ArrayRef<keel::f64>(a1, 1u), mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::ss2tf(
        keel::MatRef<keel::f64>(a.viewDouble(scratch), N, N),
        b.viewDouble(scratch), c.viewDouble(scratch), d, scratch.allocator());
    if (!outs.empty()) outs[0] = res.is_ok() ? Value::fromRow(res->b.as_ref(), mr) : Value::fromRow<keel::f64>({}, mr);
    if (outs.size() > 1u) outs[1] = res.is_ok() ? Value::fromRow(res->a.as_ref(), mr) : Value::fromRow<keel::f64>({}, mr);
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
    auto [b, a] = numkit::builtin::zp2tf(z, p, kArg.toScalar(), mr);
    tf2ss(b, a, outs, mr);
}

void sos2ss(const Value &sos, const Value &g, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto [b, a] = sos2tf<2>(sos, g, mr);
    tf2ss(b, a, outs, mr);
}

Value ss2sos(const Value &a, const Value &b, const Value &c, const Value &dArg,
             const Value &iu, const Value &order, const Value &scale, keel::Allocator *mr)
{
    const Value d = dArg.isEmpty() ? Value::scalar(0.0, mr) : dArg;
    if (!d.isNumeric() || d.isComplex())
        throw Error("ss2sos: D must be a real numeric scalar or matrix",
                    0, 0, "ss2sos", "", "numkit:ss2sos:invalidD");
    auto [num, den] = ss2tf<2>(a, b, c, d, iu, mr);
    return tf2sos(num, den, order, scale, mr);
}

} // namespace numkit::signal
