// src/filter_predicates.cpp — isfir, isstable, isminphase, ismaxphase, islinphase, isallpass, filtord, firtype, filternorm.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/sys/plugin.hpp>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

constexpr keel::f64 kTol = 1e-12;

} // namespace

Value isfir(const Value &b, const Value &aArg, keel::Allocator *mr)
{
    keel::unused(b);
    if (aArg.isUnset() || aArg.isEmpty()) return Value::logicalScalar(true, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::logicalScalar(stem::signal::is_trivial_den(aArg.viewDouble(scratch), kTol), mr);
}

Value isstable(const Value &b, const Value &aArg, const Value &tolArg,
               PluginContext *ctx, keel::Allocator *mr)
{
    keel::unused(tolArg);
    if (b.isStruct() || b.isObject()) {
        if (ctx) {
            return ctx->callFunctionHandle(Value::funcHandle("control.isstable", mr),
                                           keel::ArrayRef<Value>(&b, 1u));
        }
    }
    if (aArg.isUnset() || aArg.isEmpty()) return Value::logicalScalar(true, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = aArg.viewDouble(scratch);
    const auto res = stem::signal::is_stable_den(av, scratch.allocator());
    return Value::logicalScalar(res.is_ok() ? *res : true, mr);
}

Value isminphase(const Value &b, const Value &aArg, const Value &tol, const Value &opt,
                 keel::Allocator *mr)
{
    keel::unused(tol);
    keel::unused(opt);
    const Value a = detail::defaultDen(aArg, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::is_minphase_tf(b.viewDouble(scratch), a.viewDouble(scratch),
                                                 scratch.allocator());
    return Value::logicalScalar(res.is_ok() ? *res : true, mr);
}

Value ismaxphase(const Value &b, const Value &aArg, const Value &tol, const Value &opt,
                 keel::Allocator *mr)
{
    keel::unused(tol);
    keel::unused(opt);
    if (b.numel() < 2u) return Value::logicalScalar(false, mr);
    const Value a = detail::defaultDen(aArg, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::is_maxphase_tf(b.viewDouble(scratch), a.viewDouble(scratch),
                                                 scratch.allocator());
    return Value::logicalScalar(res.is_ok() ? *res : false, mr);
}

Value islinphase(const Value &b, const Value &aArg, const Value &tol, const Value &opt,
                 keel::Allocator *mr)
{
    keel::unused(tol);
    keel::unused(opt);
    const Value a = detail::defaultDen(aArg, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!stem::signal::is_trivial_den(a.viewDouble(scratch), kTol))
        return Value::logicalScalar(false, mr);
    return Value::logicalScalar(stem::signal::is_linphase_coeffs(b.viewDouble(scratch), kTol), mr);
}

Value isallpass(const Value &b, const Value &aArg, const Value &tol, keel::Allocator *mr)
{
    keel::unused(tol);
    const Value a = detail::defaultDen(aArg, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::logicalScalar(
        stem::signal::is_allpass_coeffs(b.viewDouble(scratch), a.viewDouble(scratch), 1e-9), mr);
}

Value filtord(const Value &b, const Value &aArg, const Value &dim, keel::Allocator *mr)
{
    keel::unused(dim);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> bv(scratch.allocator());
    keel::discard(stem::signal::trim_trailing_zeros(b.viewDouble(scratch), kTol, bv, scratch.allocator()));
    keel::usize n = bv.size();
    if (!aArg.isUnset() && !aArg.isEmpty()) {
        keel::Array<keel::f64> av(scratch.allocator());
        keel::discard(stem::signal::trim_trailing_zeros(aArg.viewDouble(scratch), kTol, av, scratch.allocator()));
        n = keel::max(n, av.size());
    }
    const keel::i32 ord = (n == 0u) ? 0 : (keel::as<keel::i32>(n) - 1);
    return Value::scalar(keel::as<keel::f64>(ord), mr);
}

Value firtype(const Value &b, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> v(scratch.allocator());
    keel::discard(stem::signal::trim_trailing_zeros(b.viewDouble(scratch), kTol, v, scratch.allocator()));
    if (v.size() < 2u)
        throw Error("firtype: filter must have at least 2 coefficients",
                    0, 0, "firtype", "", "numkit:firtype:short");
    const auto res = stem::signal::firtype(v.as_ref());
    if (res.is_err())
        throw Error("firtype: filter is not (anti)symmetric — not a linear-phase FIR",
                    0, 0, "firtype", "", "numkit:firtype:notlinphase");
    return Value::scalar(keel::as<keel::f64>(*res), mr);
}

Value filternorm(const Value &b, const Value &a, const Value &pArg, const Value &tol,
                 keel::Allocator *mr)
{
    keel::unused(tol);
    const keel::f64 pnorm = (!pArg.isUnset() && !pArg.isEmpty()) ? pArg.toScalar() : 2.0;
    constexpr keel::usize kNpts = 8192u;
    auto [H, W] = freqz<2>(b, a, Value::scalar(keel::as<keel::f64>(kNpts), mr), Value(), Value(), mr);
    keel::unused(W);
    const auto res = stem::signal::filternorm_eval({H.complexData(), H.numel()}, pnorm);
    if (res.is_err())
        throw Error("filternorm: only pnorm = 2 or inf supported",
                    0, 0, "filternorm", "", "numkit:filternorm:p");
    return Value::scalar(*res, mr);
}

} // namespace numkit::signal
