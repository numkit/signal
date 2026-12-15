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
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

constexpr keel::f64 kTol = 1e-12;

} // namespace

Value isfir(const Value &b, const Value &aArg, keel::Allocator *mr)
{
    keel::unused(b);
    if (aArg.isUnset() || aArg.isEmpty()) return Value::logicalScalar(true, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::logicalScalar(stem::signal::is_trivial_den(coerce::viewDouble(aArg, scratch), kTol), mr);
}

Value isstable(const Value &b, const Value &aArg, const Value &tolArg,
               PluginContext *ctx, keel::Allocator *mr)
{
    if (b.isStruct() || b.isObject()) {
        if (ctx) {
            return ctx->callFunctionHandle(fn_handle::create("control.isstable", mr),
                                           keel::ArrayRef<Value>(&b, 1u));
        }
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!tolArg.isUnset() && !tolArg.isEmpty() && tolArg.isText()) {
        keel::String s = tolArg.toString();
        s.to_ascii_lower_in_place();
        if (s != "ctf")
            throw Error("isstable: unrecognized flag", 0, 0, "isstable", "", "numkit:isstable:badFlag");
        if (aArg.isUnset() || aArg.isEmpty())
            throw Error("isstable: ctf form requires numerator and denominator matrices",
                        0, 0, "isstable", "", "numkit:isstable:badArg");
        const auto res = stem::signal::is_stable_ctf(
            keel::MatRef<keel::f64>(coerce::viewDouble(aArg, scratch), aArg.dims().rows(), aArg.dims().cols()),
            scratch.allocator());
        return Value::logicalScalar(res.is_ok() ? *res : false, mr);
    }
    if (aArg.isUnset() || aArg.isEmpty()) {
        if (b.dims().ndim() == 2u && b.dims().cols() == 6u && b.dims().rows() > 1u) {
            const auto res = stem::signal::is_stable_sos(
                keel::MatRef<keel::f64>(coerce::viewDouble(b, scratch), b.dims().rows(), 6u),
                scratch.allocator());
            return Value::logicalScalar(res.is_ok() ? *res : false, mr);
        }
        return Value::logicalScalar(true, mr);
    }
    const auto av = coerce::viewDouble(aArg, scratch);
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
    const auto res = stem::signal::is_minphase_tf(coerce::viewDouble(b, scratch), coerce::viewDouble(a, scratch),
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
    const auto res = stem::signal::is_maxphase_tf(coerce::viewDouble(b, scratch), coerce::viewDouble(a, scratch),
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
    if (!stem::signal::is_trivial_den(coerce::viewDouble(a, scratch), kTol))
        return Value::logicalScalar(false, mr);
    return Value::logicalScalar(stem::signal::is_linphase_coeffs(coerce::viewDouble(b, scratch), kTol), mr);
}

Value isallpass(const Value &b, const Value &aArg, const Value &tolArg, keel::Allocator *mr)
{
    const keel::f64 tol = (!tolArg.isUnset() && !tolArg.isEmpty())
        ? argcheck::expectedReal(tolArg, 3, "tol", "isallpass")
        : 1e-9;
    const Value a = detail::defaultDen(aArg, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (b.isComplex() || a.isComplex()) {
        return Value::logicalScalar(
            stem::signal::is_allpass_coeffs(coerce::viewComplex(b, scratch), coerce::viewComplex(a, scratch), tol), mr);
    }
    return Value::logicalScalar(
        stem::signal::is_allpass_coeffs(coerce::viewDouble(b, scratch), coerce::viewDouble(a, scratch), tol), mr);
}

Value filtord(const Value &b, const Value &aArg, const Value &dim, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!dim.isUnset() && !dim.isEmpty() && dim.isText()) {
        keel::String s = dim.toString();
        s.to_ascii_lower_in_place();
        if (s != "ctf")
            throw Error("filtord: unrecognized flag", 0, 0, "filtord", "", "numkit:filtord:badFlag");
        if (aArg.isUnset() || aArg.isEmpty())
            throw Error("filtord: ctf form requires numerator and denominator matrices",
                        0, 0, "filtord", "", "numkit:filtord:badArg");
        const keel::usize ord = stem::signal::filtord_ctf(
            keel::MatRef<keel::f64>(coerce::viewDouble(b, scratch), b.dims().rows(), b.dims().cols()),
            keel::MatRef<keel::f64>(coerce::viewDouble(aArg, scratch), aArg.dims().rows(), aArg.dims().cols()),
            kTol);
        return Value::scalar(keel::as<keel::f64>(ord), mr);
    }
    if ((aArg.isUnset() || aArg.isEmpty()) && b.dims().ndim() == 2u
        && b.dims().cols() == 6u && b.dims().rows() > 1u) {
        const keel::usize ord = stem::signal::filtord_sos(
            keel::MatRef<keel::f64>(coerce::viewDouble(b, scratch), b.dims().rows(), 6u), kTol);
        return Value::scalar(keel::as<keel::f64>(ord), mr);
    }
    keel::Array<keel::f64> bv(scratch.allocator());
    keel::discard(stem::signal::trim_trailing_zeros(coerce::viewDouble(b, scratch), kTol, bv, scratch.allocator()));
    keel::usize n = bv.size();
    if (!aArg.isUnset() && !aArg.isEmpty()) {
        keel::Array<keel::f64> av(scratch.allocator());
        keel::discard(stem::signal::trim_trailing_zeros(coerce::viewDouble(aArg, scratch), kTol, av, scratch.allocator()));
        n = keel::max(n, av.size());
    }
    const keel::i32 ord = (n == 0u) ? 0 : (keel::as<keel::i32>(n) - 1);
    return Value::scalar(keel::as<keel::f64>(ord), mr);
}

Value firtype(const Value &b, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> v(scratch.allocator());
    keel::discard(stem::signal::trim_trailing_zeros(coerce::viewDouble(b, scratch), kTol, v, scratch.allocator()));
    if (v.size() < 2u)
        throw Error("firtype: filter must have at least 2 coefficients",
                    0, 0, "firtype", "", "numkit:firtype:short");
    const auto res = stem::signal::firtype(v.as_ref());
    if (res.is_err())
        throw Error("firtype: filter is not (anti)symmetric — not a linear-phase FIR",
                    0, 0, "firtype", "", "numkit:firtype:notlinphase");
    return Value::scalar(keel::as<keel::f64>(*res), mr);
}

Value filternorm(const Value &b, const Value &a, const Value &pArg, const Value &tolArg,
                 keel::Allocator *mr)
{
    if (!tolArg.isUnset() && !tolArg.isEmpty()) {
        const keel::f64 tol = argcheck::expectedReal(tolArg, 4, "tol", "filternorm");
        if (!keel::is_finite(tol) || tol <= 0.0)
            throw Error("filternorm: tol must be a positive scalar",
                        0, 0, "filternorm", "", "numkit:filternorm:badTol");
    }
    const keel::f64 pnorm = (!pArg.isUnset() && !pArg.isEmpty()) ? pArg.toScalar() : 2.0;
    constexpr keel::usize kNpts = 8192u;
    auto [H, W] = freqz<2>(b, a, Value::scalar(keel::as<keel::f64>(kNpts), mr),
                           Value::fromString("whole", mr), Value(), mr);
    keel::unused(W);
    const auto res = stem::signal::filternorm_eval({H.data<keel::c64>(), H.numel()}, pnorm);
    if (res.is_err())
        throw Error("filternorm: only pnorm = 2 or inf supported",
                    0, 0, "filternorm", "", "numkit:filternorm:p");
    return Value::scalar(*res, mr);
}

} // namespace numkit::signal
