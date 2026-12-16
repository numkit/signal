// src/windows.cpp — Window functions & Slepian tapers (stem::signal delegation).

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

keel::usize checkWindowLength(const Value &lVal, keel::StringRef fn)
{
    const keel::f64 raw = argcheck::expectedReal(lVal, 1, "L", fn);
    if (!keel::is_finite(raw) || raw < 0.0)
        throw Error(keel::format("{}: window length L must be a finite non-negative integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidLength", fn));
    return keel::as<keel::usize>(keel::round_i64(raw));
}

void parseWindowOpt(const Value &arg, keel::StringRef fn, bool allowSflag,
                    bool &periodic, bool &wantSingle)
{
    if (arg.isUnset() || arg.isEmpty()) return;
    if (!arg.isText())
        throw Error(keel::format("{}: option flag must be a string", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidOption", fn));
    keel::String low = arg.toString();
    low.to_ascii_lower_in_place();
    if (low == "single") {
        wantSingle = true;
    } else if (low == "double") {
        wantSingle = false;
    } else if (allowSflag && (low == "periodic" || low == "p")) {
        periodic = true;
    } else if (allowSflag && (low == "symmetric" || low == "s")) {
        periodic = false;
    } else {
        throw Error(keel::format("{}: unrecognized option '{}'", fn, arg.toString()),
                    0, 0, fn, "", keel::format("numkit:{}:invalidOption", fn));
    }
}

template <typename Fn>
Value buildSimpleWindow(const Value &lVal, const Value &opt1, const Value &opt2,
                        keel::StringRef fn, bool allowSflag, Fn &&fillSym,
                        keel::Allocator *mr)
{
    const keel::usize L = checkWindowLength(lVal, fn);
    bool periodic = false;
    bool wantSingle = false;
    parseWindowOpt(opt1, fn, allowSflag, periodic, wantSingle);
    parseWindowOpt(opt2, fn, allowSflag, periodic, wantSingle);

    if (L == 0u)
        return Value::matrix(0u, 1u, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value out = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
    if (!periodic) {
        fillSym(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), L));
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::f64> tmp(L + 1u, 0.0, scratch.allocator());
        fillSym(tmp.as_mut_ref());
        keel::copy_n(tmp.data(), L, out.dataMut<keel::f64>());
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
}

keel::f64 checkRealParam(const Value &v, keel::i32 argPos, keel::StringRef name,
                         keel::StringRef fn, keel::f64 dflt)
{
    if (v.isUnset() || v.isEmpty()) return dflt;
    return argcheck::expectedReal(v, argPos, name, fn);
}

} // namespace

Value hamming(const Value &l, const Value &sflag, keel::Allocator *mr)
{
    return buildSimpleWindow(l, sflag, Value(), "hamming", true,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::hamming(out); }, mr);
}

Value hann(const Value &l, const Value &sflag, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, sflag, opt, "hann", true,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::hann(out); }, mr);
}

Value hanning(const Value &l, const Value &sflag, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, sflag, opt, "hanning", true,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::hann(out); }, mr);
}

Value blackman(const Value &l, const Value &sflag, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, sflag, opt, "blackman", true,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::blackman(out); }, mr);
}

Value rectwin(const Value &l, keel::Allocator *mr)
{
    return buildSimpleWindow(l, Value(), Value(), "rectwin", false,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::rectwin(out); }, mr);
}

Value bartlett(const Value &l, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, opt, Value(), "bartlett", false,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::bartlett(out); }, mr);
}

Value triang(const Value &l, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, opt, Value(), "triang", false,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::triang(out); }, mr);
}

Value flattopwin(const Value &l, const Value &sflag, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, sflag, opt, "flattopwin", true,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::flattopwin(out); }, mr);
}

Value parzenwin(const Value &l, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, opt, Value(), "parzenwin", false,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::parzenwin(out); }, mr);
}

Value nuttallwin(const Value &l, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, opt, Value(), "nuttallwin", true,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::nuttallwin(out); }, mr);
}

Value blackmanharris(const Value &l, const Value &sflag, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, sflag, opt, "blackmanharris", true,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::blackmanharris(out); }, mr);
}

Value bohmanwin(const Value &l, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, opt, Value(), "bohmanwin", false,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::bohmanwin(out); }, mr);
}

Value barthannwin(const Value &l, const Value &opt, keel::Allocator *mr)
{
    return buildSimpleWindow(l, opt, Value(), "barthannwin", false,
                             [](keel::MutArrayRef<keel::f64> out) { stem::signal::barthannwin(out); }, mr);
}

Value kaiser(const Value &l, const Value &betaVal, keel::Allocator *mr)
{
    const keel::usize L = checkWindowLength(l, "kaiser");
    const keel::f64 beta = checkRealParam(betaVal, 2, "beta", "kaiser", 0.5);
    if (!keel::is_finite(beta) || beta < 0.0)
        throw Error("kaiser: beta must be finite and non-negative",
                    0, 0, "kaiser", "", "numkit:kaiser:invalidBeta");
    Value out = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
    if (L == 0u) return out;
    auto err = stem::signal::kaiser(beta, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), L));
    if (err.is_err())
        throw Error("kaiser: invalid parameters", 0, 0, "kaiser", "", "numkit:kaiser:invalidInput");
    return out;
}

Value tukeywin(const Value &l, const Value &rVal, keel::Allocator *mr)
{
    const keel::usize L = checkWindowLength(l, "tukeywin");
    const keel::f64 r = checkRealParam(rVal, 2, "r", "tukeywin", 0.5);
    Value out = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
    if (L == 0u) return out;
    auto err = stem::signal::tukeywin(r, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), L));
    if (err.is_err())
        throw Error("tukeywin: taper fraction r must be finite",
                    0, 0, "tukeywin", "", "numkit:tukeywin:invalidRatio");
    return out;
}

Value gausswin(const Value &l, const Value &alphaVal, keel::Allocator *mr)
{
    const keel::usize L = checkWindowLength(l, "gausswin");
    const keel::f64 alpha = checkRealParam(alphaVal, 2, "alpha", "gausswin", 2.5);
    if (!keel::is_finite(alpha) || alpha <= 0.0)
        throw Error("gausswin: alpha must be finite and positive",
                    0, 0, "gausswin", "", "numkit:gausswin:invalidAlpha");
    Value out = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
    if (L == 0u) return out;
    auto err = stem::signal::gausswin(alpha, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), L));
    if (err.is_err())
        throw Error("gausswin: invalid parameters", 0, 0, "gausswin", "", "numkit:gausswin:invalidInput");
    return out;
}

Value chebwin(const Value &l, const Value &rVal, const Value &opt, keel::Allocator *mr)
{
    const keel::usize L = checkWindowLength(l, "chebwin");
    bool wantSingle = false;
    bool dummyPeriodic = false;
    keel::f64 r = 100.0;
    if (!rVal.isUnset() && !rVal.isEmpty()) {
        if (rVal.isText()) {
            parseWindowOpt(rVal, "chebwin", false, dummyPeriodic, wantSingle);
        } else {
            r = argcheck::expectedReal(rVal, 2, "r", "chebwin");
        }
    }
    parseWindowOpt(opt, "chebwin", false, dummyPeriodic, wantSingle);
    if (!keel::is_finite(r) || r <= 0.0)
        throw Error("chebwin: sidelobe attenuation r must be finite and positive",
                    0, 0, "chebwin", "", "numkit:chebwin:invalidAtten");
    if (L == 0u)
        return Value::matrix(0u, 1u, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value out = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto err = stem::signal::chebwin(r, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), L),
                                     scratch.allocator());
    if (err.is_err())
        throw Error("chebwin: invalid parameters", 0, 0, "chebwin", "", "numkit:chebwin:invalidInput");
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
}

Value taylorwin(const Value &l, const Value &nbarVal, const Value &sllVal, keel::Allocator *mr)
{
    const keel::usize L = checkWindowLength(l, "taylorwin");
    const keel::i32 nbar = (!nbarVal.isUnset() && !nbarVal.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(nbarVal, 2, "nbar", "taylorwin"), 2, "nbar", "taylorwin")
        : 4;
    const keel::f64 sll = checkRealParam(sllVal, 3, "sll", "taylorwin", -30.0);
    if (nbar < 2)
        throw Error("taylorwin: nbar must be an integer >= 2",
                    0, 0, "taylorwin", "", "numkit:taylorwin:invalidNbar");
    if (!keel::is_finite(sll) || sll >= 0.0)
        throw Error("taylorwin: sidelobe level sll must be negative",
                    0, 0, "taylorwin", "", "numkit:taylorwin:invalidSll");
    Value out = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
    if (L == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto err = stem::signal::taylorwin(nbar, sll,
                                       keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), L),
                                       scratch.allocator());
    if (err.is_err())
        throw Error("taylorwin: invalid parameters", 0, 0, "taylorwin", "", "numkit:taylorwin:invalidInput");
    return out;
}

void dpss(const Value &nVal, const Value &nwVal, const Value &kVal, const Value &methodVal,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "dpss");
    const keel::usize N = checkWindowLength(nVal, "dpss");
    const keel::f64 nw = argcheck::expectedReal(nwVal, 2, "nw", "dpss");
    if (!keel::is_finite(nw) || nw <= 0.0 || 2.0 * nw >= keel::as<keel::f64>(N > 0u ? N : 1u))
        throw Error("dpss: time-halfbandwidth product NW must satisfy 0 < 2*NW < N",
                    0, 0, "dpss", "", "numkit:dpss:invalidNW");

    bool traceOnly = false;
    auto checkMethod = [&](const Value &mv) {
        if (mv.isUnset() || mv.isEmpty()) return;
        if (!mv.isText())
            throw Error("dpss: method must be a string", 0, 0, "dpss", "", "numkit:dpss:invalidMethod");
        keel::String low = mv.toString();
        low.to_ascii_lower_in_place();
        if (low == "trace" || low == "spline" || low == "linear") {
            traceOnly = (low == "trace");
        } else {
            throw Error(keel::format("dpss: unrecognized method '{}'", mv.toString()),
                        0, 0, "dpss", "", "numkit:dpss:invalidMethod");
        }
    };

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize kStart = 1u;
    keel::usize kEnd = keel::min(N, keel::max<keel::usize>(1u, keel::as<keel::usize>(keel::floor(2.0 * nw))));

    if (!kVal.isUnset() && !kVal.isEmpty()) {
        if (kVal.isText()) {
            checkMethod(kVal);
        } else {
            argcheck::requireRealFloat(kVal, "dpss", "k", 3, argcheck::Attr::None, detail::kInputRealVoice);
            const auto kv = coerce::viewDouble(kVal, scratch);
            if (kv.size() == 1u) {
                const keel::i64 ki = keel::round_i64(kv[0]);
                if (ki < 1 || keel::as<keel::usize>(ki) > N)
                    throw Error("dpss: k must be an integer in [1, N]",
                                0, 0, "dpss", "", "numkit:dpss:invalidK");
                kStart = 1u;
                kEnd = keel::as<keel::usize>(ki);
            } else {
                const keel::i64 k1 = keel::round_i64(kv[0]);
                const keel::i64 k2 = keel::round_i64(kv[kv.size() - 1u]);
                if (k1 < 1 || k2 < k1 || keel::as<keel::usize>(k2) > N)
                    throw Error("dpss: sequence index range k must satisfy 1 <= k(1) <= k(end) <= N",
                                0, 0, "dpss", "", "numkit:dpss:invalidK");
                kStart = keel::as<keel::usize>(k1);
                kEnd = keel::as<keel::usize>(k2);
            }
        }
    }
    checkMethod(methodVal);
    keel::unused(traceOnly);

    const keel::usize kOut = kEnd - kStart + 1u;
    if (N == 0u) {
        outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    if (kStart == 1u) {
        Value E = Value::matrix(N, kOut, ValueType::DOUBLE, mr);
        Value V = Value::matrix(kOut, 1u, ValueType::DOUBLE, mr);
        auto err = stem::signal::dpss(
            N, nw,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(E.dataMut<keel::f64>(), N * kOut), N, kOut),
            keel::MutArrayRef<keel::f64>(V.dataMut<keel::f64>(), kOut),
            scratch.allocator());
        if (err.is_err())
            throw Error("dpss: computation failed", 0, 0, "dpss", "", "numkit:dpss:failed");
        outs[0] = keel::move(E);
        if (outs.size() > 1u) outs[1] = keel::move(V);
        return;
    }

    keel::Array<keel::f64> fullE(N * kEnd, 0.0, scratch.allocator());
    keel::Array<keel::f64> fullV(kEnd, 0.0, scratch.allocator());
    auto err = stem::signal::dpss(
        N, nw,
        keel::MutMatRef<keel::f64>(fullE.as_mut_ref(), N, kEnd),
        fullV.as_mut_ref(),
        scratch.allocator());
    if (err.is_err())
        throw Error("dpss: computation failed", 0, 0, "dpss", "", "numkit:dpss:failed");

    Value E = Value::matrix(N, kOut, ValueType::DOUBLE, mr);
    Value V = Value::matrix(kOut, 1u, ValueType::DOUBLE, mr);
    const keel::usize colOff = kStart - 1u;
    keel::copy_n(fullE.data() + colOff * N, kOut * N, E.dataMut<keel::f64>());
    keel::copy_n(fullV.data() + colOff, kOut, V.dataMut<keel::f64>());
    outs[0] = keel::move(E);
    if (outs.size() > 1u) outs[1] = keel::move(V);
}

} // namespace numkit::signal
