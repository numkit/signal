// src/filter_design_fir.cpp — FIR filter design: fir1, firls, fir2, firpm.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

keel::i32 parseFirOrder(const Value &v, keel::i32 argNum, keel::StringRef name, keel::StringRef fn)
{
    const keel::f64 n = argcheck::expectedReal(v, argNum, name, fn);
    if (n != keel::floor(n)) {
        const auto numStr = argcheck::detail::num(n);
        throw Error(keel::format("{}: filter order {} must be a positive integer (got {}).", fn, name, numStr),
                    0, 0, fn, "", keel::format("numkit:{}:orderNotInteger", fn));
    }
    return keel::as<keel::i32>(n);
}

void classifyFir1Opt(const Value &v, keel::String &type, Value &window, bool &scale)
{
    if (v.isUnset() || v.isEmpty()) return;
    if (v.isText()) {
        keel::String s = v.toString();
        keel::String sl = s.clone();
        sl.to_ascii_lower_in_place();
        if (sl == "noscale") scale = false;
        else if (sl == "scale") scale = true;
        else type = keel::move(s);
    } else if (v.isNumeric()) {
        window = v;
    }
}

stem::signal::FirFtype parseFirFtype(const Value &v, keel::StringRef fn)
{
    if (v.isUnset() || v.isEmpty()) return stem::signal::FirFtype::Standard;
    keel::String fl = v.toString();
    fl.to_ascii_lower_in_place();
    if (fl == "hilbert" || fl == "h") return stem::signal::FirFtype::Hilbert;
    if (fl == "differentiator" || fl == "d") return stem::signal::FirFtype::Differentiator;
    throw Error(keel::format("{}: ftype must be 'hilbert' or 'differentiator'", fn),
                0, 0, fn, "", keel::format("numkit:{}:badFtype", fn));
}

void classifyFir2Opt(const Value &a, keel::i32 &npt, keel::i32 &lap, Value &window, keel::i32 &scalarsSeen)
{
    if (a.isUnset() || a.isEmpty()) return;
    if (a.numel() == 1u) {
        if (scalarsSeen == 0)
            npt = argcheck::expectedPositiveInteger(argcheck::expectedReal(a, 0, "npt", "fir2"), 0, "npt", "fir2");
        else if (scalarsSeen == 1)
            lap = argcheck::expectedPositiveInteger(argcheck::expectedReal(a, 0, "lap", "fir2"), 0, "lap", "fir2");
        else
            throw Error("fir2: too many scalar arguments", 0, 0, "fir2", "", "numkit:fir2:nargin");
        ++scalarsSeen;
    } else {
        window = a;
    }
}

} // namespace

Value fir1(const Value &nArg, const Value &wnArg, const Value &ftypeArg, const Value &winArg,
           const Value &scaleArg, const Value &opt6, keel::Allocator *mr)
{
    const keel::i32 n = parseFirOrder(nArg, 1, "n", "fir1");
    argcheck::expectedPositive(keel::as<keel::f64>(n), 1, "n", "fir1");

    if (!wnArg.isNumeric() || wnArg.isComplex() || wnArg.isEmpty() || !wnArg.dims().isVector())
        throw Error("fir1: cutoff frequency Wn must be a real non-empty vector.",
                    0, 0, "fir1", "", "numkit:fir1:invalidWn");

    keel::String type;
    Value window = Value::Empty;
    bool scale = true;
    classifyFir1Opt(ftypeArg, type, window, scale);
    classifyFir1Opt(winArg, type, window, scale);
    classifyFir1Opt(scaleArg, type, window, scale);
    classifyFir1Opt(opt6, type, window, scale);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto w = coerce::viewDouble(wnArg, scratch);
    const keel::usize nw = w.size();
    keel::String tLower = type.clone();
    tLower.to_ascii_lower_in_place();
    if (tLower.empty()) tLower.assign((nw == 1u) ? "low" : (nw == 2u ? "bandpass" : "dc-0"));

    if (nw == 1u) {
        argcheck::expectedPositive(w[0], 2, "Wn", "fir1");
        if (w[0] >= 1.0) {
            const auto numStr = argcheck::detail::num(w[0]);
            throw Error(keel::format("fir1: cutoff frequency Wn must be inside the open interval (0, 1) (got {}).", numStr),
                        0, 0, "fir1", "", "numkit:fir1:wnOutOfRange");
        }
    } else {
        const keel::Error we = stem::signal::check_wn_strict_increasing(w);
        if (we.is_err()) {
            const bool rangeErr = !stem::signal::all_in_closed_range(w, 1e-15, 1.0 - 1e-15);
            throw Error(rangeErr ? "fir1: cutoff frequencies Wn must be inside (0, 1)."
                                 : "fir1: cutoff frequencies Wn must be strictly increasing.",
                        0, 0, "fir1", "",
                        rangeErr ? "numkit:fir1:wnOutOfRange" : "numkit:fir1:wnNotIncreasing");
        }
    }

    bool firstBandPass = false;
    if (nw == 1u) {
        if (tLower == "low") firstBandPass = true;
        else if (tLower == "high") firstBandPass = false;
        else throw Error(keel::format("fir1: type must be one of: 'low', 'high' (got '{}').", tLower),
                         0, 0, "fir1", "", "numkit:fir1:invalidType");
    } else {
        if (tLower == "bandpass" || tLower == "dc-0") firstBandPass = false;
        else if (tLower == "stop" || tLower == "dc-1") firstBandPass = true;
        else throw Error(keel::format("fir1: invalid filter type '{}'.", type),
                         0, 0, "fir1", "", "numkit:fir1:invalidType");
    }

    if (nw == 1u && window.isEmpty() && scale && (tLower == "low" || tLower == "high")) {
        const keel::usize filtLen = keel::as<keel::usize>(n + 1);
        Value bv = Value::matrix(1u, filtLen, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::fir1_single(n, w[0], tLower == "high", {bv.dataMut<keel::f64>(), filtLen}));
        return bv;
    }

    const bool passAtNyquist = ((nw % 2u == 1u) ? !firstBandPass : firstBandPass);
    const keel::i32 effN = (passAtNyquist && (n % 2 == 1) && window.isEmpty()) ? (n + 1) : n;
    const keel::usize filtLen = keel::as<keel::usize>(effN + 1);
    keel::ArrayRef<keel::f64> winVec{};
    if (!window.isEmpty()) {
        if (window.numel() != filtLen)
            throw Error("fir1: window length must equal N + 1.", 0, 0, "fir1", "", "numkit:fir1:badWindowLength");
        winVec = coerce::viewDouble(window, scratch);
    }

    Value bv = Value::matrix(1u, filtLen, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::fir1_multiband(n, w, firstBandPass, winVec, scale,
                                       {bv.dataMut<keel::f64>(), filtLen}, scratch.allocator()));
    return bv;
}

Value firls(const Value &nArg, const Value &fArg, const Value &aArg,
            const Value &wArg, const Value &ftypeArg, keel::Allocator *mr)
{
    const keel::i32 n = parseFirOrder(nArg, 1, "N", "firls");
    if (n < 1)
        throw Error("firls: filter order must be a positive integer", 0, 0, "firls", "", "numkit:firls:badOrder");

    Value wVal = Value::Empty;
    Value ftVal = Value::Empty;
    if (!wArg.isUnset() && !wArg.isEmpty()) {
        if (wArg.isText()) ftVal = wArg;
        else wVal = wArg;
    }
    if (!ftypeArg.isUnset() && !ftypeArg.isEmpty()) {
        if (ftypeArg.isText()) ftVal = ftypeArg;
        else wVal = ftypeArg;
    }

    const auto kftype = parseFirFtype(ftVal, "firls");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fv = coerce::viewDouble(fArg, scratch);
    const auto av = coerce::viewDouble(aArg, scratch);
    const auto wv = wVal.isEmpty() ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(wVal, scratch);

    if (fv.empty() || fv.size() != av.size() || (fv.size() % 2u) != 0u)
        throw Error("firls: F and A must have the same even non-empty length", 0, 0, "firls", "", "numkit:firls:badLen");
    if (!stem::signal::all_in_closed_range(fv, 0.0, 1.0))
        throw Error("firls: F values must be in [0, 1]", 0, 0, "firls", "", "numkit:firls:badF");
    if (!stem::signal::is_nondecreasing(fv))
        throw Error("firls: F must be non-decreasing", 0, 0, "firls", "", "numkit:firls:badF");
    if (!wv.empty()) {
        if (wv.size() != fv.size() / 2u)
            throw Error("firls: W must have one weight per frequency band", 0, 0, "firls", "", "numkit:firls:badWLen");
        if (!stem::signal::all_positive_finite(wv))
            throw Error("firls: weights W must be positive and finite", 0, 0, "firls", "", "numkit:firls:badW");
    }

    const keel::usize len = keel::as<keel::usize>(n + 1);
    Value bv = Value::matrix(1u, len, ValueType::DOUBLE, mr);
    const auto st = stem::signal::firls(n, fv, av, wv, kftype,
                                        {bv.dataMut<keel::f64>(), len}, scratch.allocator());
    if (!st.is_ok())
        throw Error("firls: Q matrix is not positive-definite", 0, 0, "firls", "", "numkit:firls:singular");
    return bv;
}

Value fir2(const Value &nArg, const Value &fArg, const Value &mArg,
           const Value &nptArg, const Value &lapArg, const Value &winArg, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nArg, 1, "N", "fir2"), 1, "N", "fir2");
    if (n <= 0)
        throw Error("n must be a positive integer.", 0, 0, "fir2", "", "numkit:fir2:BadN");

    keel::i32 npt = 512, lap = 25, scalarsSeen = 0;
    Value window = Value::Empty;
    classifyFir2Opt(nptArg, npt, lap, window, scalarsSeen);
    classifyFir2Opt(lapArg, npt, lap, window, scalarsSeen);
    classifyFir2Opt(winArg, npt, lap, window, scalarsSeen);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fv = coerce::viewDouble(fArg, scratch);
    const auto mv = coerce::viewDouble(mArg, scratch);
    if (fv.size() != mv.size())
        throw Error("The frequency and magnitude vectors must be the same length.",
                    0, 0, "fir2", "", "numkit:fir2:MismatchedDimensions");
    if (fv.size() < 2u)
        throw Error("The frequency vector must have at least 2 elements.", 0, 0, "fir2", "", "numkit:fir2:BadFLen");
    if (fv[0] != 0.0 || fv[fv.size() - 1u] != 1.0)
        throw Error("The first frequency must be 0 and the last 1.", 0, 0, "fir2", "", "numkit:fir2:InvalidRange");
    if (!stem::signal::is_nondecreasing(fv))
        throw Error("Frequencies must be non-decreasing.", 0, 0, "fir2", "", "numkit:fir2:InvalidFreqVec");

    const keel::i32 effN = ((n % 2) == 1 && mv[fv.size() - 1u] != 0.0) ? (n + 1) : n;
    const keel::i32 nn = effN + 1;
    if (npt > 0 && 2 * npt < nn)
        throw Error("The number of grid points must be greater than or equal to ceil(nn/2).",
                    0, 0, "fir2", "", "numkit:fir2:InvalidNpt");

    keel::ArrayRef<keel::f64> winVec{};
    if (!window.isEmpty()) {
        if (keel::as<keel::i32>(window.numel()) != nn)
            throw Error("The window length must equal the filter length.", 0, 0, "fir2", "", "numkit:fir2:BadWindow");
        winVec = coerce::viewDouble(window, scratch);
    }

    const keel::usize filtLen = keel::as<keel::usize>(nn);
    Value b = Value::matrix(1u, filtLen, ValueType::DOUBLE, mr);
    const auto st = stem::signal::fir2(n, fv, mv, npt, lap, winVec,
                                       {b.dataMut<keel::f64>(), filtLen}, scratch.allocator());
    if (!st.is_ok())
        throw Error("Internal grid index out of range.", 0, 0, "fir2", "", "numkit:fir2:SignalErr");
    return b;
}

void firpm(const Value &nArg, const Value &fArg, const Value &aArg, const Value &wArg,
           const Value &ftypeArg, const Value &opt6, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(opt6);
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nArg, 1, "N", "firpm"), 1, "N", "firpm");
    if (n < 3)
        throw Error("Filter order must be 3 or more", 0, 0, "firpm", "", "numkit:firpm:badOrder");

    Value wVal = Value::Empty;
    Value ftVal = Value::Empty;
    auto checkArg = [&](const Value &v) {
        if (v.isUnset() || v.isEmpty()) return;
        if (v.isCell())
            throw Error("firpm: cell-form lgrid argument deferred", 0, 0, "firpm", "", "numkit:firpm:unsupportedLgrid");
        if (v.isText()) ftVal = v;
        else wVal = v;
    };
    checkArg(wArg);
    checkArg(ftypeArg);

    const auto kftype = parseFirFtype(ftVal, "firpm");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fv = coerce::viewDouble(fArg, scratch);
    const auto av = coerce::viewDouble(aArg, scratch);
    const auto wv = wVal.isEmpty() ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(wVal, scratch);

    const keel::Error ve = stem::signal::validate_fir_bands(fv, av, wv, true);
    if (ve.is_err())
        throw Error("firpm: invalid frequency/amplitude/weight band specification",
                    0, 0, "firpm", "", "numkit:firpm:badBands");

    const keel::usize len = keel::as<keel::usize>(n + 1);
    Value bOut = Value::matrix(1u, len, ValueType::DOUBLE, mr);
    const auto res = stem::signal::firpm(n, fv, av, wv, kftype,
                                         {bOut.dataMut<keel::f64>(), len}, scratch.allocator());
    if (!res.is_ok())
        throw Error("firpm: dense grid too small for filter order", 0, 0, "firpm", "", "numkit:firpm:internal");
    if (!outs.empty()) outs[0] = keel::move(bOut);
    if (outs.size() > 1u) outs[1] = Value::scalar(*res, mr);
}

} // namespace numkit::signal
