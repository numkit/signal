// src/spectral_metrics.cpp — Bandpower, bandwidth, spectral shape & distortion metrics.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

keel::String toLowerText(const Value &v)
{
    keel::String s = v.toString().clone();
    s.to_ascii_lower_in_place();
    return s;
}

[[noreturn]] void fail(keel::StringRef fn, keel::StringRef msg, keel::StringRef id)
{
    throw Error(keel::format("{}: {}", fn, msg), 0, 0, fn, "", id);
}

[[noreturn]] void failFmt(keel::StringRef fn, const keel::String &msg, keel::StringRef id)
{
    throw Error(keel::format("{}: {}", fn, msg), 0, 0, fn, "", id);
}

keel::f64 requirePosScalar(const Value &v, keel::StringRef fn, keel::StringRef arg, keel::StringRef id)
{
    if (!v.isNumeric() || v.isComplex() || v.numel() != 1u)
        failFmt(fn, keel::format("{} must be a real positive scalar", arg), id);
    const keel::f64 x = v.toScalar();
    if (!keel::is_finite(x) || !(x > 0.0))
        failFmt(fn, keel::format("{} must be finite and positive", arg), id);
    return x;
}

keel::f64 requireNonNegScalar(const Value &v, keel::StringRef fn, keel::StringRef arg, keel::StringRef id)
{
    if (!v.isNumeric() || v.isComplex() || v.numel() != 1u)
        failFmt(fn, keel::format("{} must be a real non-negative scalar", arg), id);
    const keel::f64 x = v.toScalar();
    if (!keel::is_finite(x) || x < 0.0)
        failFmt(fn, keel::format("{} must be finite and non-negative", arg), id);
    return x;
}

keel::i32 requirePosIntScalar(const Value &v, keel::StringRef fn, keel::StringRef arg)
{
    const keel::f64 x = requirePosScalar(v, fn, arg, "numkit:signal:badHarmonicCount");
    if (keel::floor(x) != x || x > 1e6)
        failFmt(fn, keel::format("{} must be a positive integer", arg), "numkit:signal:badHarmonicCount");
    return keel::as<keel::i32>(x);
}

void throwOnStemError(const keel::Error &err, keel::StringRef fn, keel::StringRef id)
{
    if (!err.is_ok()) fail(fn, "invalid input arguments", id);
}

template <typename ResultT>
ResultT unwrapOrThrow(keel::Result<ResultT> &&r, keel::StringRef fn, keel::StringRef id)
{
    if (!r.is_ok()) fail(fn, "invalid input arguments", id);
    return keel::move(*r);
}

bool isMatrix2d(const Value &v) noexcept
{
    return v.dims().rows() > 1u && v.dims().cols() > 1u;
}

Value wrapColVector(keel::ArrayRef<keel::f64> v, keel::Allocator *mr)
{
    return v.empty() ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr) : fromCol(v, mr);
}

struct BandSpecArgs {
    bool isPsd = false;
    keel::f64 fs = 0.0;
    const Value *f = nullptr;
    const Value *freqrange = nullptr;
    const Value *extra = nullptr;
};

BandSpecArgs parseBandSpec(const Value &x, const Value &a2, const Value &a3, const Value &a4,
                           const Value &a5, keel::StringRef fn)
{
    argcheck::requireRealFloat(x, fn, "x", 1, argcheck::Attr::None, detail::kInputRealVoice);
    const Value *raw[4] = {&a2, &a3, &a4, &a5};
    keel::usize nArgs = (!a5.isUnset() ? 4u : (!a4.isUnset() ? 3u : (!a3.isUnset() ? 2u : (!a2.isUnset() ? 1u : 0u))));

    BandSpecArgs out{};
    bool explicitPsd = false;
    if (nArgs > 0u && raw[nArgs - 1u]->isText()) {
        if (toLowerText(*raw[nArgs - 1u]) != "psd") fail(fn, "unrecognized option", "numkit:signal:badOption");
        explicitPsd = true;
        --nArgs;
    }
    if (explicitPsd && nArgs == 0u) fail(fn, "frequency vector f required with 'psd'", "numkit:signal:badArgs");
    const Value *argF = (nArgs >= 1u) ? raw[0] : nullptr;
    if ((nArgs >= 2u && raw[1]->isText()) || (nArgs >= 3u && raw[2]->isText()))
        fail(fn, "unexpected text argument", "numkit:signal:badOption");
    if (nArgs >= 4u) fail(fn, "too many arguments", "numkit:signal:tooManyArgs");

    out.isPsd = explicitPsd || (argF != nullptr && !argF->isEmpty() && argF->numel() > 1u);
    if (out.isPsd) {
        argcheck::requireRealFloat(*argF, fn, "f", 2, argcheck::Attr::None, detail::kInputRealVoice);
        out.f = argF;
    } else if (argF != nullptr && !argF->isEmpty()) {
        out.fs = requirePosScalar(*argF, fn, "fs", "numkit:signal:badFs");
    }
    if (nArgs >= 2u && !raw[1]->isEmpty()) out.freqrange = raw[1];
    if (nArgs >= 3u && !raw[2]->isEmpty()) out.extra = raw[2];
    return out;
}

void parseOptionalFreqRange(const Value *fr, bool isPsd, keel::f64 fs, keel::StringRef fn,
                            keel::ArenaTemp &scratch, keel::Optional<keel::f64> &fLo,
                            keel::Optional<keel::f64> &fHi)
{
    if (fr == nullptr) return;
    if (!fr->isNumeric() || fr->isComplex() || fr->numel() != 2u)
        throw Error(keel::format("{}: freqrange must be a 2-element real vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:freqRange", fn));
    const auto v = coerce::viewDouble(*fr, scratch);
    if (!keel::is_finite(v[0]) || !keel::is_finite(v[1]) || !(v[0] < v[1]))
        throw Error(keel::format("{}: freqrange must satisfy fmin < fmax", fn),
                    0, 0, fn, "", keel::format("numkit:{}:freqRange", fn));
    if (!isPsd) {
        const keel::f64 fMax = 0.5 * ((fs > 0.0) ? fs : keel::kTau);
        if (v[0] < 0.0 || v[1] > fMax)
            throw Error(keel::format("{}: freqrange exceeds Nyquist limit", fn),
                        0, 0, fn, "", keel::format("numkit:{}:freqRange", fn));
    }
    fLo = v[0];
    fHi = v[1];
}

enum class DistMode : keel::u8 { Time = 0, Psd = 1, Power = 2 };

struct DistArgs {
    DistMode mode = DistMode::Time;
    bool aliased = false;
    keel::f64 fs = 0.0;
    keel::f64 rbw = 0.0;
    keel::i32 nHarm = 6;
    keel::f64 msd = 0.0;
    const Value *f = nullptr;
};

DistArgs parseDistortion(const Value &x, const Value &a2, const Value &a3, const Value &a4,
                         const Value &a5, const Value &a6, keel::StringRef fn, bool allowPsd,
                         bool allowPower, bool allowAliased, bool allowNHarm, bool allowMsd)
{
    argcheck::requireRealFloat(x, fn, "x", 1, argcheck::Attr::None, detail::kInputRealVoice);
    DistArgs out{};
    const Value *nums[5]{};
    keel::usize nNum = 0u;
    auto pushArg = [&](const Value &v) {
        if (v.isUnset()) return;
        if (v.isText()) {
            const keel::String low = toLowerText(v);
            if (low == "psd") {
                if (!allowPsd || out.mode == DistMode::Power) fail(fn, "invalid 'psd' option", "numkit:signal:badOption");
                out.mode = DistMode::Psd;
            } else if (low == "power") {
                if (!allowPower || out.mode == DistMode::Psd) fail(fn, "invalid 'power' option", "numkit:signal:badOption");
                out.mode = DistMode::Power;
            } else if (low == "aliased") {
                if (!allowAliased) fail(fn, "'aliased' is not supported", "numkit:signal:badOption");
                out.aliased = true;
            } else {
                failFmt(fn, keel::format("unrecognized option '{}'", v.toString()), "numkit:signal:badOption");
            }
            return;
        }
        nums[nNum++] = &v;
    };
    pushArg(a2);
    pushArg(a3);
    pushArg(a4);
    pushArg(a5);
    pushArg(a6);

    auto parseTailHarmOrMsd = [&](keel::usize idx) {
        if (idx >= nNum || nums[idx]->isEmpty()) return;
        if (allowNHarm) out.nHarm = requirePosIntScalar(*nums[idx], fn, "n");
        else if (allowMsd) out.msd = requireNonNegScalar(*nums[idx], fn, "minSpurDistance", "numkit:signal:badMsd");
        else fail(fn, "too many arguments", "numkit:signal:tooManyArgs");
    };
    if (out.mode == DistMode::Time) {
        if (nNum >= 1u && !nums[0]->isEmpty()) out.fs = requirePosScalar(*nums[0], fn, "fs", "numkit:signal:badFs");
        parseTailHarmOrMsd(1u);
        if (nNum > 2u) fail(fn, "too many arguments", "numkit:signal:tooManyArgs");
        return out;
    }
    if (nNum < 1u || nums[0]->isEmpty()) fail(fn, "frequency vector f required", "numkit:signal:badArgs");
    argcheck::requireRealFloat(*nums[0], fn, "f", 2, argcheck::Attr::None, detail::kInputRealVoice);
    out.f = nums[0];
    if (out.mode == DistMode::Psd || allowMsd) {
        parseTailHarmOrMsd(1u);
        if (nNum > 2u) fail(fn, "too many arguments", "numkit:signal:tooManyArgs");
    } else {
        if (nNum < 2u || nums[1]->isEmpty()) fail(fn, "resolution bandwidth rbw required with 'power'", "numkit:signal:badArgs");
        out.rbw = requirePosScalar(*nums[1], fn, "rbw", "numkit:signal:badRbw");
        parseTailHarmOrMsd(2u);
        if (nNum > 3u) fail(fn, "too many arguments", "numkit:signal:tooManyArgs");
    }
    return out;
}

Value bandpowerPsdImpl(const Value &pxx, const Value &f, const Value &freqrange, keel::Allocator *mr)
{
    argcheck::requireRealFloat(pxx, "bandpower", "pxx", 1, argcheck::Attr::None, detail::kInputRealVoice);
    argcheck::requireRealFloat(f, "bandpower", "f", 2, argcheck::Attr::None, detail::kInputRealVoice);
    const bool anySingle = (pxx.type() == ValueType::SINGLE) || (f.type() == ValueType::SINGLE);
    const bool mat = isMatrix2d(pxx);
    const keel::usize nRows = mat ? pxx.dims().rows() : pxx.numel();
    const keel::usize nCols = mat ? pxx.dims().cols() : 1u;
    if (f.numel() != nRows || nRows < 2u)
        throw Error("bandpower: frequency vector f must have the same length as pxx (>= 2)",
                    0, 0, "bandpower", "", "numkit:bandpower:freqVecLength");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Optional<keel::f64> fLo;
    keel::Optional<keel::f64> fHi;
    if (!freqrange.isUnset() && !freqrange.isEmpty()) {
        if (!freqrange.isNumeric() || freqrange.isComplex() || freqrange.numel() != 2u)
            throw Error(keel::format("bandpower: freqrange must be a 2-element vector [fmin, fmax] (got {} elements)",
                                     freqrange.numel()),
                        0, 0, "bandpower", "", "numkit:bandpower:freqRange");
        const auto frv = coerce::viewDouble(freqrange, scratch);
        fLo = frv[0];
        fHi = frv[1];
    }

    keel::Array<keel::f64> outVals(nCols, 0.0, scratch.allocator());
    throwOnStemError(stem::signal::bandpower_psd_cols(
        keel::MatRef<keel::f64>(coerce::viewDouble(pxx, scratch), nRows, nCols),
        coerce::viewDouble(f, scratch), fLo, fHi, outVals.as_mut_ref()),
        "bandpower", "numkit:bandpower:freqRange");
    Value out = mat ? fromRow(outVals.as_ref(), mr) : Value::scalar(outVals[0], mr);
    return numkit::coerce::narrowDoubleToSingleIf(out, anySingle, mr);
}

Value evalSpectralNvScalar(const Value &x, keel::ArrayRef<Value> opts,
                           keel::Result<keel::f64> (*fn)(keel::ArrayRef<keel::f64>, keel::f64, keel::Allocator *),
                           keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 fs = (opts.empty() || opts[0].isUnset() || opts[0].isEmpty()) ? 0.0 : opts[0].toScalar();
    return Value::scalar(fn(coerce::viewDouble(x, scratch), fs, scratch.allocator()).value_or(0.0), mr);
}

void writeBwOuts(keel::f64 bw, keel::f64 flo, keel::f64 fhi, keel::f64 pwr,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    outs[0] = Value::scalar(bw, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(flo, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(fhi, mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(pwr, mr);
}

template <typename PsdFn, typename TimeFn>
void evalMeanMedFreq(const Value &x, const Value &a2, const Value &a3, const Value &a4,
                     keel::StringRef fn, PsdFn &&psdFn, TimeFn &&timeFn,
                     keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, fn);
    const BandSpecArgs args = parseBandSpec(x, a2, a3, a4, Value(), fn);
    if (args.extra != nullptr) fail(fn, "too many arguments", "numkit:signal:tooManyArgs");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Optional<keel::f64> fLo, fHi;
    parseOptionalFreqRange(args.freqrange, args.isPsd, args.fs, fn, scratch, fLo, fHi);
    const auto res = args.isPsd
        ? unwrapOrThrow(psdFn(coerce::viewDouble(x, scratch), coerce::viewDouble(*args.f, scratch), fLo, fHi, scratch.allocator()),
                        fn, "numkit:signal:badArgs")
        : unwrapOrThrow(timeFn(coerce::viewDouble(x, scratch), args.fs, fLo, fHi, scratch.allocator()),
                        fn, "numkit:signal:badArgs");
    outs[0] = Value::scalar(res.freq, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.power, mr);
}

} // namespace

Value bandpower(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
                keel::Allocator *mr)
{
    const bool hasArg3 = !arg3.isUnset();
    const bool hasArg4 = !arg4.isUnset();
    if (hasArg4 || (hasArg3 && arg3.isText())) {
        const Value &last = hasArg4 ? arg4 : arg3;
        if (!last.isText() || toLowerText(last) != "psd")
            throw Error("bandpower: unrecognized option ('psd' is the only supported option)",
                        0, 0, "bandpower", "", "numkit:bandpower:badOption");
        return bandpowerPsdImpl(x, arg2, hasArg4 ? arg3 : Value(), mr);
    }

    const bool xSingle = (x.type() == ValueType::SINGLE);
    argcheck::requireFloat(x, "bandpower", "x", 1);
    const bool mat = isMatrix2d(x);
    if (arg2.isUnset() || arg2.isEmpty()) {
        if (x.isEmpty()) return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), xSingle, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::usize nRows = mat ? x.dims().rows() : x.numel();
        const keel::usize nCols = mat ? x.dims().cols() : 1u;
        keel::Array<keel::f64> outVals(nCols, 0.0, scratch.allocator());
        const keel::Error err = x.isComplex()
            ? stem::signal::bandpower_cols(keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), nRows, nCols), outVals.as_mut_ref())
            : stem::signal::bandpower_cols(keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nRows, nCols), outVals.as_mut_ref());
        throwOnStemError(err, "bandpower", "numkit:bandpower:badArgs");
        Value out = mat ? fromRow(outVals.as_ref(), mr) : Value::scalar(outVals[0], mr);
        return numkit::coerce::narrowDoubleToSingleIf(out, xSingle, mr);
    }

    if (arg3.isUnset() || arg3.isEmpty())
        throw Error("bandpower: fs requires freqrange — specify both together (bandpower(x, fs, freqrange))",
                    0, 0, "bandpower", "", "numkit:bandpower:freqRangeRequired");
    if (!arg3.isNumeric() || arg3.isComplex() || arg3.numel() != 2u)
        throw Error(keel::format("bandpower: freqrange must be a 2-element vector [fmin, fmax] (got {} elements)",
                                 arg3.numel()),
                    0, 0, "bandpower", "", "numkit:bandpower:freqRange");
    const keel::f64 fsv = requirePosScalar(arg2, "bandpower", "fs", "numkit:bandpower:fs");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto frv = coerce::viewDouble(arg3, scratch);
    const keel::f64 maxFreq = x.isComplex() ? fsv : (0.5 * fsv);
    if (!keel::is_finite(frv[0]) || !keel::is_finite(frv[1]) || !(frv[0] < frv[1]) ||
        frv[0] < 0.0 || frv[1] > maxFreq) {
        throw Error("bandpower: freqrange out of bounds", 0, 0, "bandpower", "", "numkit:bandpower:freqRange");
    }

    const keel::usize nRows = mat ? x.dims().rows() : x.numel();
    const keel::usize nCols = mat ? x.dims().cols() : 1u;
    keel::Array<keel::f64> outVals(nCols, 0.0, scratch.allocator());
    const keel::Error err = x.isComplex()
        ? stem::signal::bandpower_time_cols(keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), nRows, nCols),
                                            fsv, frv[0], frv[1], outVals.as_mut_ref(), scratch.allocator())
        : stem::signal::bandpower_time_cols(keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nRows, nCols),
                                            fsv, frv[0], frv[1], outVals.as_mut_ref(), scratch.allocator());
    throwOnStemError(err, "bandpower", "numkit:bandpower:badArgs");
    Value out = mat ? fromRow(outVals.as_ref(), mr) : Value::scalar(outVals[0], mr);
    return numkit::coerce::narrowDoubleToSingleIf(out, xSingle, mr);
}

void meanfreq(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto psdCall = [](keel::ArrayRef<keel::f64> p, keel::ArrayRef<keel::f64> f,
                      keel::Optional<keel::f64> lo, keel::Optional<keel::f64> hi, keel::Allocator *) {
        return stem::signal::meanfreq_psd(p, f, lo, hi);
    };
    evalMeanMedFreq(x, arg2, arg3, arg4, "meanfreq", psdCall, stem::signal::meanfreq_time_ext, outs, mr);
}

void medfreq(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalMeanMedFreq(x, arg2, arg3, arg4, "medfreq", stem::signal::medfreq_psd,
                    stem::signal::medfreq_time_ext, outs, mr);
}

Value enbw(const Value &win, const Value &fs, keel::Allocator *mr)
{
    const keel::f64 fsVal = (fs.isUnset() || fs.isEmpty()) ? 0.0 : requirePosScalar(fs, "enbw", "fs", "numkit:enbw:badFs");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::scalar(unwrapOrThrow(stem::signal::enbw(coerce::viewDouble(win, scratch), fsVal), "enbw", "numkit:enbw:badArgs"), mr);
}

void obw(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "obw");
    argcheck::checkNargout(outs.size(), 4u, "obw");
    const Value a2 = (opts.size() > 0u) ? opts[0] : Value(), a3 = (opts.size() > 1u) ? opts[1] : Value();
    const Value a4 = (opts.size() > 2u) ? opts[2] : Value(), a5 = (opts.size() > 3u) ? opts[3] : Value();
    const BandSpecArgs args = parseBandSpec(x, a2, a3, a4, a5, "obw");
    keel::f64 pct = 99.0;
    if (args.extra != nullptr) {
        pct = requirePosScalar(*args.extra, "obw", "p", "numkit:obw:badPercent");
        if (!(pct < 100.0)) fail("obw", "percentage p must lie strictly inside (0, 100)", "numkit:obw:badPercent");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Optional<keel::f64> fLo, fHi;
    parseOptionalFreqRange(args.freqrange, args.isPsd, args.fs, "obw", scratch, fLo, fHi);
    const auto res = args.isPsd
        ? unwrapOrThrow(stem::signal::obw_psd(coerce::viewDouble(x, scratch), coerce::viewDouble(*args.f, scratch), fLo, fHi,
                                              pct * 0.01, scratch.allocator()), "obw", "numkit:obw:badArgs")
        : unwrapOrThrow(stem::signal::obw_time_ext(coerce::viewDouble(x, scratch), args.fs, fLo, fHi,
                                                   pct * 0.01, scratch.allocator()), "obw", "numkit:obw:badArgs");
    writeBwOuts(res.bw, res.flo, res.fhi, res.power, outs, mr);
}

void powerbw(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
             const Value &arg5, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4u, "powerbw");
    const BandSpecArgs args = parseBandSpec(x, arg2, arg3, arg4, arg5, "powerbw");
    const keel::f64 rDb = (args.extra != nullptr) ? requirePosScalar(*args.extra, "powerbw", "r", "numkit:powerbw:badDb") : 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Optional<keel::f64> fLo, fHi;
    parseOptionalFreqRange(args.freqrange, args.isPsd, args.fs, "powerbw", scratch, fLo, fHi);
    const auto res = args.isPsd
        ? unwrapOrThrow(stem::signal::powerbw_psd(coerce::viewDouble(x, scratch), coerce::viewDouble(*args.f, scratch), fLo, fHi,
                                                  rDb, scratch.allocator()), "powerbw", "numkit:powerbw:badArgs")
        : unwrapOrThrow(stem::signal::powerbw_time_ext(coerce::viewDouble(x, scratch), args.fs, fLo, fHi,
                                                       rDb, scratch.allocator()), "powerbw", "numkit:powerbw:badArgs");
    writeBwOuts(res.bw, res.flo, res.fhi, res.power, outs, mr);
}

Value spectralcrest(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return evalSpectralNvScalar(x, opts, stem::signal::spectral_crest, mr); }
Value spectralflatness(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return evalSpectralNvScalar(x, opts, stem::signal::spectral_flatness, mr); }
Value spectralentropy(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return evalSpectralNvScalar(x, opts, stem::signal::spectral_entropy, mr); }
Value spectralkurtosis(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return evalSpectralNvScalar(x, opts, stem::signal::spectral_kurtosis, mr); }
Value spectralskewness(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return evalSpectralNvScalar(x, opts, stem::signal::spectral_skewness, mr); }

void snr(const Value &x, const Value &fs, const Value &n, const Value &opt4,
         const Value &opt5, const Value &opt6, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "snr");
    const DistArgs da = parseDistortion(x, fs, n, opt4, opt5, opt6, "snr", true, true, true, true, false);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const stem::signal::SnrResult res = (da.mode == DistMode::Psd)
        ? unwrapOrThrow(stem::signal::snr_psd(xv, coerce::viewDouble(*da.f, scratch), keel::kNullOpt, da.nHarm,
                                              da.aliased, scratch.allocator()), "snr", "numkit:snr:badArgs")
        : (da.mode == DistMode::Power)
        ? unwrapOrThrow(stem::signal::snr_power(xv, coerce::viewDouble(*da.f, scratch), da.rbw, da.nHarm,
                                                da.aliased, scratch.allocator()), "snr", "numkit:snr:badArgs")
        : unwrapOrThrow(stem::signal::snr_time_ext(xv, da.fs, da.nHarm, da.aliased, scratch.allocator()),
                        "snr", "numkit:snr:badArgs");
    outs[0] = Value::scalar(res.snr_db, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.noise_pow_db, mr);
}

void sinad(const Value &x, const Value &fs, const Value &arg3, const Value &arg4,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "sinad");
    const DistArgs da = parseDistortion(x, fs, arg3, arg4, Value(), Value(), "sinad", true, true, false, false, false);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const stem::signal::SinadResult res = (da.mode == DistMode::Psd)
        ? unwrapOrThrow(stem::signal::sinad_psd(xv, coerce::viewDouble(*da.f, scratch), keel::kNullOpt,
                                                scratch.allocator()), "sinad", "numkit:sinad:badArgs")
        : (da.mode == DistMode::Power)
        ? unwrapOrThrow(stem::signal::sinad_power(xv, coerce::viewDouble(*da.f, scratch), da.rbw,
                                                  scratch.allocator()), "sinad", "numkit:sinad:badArgs")
        : unwrapOrThrow(stem::signal::sinad_time_ext(xv, da.fs, scratch.allocator()), "sinad", "numkit:sinad:badArgs");
    outs[0] = Value::scalar(res.sinad_db, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.dist_pow_db, mr);
}

void thd(const Value &x, const Value &fs, const Value &n, const Value &opt4,
         const Value &opt5, const Value &opt6, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "thd");
    const DistArgs da = parseDistortion(x, fs, n, opt4, opt5, opt6, "thd", true, true, true, true, false);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const stem::signal::ThdResult res = (da.mode == DistMode::Psd)
        ? unwrapOrThrow(stem::signal::thd_psd(xv, coerce::viewDouble(*da.f, scratch), keel::kNullOpt, da.nHarm,
                                              da.aliased, scratch.allocator()), "thd", "numkit:thd:badArgs")
        : (da.mode == DistMode::Power)
        ? unwrapOrThrow(stem::signal::thd_power(xv, coerce::viewDouble(*da.f, scratch), da.rbw, da.nHarm,
                                                da.aliased, scratch.allocator()), "thd", "numkit:thd:badArgs")
        : unwrapOrThrow(stem::signal::thd_time_ext(xv, da.fs, da.nHarm, da.aliased, scratch.allocator()),
                        "thd", "numkit:thd:badArgs");
    outs[0] = Value::scalar(res.thd_db, mr);
    if (outs.size() > 1u) outs[1] = wrapColVector(res.harm_pow_db.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = wrapColVector(res.harm_freq.as_ref(), mr);
}

void sfdr(const Value &x, const Value &fs, const Value &msd, const Value &rbh,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "sfdr");
    const DistArgs da = parseDistortion(x, fs, msd, rbh, Value(), Value(), "sfdr", false, true, false, false, true);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const stem::signal::SfdrFullResult res = (da.mode == DistMode::Power)
        ? unwrapOrThrow(stem::signal::sfdr_power(xv, coerce::viewDouble(*da.f, scratch), da.msd, scratch.allocator()),
                        "sfdr", "numkit:sfdr:badArgs")
        : unwrapOrThrow(stem::signal::sfdr_full_time_msd(xv, da.fs, da.msd, scratch.allocator()),
                        "sfdr", "numkit:sfdr:badArgs");
    outs[0] = Value::scalar(res.sfdr_db, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.spur_power_db, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(res.spur_freq, mr);
}

} // namespace numkit::signal
