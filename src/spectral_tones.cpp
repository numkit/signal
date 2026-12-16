// src/spectral_tones.cpp — pspectrum, instfreq, and instbw.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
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
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

stem::signal::PspectrumOptions validateAndBuildPspecOpts(
    const Value &x, const Value &fsOrT, stem::signal::PspectrumMode mode,
    keel::f64 leakage, keel::f64 overlapPct, keel::f64 timeRes,
    keel::f64 fmin, keel::f64 fmax, bool hasTwoSided, bool twoSided,
    keel::StringRef caller, keel::ArenaTemp &scratch)
{
    argcheck::requireFloat(x, caller, "x", 1);
    if (x.isEmpty() || x.numel() < 2u)
        throw Error(keel::format("{}: input signal X must have at least 2 samples", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidSignal", caller));
    if (x.dims().ndim() > 2u)
        throw Error(keel::format("{}: input signal X must be a vector or 2-D matrix", caller),
                    0, 0, caller, "", keel::format("numkit:{}:expected2D", caller));
    if (!keel::is_finite(leakage) || leakage < 0.0 || leakage > 1.0)
        throw Error(keel::format("{}: 'Leakage' must be in [0, 1]", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidLeakage", caller));
    if (overlapPct >= 100.0 || (overlapPct < 0.0 && overlapPct != -1.0))
        throw Error(keel::format("{}: 'OverlapPercent' must be in [0, 100)", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidOverlap", caller));
    if (timeRes <= 0.0 && timeRes != -1.0)
        throw Error(keel::format("{}: 'TimeResolution' must be positive", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidTimeResolution", caller));

    stem::signal::PspectrumOptions kopts;
    kopts.mode = mode;
    kopts.leakage = leakage;
    kopts.overlap_percent = overlapPct;
    kopts.time_resolution = timeRes;
    kopts.fmin = fmin;
    kopts.fmax = fmax;
    kopts.two_sided = hasTwoSided ? keel::Optional<bool>(twoSided) : keel::kNullOpt;
    kopts.is_norm_freq = fsOrT.isUnset() || fsOrT.isEmpty();
    kopts.fs = keel::kTau;
    kopts.t0 = 0.0;

    const keel::usize N = x.dims().isVector() ? x.numel() : x.dims().rows();
    if (!kopts.is_norm_freq) {
        argcheck::requireRealFloat(fsOrT, caller, "fs", 2, argcheck::Attr::None, detail::kInputRealVoice);
        if (fsOrT.numel() == 1u) {
            kopts.fs = fsOrT.toScalar();
            if (!keel::is_finite(kopts.fs) || kopts.fs <= 0.0)
                throw Error(keel::format("{}: sample rate Fs must be finite and positive", caller),
                            0, 0, caller, "", keel::format("numkit:{}:invalidFs", caller));
        } else {
            if (!fsOrT.dims().isVector() || fsOrT.numel() != N)
                throw Error(keel::format("{}: time vector T must match signal length", caller),
                            0, 0, caller, "", keel::format("numkit:{}:invalidTimeVector", caller));
            const auto tv = coerce::viewDouble(fsOrT, scratch);
            if (!stem::signal::is_strictly_increasing_finite(tv))
                throw Error(keel::format("{}: time vector T must be finite and strictly increasing", caller),
                            0, 0, caller, "", keel::format("numkit:{}:invalidTimeVector", caller));
            const keel::f64 dt = (tv[N - 1u] - tv[0]) / keel::as<keel::f64>(N - 1u);
            kopts.fs = 1.0 / dt;
            kopts.t0 = tv[0] - 0.5 * dt;
        }
    }

    if (!keel::is_nan(fmin) && !keel::is_nan(fmax)) {
        if (fmin >= fmax || fmin < -0.5 * kopts.fs - 1e-12 || fmax > 0.5 * kopts.fs + 1e-12)
            throw Error(keel::format("{}: 'FrequencyLimits' must satisfy [fmin, fmax] within Nyquist interval", caller),
                        0, 0, caller, "", keel::format("numkit:{}:invalidFrequencyLimits", caller));
    }
    return kopts;
}

template <typename FnReal, typename FnCplx>
void runInstBatch(const Value &x, const stem::signal::PspectrumOptions &kopts,
                  keel::MutArrayRef<Value> outs, FnReal &&fnReal, FnCplx &&fnCplx,
                  keel::Allocator *mr, keel::ArenaTemp &scratch)
{
    const bool isVec = x.dims().isVector();
    const keel::usize N = isVec ? x.numel() : x.dims().rows();
    const keel::usize nCh = isVec ? 1u : x.dims().cols();
    keel::Array<keel::f64> flat(scratch.allocator());
    keel::Array<keel::f64> tArr(scratch.allocator());
    keel::usize nT = 0u;
    if (x.isComplex()) {
        keel::discard(fnCplx(keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), N, nCh),
                     kopts, flat, tArr, &nT, scratch.allocator()));
    } else {
        const auto xv = coerce::viewDouble(x, scratch);
        keel::discard(fnReal(keel::MatRef<keel::f64>(xv, N, nCh), kopts, flat, tArr, &nT, scratch.allocator()));
    }
    Value mat = Value::matrix(nT, nCh, ValueType::DOUBLE, mr);
    if (!flat.empty()) keel::copy_n(flat.data(), flat.size(), mat.dataMut<keel::f64>());
    outs[0] = keel::move(mat);
    if (outs.size() > 1u) {
        Value tv = Value::matrix(tArr.size(), 1u, ValueType::DOUBLE, mr);
        if (!tArr.empty()) keel::copy_n(tArr.data(), tArr.size(), tv.dataMut<keel::f64>());
        outs[1] = keel::move(tv);
    }
}

void parseFreqLimitsVal(const Value &val, keel::StringRef caller, keel::f64 &fmin, keel::f64 &fmax)
{
    if (!val.isNumeric() || val.isComplex() || val.numel() != 2u)
        throw Error(keel::format("{}: 'FrequencyLimits' must be a 2-element real numeric vector", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidFrequencyLimits", caller));
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const auto fv = coerce::viewDouble(val, scratch);
    if (!keel::is_finite(fv[0]) || !keel::is_finite(fv[1]))
        throw Error(keel::format("{}: 'FrequencyLimits' elements must be finite", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidFrequencyLimits", caller));
    fmin = fv[0];
    fmax = fv[1];
}

template <typename TfdFn>
void runTfdInst(const Value &p, const Value &fArg, const Value &tArg, keel::f64 fmin, keel::f64 fmax,
                keel::StringRef fn, TfdFn &&kernel, keel::MutArrayRef<Value> outs,
                keel::ArenaTemp &scratch, keel::Allocator *mr)
{
    argcheck::requireRealFloat(p, fn, "p", 1);
    argcheck::requireRealFloat(fArg, fn, "f", 2);
    argcheck::requireRealFloat(tArg, fn, "t", 3);
    if (p.dims().ndim() != 2u || fArg.numel() != p.dims().rows() || tArg.numel() != p.dims().cols())
        throw Error(keel::format("{}: P dimensions must match F and T", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badTfdDims", fn));
    const auto pv = coerce::viewDouble(p, scratch);
    const auto fv = coerce::viewDouble(fArg, scratch);
    const keel::usize nf = p.dims().rows(), nt = p.dims().cols();
    Value out = Value::matrix(nt, 1u, ValueType::DOUBLE, mr);
    if (!keel::is_nan(fmin) && !keel::is_nan(fmax)) {
        if (fmin >= fmax)
            throw Error(keel::format("{}: 'FrequencyLimits' must be strictly increasing", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidFrequencyLimits", fn));
        keel::Array<keel::f64> pSub(scratch.allocator()), fSub(scratch.allocator());
        stem::signal::filter_tfd_freq_limits(
            keel::MatRef<keel::f64>(pv, nf, nt), fv, fmin, fmax, pSub, fSub, scratch.allocator());
        keel::discard(kernel(keel::MatRef<keel::f64>(pSub.as_ref(), fSub.size(), nt),
                             fSub.as_ref(), keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nt)));
    } else {
        keel::discard(kernel(keel::MatRef<keel::f64>(pv, nf, nt),
                             fv, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nt)));
    }
    outs[0] = keel::move(out);
    if (outs.size() > 1u) {
        const auto tv = coerce::viewDouble(tArg, scratch);
        Value tOut = Value::matrix(nt, 1u, ValueType::DOUBLE, mr);
        keel::copy_n(tv.data(), nt, tOut.dataMut<keel::f64>());
        outs[1] = keel::move(tOut);
    }
}

} // namespace

void pspectrum(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
               keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "pspectrum");
    argcheck::ArgParser ap(opts, "pspectrum", 2u);
    Value fsOrT;
    if (const Value *a = ap.consumePositionalNonText(); a) fsOrT = *a;

    static constexpr argcheck::EnumChoice<stem::signal::PspectrumMode> kModes[] = {
        {"power", stem::signal::PspectrumMode::Power},
        {"spectrogram", stem::signal::PspectrumMode::Spectrogram},
    };
    auto mode = stem::signal::PspectrumMode::Power;
    keel::discard(ap.tryPositionalEnum(mode, kModes, "type", false));

    keel::f64 leakage = 0.5, overlapPct = -1.0, timeRes = -1.0;
    keel::f64 fmin = keel::Limits<keel::f64>::quiet_nan();
    keel::f64 fmax = keel::Limits<keel::f64>::quiet_nan();
    bool hasTwoSided = false, twoSided = false;

    ap.parse(
        argcheck::optReal(leakage, "Leakage"),
        argcheck::optReal(overlapPct, "OverlapPercent"),
        argcheck::optReal(timeRes, "TimeResolution"),
        argcheck::optCustom("FrequencyLimits", [&](const Value &v, keel::i32, keel::StringRef) {
            parseFreqLimitsVal(v, "pspectrum", fmin, fmax);
        }),
        argcheck::optBool(twoSided, "TwoSided").track(hasTwoSided));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto kopts = validateAndBuildPspecOpts(
        x, fsOrT, mode, leakage, overlapPct, timeRes, fmin, fmax, hasTwoSided, twoSided, "pspectrum", scratch);

    const bool isVec = x.dims().isVector();
    const keel::usize N = isVec ? x.numel() : x.dims().rows();
    const keel::usize nCh = isVec ? 1u : x.dims().cols();
    if (mode == stem::signal::PspectrumMode::Spectrogram && nCh > 1u)
        throw Error("pspectrum: 'spectrogram' mode requires a 1-D vector input",
                    0, 0, "pspectrum", "", "numkit:pspectrum:expectedVector");

    stem::signal::PspectrumResult kres(scratch.allocator());
    if (x.isComplex()) {
        auto r = stem::signal::pspectrum(
            keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), N, nCh),
            kopts, scratch.allocator());
        if (r.is_ok()) kres = keel::move(*r);
    } else {
        auto r = stem::signal::pspectrum(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), N, nCh), kopts, scratch.allocator());
        if (r.is_ok()) kres = keel::move(*r);
    }

    Value P = Value::matrix(kres.n_freq, kres.n_cols, ValueType::DOUBLE, mr);
    if (!kres.p.empty()) keel::copy_n(kres.p.data(), kres.p.size(), P.dataMut<keel::f64>());
    Value F = Value::matrix(kres.n_freq, 1u, ValueType::DOUBLE, mr);
    if (!kres.f.empty()) keel::copy_n(kres.f.data(), kres.f.size(), F.dataMut<keel::f64>());
    outs[0] = keel::move(P);
    if (outs.size() > 1u) outs[1] = keel::move(F);
    if (outs.size() > 2u) {
        if (kres.t.empty()) {
            outs[2] = Value::Empty;
        } else {
            Value T = Value::matrix(kres.t.size(), 1u, ValueType::DOUBLE, mr);
            keel::copy_n(kres.t.data(), kres.t.size(), T.dataMut<keel::f64>());
            outs[2] = keel::move(T);
        }
    }
}

void instfreq(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
              keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "instfreq");
    argcheck::ArgParser ap(opts, "instfreq", 2u);
    Value fsOrT, thirdArg;
    if (const Value *a = ap.consumePositionalNonText(); a) fsOrT = *a;
    if (const Value *b = ap.consumePositionalNonText(); b) thirdArg = *b;

    keel::f64 leakage = 0.5, overlapPct = -1.0, timeRes = -1.0;
    keel::f64 fmin = keel::Limits<keel::f64>::quiet_nan();
    keel::f64 fmax = keel::Limits<keel::f64>::quiet_nan();
    bool hasTwoSided = false, twoSided = false;
    keel::String method = keel::String::from("tfmoment");

    ap.parse(
        argcheck::optReal(leakage, "Leakage"),
        argcheck::optReal(overlapPct, "OverlapPercent"),
        argcheck::optReal(timeRes, "TimeResolution"),
        argcheck::optCustom("FrequencyLimits", [&](const Value &v, keel::i32, keel::StringRef) {
            parseFreqLimitsVal(v, "instfreq", fmin, fmax);
        }),
        argcheck::optBool(twoSided, "TwoSided").track(hasTwoSided),
        argcheck::optString(method, "Method"));
    method.to_ascii_lower_in_place();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!fsOrT.isUnset() && !fsOrT.isEmpty() && !thirdArg.isUnset() && !thirdArg.isEmpty()) {
        if (method == "hilbert")
            throw Error("instfreq: 'hilbert' method is not valid for time-frequency distribution input",
                        0, 0, "instfreq", "", "numkit:instfreq:method");
        runTfdInst(x, fsOrT, thirdArg, fmin, fmax, "instfreq", stem::signal::instfreq_from_spec,
                   outs, scratch, mr);
        return;
    }

    if (method == "hilbert") {
        const auto kopts = validateAndBuildPspecOpts(
            x, fsOrT, stem::signal::PspectrumMode::Spectrogram,
            leakage, overlapPct, timeRes, fmin, fmax, hasTwoSided, twoSided, "instfreq", scratch);
        const keel::usize n = x.numel();
        const bool isTimeVec = !kopts.is_norm_freq && fsOrT.numel() > 1u;
        const keel::f64 tStart = isTimeVec ? (kopts.t0 + 0.5 / kopts.fs) : 0.0;
        const keel::f64 effFs = kopts.is_norm_freq ? 1.0 : kopts.fs;
        Value out = Value::matrix(n - 1u, 1u, ValueType::DOUBLE, mr);
        Value tOut = Value::matrix(n - 1u, 1u, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::instfreq_hilbert(
            coerce::viewDouble(x, scratch), effFs, tStart,
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n - 1u),
            keel::MutArrayRef<keel::f64>(tOut.dataMut<keel::f64>(), n - 1u),
            scratch.allocator()));
        outs[0] = keel::move(out);
        if (outs.size() > 1u) outs[1] = keel::move(tOut);
        return;
    }
    if (method != "tfmoment")
        throw Error(keel::format("instfreq: 'Method' must be 'tfmoment' or 'hilbert' (got '{}')", method),
                    0, 0, "instfreq", "", "numkit:instfreq:method");

    Value effFs = (fsOrT.isUnset() || fsOrT.isEmpty()) ? Value::scalar(1.0, mr) : fsOrT;
    auto kopts = validateAndBuildPspecOpts(
        x, effFs, stem::signal::PspectrumMode::Spectrogram,
        leakage, overlapPct, timeRes, fmin, fmax, hasTwoSided, twoSided, "instfreq", scratch);
    kopts.is_norm_freq = false;

    runInstBatch(
        x, kopts, outs,
        [](keel::MatRef<keel::f64> xm, const stem::signal::PspectrumOptions &o,
           keel::Array<keel::f64> &f, keel::Array<keel::f64> &t, keel::usize *nt, keel::Allocator *a) {
            return stem::signal::instfreq_batch(xm, o, f, t, nt, a);
        },
        [](keel::MatRef<keel::c64> xm, const stem::signal::PspectrumOptions &o,
           keel::Array<keel::f64> &f, keel::Array<keel::f64> &t, keel::usize *nt, keel::Allocator *a) {
            return stem::signal::instfreq_batch(xm, o, f, t, nt, a);
        },
        mr, scratch);
}

void instbw(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "instbw");
    argcheck::ArgParser ap(opts, "instbw", 2u);
    Value fsOrT, thirdArg;
    if (const Value *a = ap.consumePositionalNonText(); a) fsOrT = *a;
    if (const Value *b = ap.consumePositionalNonText(); b) thirdArg = *b;

    const keel::f64 defScale = 2.0 * keel::sqrt(keel::kPi);
    keel::f64 leakage = 0.5, overlapPct = -1.0, timeRes = -1.0, scaleFactor = defScale;
    keel::f64 fmin = keel::Limits<keel::f64>::quiet_nan();
    keel::f64 fmax = keel::Limits<keel::f64>::quiet_nan();
    bool hasTwoSided = false, twoSided = false;

    ap.parse(
        argcheck::optReal(leakage, "Leakage"),
        argcheck::optReal(overlapPct, "OverlapPercent"),
        argcheck::optReal(timeRes, "TimeResolution"),
        argcheck::optReal(scaleFactor, "ScaleFactor"),
        argcheck::optCustom("FrequencyLimits", [&](const Value &v, keel::i32, keel::StringRef) {
            parseFreqLimitsVal(v, "instbw", fmin, fmax);
        }),
        argcheck::optBool(twoSided, "TwoSided").track(hasTwoSided));
    if (!keel::is_finite(scaleFactor) || !(scaleFactor > 0.0))
        throw Error("instbw: 'ScaleFactor' must be positive and finite",
                    0, 0, "instbw", "", "numkit:instbw:badScaleFactor");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!fsOrT.isUnset() && !fsOrT.isEmpty() && !thirdArg.isUnset() && !thirdArg.isEmpty()) {
        runTfdInst(x, fsOrT, thirdArg, fmin, fmax, "instbw", stem::signal::instbw_from_spec,
                   outs, scratch, mr);
    } else {
        Value effFs = (fsOrT.isUnset() || fsOrT.isEmpty()) ? Value::scalar(1.0, mr) : fsOrT;
        auto kopts = validateAndBuildPspecOpts(
            x, effFs, stem::signal::PspectrumMode::Spectrogram,
            leakage, overlapPct, timeRes, fmin, fmax, hasTwoSided, twoSided, "instbw", scratch);
        kopts.is_norm_freq = false;

        runInstBatch(
            x, kopts, outs,
            [](keel::MatRef<keel::f64> xm, const stem::signal::PspectrumOptions &o,
               keel::Array<keel::f64> &f, keel::Array<keel::f64> &t, keel::usize *nt, keel::Allocator *a) {
                return stem::signal::instbw_batch(xm, o, f, t, nt, a);
            },
            [](keel::MatRef<keel::c64> xm, const stem::signal::PspectrumOptions &o,
               keel::Array<keel::f64> &f, keel::Array<keel::f64> &t, keel::usize *nt, keel::Allocator *a) {
                return stem::signal::instbw_batch(xm, o, f, t, nt, a);
            },
            mr, scratch);
    }
    if (scaleFactor != defScale) {
        stem::signal::scale_inplace(
            keel::MutArrayRef<keel::f64>(outs[0].dataMut<keel::f64>(), outs[0].numel()),
            scaleFactor / defScale);
    }
}

template <typename TfdFn>
void runTfdInst(const Value &p, const Value &fArg, const Value &tArg, keel::f64 fmin, keel::f64 fmax,
                keel::StringRef fn, TfdFn &&kernel, keel::MutArrayRef<Value> outs,
                keel::ArenaTemp &scratch, keel::Allocator *mr)
{
    argcheck::requireRealFloat(p, fn, "p", 1);
    argcheck::requireRealFloat(fArg, fn, "f", 2);
    argcheck::requireRealFloat(tArg, fn, "t", 3);
    if (p.dims().ndim() != 2u || fArg.numel() != p.dims().rows() || tArg.numel() != p.dims().cols())
        throw Error(keel::format("{}: P dimensions must match F and T", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badTfdDims", fn));
    const auto pv = coerce::viewDouble(p, scratch);
    const auto fv = coerce::viewDouble(fArg, scratch);
    const keel::usize nf = p.dims().rows(), nt = p.dims().cols();
    Value out = Value::matrix(nt, 1u, ValueType::DOUBLE, mr);
    if (!keel::is_nan(fmin) && !keel::is_nan(fmax)) {
        if (fmin >= fmax)
            throw Error(keel::format("{}: 'FrequencyLimits' must be strictly increasing", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidFrequencyLimits", fn));
        keel::Array<keel::f64> pSub(scratch.allocator()), fSub(scratch.allocator());
        stem::signal::filter_tfd_freq_limits(
            keel::MatRef<keel::f64>(pv, nf, nt), fv, fmin, fmax, pSub, fSub, scratch.allocator());
        keel::discard(kernel(keel::MatRef<keel::f64>(pSub.as_ref(), fSub.size(), nt),
                             fSub.as_ref(), keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nt)));
    } else {
        keel::discard(kernel(keel::MatRef<keel::f64>(pv, nf, nt),
                             fv, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nt)));
    }
    outs[0] = keel::move(out);
    if (outs.size() > 1u) {
        const auto tv = coerce::viewDouble(tArg, scratch);
        Value tOut = Value::matrix(nt, 1u, ValueType::DOUBLE, mr);
        keel::copy_n(tv.data(), nt, tOut.dataMut<keel::f64>());
        outs[1] = keel::move(tOut);
    }
}

} // namespace numkit::signal
