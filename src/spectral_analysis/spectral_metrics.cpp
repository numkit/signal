// toolboxes/signal/src/spectral_analysis/spectral_metrics.cpp
//
// Spectral measurement functions, harmonic metrics, pspectrum, instfreq/instbw
// (delegates numeric kernels to stem::signal).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <stem/signal.h>
#include <keel/tuple.h>
#include <numkit/signal/spectral_analysis/spectral_metrics.hpp>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <numkit/dsp/detail/signal_detail.hpp>

namespace numkit::signal {

namespace {

keel::f64 scalarOr(const Value &v, keel::f64 dflt)
{
    return v.isEmpty() ? dflt : v.toScalar();
}

keel::ArrayRef<keel::f64> readRealVec(const Value &x, keel::ArenaTemp &scratch)
{
    return x.viewDouble(scratch);
}

void pspectrum_argcheck(const Value &x, const Value &fsOrT,
                        const PspectrumOptions &opts, const char *caller)
{
    detail::requireFloatInput(x, caller);
    if (x.isEmpty() || x.numel() < 2)
        throw Error(keel::format("{}: input signal X must have at least 2 samples", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidSignal", caller));
    if (x.dims().ndims() > 2)
        throw Error(keel::format("{}: input signal X must be a vector or 2-D matrix", caller),
                    0, 0, caller, "", keel::format("numkit:{}:expected2D", caller));
    if (opts.type != "power" && opts.type != "spectrogram")
        throw Error(keel::format("{}: spectrum type must be 'power' or 'spectrogram'", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidType", caller));
    if (!keel::is_finite(opts.leakage) || opts.leakage < 0.0 || opts.leakage > 1.0)
        throw Error(keel::format("{}: 'Leakage' must be in [0, 1]", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidLeakage", caller));
    if (opts.overlapPercent >= 100.0 || (opts.overlapPercent < 0.0 && opts.overlapPercent != -1.0))
        throw Error(keel::format("{}: 'OverlapPercent' must be in [0, 100)", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidOverlap", caller));
    if (opts.timeResolution <= 0.0 && opts.timeResolution != -1.0)
        throw Error(keel::format("{}: 'TimeResolution' must be positive", caller),
                    0, 0, caller, "", keel::format("numkit:{}:invalidTimeResolution", caller));
    if (!fsOrT.isEmpty()) {
        detail::requireRealFloatInput(fsOrT, caller);
        if (fsOrT.numel() == 1) {
            const keel::f64 fsv = fsOrT.toScalar();
            if (!keel::is_finite(fsv) || fsv <= 0.0)
                throw Error(keel::format("{}: sample rate Fs must be finite and positive", caller),
                            0, 0, caller, "", keel::format("numkit:{}:invalidFs", caller));
        } else {
            const keel::usize N = x.dims().isVector() ? x.numel() : x.dims().rows();
            if (!fsOrT.dims().isVector() || fsOrT.numel() != N)
                throw Error(keel::format("{}: time vector T must match signal length", caller),
                            0, 0, caller, "", keel::format("numkit:{}:invalidTimeVector", caller));
            for (keel::usize i = 0; i < N; ++i) {
                const keel::f64 ti = fsOrT.elemAsDouble(i);
                if (!keel::is_finite(ti) || (i > 0 && ti <= fsOrT.elemAsDouble(i - 1)))
                    throw Error(keel::format("{}: time vector T must be finite and strictly increasing", caller),
                                0, 0, caller, "", keel::format("numkit:{}:invalidTimeVector", caller));
            }
        }
    }
}

PspectrumOptions clonePspectrumOptions(const PspectrumOptions &inOpts, keel::StringRef overrideType)
{
    PspectrumOptions opts;
    opts.type.assign(overrideType);
    opts.leakage = inOpts.leakage;
    opts.overlapPercent = inOpts.overlapPercent;
    opts.timeResolution = inOpts.timeResolution;
    opts.fmin = inOpts.fmin;
    opts.fmax = inOpts.fmax;
    opts.twoSided = inOpts.twoSided;
    opts.hasTwoSided = inOpts.hasTwoSided;
    return opts;
}

stem::signal::PspectrumOptions toKeelPspecOpts(const Value &x, const Value &fsOrT,
                                               const PspectrumOptions &opts, const char *caller)
{
    const bool isVec = x.dims().isVector();
    const keel::usize N = isVec ? x.numel() : x.dims().rows();

    stem::signal::PspectrumOptions kopts;
    kopts.mode = (opts.type == "spectrogram") ? stem::signal::PspectrumMode::Spectrogram
                                              : stem::signal::PspectrumMode::Power;
    kopts.leakage = opts.leakage;
    kopts.overlap_percent = opts.overlapPercent;
    kopts.time_resolution = opts.timeResolution;
    kopts.fmin = opts.fmin;
    kopts.fmax = opts.fmax;
    kopts.two_sided = opts.hasTwoSided ? keel::Optional<bool>(opts.twoSided) : keel::kNullOpt;
    kopts.is_norm_freq = fsOrT.isEmpty();
    kopts.fs = keel::kTau;
    kopts.t0 = 0.0;

    if (!kopts.is_norm_freq) {
        if (fsOrT.numel() == 1) {
            kopts.fs = fsOrT.toScalar();
            kopts.t0 = 0.0;
        } else {
            const keel::f64 tStart = fsOrT.elemAsDouble(0);
            const keel::f64 tEnd = fsOrT.elemAsDouble(N - 1);
            const keel::f64 dt = (tEnd - tStart) / keel::as<keel::f64>(N - 1);
            kopts.fs = 1.0 / dt;
            kopts.t0 = tStart - 0.5 * dt;
        }
    }

    if (!keel::is_nan(opts.fmin) && !keel::is_nan(opts.fmax)) {
        if (opts.fmin >= opts.fmax || opts.fmin < -0.5 * kopts.fs - 1e-12 ||
            opts.fmax > 0.5 * kopts.fs + 1e-12)
            throw Error(keel::format("{}: 'FrequencyLimits' must satisfy [fmin, fmax] within Nyquist interval", caller),
                        0, 0, caller, "", keel::format("numkit:{}:invalidFrequencyLimits", caller));
    }
    return kopts;
}

PspectrumResult pspectrumImpl(const Value &x, const Value &fsOrT,
                              const PspectrumOptions &opts, const char *caller,
                              keel::Allocator *mr)
{
    pspectrum_argcheck(x, fsOrT, opts, caller);
    const bool isVec = x.dims().isVector();
    const keel::usize N = isVec ? x.numel() : x.dims().rows();
    const keel::usize nCh = isVec ? 1 : x.dims().cols();
    if (opts.type == "spectrogram" && nCh > 1)
        throw Error(keel::format("{}: 'spectrogram' mode requires a 1-D vector input", caller),
                    0, 0, caller, "", keel::format("numkit:{}:expectedVector", caller));

    const stem::signal::PspectrumOptions kopts = toKeelPspecOpts(x, fsOrT, opts, caller);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::signal::PspectrumResult kres(scratch.allocator());
    if (x.isComplex()) {
        auto res_opt = stem::signal::pspectrum(
            keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(x.complexData(), N * nCh), N, nCh),
            kopts, scratch.allocator());
        if (res_opt.is_ok()) kres = keel::move(*res_opt);
    } else {
        auto xv = readRealVec(x, scratch);
        auto res_opt = stem::signal::pspectrum(
            keel::MatRef<keel::f64>(xv, N, nCh),
            kopts, scratch.allocator());
        if (res_opt.is_ok()) kres = keel::move(*res_opt);
    }

    Value P = Value::matrix(kres.n_freq, kres.n_cols, ValueType::DOUBLE, mr);
    if (!kres.p.empty())
        keel::copy_n(kres.p.data(), kres.p.size(), P.doubleDataMut());
    Value F = Value::matrix(kres.n_freq, 1, ValueType::DOUBLE, mr);
    if (!kres.f.empty())
        keel::copy_n(kres.f.data(), kres.f.size(), F.doubleDataMut());
    if (kres.t.empty()) {
        return {keel::move(P), keel::move(F), Value::Empty};
    }
    Value T = Value::matrix(kres.t.size(), 1, ValueType::DOUBLE, mr);
    keel::copy_n(kres.t.data(), kres.t.size(), T.doubleDataMut());
    return {keel::move(P), keel::move(F), keel::move(T)};
}

Value extractColumnValue(const Value &mat, keel::usize colIdx, keel::Allocator *mr)
{
    const keel::usize R = mat.dims().rows();
    if (mat.isComplex()) {
        Value out = Value::complexMatrix(R, 1, mr);
        keel::copy_n(mat.complexData() + colIdx * R, R, out.complexDataMut());
        return out;
    }
    Value xD = detail::widenSingleToDouble(mat, mr);
    Value out = Value::matrix(R, 1, ValueType::DOUBLE, mr);
    keel::copy_n(xD.doubleData() + colIdx * R, R, out.doubleDataMut());
    return out;
}

} // anonymous

Value bandpower(const Value &x, const Value &fs, const Value &freqrange, keel::Allocator *mr)
{
    const bool xSingle = (x.type() == ValueType::SINGLE);
    detail::requireFloatInput(x, "bandpower");
    if (fs.isEmpty()) {
        const keel::usize n = x.numel();
        if (n == 0) return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), xSingle, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::f64 s = 0.0;
        if (x.isComplex()) {
            const keel::c64 *xd = x.complexData();
            for (keel::usize i = 0; i < n; ++i) s += keel::norm(xd[i]);
        } else {
            const auto xv = x.viewDouble(scratch);
            for (keel::usize i = 0; i < n; ++i) s += xv[i] * xv[i];
        }
        return detail::narrowDoubleToSingleIf(Value::scalar(s / keel::as<keel::f64>(n), mr), xSingle, mr);
    }
    if (freqrange.isEmpty())
        throw Error("bandpower: fs requires freqrange — specify both together (bandpower(x, fs, freqrange))",
                    0, 0, "bandpower", "", "numkit:bandpower:freqRangeRequired");
    if (freqrange.numel() != 2)
        throw Error(keel::format("bandpower: freqrange must be a 2-element vector [fmin, fmax] (got {} elements)",
                                 freqrange.numel()),
                    0, 0, "bandpower", "", "numkit:bandpower:freqRange");
    if (fs.numel() != 1 || fs.isComplex())
        throw Error("bandpower: fs must be a real scalar",
                    0, 0, "bandpower", "", "numkit:bandpower:fs");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 pwr = 0.0;
    const keel::f64 fsv = fs.toScalar();
    const keel::f64 fLo = freqrange.elemAsDouble(0);
    const keel::f64 fHi = freqrange.elemAsDouble(1);
    if (x.isComplex()) {
        const keel::usize n = x.numel();
        const keel::f64 effFs = (fsv > 0.0) ? fsv : keel::kTau;
        keel::Array<keel::f64> pxx(n, 0.0, scratch.allocator());
        keel::Array<keel::f64> fv(n, 0.0, scratch.allocator());
        (void)stem::signal::periodogram(
            keel::ArrayRef<keel::c64>(x.complexData(), n), {}, n, effFs,
            pxx.as_mut_ref(), fv.as_mut_ref(), scratch.allocator());
        pwr = stem::signal::bandpower_psd(pxx.as_ref(), fv.as_ref(), fLo, fHi).value_or(0.0);
    } else {
        auto xv = readRealVec(x, scratch);
        pwr = stem::signal::bandpower_time(xv, fsv, fLo, fHi, scratch.allocator()).value_or(0.0);
    }
    return detail::narrowDoubleToSingleIf(Value::scalar(pwr, mr), xSingle, mr);
}

Value bandpowerPsd(const Value &pxx, const Value &f, const Value &freqrange, keel::Allocator *mr)
{
    detail::requireRealFloatInput(pxx, "bandpower", "pxx", 1);
    detail::requireRealFloatInput(f, "bandpower", "f", 2);
    const bool anySingle = (pxx.type() == ValueType::SINGLE) || (f.type() == ValueType::SINGLE);
    const keel::usize n = pxx.numel();
    if (f.numel() != n || n < 2)
        throw Error("bandpower: frequency vector f must have the same length as pxx (>= 2)",
                    0, 0, "bandpower", "", "numkit:bandpower:freqVecLength");
    if (!freqrange.isEmpty() && freqrange.numel() != 2)
        throw Error(keel::format("bandpower: freqrange must be a 2-element vector [fmin, fmax] (got {} elements)",
                                 freqrange.numel()),
                    0, 0, "bandpower", "", "numkit:bandpower:freqRange");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto pv = readRealVec(pxx, scratch);
    auto fv = readRealVec(f, scratch);
    const bool useRange = !freqrange.isEmpty();
    const keel::f64 pwr = useRange
        ? stem::signal::bandpower_psd(pv, fv,
                                      freqrange.elemAsDouble(0), freqrange.elemAsDouble(1)).value_or(0.0)
        : stem::signal::bandpower_psd(pv, fv).value_or(0.0);
    return detail::narrowDoubleToSingleIf(Value::scalar(pwr, mr), anySingle, mr);
}

Value meanfreq(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::meanfreq_time(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value medfreq(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::medfreq_time(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value enbw(const Value &window, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto wv = readRealVec(window, scratch);
    const keel::f64 out = stem::signal::enbw(wv, scalarOr(fs, 0.0)).value_or(0.0);
    return Value::scalar(out, mr);
}

keel::Tuple<Value, Value, Value, Value>
obw(const Value &x, const Value &fs, keel::f64 p, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const auto res_opt = stem::signal::obw_time(xv, scalarOr(fs, 0.0), p, scratch.allocator());
    const stem::signal::ObwResult res = res_opt.value_or(stem::signal::ObwResult{});
    return keel::make_tuple(Value::scalar(res.bw, mr),
                            Value::scalar(res.flo, mr),
                            Value::scalar(res.fhi, mr),
                            Value::scalar(res.power, mr));
}

Value powerbw(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::powerbw_time(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value spectralcrest(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::spectral_crest(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value spectralflatness(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::spectral_flatness(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value spectralentropy(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::spectral_entropy(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value spectralkurtosis(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::spectral_kurtosis(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value spectralskewness(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::spectral_skewness(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value snr(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::snr_time(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value sinad(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::sinad_time(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value thd(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::thd_time(xv, scalarOr(fs, 0.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value sfdr(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 out = stem::signal::sfdr_time(xv, scalarOr(fs, 1.0), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

keel::Tuple<Value, Value, Value>
sfdrFull(const Value &x, const Value &fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    const keel::f64 qnan = keel::Limits<keel::f64>::quiet_nan();
    const auto res_opt = stem::signal::sfdr_full_time(xv, scalarOr(fs, 1.0), scratch.allocator());
    const stem::signal::SfdrFullResult res =
        res_opt.value_or(stem::signal::SfdrFullResult{qnan, qnan, qnan});
    return {Value::scalar(res.sfdr_db, mr),
            Value::scalar(res.spur_power_db, mr),
            Value::scalar(res.spur_freq, mr)};
}

PspectrumResult pspectrum(const Value &x, const Value &fsOrT,
                          const PspectrumOptions &opts, keel::Allocator *mr)
{
    return pspectrumImpl(x, fsOrT, opts, "pspectrum", mr);
}

keel::Tuple<Value, Value>
instfreqHilbert(const Value &x, const Value &fs, keel::Allocator *mr)
{
    detail::requireFloatInput(x, "instfreq");
    keel::f64 fsv = 1.0;
    keel::f64 t0 = 0.0;
    if (!fs.isEmpty()) {
        detail::requireRealFloatInput(fs, "instfreq");
        if (fs.numel() == 1) {
            fsv = fs.toScalar();
            if (!keel::is_finite(fsv) || fsv <= 0.0)
                throw Error("instfreq: sample rate Fs must be finite and positive",
                            0, 0, "instfreq", "", "numkit:instfreq:invalidFs");
        } else {
            const keel::usize N = x.dims().isVector() ? x.numel() : x.dims().rows();
            if (!fs.dims().isVector() || fs.numel() != N)
                throw Error("instfreq: time vector T must match signal length",
                            0, 0, "instfreq", "", "numkit:instfreq:invalidTimeVector");
            const keel::f64 tStart = fs.elemAsDouble(0);
            const keel::f64 tEnd   = fs.elemAsDouble(N - 1);
            const keel::f64 dt     = (tEnd - tStart) / keel::as<keel::f64>(N - 1);
            fsv = 1.0 / dt;
            t0 = tStart;
        }
    }

    const keel::usize n = x.numel();
    if (n < 2) {
        return {Value::matrix(0, 1, ValueType::DOUBLE, mr),
                Value::matrix(0, 1, ValueType::DOUBLE, mr)};
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readRealVec(x, scratch);
    auto out = Value::matrix(n - 1, 1, ValueType::DOUBLE, mr);
    auto tOut = Value::matrix(n - 1, 1, ValueType::DOUBLE, mr);
    (void)stem::signal::instfreq_hilbert(
        xv, fsv, t0,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n - 1),
        keel::MutArrayRef<keel::f64>(tOut.doubleDataMut(), n - 1),
        scratch.allocator());
    return {keel::move(out), keel::move(tOut)};
}

keel::Tuple<Value, Value>
instfreqWithTime(const Value &x, const Value &fs,
                 const PspectrumOptions &inOpts, keel::Allocator *mr)
{
    PspectrumOptions opts = clonePspectrumOptions(inOpts, "spectrogram");
    const Value effFs = fs.isEmpty() ? Value::scalar(1.0, mr) : fs;
    const bool isVec = x.dims().isVector();
    const keel::usize nCh = isVec ? 1 : x.dims().cols();

    if (nCh == 1) {
        auto spec = pspectrumImpl(x, effFs, opts, "instfreq", mr);
        const keel::usize nF = spec.p.dims().rows();
        const keel::usize nT = spec.p.dims().cols();
        Value ifr = Value::matrix(nT, 1, ValueType::DOUBLE, mr);
        if (nF > 0 && nT > 0) {
            (void)stem::signal::instfreq_from_spec(
                keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(spec.p.doubleData(), nF * nT), nF, nT),
                keel::ArrayRef<keel::f64>(spec.f.doubleData(), nF),
                keel::MutArrayRef<keel::f64>(ifr.doubleDataMut(), nT));
        }
        return {keel::move(ifr), keel::move(spec.t)};
    }

    Value ifrMat;
    Value tVec;
    for (keel::usize ch = 0; ch < nCh; ++ch) {
        Value colVal = extractColumnValue(x, ch, mr);
        auto spec = pspectrumImpl(colVal, effFs, opts, "instfreq", mr);
        const keel::usize nF = spec.p.dims().rows();
        const keel::usize nT = spec.p.dims().cols();
        if (ch == 0) {
            ifrMat = Value::matrix(nT, nCh, ValueType::DOUBLE, mr);
            tVec = keel::move(spec.t);
        }
        if (nF > 0 && nT > 0) {
            (void)stem::signal::instfreq_from_spec(
                keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(spec.p.doubleData(), nF * nT), nF, nT),
                keel::ArrayRef<keel::f64>(spec.f.doubleData(), nF),
                keel::MutArrayRef<keel::f64>(ifrMat.doubleDataMut() + ch * nT, nT));
        }
    }
    return {keel::move(ifrMat), keel::move(tVec)};
}

Value instfreq(const Value &x, const Value &fs, keel::Allocator *mr)
{
    auto [ifr, t] = instfreqWithTime(x, fs, PspectrumOptions{}, mr);
    (void)t;
    return ifr;
}

keel::Tuple<Value, Value>
instbwWithTime(const Value &x, const Value &fs,
               const PspectrumOptions &inOpts, keel::Allocator *mr)
{
    PspectrumOptions opts = clonePspectrumOptions(inOpts, "spectrogram");
    const Value effFs = fs.isEmpty() ? Value::scalar(1.0, mr) : fs;
    const bool isVec = x.dims().isVector();
    const keel::usize nCh = isVec ? 1 : x.dims().cols();

    if (nCh == 1) {
        auto spec = pspectrumImpl(x, effFs, opts, "instbw", mr);
        const keel::usize nF = spec.p.dims().rows();
        const keel::usize nT = spec.p.dims().cols();
        Value ibw = Value::matrix(nT, 1, ValueType::DOUBLE, mr);
        if (nF > 0 && nT > 0) {
            (void)stem::signal::instbw_from_spec(
                keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(spec.p.doubleData(), nF * nT), nF, nT),
                keel::ArrayRef<keel::f64>(spec.f.doubleData(), nF),
                keel::MutArrayRef<keel::f64>(ibw.doubleDataMut(), nT));
        }
        return {keel::move(ibw), keel::move(spec.t)};
    }

    Value ibwMat;
    Value tVec;
    for (keel::usize ch = 0; ch < nCh; ++ch) {
        Value colVal = extractColumnValue(x, ch, mr);
        auto spec = pspectrumImpl(colVal, effFs, opts, "instbw", mr);
        const keel::usize nF = spec.p.dims().rows();
        const keel::usize nT = spec.p.dims().cols();
        if (ch == 0) {
            ibwMat = Value::matrix(nT, nCh, ValueType::DOUBLE, mr);
            tVec = keel::move(spec.t);
        }
        if (nF > 0 && nT > 0) {
            (void)stem::signal::instbw_from_spec(
                keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(spec.p.doubleData(), nF * nT), nF, nT),
                keel::ArrayRef<keel::f64>(spec.f.doubleData(), nF),
                keel::MutArrayRef<keel::f64>(ibwMat.doubleDataMut() + ch * nT, nT));
        }
    }
    return {keel::move(ibwMat), keel::move(tVec)};
}

Value instbw(const Value &x, const Value &fs, keel::Allocator *mr)
{
    auto [ibw, t] = instbwWithTime(x, fs, PspectrumOptions{}, mr);
    (void)t;
    return ibw;
}

} // namespace numkit::signal
