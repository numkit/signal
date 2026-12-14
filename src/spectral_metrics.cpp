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

namespace numkit::signal {

namespace {

keel::f64 fsScalarOr(const Value &v, keel::f64 dflt)
{
    return (v.isUnset() || v.isEmpty()) ? dflt : v.toScalar();
}

Value bandpowerPsdImpl(const Value &pxx, const Value &f, const Value &freqrange, keel::Allocator *mr)
{
    argcheck::requireRealFloat(pxx, "bandpower", "pxx", 1, argcheck::Attr::None, detail::kInputRealVoice);
    argcheck::requireRealFloat(f, "bandpower", "f", 2, argcheck::Attr::None, detail::kInputRealVoice);
    const bool anySingle = (pxx.type() == ValueType::SINGLE) || (f.type() == ValueType::SINGLE);
    const keel::usize n = pxx.numel();
    if (f.numel() != n || n < 2u)
        throw Error("bandpower: frequency vector f must have the same length as pxx (>= 2)",
                    0, 0, "bandpower", "", "numkit:bandpower:freqVecLength");
    const bool hasRange = !freqrange.isUnset() && !freqrange.isEmpty();
    if (hasRange && freqrange.numel() != 2u)
        throw Error(keel::format("bandpower: freqrange must be a 2-element vector [fmin, fmax] (got {} elements)",
                                 freqrange.numel()),
                    0, 0, "bandpower", "", "numkit:bandpower:freqRange");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = pxx.viewDouble(scratch);
    const auto fv = f.viewDouble(scratch);
    keel::f64 pwr = 0.0;
    if (hasRange) {
        const auto frv = freqrange.viewDouble(scratch);
        pwr = stem::signal::bandpower_psd(pv, fv, frv[0], frv[1]).value_or(0.0);
    } else {
        pwr = stem::signal::bandpower_psd(pv, fv).value_or(0.0);
    }
    return numkit::narrowDoubleToSingleIf(Value::scalar(pwr, mr), anySingle, mr);
}

template <typename KernelFn>
Value evalSpectralMetricScalar(const Value &x, const Value &fsVal, keel::f64 fsDefault,
                               KernelFn &&fn, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const keel::f64 out = fn(xv, fsScalarOr(fsVal, fsDefault), scratch.allocator()).value_or(0.0);
    return Value::scalar(out, mr);
}

Value evalSpectralNvScalar(const Value &x, keel::ArrayRef<Value> opts,
                           keel::Result<keel::f64> (*fn)(keel::ArrayRef<keel::f64>, keel::f64, keel::Allocator *),
                           keel::Allocator *mr)
{
    const Value fsVal = opts.empty() ? Value() : opts[0];
    return evalSpectralMetricScalar(x, fsVal, 0.0, fn, mr);
}

} // namespace

Value bandpower(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
                keel::Allocator *mr)
{
    const bool hasArg3 = !arg3.isUnset();
    const bool hasArg4 = !arg4.isUnset();
    if (hasArg4 || (hasArg3 && arg3.isText())) {
        const Value &last = hasArg4 ? arg4 : arg3;
        if (!last.isText())
            throw Error("bandpower: unrecognized 4th input option ('psd' is the only supported option in the reference engine)",
                        0, 0, "bandpower", "", "numkit:bandpower:badOption");
        const keel::String rawOpt = last.toString();
        keel::String low = rawOpt.clone();
        low.to_ascii_lower_in_place();
        if (low != "psd")
            throw Error(keel::format("bandpower: unrecognized option '{}' ('psd' is the only supported option)", rawOpt),
                        0, 0, "bandpower", "", "numkit:bandpower:badOption");
        const Value fr = hasArg4 ? arg3 : Value();
        return bandpowerPsdImpl(x, arg2, fr, mr);
    }

    const bool xSingle = (x.type() == ValueType::SINGLE);
    argcheck::requireFloat(x, "bandpower", "x", 1);
    if (arg2.isUnset() || arg2.isEmpty()) {
        const keel::usize n = x.numel();
        if (n == 0u) return numkit::narrowDoubleToSingleIf(Value::scalar(0.0, mr), xSingle, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::f64 s = x.isComplex()
            ? stem::signal::sum_norm_squares(x.viewComplex(scratch))
            : stem::signal::sum_squares(x.viewDouble(scratch));
        return numkit::narrowDoubleToSingleIf(Value::scalar(s / keel::as<keel::f64>(n), mr), xSingle, mr);
    }

    if (arg3.isUnset() || arg3.isEmpty())
        throw Error("bandpower: fs requires freqrange — specify both together (bandpower(x, fs, freqrange))",
                    0, 0, "bandpower", "", "numkit:bandpower:freqRangeRequired");
    if (arg3.numel() != 2u)
        throw Error(keel::format("bandpower: freqrange must be a 2-element vector [fmin, fmax] (got {} elements)",
                                 arg3.numel()),
                    0, 0, "bandpower", "", "numkit:bandpower:freqRange");
    if (arg2.numel() != 1u || arg2.isComplex())
        throw Error("bandpower: fs must be a real scalar",
                    0, 0, "bandpower", "", "numkit:bandpower:fs");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 fsv = arg2.toScalar();
    const auto frv = arg3.viewDouble(scratch);
    const keel::f64 fLo = frv[0];
    const keel::f64 fHi = frv[1];
    keel::f64 pwr = 0.0;
    if (x.isComplex()) {
        const keel::usize n = x.numel();
        const keel::f64 effFs = (fsv > 0.0) ? fsv : keel::kTau;
        keel::Array<keel::f64> pxx(n, 0.0, scratch.allocator());
        keel::Array<keel::f64> fv(n, 0.0, scratch.allocator());
        keel::discard(stem::signal::periodogram(
            x.viewComplex(scratch), {}, n, effFs,
            pxx.as_mut_ref(), fv.as_mut_ref(), scratch.allocator()));
        pwr = stem::signal::bandpower_psd(pxx.as_ref(), fv.as_ref(), fLo, fHi).value_or(0.0);
    } else {
        pwr = stem::signal::bandpower_time(x.viewDouble(scratch), fsv, fLo, fHi,
                                           scratch.allocator()).value_or(0.0);
    }
    return numkit::narrowDoubleToSingleIf(Value::scalar(pwr, mr), xSingle, mr);
}

Value meanfreq(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
               keel::Allocator *mr)
{
    keel::unused(arg3);
    keel::unused(arg4);
    return evalSpectralMetricScalar(x, arg2, 0.0, stem::signal::meanfreq_time, mr);
}

Value medfreq(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
              keel::Allocator *mr)
{
    keel::unused(arg3);
    keel::unused(arg4);
    return evalSpectralMetricScalar(x, arg2, 0.0, stem::signal::medfreq_time, mr);
}

Value enbw(const Value &win, const Value &fs, keel::Allocator *mr)
{
    keel::f64 fsVal = 0.0;
    if (!fs.isUnset() && !fs.isEmpty()) {
        fsVal = argcheck::expectedReal(fs, 2, "fs", "enbw");
        if (!keel::is_finite(fsVal) || fsVal <= 0.0)
            throw Error("enbw: sampling frequency fs must be positive and finite",
                        0, 0, "enbw", "", "numkit:enbw:badFs");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wv = win.viewDouble(scratch);
    const auto res = stem::signal::enbw(wv, fsVal);
    if (!res.is_ok())
        throw Error("enbw: invalid arguments", 0, 0, "enbw", "", "numkit:enbw:badArgs");
    return Value::scalar(*res, mr);
}

void obw(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
         keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "obw");
    argcheck::checkNargout(outs.size(), 4u, "obw");
    const Value fsVal = opts.empty() ? Value() : opts[0];
    const keel::f64 p = (opts.size() >= 2u && !opts[1].isEmpty()) ? opts[1].toScalar() : 0.99;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const auto res = stem::signal::obw_time(xv, fsScalarOr(fsVal, 0.0), p, scratch.allocator())
        .value_or(stem::signal::ObwResult{});
    outs[0] = Value::scalar(res.bw, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.flo, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(res.fhi, mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(res.power, mr);
}

Value powerbw(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
              const Value &arg5, keel::Allocator *mr)
{
    keel::unused(arg3);
    keel::unused(arg4);
    keel::unused(arg5);
    return evalSpectralMetricScalar(x, arg2, 0.0, stem::signal::powerbw_time, mr);
}

Value spectralcrest(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return evalSpectralNvScalar(x, opts, stem::signal::spectral_crest, mr);
}

Value spectralflatness(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return evalSpectralNvScalar(x, opts, stem::signal::spectral_flatness, mr);
}

Value spectralentropy(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return evalSpectralNvScalar(x, opts, stem::signal::spectral_entropy, mr);
}

Value spectralkurtosis(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return evalSpectralNvScalar(x, opts, stem::signal::spectral_kurtosis, mr);
}

Value spectralskewness(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return evalSpectralNvScalar(x, opts, stem::signal::spectral_skewness, mr);
}

Value snr(const Value &x, const Value &fs, const Value &n, const Value &opt4,
          const Value &opt5, const Value &opt6, keel::Allocator *mr)
{
    keel::unused(n);
    keel::unused(opt4);
    keel::unused(opt5);
    keel::unused(opt6);
    return evalSpectralMetricScalar(x, fs, 0.0, stem::signal::snr_time, mr);
}

Value sinad(const Value &x, const Value &fs, const Value &arg3, const Value &arg4,
            keel::Allocator *mr)
{
    keel::unused(arg3);
    keel::unused(arg4);
    return evalSpectralMetricScalar(x, fs, 0.0, stem::signal::sinad_time, mr);
}

Value thd(const Value &x, const Value &fs, const Value &n, const Value &opt4,
          const Value &opt5, const Value &opt6, keel::Allocator *mr)
{
    keel::unused(n);
    keel::unused(opt4);
    keel::unused(opt5);
    keel::unused(opt6);
    return evalSpectralMetricScalar(x, fs, 0.0, stem::signal::thd_time, mr);
}

void sfdr(const Value &x, const Value &fs, const Value &msd, const Value &rbh,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(msd);
    keel::unused(rbh);
    argcheck::checkNargout(outs.size(), 3u, "sfdr");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const keel::f64 fsv = fsScalarOr(fs, 1.0);
    if (outs.size() <= 1u) {
        outs[0] = Value::scalar(stem::signal::sfdr_time(xv, fsv, scratch.allocator()).value_or(0.0), mr);
        return;
    }
    const keel::f64 qnan = keel::Limits<keel::f64>::quiet_nan();
    const auto res = stem::signal::sfdr_full_time(xv, fsv, scratch.allocator())
        .value_or(stem::signal::SfdrFullResult{qnan, qnan, qnan});
    outs[0] = Value::scalar(res.sfdr_db, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.spur_power_db, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(res.spur_freq, mr);
}

} // namespace numkit::signal
