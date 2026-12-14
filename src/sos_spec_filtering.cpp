// src/sos_spec_filtering.cpp — sosfilt, sosfiltfilt, lowpass, highpass, bandpass, bandstop.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

keel::MatRef<keel::f64> prepareSos(const Value &sos, Value &sosD, keel::StringRef fn,
                                   keel::Allocator *mr)
{
    if (sos.dims().ndim() != 2u || sos.dims().cols() != 6u || sos.dims().rows() == 0u)
        throw Error(keel::format("{}: sos matrix must be Lx6 with L >= 1", fn),
                    0, 0, fn, "", keel::format("numkit:{}:sosShape", fn));
    if (sos.type() != ValueType::DOUBLE && sos.type() != ValueType::SINGLE)
        throw Error(keel::format("{}: sos matrix must be DOUBLE or SINGLE", fn),
                    0, 0, fn, "", keel::format("numkit:{}:sosType", fn));

    sosD = numkit::widenSingleToDouble(sos, mr);
    const keel::usize L = sosD.dims().rows();
    keel::MatRef<keel::f64> sosMat(keel::ArrayRef<keel::f64>(sosD.doubleData(), L * 6u), L, 6u);
    if (stem::signal::sos_has_zero_a0(sosMat))
        throw Error(keel::format("{}: section a0 is zero", fn),
                    0, 0, fn, "", keel::format("numkit:{}:zeroLead", fn));
    return sosMat;
}

keel::f64 normaliseCutoff(keel::f64 f, keel::f64 fs, keel::StringRef fn)
{
    if (!(fs > 0.0))
        throw Error(keel::format("{}: fs must be positive", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badFs", fn));
    const keel::f64 w = 2.0 * f / fs;
    if (!(w > 0.0) || !(w < 1.0))
        throw Error(keel::format("{}: cutoff must be in (0, fs/2)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badCutoff", fn));
    return w;
}

Value pairWn(keel::f64 w1, keel::f64 w2, keel::Allocator *mr)
{
    Value v = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    v.doubleDataMut()[0] = w1;
    v.doubleDataMut()[1] = w2;
    return v;
}

Value runSpecEllipSos(const Value &x, const Value &wnVal, keel::StringRef ftype,
                      keel::i32 order, keel::Allocator *mr)
{
    const keel::i32 effOrder = (order == 8) ? 7 : order;
    auto [b, a] = ellip<2>(Value::scalar(keel::as<keel::f64>(effOrder), mr),
                           Value::scalar(0.1, mr), Value::scalar(60.0, mr),
                           wnVal, Value::fromString(ftype, mr), Value(), Value(), mr);
    Value sos = tf2sos(b, a, Value(), Value(), mr);
    return sosfiltfilt(sos, x, mr);
}

void parseLowHighSpec(const Value &fpassArg, keel::ArrayRef<Value> opts, keel::StringRef fn,
                      keel::f64 &outFpass, keel::f64 &outFs, keel::i32 &outOrder)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 9u, fn);
    outOrder = 8;
    outFs = 2.0;
    if (fpassArg.isText() && !opts.empty()) {
        outFpass = opts[0].toScalar();
        return;
    }
    outFpass = fpassArg.toScalar();
    if (!opts.empty() && !opts[0].isEmpty()) outFs = opts[0].toScalar();
    if (opts.size() >= 2u && !opts[1].isEmpty()) {
        outOrder = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(opts[1], 4, "order", fn), 4, "order", fn);
    }
}

void parseBandSpec(const Value &fbandArg, keel::ArrayRef<Value> opts, keel::StringRef fn,
                   keel::f64 &outFlo, keel::f64 &outFhi, keel::f64 &outFs, keel::i32 &outOrder,
                   keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 9u, fn);
    if (!fbandArg.isNumeric() || fbandArg.isComplex() || fbandArg.numel() != 2u) {
        throw Error(keel::format("{}: passband/stopband must be a 2-element real vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badCutoff", fn));
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto bv = fbandArg.viewDouble(scratch);
    outFlo = bv[0];
    outFhi = bv[1];
    outFs = (!opts.empty() && !opts[0].isEmpty()) ? opts[0].toScalar() : 2.0;
    outOrder = (opts.size() >= 2u && !opts[1].isEmpty())
        ? argcheck::expectedPositiveInteger(
              argcheck::expectedReal(opts[1], 4, "order", fn), 4, "order", fn)
        : 8;
    if (outOrder < 1)
        throw Error(keel::format("{}: order must be >= 1", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badOrder", fn));
    if (!(outFlo < outFhi))
        throw Error(keel::format("{}: low cutoff must be < high cutoff", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badCutoff", fn));
}

} // namespace

Value sosfilt(const Value &sos, const Value &x, const Value &dim, keel::Allocator *mr)
{
    keel::unused(dim);
    Value sosD;
    const auto sosMat = prepareSos(sos, sosD, "sosfilt", mr);
    if (!isFloatType(x.type())) {
        throw Error(keel::format("sosfilt: signal x must have floating point precision (got a {} {} array)",
                                 x.shapeString(), mtypeName(x.type())),
                    0, 0, "sosfilt", "", "numkit:sosfilt:xType");
    }

    const bool anySingle = (sos.type() == ValueType::SINGLE) || (x.type() == ValueType::SINGLE)
        || (x.type() == ValueType::COMPLEX_SINGLE);
    if (x.isComplex()) {
        if (x.isEmpty()) return createLike(x, anySingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX, mr);
        const keel::usize n = x.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value xr = createLike(x, ValueType::DOUBLE, scratch.allocator());
        Value xi = createLike(x, ValueType::DOUBLE, scratch.allocator());
        stem::signal::deinterleave_complex(
            x.viewComplex(scratch), {xr.doubleDataMut(), n}, {xi.doubleDataMut(), n});
        Value yr = sosfilt(sosD, xr, Value(), scratch.allocator());
        Value yi = sosfilt(sosD, xi, Value(), scratch.allocator());
        Value out = createLike(x, ValueType::COMPLEX, mr);
        stem::signal::interleave_complex(
            {yr.doubleData(), n}, {yi.doubleData(), n}, {out.complexDataMut(), n});
        return numkit::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
    }

    if (x.isEmpty())
        return createLike(x, anySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value xD = numkit::widenSingleToDouble(x, mr);
    Value out = createLike(x, ValueType::DOUBLE, mr);
    if (xD.dims().isVector()) {
        const keel::usize n = xD.numel();
        keel::discard(stem::signal::sosfilt(sosMat, {xD.doubleData(), n}, {out.doubleDataMut(), n}, mr));
        return numkit::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
    }
    const keel::usize r = xD.dims().rows(), c = xD.dims().cols();
    keel::discard(stem::signal::sosfilt_cols(
        sosMat, keel::MatRef<keel::f64>({xD.doubleData(), r * c}, r, c),
        keel::MutMatRef<keel::f64>({out.doubleDataMut(), r * c}, r, c), mr));
    return numkit::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
}

Value sosfiltfilt(const Value &sos, const Value &x, keel::Allocator *mr)
{
    Value sosD;
    const auto sosMat = prepareSos(sos, sosD, "sosfiltfilt", mr);
    if (x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE) {
        throw Error(keel::format("sosfiltfilt: signal x must have floating point precision (got a {} {} array)",
                                 x.shapeString(), mtypeName(x.type())),
                    0, 0, "sosfiltfilt", "", "numkit:sosfiltfilt:xType");
    }

    const bool anySingle = (sos.type() == ValueType::SINGLE) || (x.type() == ValueType::SINGLE);
    if (x.isEmpty())
        return createLike(x, anySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value xD = numkit::widenSingleToDouble(x, mr);
    Value out = createLike(x, ValueType::DOUBLE, mr);
    if (xD.dims().isVector()) {
        const keel::usize n = xD.numel();
        keel::discard(stem::signal::sosfiltfilt(sosMat, {xD.doubleData(), n}, {out.doubleDataMut(), n}, mr));
        return numkit::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
    }
    const keel::usize r = xD.dims().rows(), c = xD.dims().cols();
    keel::discard(stem::signal::sosfiltfilt_cols(
        sosMat, keel::MatRef<keel::f64>({xD.doubleData(), r * c}, r, c),
        keel::MutMatRef<keel::f64>({out.doubleDataMut(), r * c}, r, c), mr));
    return numkit::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
}

Value lowpass(const Value &x, const Value &fpass, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::f64 fp = 0.0, fs = 2.0;
    keel::i32 order = 8;
    parseLowHighSpec(fpass, opts, "lowpass", fp, fs, order);
    if (order < 1) throw Error("lowpass: order must be >= 1", 0, 0, "lowpass", "", "numkit:lowpass:badOrder");
    const keel::f64 wp = normaliseCutoff(fp, fs, "lowpass");
    return runSpecEllipSos(x, Value::scalar(wp, mr), "low", order, mr);
}

Value highpass(const Value &x, const Value &fpass, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::f64 fp = 0.0, fs = 2.0;
    keel::i32 order = 8;
    parseLowHighSpec(fpass, opts, "highpass", fp, fs, order);
    if (order < 1) throw Error("highpass: order must be >= 1", 0, 0, "highpass", "", "numkit:highpass:badOrder");
    const keel::f64 wp = normaliseCutoff(fp, fs, "highpass");
    return runSpecEllipSos(x, Value::scalar(wp, mr), "high", order, mr);
}

Value bandpass(const Value &x, const Value &fpass, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::f64 flo = 0.0, fhi = 0.0, fs = 2.0;
    keel::i32 order = 8;
    parseBandSpec(fpass, opts, "bandpass", flo, fhi, fs, order, mr);
    const keel::f64 wlo = normaliseCutoff(flo, fs, "bandpass");
    const keel::f64 whi = normaliseCutoff(fhi, fs, "bandpass");
    return runSpecEllipSos(x, pairWn(wlo, whi, mr), "bandpass", order, mr);
}

Value bandstop(const Value &x, const Value &fstop, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::f64 flo = 0.0, fhi = 0.0, fs = 2.0;
    keel::i32 order = 8;
    parseBandSpec(fstop, opts, "bandstop", flo, fhi, fs, order, mr);
    const keel::f64 wlo = normaliseCutoff(flo, fs, "bandstop");
    const keel::f64 whi = normaliseCutoff(fhi, fs, "bandstop");
    return runSpecEllipSos(x, pairWn(wlo, whi, mr), "stop", order, mr);
}

} // namespace numkit::signal
