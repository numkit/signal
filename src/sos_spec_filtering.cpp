// src/sos_spec_filtering.cpp — sosfilt, sosfiltfilt, lowpass, highpass, bandpass, bandstop.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/coercions.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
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

    sosD = numkit::coerce::widenSingleToDouble(sos, mr);
    const keel::usize L = sosD.dims().rows();
    keel::MatRef<keel::f64> sosMat(keel::ArrayRef<keel::f64>(sosD.data<keel::f64>(), L * 6u), L, 6u);
    if (stem::signal::sos_has_zero_a0(sosMat))
        throw Error(keel::format("{}: section a0 is zero", fn),
                    0, 0, fn, "", keel::format("numkit:{}:zeroLead", fn));
    return sosMat;
}

keel::f64 normaliseCutoff(keel::f64 f, keel::f64 fs, keel::StringRef fn)
{
    if (!keel::is_finite(fs) || !(fs > 0.0))
        throw Error(keel::format("{}: fs must be positive and finite", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badFs", fn));
    const keel::f64 w = 2.0 * f / fs;
    if (!keel::is_finite(f) || !(w > 0.0) || !(w < 1.0))
        throw Error(keel::format("{}: cutoff must be finite and in (0, fs/2)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badCutoff", fn));
    return w;
}

Value runSpecFilterImpl(const Value &x, const Value &fArg, keel::ArrayRef<Value> opts,
                        stem::signal::FilterType ftype, bool isBand, keel::StringRef fn,
                        keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 9u, fn);
    argcheck::requireFloat(x, fn);
    const bool legacyScalar = (!isBand && fArg.isText() && !opts.empty());

    keel::f64 fs = 2.0;
    keel::f64 f1 = 0.0;
    keel::f64 f2 = 0.0;
    stem::signal::SpecFilterOptions sfOpts;
    sfOpts.ftype = ftype;

    if (legacyScalar) {
        f1 = argcheck::expectedReal(opts[0], 3, "fpass", fn);
        normaliseCutoff(f1, fs, fn);
    } else {
        argcheck::ArgParser ap(opts, fn, 3u);
        if (const Value *fsArg = ap.consumePositionalNonText(); fsArg && !fsArg->isEmpty()) {
            fs = argcheck::expectedReal(*fsArg, 3, "fs", fn);
            if (!keel::is_finite(fs) || !(fs > 0.0))
                throw Error(keel::format("{}: fs must be positive", fn), 0, 0, fn, "",
                            keel::format("numkit:{}:badFs", fn));
        }

        if (isBand) {
            if (!fArg.isNumeric() || fArg.isComplex() || fArg.numel() != 2u)
                throw Error(keel::format("{}: passband/stopband must be a 2-element real vector", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badCutoff", fn));
            keel::ArenaTemp sc = keel::get_scratch(mr);
            const auto bv = coerce::viewDouble(fArg, sc);
            f1 = bv[0];
            f2 = bv[1];
            normaliseCutoff(f1, fs, fn);
            normaliseCutoff(f2, fs, fn);
            if (!(f1 < f2))
                throw Error(keel::format("{}: low cutoff must be < high cutoff", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badCutoff", fn));
        } else {
            f1 = argcheck::expectedReal(fArg, 2, "fpass", fn);
            normaliseCutoff(f1, fs, fn);
        }

        static constexpr argcheck::EnumChoice<stem::signal::SpecFilterResp> kResp[] = {
            {"auto", stem::signal::SpecFilterResp::Auto},
            {"fir", stem::signal::SpecFilterResp::Fir},
            {"iir", stem::signal::SpecFilterResp::Iir},
        };
        Value steepVal;
        ap.parse(
            argcheck::optEnum(sfOpts.resp, "ImpulseResponse", kResp),
            argcheck::optValue(steepVal, "Steepness"),
            argcheck::optReal(sfOpts.stopband_atten_db, "StopbandAttenuation", 0.0, 1e9, false, true));

        if (!steepVal.isUnset() && !steepVal.isEmpty()) {
            argcheck::requireRealFloat(steepVal, fn, "Steepness", 0);
            keel::ArenaTemp sc = keel::get_scratch(mr);
            const auto sv = coerce::viewDouble(steepVal, sc);
            if (sv.size() == 1u) {
                sfOpts.steepness1 = sv[0];
                sfOpts.steepness2 = sv[0];
                sfOpts.scalar_steepness = true;
            } else if (isBand && sv.size() == 2u) {
                sfOpts.steepness1 = sv[0];
                sfOpts.steepness2 = sv[1];
                sfOpts.scalar_steepness = false;
            } else {
                throw Error(keel::format("{}: invalid Steepness size", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badSteepness", fn));
            }
            if (!(sfOpts.steepness1 >= 0.5 && sfOpts.steepness1 < 1.0) ||
                !(sfOpts.steepness2 >= 0.5 && sfOpts.steepness2 < 1.0))
                throw Error(keel::format("{}: Steepness must be in [0.5, 1)", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badSteepness", fn));
        }
    }

    sfOpts.fs = fs;
    sfOpts.f1 = f1;
    sfOpts.f2 = f2;

    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    if (x.isEmpty())
        return createLike(x, x.isComplex() ? (isSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
                                           : (isSingle ? ValueType::SINGLE : ValueType::DOUBLE), mr);

    const bool isVec = x.dims().isVector();
    const keel::usize rows = isVec ? x.numel() : x.dims().rows();
    const keel::usize cols = isVec ? 1u : x.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (x.isComplex()) {
        const keel::usize n = x.numel();
        Value xr = createLike(x, ValueType::DOUBLE, scratch.allocator());
        Value xi = createLike(x, ValueType::DOUBLE, scratch.allocator());
        Value yr = createLike(x, ValueType::DOUBLE, scratch.allocator());
        Value yi = createLike(x, ValueType::DOUBLE, scratch.allocator());
        stem::signal::deinterleave_complex(coerce::viewComplex(x, scratch), {xr.dataMut<keel::f64>(), n}, {xi.dataMut<keel::f64>(), n});
        const keel::Error e1 = stem::signal::spec_filter_cols(
            keel::MatRef<keel::f64>({xr.data<keel::f64>(), n}, rows, cols), sfOpts,
            keel::MutMatRef<keel::f64>({yr.dataMut<keel::f64>(), n}, rows, cols), scratch.allocator());
        const keel::Error e2 = stem::signal::spec_filter_cols(
            keel::MatRef<keel::f64>({xi.data<keel::f64>(), n}, rows, cols), sfOpts,
            keel::MutMatRef<keel::f64>({yi.dataMut<keel::f64>(), n}, rows, cols), scratch.allocator());
        if (!e1.is_ok() || !e2.is_ok())
            throw Error(keel::format("{}: filtering failed", fn), 0, 0, fn, "", keel::format("numkit:{}:failed", fn));
        Value out = createLike(x, ValueType::COMPLEX, mr);
        stem::signal::interleave_complex({yr.data<keel::f64>(), n}, {yi.data<keel::f64>(), n}, {out.dataMut<keel::c64>(), n});
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), isSingle, mr);
    }

    Value xD = numkit::coerce::widenSingleToDouble(x, scratch.allocator());
    Value out = createLike(x, ValueType::DOUBLE, mr);
    const keel::Error err = stem::signal::spec_filter_cols(
        keel::MatRef<keel::f64>({xD.data<keel::f64>(), xD.numel()}, rows, cols), sfOpts,
        keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), out.numel()}, rows, cols), scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("{}: filtering failed", fn), 0, 0, fn, "", keel::format("numkit:{}:failed", fn));
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), isSingle, mr);
}

} // namespace

Value sosfilt(const Value &sos, const Value &x, const Value &dim, keel::Allocator *mr)
{
    Value sosD;
    const auto sosMat = prepareSos(sos, sosD, "sosfilt", mr);
    if (!isFloatType(x.type())) {
        throw Error(keel::format("sosfilt: signal x must have floating point precision (got a {} {} array)",
                                 x.dims().toString(), mtypeName(x.type())),
                    0, 0, "sosfilt", "", "numkit:sosfilt:xType");
    }

    keel::i32 dimVal = 0;
    if (!dim.isUnset() && !dim.isEmpty()) {
        dimVal = argcheck::dimArg(dim, "sosfilt");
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
            coerce::viewComplex(x, scratch), {xr.dataMut<keel::f64>(), n}, {xi.dataMut<keel::f64>(), n});
        Value yr = sosfilt(sosD, xr, dim, scratch.allocator());
        Value yi = sosfilt(sosD, xi, dim, scratch.allocator());
        Value out = createLike(x, ValueType::COMPLEX, mr);
        stem::signal::interleave_complex(
            {yr.data<keel::f64>(), n}, {yi.data<keel::f64>(), n}, {out.dataMut<keel::c64>(), n});
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
    }

    if (x.isEmpty())
        return createLike(x, anySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value xD = numkit::coerce::widenSingleToDouble(x, mr);
    Value out = createLike(x, ValueType::DOUBLE, mr);
    const keel::i32 opDim = (dimVal > 0) ? dimVal : xD.dims().firstNonSingletonDim();
    const numkit::BnoExtent bno = numkit::bnoExtentForDim(xD.dims(), opDim);
    keel::discard(stem::signal::sosfilt_bno(
        sosMat, {xD.data<keel::f64>(), xD.numel()}, bno.B, bno.N, bno.O,
        {out.dataMut<keel::f64>(), out.numel()}, mr));
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
}

Value sosfiltfilt(const Value &sos, const Value &x, keel::Allocator *mr)
{
    Value sosD;
    const auto sosMat = prepareSos(sos, sosD, "sosfiltfilt", mr);
    if (x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE) {
        throw Error(keel::format("sosfiltfilt: signal x must have floating point precision (got a {} {} array)",
                                 x.dims().toString(), mtypeName(x.type())),
                    0, 0, "sosfiltfilt", "", "numkit:sosfiltfilt:xType");
    }

    const bool anySingle = (sos.type() == ValueType::SINGLE) || (x.type() == ValueType::SINGLE);
    if (x.isEmpty())
        return createLike(x, anySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value xD = numkit::coerce::widenSingleToDouble(x, mr);
    Value out = createLike(x, ValueType::DOUBLE, mr);
    if (xD.dims().isVector()) {
        const keel::usize n = xD.numel();
        keel::discard(stem::signal::sosfiltfilt(sosMat, {xD.data<keel::f64>(), n}, {out.dataMut<keel::f64>(), n}, mr));
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
    }
    const keel::usize r = xD.dims().rows(), c = xD.dims().cols();
    keel::discard(stem::signal::sosfiltfilt_cols(
        sosMat, keel::MatRef<keel::f64>({xD.data<keel::f64>(), r * c}, r, c),
        keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), r * c}, r, c), mr));
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
}

Value lowpass(const Value &x, const Value &fpass, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSpecFilterImpl(x, fpass, opts, stem::signal::FilterType::Lowpass, false, "lowpass", mr);
}

Value highpass(const Value &x, const Value &fpass, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSpecFilterImpl(x, fpass, opts, stem::signal::FilterType::Highpass, false, "highpass", mr);
}

Value bandpass(const Value &x, const Value &fpass, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSpecFilterImpl(x, fpass, opts, stem::signal::FilterType::Bandpass, true, "bandpass", mr);
}

Value bandstop(const Value &x, const Value &fstop, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSpecFilterImpl(x, fstop, opts, stem::signal::FilterType::Bandstop, true, "bandstop", mr);
}

} // namespace numkit::signal
