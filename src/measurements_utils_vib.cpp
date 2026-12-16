// src/measurements_utils_vib.cpp — Sequence period, ZCR, CUSUM, signal stats & vibration analysis.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/vecdim.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

keel::i32 parseSignalDim(const Value &dimVal, const Value &x, keel::StringRef fn)
{
    const keel::i32 dim = (!dimVal.isUnset() && !dimVal.isEmpty()) ? argcheck::dimArg(dimVal, fn) : 0;
    return numkit::resolveDim(x, dim, fn);
}

Value magWorkIfComplex(const Value &x, keel::ArenaTemp &scratch)
{
    if (!x.isComplex()) return x;
    Value work = numkit::createForDimsUninit(x.dims(), ValueType::DOUBLE, scratch.allocator());
    stem::signal::complex_abs(coerce::viewComplex(x, scratch), {work.dataMut<keel::f64>(), work.numel()});
    return work;
}

bool matchTextCi(const Value &v, keel::StringRef lit)
{
    return v.isText() && v.toString().equals_ignore_ascii_case(lit);
}

} // namespace

void seqperiod(const Value &x, const Value &tolVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "seqperiod");
    const keel::f64 tol = (!tolVal.isUnset() && !tolVal.isEmpty()) ? tolVal.toScalar() : 1e-10;
    const keel::usize N = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.dims().isVector()) {
        if (N == 0u) {
            outs[0] = Value::scalar(0.0, mr);
            if (outs.size() > 1u) outs[1] = Value::scalar(0.0, mr);
            return;
        }
        const keel::usize period = stem::signal::seqperiod(coerce::viewDouble(x, scratch), tol);
        outs[0] = Value::scalar(keel::as<keel::f64>(period), mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(keel::as<keel::f64>(N) / keel::as<keel::f64>(period), mr);
        return;
    }
    const keel::usize M = x.dims().dim(0u);
    const keel::usize C = (M > 0u) ? (N / M) : x.dims().cols();
    const Dims outDims = x.dims().withDim(0u, 1u);
    Value pOut = numkit::createForDims(outDims, ValueType::DOUBLE, mr);
    Value numOut = (outs.size() > 1u) ? numkit::createForDims(outDims, ValueType::DOUBLE, mr)
                                      : Value::matrix(1u, C, ValueType::DOUBLE, scratch.allocator());
    if (C > 0u) {
        const auto xv = coerce::viewDouble(x, scratch);
        keel::discard(stem::signal::seqperiod_cols(
            {xv, M, C}, tol, {pOut.dataMut<keel::f64>(), C}, {numOut.dataMut<keel::f64>(), C}));
    }
    outs[0] = keel::move(pOut);
    if (outs.size() > 1u) outs[1] = keel::move(numOut);
}

void zerocrossrate(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "zerocrossrate");
    argcheck::requireRealFloat(x, "zerocrossrate", "x", 1);

    const bool isVec = x.dims().isVector();
    const keel::usize M = isVec ? x.numel() : x.dims().rows();
    const keel::usize C = isVec ? 1u : ((M > 0u) ? (x.numel() / M) : x.dims().cols());

    stem::signal::ZeroCrossRateOptions zopt;
    zopt.window_length = M;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 initScalar = 0.0;
    keel::ArrayRef<keel::f64> initRef;

    if (!opts.empty() && !opts[0].isUnset() && !opts[0].isEmpty() && !opts[0].isText()) {
        if (opts.size() > 1u)
            throw Error("zerocrossrate: too many positional arguments", 0, 0, "zerocrossrate", "", "numkit:zerocrossrate:TooManyInputs");
        zopt.level = argcheck::expectedReal(opts[0], 2, "level", "zerocrossrate");
        initScalar = zopt.level;
        initRef = {&initScalar, 1u};
    } else if (!opts.empty()) {
        static constexpr argcheck::EnumChoice<stem::signal::ZeroCrossMethod> kMethod[] = {
            {"difference", stem::signal::ZeroCrossMethod::Difference},
            {"comparison", stem::signal::ZeroCrossMethod::Comparison},
        };
        static constexpr argcheck::EnumChoice<stem::signal::ZeroCrossEdge> kEdge[] = {
            {"both",    stem::signal::ZeroCrossEdge::Both},
            {"rising",  stem::signal::ZeroCrossEdge::Rising},
            {"falling", stem::signal::ZeroCrossEdge::Falling},
        };
        Value initVal;
        keel::i32 winLen = keel::as<keel::i32>(M);
        keel::i32 ovLen = 0;
        argcheck::ArgParser ap(opts, "zerocrossrate", 2u);
        ap.parse(
            argcheck::optEnum(zopt.method, "Method", kMethod),
            argcheck::optEnum(zopt.edge, "TransitionEdge", kEdge),
            argcheck::optReal(zopt.level, "Level"),
            argcheck::optReal(zopt.threshold, "Threshold", 0.0, 1e300, true, false),
            argcheck::optValue(initVal, "InitialState"),
            argcheck::optInt(winLen, "WindowLength", 1.0),
            argcheck::optInt(ovLen, "OverlapLength", 0.0));
        zopt.window_length = keel::as<keel::usize>(winLen);
        zopt.overlap_length = keel::as<keel::usize>(ovLen);
        if (!initVal.isUnset() && !initVal.isEmpty()) {
            argcheck::requireRealFloat(initVal, "zerocrossrate", "InitialState", 0);
            initRef = coerce::viewDouble(initVal, scratch);
        }
    }
    zopt.initial_state = initRef;

    if (M == 0u || C == 0u) {
        outs[0] = Value::matrix(0u, C, ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, C, ValueType::DOUBLE, mr);
        return;
    }
    if (zopt.window_length == 0u || zopt.window_length > M || zopt.overlap_length >= zopt.window_length)
        throw Error("zerocrossrate: invalid WindowLength or OverlapLength",
                    0, 0, "zerocrossrate", "", "numkit:zerocrossrate:badWindow");

    const keel::usize hop = zopt.window_length - zopt.overlap_length;
    const keel::usize frames = (M - zopt.window_length) / hop + 1u;
    Value rOut = Value::matrix(frames, C, ValueType::DOUBLE, mr);
    Value cOut = (outs.size() > 1u) ? Value::matrix(frames, C, ValueType::DOUBLE, mr)
                                    : Value::matrix(frames, C, ValueType::DOUBLE, scratch.allocator());
    const auto xv = coerce::viewDouble(x, scratch);
    const keel::Error err = stem::signal::zerocrossrate_cols(
        {xv, M, C}, zopt,
        {keel::MutArrayRef<keel::f64>(rOut.dataMut<keel::f64>(), frames * C), frames, C},
        {keel::MutArrayRef<keel::f64>(cOut.dataMut<keel::f64>(), frames * C), frames, C},
        scratch.allocator());
    if (!err.is_ok())
        throw Error("zerocrossrate: invalid options or signal", 0, 0, "zerocrossrate", "", "numkit:zerocrossrate:failed");
    outs[0] = keel::move(rOut);
    if (outs.size() > 1u) outs[1] = keel::move(cOut);
}

void cusum(const Value &x, const Value &climitVal, const Value &mshiftVal,
           const Value &tmeanVal, const Value &tdevVal, const Value &opt6,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4u, "cusum");
    argcheck::requireRealFloat(x, "cusum", "x", 1);

    const Value *pos[5]{};
    keel::usize nPos = 0u;
    bool reportAll = false;
    auto pushArg = [&](const Value &v) {
        if (v.isUnset()) return;
        if (v.isText()) {
            if (matchTextCi(v, "all")) { reportAll = true; return; }
            throw Error("cusum: unknown string flag", 0, 0, "cusum", "", "numkit:cusum:badFlag");
        }
        if (reportAll)
            throw Error("cusum: numeric argument not allowed after 'all'", 0, 0, "cusum", "", "numkit:cusum:arity");
        pos[nPos++] = &v;
    };
    pushArg(climitVal); pushArg(mshiftVal); pushArg(tmeanVal); pushArg(tdevVal); pushArg(opt6);
    if (nPos > 4u)
        throw Error("cusum: too many numeric input arguments", 0, 0, "cusum", "", "numkit:cusum:arity");

    const keel::f64 climit = (nPos >= 1u && !pos[0]->isEmpty()) ? argcheck::expectedReal(*pos[0], 2, "climit", "cusum") : 5.0;
    const keel::f64 mshift = (nPos >= 2u && !pos[1]->isEmpty()) ? argcheck::expectedReal(*pos[1], 3, "mshift", "cusum") : 1.0;
    const keel::Optional<keel::f64> tmean = (nPos >= 3u && !pos[2]->isEmpty())
        ? keel::Optional<keel::f64>(argcheck::expectedReal(*pos[2], 4, "tmean", "cusum")) : keel::kNullOpt;
    const keel::Optional<keel::f64> tdev = (nPos >= 4u && !pos[3]->isEmpty())
        ? keel::Optional<keel::f64>(argcheck::expectedReal(*pos[3], 5, "tdev", "cusum")) : keel::kNullOpt;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const auto res = stem::signal::cusum_ext(xv, climit, mshift, tmean, tdev, reportAll, scratch.allocator());
    if (!res.is_ok())
        throw Error("cusum: invalid parameters", 0, 0, "cusum", "", "numkit:cusum:badParam");

    outs[0] = res->iupper.empty() ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
                                  : fromCol(res->iupper.as_ref(), mr);
    if (outs.size() > 1u)
        outs[1] = res->ilower.empty() ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
                                      : fromCol(res->ilower.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = fromCol(res->uppersum.as_ref(), mr);
    if (outs.size() > 3u) outs[3] = fromCol(res->lowersum.as_ref(), mr);
}

[[nodiscard]] bool parseRmsNanFlag(const Value &v, bool &omitNan)
{
    if (!v.isText()) return false;
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s.as_ref() == "omitnan" || s.as_ref() == "omitmissing") { omitNan = true; return true; }
    if (s.as_ref() == "includenan" || s.as_ref() == "includemissing") { omitNan = false; return true; }
    return false;
}

Value rms(const Value &x, const Value &dim, const Value &nanflag, keel::Allocator *mr)
{
    bool omitNan = false;
    keel::i32 scalarDim = 0;
    vecdim::DimSet vecdimSet;
    bool hasDimArg = (!dim.isUnset() && !dim.isEmpty());
    if (hasDimArg) {
        if (dim.isText() && parseRmsNanFlag(dim, omitNan)) {
            if (!nanflag.isUnset())
                throw Error("rms: too many or duplicated nanflag arguments",
                            0, 0, "rms", "", "numkit:rms:badFlag");
        } else {
            vecdim::parseDimSlot(x, dim, "rms", scalarDim, vecdimSet);
        }
    }
    if (!nanflag.isUnset() && !nanflag.isEmpty()) {
        if (!parseRmsNanFlag(nanflag, omitNan))
            throw Error("rms: unknown missing-value flag (expected 'omitnan' or 'includenan')",
                        0, 0, "rms", "", "numkit:rms:badFlag");
    }

    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value work = x;
    if (x.isComplex()) {
        work = numkit::createForDimsUninit(x.dims(), ValueType::DOUBLE, scratch.allocator());
        const auto zv = coerce::viewComplex(x, scratch);
        keel::transform(zv, [](keel::c64 z) noexcept { return keel::abs(z); },
                        keel::MutArrayRef<keel::f64>(work.dataMut<keel::f64>(), work.numel()));
    }

    auto reduceOne = [&](const Value &in, keel::i32 d, keel::Allocator *outMr) {
        if (in.isEmpty())
            return numkit::emptyReductionResult(in, d, ValueType::DOUBLE, keel::kNaN, outMr);
        return numkit::applyAlongDim(in, numkit::resolveDim(in, d, "rms"),
            [omitNan](keel::usize, keel::f64 *slice, keel::usize n) {
                const keel::usize effN = omitNan ? numkit::compactNonNan(slice, n) : n;
                return stem::signal::slice_rms(keel::ArrayRef<keel::f64>(slice, effN));
            }, outMr);
    };

    Value out;
    if (!vecdimSet.empty()) {
        if (vecdim::coversAllDims(vecdimSet, work)) {
            Value flat = (work.numel() == 0u) ? Value::matrix(1u, 0u, ValueType::DOUBLE, scratch.allocator())
                                              : orientVector(numkit::coerce::toDoubleValue(work, scratch.allocator()), false, scratch.allocator());
            out = reduceOne(flat, 2, mr);
        } else if (work.isEmpty()) {
            const keel::i32 rank = vecdim::realRank(work);
            keel::Array<keel::usize> shape(keel::as<keel::usize>(rank), scratch.allocator());
            keel::iota(shape.begin(), shape.end(), keel::usize{0u});
            keel::transform(shape.as_ref(), [&](keel::usize i) noexcept {
                const keel::i32 ax = keel::as<keel::i32>(i + 1u);
                const bool listed = keel::any_of(vecdimSet.as_ref(), [ax](keel::i32 d) noexcept { return d == ax; });
                return listed ? keel::usize{1u} : (i < keel::as<keel::usize>(work.dims().ndim()) ? work.dims().dim(keel::as<keel::i32>(i)) : keel::usize{1u});
            }, shape.as_mut_ref());
            out = numkit::createForDims(Dims(shape.data(), rank), ValueType::DOUBLE, mr);
            keel::fill_n(out.dataMut<keel::f64>(), out.numel(), keel::kNaN);
        } else {
            Value collapsed = vecdim::collapseDims(work, vecdimSet, scratch.allocator());
            out = vecdim::expandReduced(reduceOne(collapsed, collapsed.dims().ndim(), scratch.allocator()),
                                        work, vecdimSet, mr);
        }
    } else {
        out = reduceOne(work, scalarDim, mr);
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), isSingle, mr);
}

Value rssq(const Value &x, const Value &dim, keel::Allocator *mr)
{
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value work = magWorkIfComplex(x, scratch);
    Value out = numkit::applyAlongDim(work, parseSignalDim(dim, work, "rssq"),
        [](keel::usize, const keel::f64 *slice, keel::usize n) {
            return stem::signal::slice_rssq(keel::ArrayRef<keel::f64>(slice, n));
        }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), isSingle, mr);
}

Value peak2peak(const Value &x, const Value &dim, keel::Allocator *mr)
{
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    Value out = numkit::applyAlongDim(x, parseSignalDim(dim, x, "peak2peak"),
        [](keel::usize, const keel::f64 *slice, keel::usize n) {
            return stem::signal::slice_peak2peak(keel::ArrayRef<keel::f64>(slice, n));
        }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), isSingle, mr);
}

Value peak2rms(const Value &x, const Value &dim, keel::Allocator *mr)
{
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value work = magWorkIfComplex(x, scratch);
    Value out = numkit::applyAlongDim(work, parseSignalDim(dim, work, "peak2rms"),
        [](keel::usize, const keel::f64 *slice, keel::usize n) {
            return stem::signal::slice_peak2rms(keel::ArrayRef<keel::f64>(slice, n));
        }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), isSingle, mr);
}

void envspectrum(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 8u, "envspectrum");
    argcheck::checkNargout(outs.size(), 4u, "envspectrum");
    argcheck::requireRealFloat(x, "envspectrum", "x", 1);

    argcheck::ArgParser ap(opts, "envspectrum", 2u);
    keel::f64 fs = 0.0;
    if (const Value *fsArg = ap.consumePositionalNonText(); fsArg && !fsArg->isEmpty()) {
        fs = argcheck::expectedReal(*fsArg, 2, "fs", "envspectrum");
        argcheck::expectedPositive(fs, 2, "fs", "envspectrum");
    }

    static constexpr argcheck::EnumChoice<stem::signal::EnvSpectrumMethod> kMethods[] = {
        {"demod", stem::signal::EnvSpectrumMethod::Demod},
        {"hilbert", stem::signal::EnvSpectrumMethod::Hilbert},
    };
    stem::signal::EnvSpectrumOptions envOpts;
    envOpts.fs = fs;
    Value bandVal;
    ap.parse(
        argcheck::optEnum(envOpts.method, "Method", kMethods),
        argcheck::optValue(bandVal, "Band"),
        argcheck::optInt(envOpts.filter_order, "FilterOrder", 1.0));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!bandVal.isUnset() && !bandVal.isEmpty()) {
        argcheck::requireRealFloat(bandVal, "envspectrum", "Band", 0);
        if (bandVal.numel() != 2u)
            throw Error("envspectrum: Band must be a 2-element vector [f1, f2]",
                        0, 0, "envspectrum", "", "numkit:envspectrum:badBand");
        const auto bv = coerce::viewDouble(bandVal, scratch);
        const keel::f64 fsEff = (fs > 0.0) ? fs : 1.0;
        if (!keel::is_finite(bv[0]) || !keel::is_finite(bv[1]) ||
            bv[0] < 0.0 || !(bv[0] < bv[1]) || bv[1] > 0.5 * fsEff)
            throw Error("envspectrum: Band [f1, f2] must satisfy 0 <= f1 < f2 <= fs/2",
                        0, 0, "envspectrum", "", "numkit:envspectrum:badBand");
        envOpts.band_lo = bv[0];
        envOpts.band_hi = bv[1];
    }

    const auto res = stem::signal::envspectrum_full(coerce::viewDouble(x, scratch), envOpts, scratch.allocator());
    if (!res.is_ok())
        throw Error("envspectrum: computation failed", 0, 0, "envspectrum", "", "numkit:envspectrum:failed");

    outs[0] = fromCol(res->es.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromCol(res->f.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = fromCol(res->env.as_ref(), mr);
    if (outs.size() > 3u) outs[3] = fromCol(res->t.as_ref(), mr);
}

void tachorpm(const Value &x, const Value &fsVal, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 12u, "tachorpm");
    argcheck::checkNargout(outs.size(), 3u, "tachorpm");
    argcheck::requireRealFloat(x, "tachorpm", "x", 1);
    const keel::f64 fs = argcheck::expectedReal(fsVal, 2, "fs", "tachorpm");
    argcheck::expectedPositive(fs, 2, "fs", "tachorpm");

    static constexpr argcheck::EnumChoice<stem::signal::TachoFitType> kFitTypes[] = {
        {"smooth", stem::signal::TachoFitType::Smooth},
        {"linear", stem::signal::TachoFitType::Linear},
    };
    stem::signal::TachoRpmOptions topts;
    topts.output_fs = fs;
    Value stVal;
    argcheck::ArgParser ap(opts, "tachorpm", 3u);
    ap.parse(
        argcheck::optReal(topts.ppr, "PulsesPerRev", 0.0, 1e300, false, true),
        argcheck::optValue(stVal, "StateLevels"),
        argcheck::optReal(topts.output_fs, "OutputFs", 0.0, 1e300, false, true),
        argcheck::optEnum(topts.fit_type, "FitType", kFitTypes),
        argcheck::optInt(topts.fit_points, "FitPoints", 2.0));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!stVal.isUnset() && !stVal.isEmpty()) {
        argcheck::requireRealFloat(stVal, "tachorpm", "StateLevels", 0);
        if (stVal.numel() != 2u || !stVal.dims().isVector())
            throw Error("tachorpm: StateLevels must be [low high]", 0, 0, "tachorpm", "", "numkit:tachorpm:badStateLevels");
        const auto sv = coerce::viewDouble(stVal, scratch);
        if (!keel::is_finite(sv[0]) || !keel::is_finite(sv[1]) || !(sv[0] < sv[1]))
            throw Error("tachorpm: StateLevels must satisfy low < high", 0, 0, "tachorpm", "", "numkit:tachorpm:badStateLevels");
        topts.has_state_levels = true;
        topts.low = sv[0];
        topts.high = sv[1];
    }

    const auto res = stem::signal::tachorpm_full(coerce::viewDouble(x, scratch), fs, topts, scratch.allocator());
    if (!res.is_ok())
        throw Error("tachorpm: invalid parameters or insufficient pulses", 0, 0, "tachorpm", "", "numkit:tachorpm:failed");
    outs[0] = fromCol(res->rpm.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromCol(res->time.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = fromCol(res->tp.as_ref(), mr);
}

void rainflow(const Value &c, const Value &arg2, const Value &arg3,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 5u, "rainflow");
    argcheck::requireRealFloat(c, "rainflow", "c", 1);
    if (!c.dims().isVector() || c.numel() < 3u)
        throw Error("rainflow: input must be a vector with at least 3 elements",
                    0, 0, "rainflow", "", "numkit:rainflow:tooShort");

    keel::f64 fs = 0.0;
    keel::ArrayRef<keel::f64> tv;
    bool isExt = false;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (!arg2.isUnset() && !arg2.isEmpty()) {
        if (arg2.isText()) {
            if (!matchTextCi(arg2, "ext") || (!arg3.isUnset() && !arg3.isEmpty()))
                throw Error("rainflow: invalid option", 0, 0, "rainflow", "", "numkit:rainflow:badOption");
            isExt = true;
        } else {
            argcheck::requireRealFloat(arg2, "rainflow", "fs", 2);
            if (arg2.numel() == 1u) {
                fs = arg2.toScalar();
                if (!keel::is_finite(fs) || !(fs > 0.0))
                    throw Error("rainflow: Fs must be positive", 0, 0, "rainflow", "", "numkit:rainflow:badFs");
            } else {
                if (!arg2.dims().isVector() || arg2.numel() != c.numel())
                    throw Error("rainflow: time vector length must match signal", 0, 0, "rainflow", "", "numkit:rainflow:badTime");
                tv = coerce::viewDouble(arg2, scratch);
            }
            if (!arg3.isUnset() && !arg3.isEmpty()) {
                if (!matchTextCi(arg3, "ext"))
                    throw Error("rainflow: expected 'ext'", 0, 0, "rainflow", "", "numkit:rainflow:badOption");
                isExt = true;
            }
        }
    } else if (!arg3.isUnset() && !arg3.isEmpty()) {
        if (!matchTextCi(arg3, "ext"))
            throw Error("rainflow: expected 'ext'", 0, 0, "rainflow", "", "numkit:rainflow:badOption");
        isExt = true;
    }

    const auto res = stem::signal::rainflow_full(
        coerce::viewDouble(c, scratch), fs, tv, isExt, outs.size() >= 2u, scratch.allocator());
    if (!res.is_ok())
        throw Error("rainflow: invalid input data", 0, 0, "rainflow", "", "numkit:rainflow:failed");

    Value cOut = Value::matrix(res->num_cycles, 5u, ValueType::DOUBLE, mr);
    if (res->num_cycles > 0u) keel::copy_n(res->cycles.data(), res->num_cycles * 5u, cOut.dataMut<keel::f64>());
    outs[0] = keel::move(cOut);
    if (outs.size() > 1u) {
        Value rmOut = Value::matrix(res->rm_rows, res->rm_cols, ValueType::DOUBLE, mr);
        if (!res->rm.empty()) keel::copy_n(res->rm.data(), res->rm.size(), rmOut.dataMut<keel::f64>());
        outs[1] = keel::move(rmOut);
    }
    if (outs.size() > 2u) outs[2] = fromCol(res->rmr.as_ref(), mr);
    if (outs.size() > 3u) outs[3] = fromCol(res->rmm.as_ref(), mr);
    if (outs.size() > 4u) outs[4] = fromCol(res->idx.as_ref(), mr);
}

void tsa(const Value &x, const Value &fsVal, const Value &tpulse, keel::ArrayRef<Value> opts,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 11u, "tsa");
    argcheck::checkNargout(outs.size(), 4u, "tsa");
    argcheck::requireRealFloat(x, "tsa", "x", 1);
    argcheck::requireRealFloat(fsVal, "tsa", "fs", 2);
    argcheck::requireRealFloat(tpulse, "tsa", "tpulse", 3);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 fs = 0.0;
    keel::ArrayRef<keel::f64> tIn;
    if (fsVal.numel() == 1u) {
        fs = argcheck::expectedReal(fsVal, 2, "fs", "tsa");
        argcheck::expectedPositive(fs, 2, "fs", "tsa");
    } else {
        if (!fsVal.dims().isVector() || fsVal.numel() != x.numel())
            throw Error("tsa: time vector length must match x", 0, 0, "tsa", "", "numkit:tsa:badTime");
        tIn = coerce::viewDouble(fsVal, scratch);
    }

    static constexpr argcheck::EnumChoice<stem::signal::TsaMethod> kMethods[] = {
        {"linear", stem::signal::TsaMethod::Linear},
        {"pchip",  stem::signal::TsaMethod::Pchip},
        {"spline", stem::signal::TsaMethod::Spline},
        {"cubic",  stem::signal::TsaMethod::Cubic},
        {"fft",    stem::signal::TsaMethod::Fft},
    };
    stem::signal::TsaOptions topts;
    argcheck::ArgParser ap(opts, "tsa", 4u);
    ap.parse(
        argcheck::optEnum(topts.method, "Method", kMethods),
        argcheck::optInt(topts.num_rotations, "NumRotations", 1.0),
        argcheck::optReal(topts.pulses_per_rot, "PulsesPerRotation", 0.0, 1e300, false, true),
        argcheck::optInt(topts.resample_factor, "ResampleFactor", 1.0));

    const auto res = stem::signal::tsa_full(
        coerce::viewDouble(x, scratch), tIn, fs, coerce::viewDouble(tpulse, scratch), topts, scratch.allocator());
    if (!res.is_ok())
        throw Error("tsa: computation failed", 0, 0, "tsa", "", "numkit:tsa:failed");
    outs[0] = fromCol(res->avg.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromCol(res->time.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = fromCol(res->phase.as_ref(), mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(res->rpm, mr);
}

} // namespace numkit::signal
