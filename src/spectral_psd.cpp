// src/spectral_psd.cpp — Periodogram, Welch, and cross-spectral PSD estimators.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>
#include <stem/specfun.h>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/bits.h>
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

constexpr keel::f64 kDefaultFs = keel::kTau;

keel::usize checkPosIntOpt(const Value &v, keel::i32 pos, keel::StringRef name, keel::StringRef fn)
{
    return keel::as<keel::usize>(
        argcheck::expectedPositiveInteger(argcheck::expectedReal(v, pos, name, fn), pos, name, fn));
}

keel::usize checkNonnegIntOpt(const Value &v, keel::i32 pos, keel::StringRef name, keel::StringRef fn)
{
    const keel::i32 n = argcheck::expectedInteger(argcheck::expectedReal(v, pos, name, fn), pos, name, fn);
    if (n < 0)
        throw Error(keel::format("{}: {} must be non-negative", fn, name),
                    0, 0, fn, "", keel::format("numkit:{}:negative{}", fn, name));
    return keel::as<keel::usize>(n);
}

keel::Array<keel::f64> resolveWelchWindow(const Value &window, keel::usize nx, keel::i32 pos,
                                          keel::StringRef fn, keel::Allocator *alloc)
{
    if (!window.isUnset() && !window.isEmpty()) {
        if (window.numel() == 1u) {
            const keel::usize winLen = checkPosIntOpt(window, pos, "window", fn);
            if (winLen > nx)
                throw Error(keel::format("{}: window length cannot exceed signal length", fn),
                            0, 0, fn, "", keel::format("numkit:{}:windowLength", fn));
            keel::Array<keel::f64> win(winLen, 0.0, alloc);
            stem::signal::hamming(win.as_mut_ref());
            return win;
        }
        if (window.numel() > nx)
            throw Error(keel::format("{}: window length cannot exceed signal length", fn),
                        0, 0, fn, "", keel::format("numkit:{}:windowLength", fn));
        return coerce::toDoubleArray(window, alloc);
    }
    keel::usize winLen = keel::max<keel::usize>(
        1u, keel::as<keel::usize>(keel::floor(keel::as<keel::f64>(nx) / 4.5)));
    if (winLen > nx) winLen = nx;
    keel::Array<keel::f64> win(winLen, 0.0, alloc);
    stem::signal::hamming(win.as_mut_ref());
    return win;
}

Value computeChiSqConf(const Value &pxx, keel::f64 conf, keel::f64 kSeg, bool realInput,
                       bool nfftEven, stem::signal::StftRange range, keel::Allocator *mr)
{
    const keel::usize nf = pxx.dims().rows();
    const keel::usize nCh = pxx.dims().cols();
    const keel::f64 alpha = 1.0 - conf;
    const keel::f64 dfHalf = 0.5 * kSeg;
    const keel::f64 r2Lo = kSeg / stem::specfun::gammaincinv(1.0 - 0.5 * alpha, kSeg);
    const keel::f64 r2Hi = kSeg / stem::specfun::gammaincinv(0.5 * alpha, kSeg);
    const keel::f64 r1Lo = dfHalf / stem::specfun::gammaincinv(1.0 - 0.5 * alpha, dfHalf);
    const keel::f64 r1Hi = dfHalf / stem::specfun::gammaincinv(0.5 * alpha, dfHalf);

    Value out = Value::matrix(nf, 2u * nCh, ValueType::DOUBLE, mr);
    if (nf > 0u && nCh > 0u) {
        stem::signal::psd_conf_interval_scale_cols(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(pxx.data<keel::f64>(), nf * nCh), nf, nCh),
            r1Lo, r1Hi, r2Lo, r2Hi, realInput, nfftEven, range,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nf * 2u * nCh),
                                       nf, 2u * nCh));
    }
    return out;
}

struct WelchCommonArgs {
    Value window;
    keel::usize noverlap = 0u;
    bool hasNoverlap = false;
    keel::usize nfft = 0u;
    const Value *fvecArg = nullptr;
    keel::f64 fs = kDefaultFs;
    keel::f64 conf = 0.95;
    bool hasConf = false;
    bool fOne = false, fTwo = false, fCen = false;
    bool fPsd = false, fPwr = false;
    bool fMax = false, fMin = false;
    bool fMimo = false;
    keel::String estStr;
};

WelchCommonArgs parseWelchCommon(keel::ArrayRef<Value> opts, keel::StringRef fn, keel::usize firstPos,
                                 bool allowFvec, bool allowEst, bool allowMimo)
{
    WelchCommonArgs a;
    argcheck::ArgParser ap(opts, fn, firstPos);
    if (const Value *aWin = ap.consumePositionalNonText(); aWin && !aWin->isEmpty()) a.window = *aWin;
    if (const Value *aNov = ap.consumePositionalNonText(); aNov && !aNov->isEmpty()) {
        a.noverlap = checkNonnegIntOpt(*aNov, keel::as<keel::i32>(firstPos + 1u), "noverlap", fn);
        a.hasNoverlap = true;
    }
    if (const Value *aNf = ap.consumePositionalNonText(); aNf && !aNf->isEmpty()) {
        if (allowFvec && aNf->numel() > 1u) {
            argcheck::requireRealFloat(*aNf, fn, "f", keel::as<keel::i32>(firstPos + 2u));
            a.fvecArg = aNf;
        } else {
            a.nfft = checkPosIntOpt(*aNf, keel::as<keel::i32>(firstPos + 2u), "nfft", fn);
        }
    }
    if (const Value *aFs = ap.consumePositionalNonText(); aFs && !aFs->isEmpty()) {
        a.fs = argcheck::expectedReal(*aFs, keel::as<keel::i32>(firstPos + 3u), "fs", fn);
        argcheck::expectedPositive(a.fs, keel::as<keel::i32>(firstPos + 3u), "fs", fn);
    }

    ap.parse(
        argcheck::optReal(a.conf, "ConfidenceLevel", 0.0, 1.0, false, false).track(a.hasConf),
        argcheck::optFlag(a.fOne, "onesided"),
        argcheck::optFlag(a.fTwo, "twosided"),
        argcheck::optFlag(a.fCen, "centered"),
        argcheck::optFlag(a.fPsd, "psd"),
        argcheck::optFlag(a.fPwr, "power"),
        argcheck::optFlag(a.fMax, "maxhold"),
        argcheck::optFlag(a.fMin, "minhold"),
        argcheck::optFlag(a.fMimo, "mimo"),
        argcheck::optString(a.estStr, "Estimator"));

    if ((a.fMax || a.fMin) && allowEst)
        throw Error(keel::format("{}: unrecognized option", fn), 0, 0, fn, "", keel::format("numkit:{}:badOption", fn));
    if (a.fMimo && !allowMimo)
        throw Error(keel::format("{}: 'mimo' is not supported for this function", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badOption", fn));
    if (!a.estStr.empty() && !allowEst)
        throw Error(keel::format("{}: 'Estimator' is not supported for this function", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badOption", fn));
    return a;
}

stem::signal::StftRange resolveRange(const WelchCommonArgs &a, bool isCplx, bool hasFvec, keel::StringRef fn)
{
    if (isCplx && a.fOne)
        throw Error(keel::format("{}: 'onesided' is invalid for complex inputs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:complexOneSided", fn));
    if (a.fCen) return stem::signal::StftRange::Centered;
    if (a.fTwo) return stem::signal::StftRange::TwoSided;
    if (a.fOne) return stem::signal::StftRange::OneSided;
    return (isCplx || hasFvec) ? stem::signal::StftRange::TwoSided : stem::signal::StftRange::OneSided;
}

void resolveCrossDims(const Value &x, const Value &y, const WelchCommonArgs &a, keel::StringRef fn,
                      keel::ArenaTemp &scratch, keel::Array<keel::f64> &win,
                      keel::usize &nx, keel::usize &mx, keel::usize &py,
                      keel::usize &noverlap, keel::usize &nfftEff, keel::usize &nOut,
                      stem::signal::StftRange &range)
{
    const bool xVec = x.dims().isVector() || x.isScalar();
    const bool yVec = y.dims().isVector() || y.isScalar();
    nx = xVec ? x.numel() : x.dims().rows();
    mx = xVec ? 1u : x.dims().cols();
    const keel::usize ny = yVec ? y.numel() : y.dims().rows();
    py = yVec ? 1u : y.dims().cols();
    if (nx != ny || nx == 0u)
        throw Error(keel::format("{}: x and y must have the same number of samples", fn),
                    0, 0, fn, "", keel::format("numkit:{}:size", fn));
    win = resolveWelchWindow(a.window, nx, 3, fn, scratch.allocator());
    noverlap = a.hasNoverlap ? a.noverlap : (win.size() / 2u);
    if (noverlap >= win.size())
        throw Error(keel::format("{}: noverlap must be strictly less than window length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badOverlap", fn));
    nfftEff = (a.nfft == 0u) ? keel::max<keel::usize>(256u, keel::bit_ceil(win.size())) : a.nfft;
    if (nfftEff < win.size())
        throw Error(keel::format("{}: nfft must be >= window length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badNfft", fn));
    range = resolveRange(a, false, false, fn);
    nOut = (range == stem::signal::StftRange::OneSided) ? (nfftEff / 2u + 1u) : nfftEff;
}

} // namespace

void periodogram(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
                 keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "periodogram");
    argcheck::requireFloat(x, "periodogram", "x", 1);

    argcheck::ArgParser ap(opts, "periodogram", 2u);
    Value window;
    if (const Value *wArg = ap.consumePositionalNonText(); wArg && !wArg->isEmpty()) window = *wArg;
    keel::usize nfft = 0u;
    if (const Value *nArg = ap.consumePositionalNonText(); nArg && !nArg->isEmpty())
        nfft = checkPosIntOpt(*nArg, 3, "nfft", "periodogram");
    keel::f64 fs = kDefaultFs;
    if (const Value *fArg = ap.consumePositionalNonText(); fArg && !fArg->isEmpty()) {
        fs = argcheck::expectedReal(*fArg, 4, "fs", "periodogram");
        argcheck::expectedPositive(fs, 4, "fs", "periodogram");
    }

    keel::f64 conf = 0.95;
    bool fOne = false, fTwo = false, fCen = false, fPsd = false, fPwr = false, fReassign = false;
    ap.parse(
        argcheck::optReal(conf, "ConfidenceLevel", 0.0, 1.0, false, false),
        argcheck::optFlag(fOne, "onesided"),
        argcheck::optFlag(fTwo, "twosided"),
        argcheck::optFlag(fCen, "centered"),
        argcheck::optFlag(fPsd, "psd"),
        argcheck::optFlag(fPwr, "power"),
        argcheck::optFlag(fReassign, "reassigned"));
    keel::unused(fPsd);

    const keel::usize N = x.numel();
    if (!window.isUnset() && !window.isEmpty() && window.numel() != N)
        throw Error("periodogram: window length must match signal length",
                    0, 0, "periodogram", "", "numkit:periodogram:windowLength");

    const bool isCplx = x.isComplex();
    if (isCplx && fOne)
        throw Error("periodogram: 'onesided' is invalid for complex inputs",
                    0, 0, "periodogram", "", "numkit:periodogram:complexOneSided");

    stem::signal::PeriodogramOptions pOpts;
    pOpts.range = fCen
        ? stem::signal::StftRange::Centered
        : ((fTwo || isCplx) ? stem::signal::StftRange::TwoSided : stem::signal::StftRange::OneSided);
    pOpts.spectrum_type = fPwr ? stem::signal::PsdSpectrumType::Power : stem::signal::PsdSpectrumType::Psd;
    pOpts.reassigned = fReassign;

    const keel::usize nfftEff = (nfft == 0u) ? keel::max<keel::usize>(256u, keel::bit_ceil(N)) : nfft;
    const keel::usize nOut = (pOpts.range == stem::signal::StftRange::OneSided) ? (nfftEff / 2u + 1u) : nfftEff;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> winArr(scratch.allocator());
    keel::ArrayRef<keel::f64> winRef;
    if (!window.isUnset() && !window.isEmpty()) {
        winArr = coerce::toDoubleArray(window, scratch.allocator());
        winRef = winArr.as_ref();
    }

    Value Pxx = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    Value F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    Value Pun;
    keel::MutArrayRef<keel::f64> punRef;
    if (fReassign && outs.size() > 2u) {
        Pun = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
        punRef = keel::MutArrayRef<keel::f64>(Pun.dataMut<keel::f64>(), nOut);
    }

    const keel::Error err = isCplx
        ? stem::signal::periodogram_ext(coerce::viewComplex(x, scratch), winRef, nfftEff, fs, pOpts,
                                        {Pxx.dataMut<keel::f64>(), nOut}, {F.dataMut<keel::f64>(), nOut},
                                        punRef, scratch.allocator())
        : stem::signal::periodogram_ext(coerce::viewDouble(x, scratch), winRef, nfftEff, fs, pOpts,
                                        {Pxx.dataMut<keel::f64>(), nOut}, {F.dataMut<keel::f64>(), nOut},
                                        punRef, scratch.allocator());
    if (!err.is_ok())
        throw Error("periodogram: computation failed", 0, 0, "periodogram", "", "numkit:periodogram:failed");

    if (outs.size() > 2u) {
        if (fReassign) {
            outs[2] = keel::move(Pun);
        } else {
            const bool nfftEven = (nfftEff % 2u == 0u);
            outs[2] = computeChiSqConf(Pxx, conf, 1.0, !isCplx, nfftEven, pOpts.range, mr);
        }
    }
    if (outs.size() > 1u) outs[1] = keel::move(F);
    outs[0] = keel::move(Pxx);
}

void pwelch(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 9u, "pwelch");
    argcheck::checkNargout(outs.size(), 3u, "pwelch");
    argcheck::requireFloat(x, "pwelch", "x", 1);

    const WelchCommonArgs a = parseWelchCommon(opts, "pwelch", 2u, true, false, false);
    const bool isVec = x.dims().isVector() || x.isScalar();
    const keel::usize nx = isVec ? x.numel() : x.dims().rows();
    const keel::usize nCh = isVec ? 1u : x.dims().cols();
    const bool isCplx = x.isComplex();
    const bool hasFvec = (a.fvecArg != nullptr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto win = resolveWelchWindow(a.window, nx, 2, "pwelch", scratch.allocator());
    const keel::usize noverlap = a.hasNoverlap ? a.noverlap : (win.size() / 2u);
    if (noverlap >= win.size())
        throw Error("pwelch: noverlap must be strictly less than window length",
                    0, 0, "pwelch", "", "numkit:pwelch:badOverlap");

    stem::signal::WelchOptions wOpts;
    wOpts.range = resolveRange(a, isCplx, hasFvec, "pwelch");
    wOpts.spectrum_type = a.fPwr ? stem::signal::PsdSpectrumType::Power : stem::signal::PsdSpectrumType::Psd;
    wOpts.mode = a.fMax ? stem::signal::WelchEstMode::MaxHold
                        : (a.fMin ? stem::signal::WelchEstMode::MinHold : stem::signal::WelchEstMode::Mean);

    keel::usize nSeg = 0u;
    keel::usize nfftEff = 0u;
    Value Pxx, F;
    if (hasFvec) {
        const auto fv = coerce::viewDouble(*a.fvecArg, scratch);
        const keel::usize nf = fv.size();
        const bool fRowVec = (a.fvecArg->dims().rows() == 1u && a.fvecArg->dims().cols() > 1u);
        const bool pRow = isVec && fRowVec;
        Pxx = Value::matrix(pRow ? 1u : nf, pRow ? nf : nCh, ValueType::DOUBLE, mr);
        F = Value::matrix(fRowVec ? 1u : nf, fRowVec ? nf : 1u, ValueType::DOUBLE, mr);
        keel::copy_n(fv.data(), nf, F.dataMut<keel::f64>());
        keel::MutMatRef<keel::f64> pMat(keel::MutArrayRef<keel::f64>(Pxx.dataMut<keel::f64>(), nf * nCh), nf, nCh);
        const keel::Error err = isCplx
            ? stem::signal::pwelch_fvec(keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), nx, nCh),
                                        win.as_ref(), noverlap, fv, a.fs, wOpts, pMat, &nSeg, scratch.allocator())
            : stem::signal::pwelch_fvec(keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nx, nCh),
                                        win.as_ref(), noverlap, fv, a.fs, wOpts, pMat, &nSeg, scratch.allocator());
        if (!err.is_ok())
            throw Error("pwelch: evaluation failed", 0, 0, "pwelch", "", "numkit:pwelch:failed");
    } else {
        nfftEff = (a.nfft == 0u) ? keel::max<keel::usize>(256u, keel::bit_ceil(win.size())) : a.nfft;
        if (nfftEff < win.size())
            throw Error("pwelch: nfft must be >= window length", 0, 0, "pwelch", "", "numkit:pwelch:badNfft");
        const keel::usize nOut = (wOpts.range == stem::signal::StftRange::OneSided) ? (nfftEff / 2u + 1u) : nfftEff;
        Pxx = Value::matrix(nOut, nCh, ValueType::DOUBLE, mr);
        F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
        keel::MutMatRef<keel::f64> pMat(keel::MutArrayRef<keel::f64>(Pxx.dataMut<keel::f64>(), nOut * nCh), nOut, nCh);
        const keel::Error err = isCplx
            ? stem::signal::pwelch_cols(keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), nx, nCh),
                                        win.as_ref(), noverlap, nfftEff, a.fs, wOpts, pMat,
                                        {F.dataMut<keel::f64>(), nOut}, &nSeg, scratch.allocator())
            : stem::signal::pwelch_cols(keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nx, nCh),
                                        win.as_ref(), noverlap, nfftEff, a.fs, wOpts, pMat,
                                        {F.dataMut<keel::f64>(), nOut}, &nSeg, scratch.allocator());
        if (!err.is_ok())
            throw Error("pwelch: evaluation failed", 0, 0, "pwelch", "", "numkit:pwelch:failed");
    }

    if (outs.size() > 2u) {
        const keel::usize nOut = Pxx.dims().rows();
        const keel::f64 kSeg = keel::as<keel::f64>(keel::max<keel::usize>(nSeg, 1u));
        const bool nfftEven = (!hasFvec) && (nfftEff % 2u == 0u);
        Value pConf = hasFvec
            ? Value::matrix(nOut, 2u * nCh, ValueType::DOUBLE, mr)
            : computeChiSqConf(Pxx, a.conf, kSeg, !isCplx, nfftEven, wOpts.range, mr);
        outs[2] = keel::move(pConf);
    }
    outs[0] = keel::move(Pxx);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

void cpsd(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 8u, "cpsd");
    argcheck::checkNargout(outs.size(), 2u, "cpsd");
    const WelchCommonArgs a = parseWelchCommon(opts, "cpsd", 3u, false, false, true);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> win(scratch.allocator());
    keel::usize nx = 0u, mx = 0u, py = 0u, noverlap = 0u, nfftEff = 0u, nOut = 0u;
    stem::signal::StftRange rng = stem::signal::StftRange::OneSided;
    resolveCrossDims(x, y, a, "cpsd", scratch, win, nx, mx, py, noverlap, nfftEff, nOut, rng);

    const keel::usize nPairs = a.fMimo ? (mx * py) : keel::max(mx, py);
    Value Pxy = a.fMimo
        ? Value::matrix3d(nOut, mx, py, ValueType::COMPLEX, mr)
        : createComplexMatrix(nOut, nPairs, mr);
    Value F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    const keel::Error err = stem::signal::cpsd_ext(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nx, mx),
        keel::MatRef<keel::f64>(coerce::viewDouble(y, scratch), nx, py),
        win.as_ref(), noverlap, nfftEff, a.fs, rng, a.fMimo,
        keel::MutArrayRef<keel::c64>(Pxy.dataMut<keel::c64>(), nOut * nPairs),
        {F.dataMut<keel::f64>(), nOut}, scratch.allocator());
    if (!err.is_ok())
        throw Error("cpsd: computation failed", 0, 0, "cpsd", "", "numkit:cpsd:failed");
    outs[0] = keel::move(Pxy);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

void mscohere(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 8u, "mscohere");
    argcheck::checkNargout(outs.size(), 2u, "mscohere");
    const WelchCommonArgs a = parseWelchCommon(opts, "mscohere", 3u, false, false, true);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> win(scratch.allocator());
    keel::usize nx = 0u, mx = 0u, py = 0u, noverlap = 0u, nfftEff = 0u, nOut = 0u;
    stem::signal::StftRange rng = stem::signal::StftRange::OneSided;
    resolveCrossDims(x, y, a, "mscohere", scratch, win, nx, mx, py, noverlap, nfftEff, nOut, rng);

    const keel::usize nCols = a.fMimo ? py : keel::max(mx, py);
    Value Cxy = Value::matrix(nOut, nCols, ValueType::DOUBLE, mr);
    Value F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    const keel::Error err = stem::signal::mscohere_ext(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nx, mx),
        keel::MatRef<keel::f64>(coerce::viewDouble(y, scratch), nx, py),
        win.as_ref(), noverlap, nfftEff, a.fs, rng, a.fMimo,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Cxy.dataMut<keel::f64>(), nOut * nCols), nOut, nCols),
        {F.dataMut<keel::f64>(), nOut}, scratch.allocator());
    if (!err.is_ok())
        throw Error("mscohere: computation failed", 0, 0, "mscohere", "", "numkit:mscohere:failed");
    outs[0] = keel::move(Cxy);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

void tfestimate(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "tfestimate");
    const WelchCommonArgs a = parseWelchCommon(opts, "tfestimate", 3u, false, true, false);
    stem::signal::TfEstimator est = stem::signal::TfEstimator::H1;
    if (!a.estStr.empty()) {
        if (a.estStr.equals_ignore_ascii_case("h1")) est = stem::signal::TfEstimator::H1;
        else if (a.estStr.equals_ignore_ascii_case("h2")) est = stem::signal::TfEstimator::H2;
        else throw Error(keel::format("tfestimate: 'Estimator' must be 'H1' or 'H2' (got '{}')", a.estStr),
                         0, 0, "tfestimate", "", "numkit:tfestimate:badEstimator");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> win(scratch.allocator());
    keel::usize nx = 0u, mx = 0u, py = 0u, noverlap = 0u, nfftEff = 0u, nOut = 0u;
    stem::signal::StftRange rng = stem::signal::StftRange::OneSided;
    resolveCrossDims(x, y, a, "tfestimate", scratch, win, nx, mx, py, noverlap, nfftEff, nOut, rng);

    const keel::usize nCols = keel::max(mx, py);
    Value Txy = createComplexMatrix(nOut, nCols, mr);
    Value F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    const keel::Error err = stem::signal::tfestimate_ext(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nx, mx),
        keel::MatRef<keel::f64>(coerce::viewDouble(y, scratch), nx, py),
        win.as_ref(), noverlap, nfftEff, a.fs, rng, est,
        keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(Txy.dataMut<keel::c64>(), nOut * nCols), nOut, nCols),
        {F.dataMut<keel::f64>(), nOut}, scratch.allocator());
    if (!err.is_ok())
        throw Error("tfestimate: computation failed", 0, 0, "tfestimate", "", "numkit:tfestimate:failed");
    outs[0] = keel::move(Txy);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

} // namespace numkit::signal
