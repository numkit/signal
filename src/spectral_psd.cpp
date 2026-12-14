// src/spectral_psd.cpp — Periodogram, Welch, cross-spectral & AR/subspace PSD estimators.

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

namespace numkit::signal {

namespace {

constexpr keel::f64 kDefaultFs = keel::kTau;

keel::Array<keel::f64> resolveWelchWindow(const Value &window, keel::usize nx,
                                          keel::Allocator *alloc)
{
    if (!window.isUnset() && !window.isEmpty() && window.numel() > 0u)
        return window.toDoubleArray(alloc);
    keel::usize winLen = keel::max<keel::usize>(
        1u, keel::as<keel::usize>(keel::floor(keel::as<keel::f64>(nx) / 4.5)));
    if (winLen > nx) winLen = nx;
    keel::Array<keel::f64> win(winLen, 0.0, alloc);
    stem::signal::hamming(win.as_mut_ref());
    return win;
}

keel::usize checkPosIntOpt(const Value &v, keel::i32 pos, const char *name, const char *fn)
{
    return keel::as<keel::usize>(
        argcheck::expectedPositiveInteger(argcheck::expectedReal(v, pos, name, fn), pos, name, fn));
}

keel::usize checkNonnegIntOpt(const Value &v, keel::i32 pos, const char *name, const char *fn)
{
    const keel::i32 n = argcheck::expectedInteger(argcheck::expectedReal(v, pos, name, fn), pos, name, fn);
    if (n < 0)
        throw Error(keel::format("{}: {} must be non-negative", fn, name),
                    0, 0, fn, "", keel::format("numkit:{}:negative{}", fn, name));
    return keel::as<keel::usize>(n);
}

Value computePeriodogramConf(const Value &pxx, keel::f64 conf, bool realInput, bool nfftEven,
                             keel::Allocator *mr)
{
    const keel::usize nf = pxx.numel();
    const keel::f64 alpha = 1.0 - conf;
    const keel::f64 qLo = 1.0 - alpha / 2.0;
    const keel::f64 qHi = alpha / 2.0;
    const keel::f64 c2Lo = -2.0 * keel::log(1.0 - qLo);
    const keel::f64 c2Hi = -2.0 * keel::log(1.0 - qHi);
    const keel::f64 eLo = stem::specfun::erfinv(qLo);
    const keel::f64 eHi = stem::specfun::erfinv(qHi);
    const keel::f64 r2Lo = 2.0 / c2Lo, r2Hi = 2.0 / c2Hi;
    const keel::f64 r1Lo = 1.0 / (2.0 * eLo * eLo), r1Hi = 1.0 / (2.0 * eHi * eHi);

    Value out = Value::matrix(nf, 2u, ValueType::DOUBLE, mr);
    if (nf > 0u) {
        stem::signal::psd_conf_interval_scale(
            keel::ArrayRef<keel::f64>(pxx.doubleData(), nf),
            r1Lo, r1Hi, r2Lo, r2Hi, realInput, nfftEven,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nf * 2u), nf, 2u));
    }
    return out;
}

template <typename Fn>
void runPseudospectrum(const Value &x, const Value &pVal, keel::ArrayRef<Value> opts,
                       keel::MutArrayRef<Value> outs, const char *fn, Fn &&kernel,
                       keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, fn);
    argcheck::requireFloat(x, fn, "x", 1);
    const keel::i32 p = argcheck::expectedPositiveInteger(argcheck::expectedReal(pVal, 2, "p", fn), 2, "p", fn);

    argcheck::ArgParser ap(opts, fn, 3u);
    const Value *nfftArg = ap.consumePositionalNonText();
    const Value *fsArg = ap.consumePositionalNonText();
    const keel::i32 nfft = (nfftArg && !nfftArg->isEmpty())
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(*nfftArg, 3, "nfft", fn), 3, "nfft", fn)
        : 256;
    const keel::f64 fs = (fsArg && !fsArg->isEmpty()) ? argcheck::expectedReal(*fsArg, 4, "fs", fn) : kDefaultFs;

    const keel::usize nf = keel::as<keel::usize>(nfft / 2 + 1);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    Value P = Value::matrix(nf, 1u, ValueType::DOUBLE, mr);
    Value F = Value::matrix(nf, 1u, ValueType::DOUBLE, mr);
    keel::discard(kernel(xv, p, nfft, fs,
                 keel::MutArrayRef<keel::f64>(P.doubleDataMut(), nf),
                 keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nf),
                 scratch.allocator()));
    outs[0] = keel::move(P);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

template <typename Fn>
void runArPsd(const Value &x, const Value &orderVal, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, const char *fn, Fn &&kernel,
              keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, fn);
    argcheck::requireFloat(x, fn, "x", 1);
    const keel::i32 p = argcheck::expectedPositiveInteger(argcheck::expectedReal(orderVal, 2, "p", fn), 2, "p", fn);
    if (p < 1)
        throw Error(keel::format("{}: order p must be >= 1", fn), 0, 0, fn, "", "numkit:ar:order");
    if (keel::as<keel::usize>(p) >= x.numel())
        throw Error(keel::format("{}: order p must be < length(x)", fn), 0, 0, fn, "", "numkit:ar:order");

    argcheck::ArgParser ap(opts, fn, 3u);
    const Value *nfftArg = ap.consumePositionalNonText();
    const Value *fsArg = ap.consumePositionalNonText();
    const keel::usize nfft = (nfftArg && !nfftArg->isEmpty()) ? checkPosIntOpt(*nfftArg, 3, "nfft", fn) : 256u;
    keel::unused(fsArg);

    const keel::usize nOut = nfft / 2u + 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    Value Pxx = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    Value F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    keel::discard(kernel(xv, keel::as<keel::usize>(p), nfft,
                 keel::MutArrayRef<keel::f64>(Pxx.doubleDataMut(), nOut),
                 keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nOut),
                 scratch.allocator()));
    outs[0] = keel::move(Pxx);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

void parseWelchArgs(keel::ArrayRef<Value> opts, const char *fn, keel::usize firstPos,
                    Value &window, keel::usize &noverlap, keel::usize &nfft,
                    keel::f64 &fs, bool &twoSided)
{
    argcheck::ArgParser ap(opts, fn, firstPos);
    if (const Value *aWin = ap.consumePositionalNonText(); aWin && !aWin->isEmpty()) window = *aWin;
    if (const Value *aNov = ap.consumePositionalNonText(); aNov && !aNov->isEmpty())
        noverlap = checkNonnegIntOpt(*aNov, keel::as<keel::i32>(firstPos + 1u), "noverlap", fn);
    if (const Value *aNf = ap.consumePositionalNonText(); aNf && !aNf->isEmpty())
        nfft = checkPosIntOpt(*aNf, keel::as<keel::i32>(firstPos + 2u), "nfft", fn);
    if (const Value *aFs = ap.consumePositionalNonText(); aFs && !aFs->isEmpty())
        fs = argcheck::expectedReal(*aFs, keel::as<keel::i32>(firstPos + 3u), "fs", fn);

    bool oneFlag = false, twoFlag = false, cenFlag = false, psdFlag = false, pwrFlag = false;
    ap.parse(
        argcheck::optFlag(oneFlag, "onesided"),
        argcheck::optFlag(twoFlag, "twosided"),
        argcheck::optFlag(cenFlag, "centered"),
        argcheck::optFlag(psdFlag, "psd"),
        argcheck::optFlag(pwrFlag, "power"));
    keel::unused(oneFlag);
    keel::unused(psdFlag);
    keel::unused(pwrFlag);
    if (twoFlag || cenFlag) twoSided = true;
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
    if (const Value *fArg = ap.consumePositionalNonText(); fArg && !fArg->isEmpty())
        fs = argcheck::expectedReal(*fArg, 4, "fs", "periodogram");

    keel::f64 conf = 0.95;
    bool fOne = false, fTwo = false, fCen = false, fPsd = false, fPwr = false;
    ap.parse(
        argcheck::optReal(conf, "ConfidenceLevel", 0.0, 1.0, false, false),
        argcheck::optFlag(fOne, "onesided"),
        argcheck::optFlag(fTwo, "twosided"),
        argcheck::optFlag(fCen, "centered"),
        argcheck::optFlag(fPsd, "psd"),
        argcheck::optFlag(fPwr, "power"));
    keel::unused(fOne);
    keel::unused(fTwo);
    keel::unused(fCen);
    keel::unused(fPsd);
    keel::unused(fPwr);

    const keel::usize N = x.numel();
    const bool isCplx = x.isComplex();
    const keel::usize nfftEff = (nfft == 0u) ? keel::max<keel::usize>(256u, keel::bit_ceil(N)) : nfft;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> winArr(scratch.allocator());
    keel::ArrayRef<keel::f64> winRef;
    if (!window.isEmpty() && window.numel() == N) {
        winArr = window.toDoubleArray(scratch.allocator());
        winRef = winArr.as_ref();
    }

    Value Pxx, F;
    if (isCplx) {
        Pxx = Value::matrix(nfftEff, 1u, ValueType::DOUBLE, mr);
        F = Value::matrix(nfftEff, 1u, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::periodogram(
            x.viewComplex(scratch), winRef, nfftEff, fs,
            keel::MutArrayRef<keel::f64>(Pxx.doubleDataMut(), nfftEff),
            keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nfftEff),
            scratch.allocator()));
    } else {
        const keel::usize nOut = nfftEff / 2u + 1u;
        Pxx = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
        F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::periodogram(
            x.viewDouble(scratch), winRef, nfftEff, fs,
            keel::MutArrayRef<keel::f64>(Pxx.doubleDataMut(), nOut),
            keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nOut),
            scratch.allocator()));
    }

    if (outs.size() > 2u) {
        const bool nfftEven = (nfft == 0u) ? true : (nfft % 2u == 0u);
        outs[2] = computePeriodogramConf(Pxx, conf, !isCplx, nfftEven, mr);
    }
    if (outs.size() > 1u) outs[1] = keel::move(F);
    outs[0] = keel::move(Pxx);
}

void pwelch(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "pwelch");
    argcheck::requireFloat(x, "pwelch", "x", 1);

    Value window;
    keel::usize noverlap = 0u, nfft = 0u;
    keel::f64 fs = kDefaultFs;
    bool twoSided = x.isComplex();
    parseWelchArgs(opts, "pwelch", 2u, window, noverlap, nfft, fs, twoSided);

    const keel::usize nx = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto win = resolveWelchWindow(window, nx, scratch.allocator());
    if (noverlap == 0u) noverlap = win.size() / 2u;
    const keel::usize nfftEff = (nfft == 0u) ? keel::max<keel::usize>(256u, keel::bit_ceil(win.size())) : nfft;

    Value Pxx, F;
    if (x.isComplex()) {
        Pxx = Value::matrix(nfftEff, 1u, ValueType::DOUBLE, mr);
        F = Value::matrix(nfftEff, 1u, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::pwelch(
            x.viewComplex(scratch), win.as_ref(), noverlap, nfftEff, fs,
            keel::MutArrayRef<keel::f64>(Pxx.doubleDataMut(), nfftEff),
            keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nfftEff),
            scratch.allocator()));
    } else {
        const keel::usize nOut = nfftEff / 2u + 1u;
        Pxx = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
        F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::pwelch(
            x.viewDouble(scratch), win.as_ref(), noverlap, nfftEff, fs,
            keel::MutArrayRef<keel::f64>(Pxx.doubleDataMut(), nOut),
            keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nOut),
            scratch.allocator()));
        if (twoSided && nOut > 1u) {
            const keel::usize fullN = (nfft > 0u) ? nfft : ((nOut - 1u) * 2u);
            auto P2 = Value::matrix(fullN, 1u, ValueType::DOUBLE, mr);
            auto F2 = Value::matrix(fullN, 1u, ValueType::DOUBLE, mr);
            stem::signal::psd_onesided_to_twosided(
                keel::ArrayRef<keel::f64>(Pxx.doubleData(), nOut), fs, fullN,
                keel::MutArrayRef<keel::f64>(P2.doubleDataMut(), fullN),
                keel::MutArrayRef<keel::f64>(F2.doubleDataMut(), fullN));
            Pxx = keel::move(P2);
            F = keel::move(F2);
        }
    }

    outs[0] = keel::move(Pxx);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

void cpsd(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "cpsd");
    if (x.numel() != y.numel())
        throw Error("cpsd: x and y must have the same length", 0, 0, "cpsd", "", "numkit:cpsd:size");

    Value window;
    keel::usize noverlap = 0u, nfft = 0u;
    keel::f64 fs = kDefaultFs;
    bool twoSided = false;
    parseWelchArgs(opts, "cpsd", 3u, window, noverlap, nfft, fs, twoSided);

    const keel::usize nx = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto win = resolveWelchWindow(window, nx, scratch.allocator());
    if (noverlap == 0u) noverlap = win.size() / 2u;
    const keel::usize nfftEff = (nfft == 0u) ? keel::max<keel::usize>(256u, keel::bit_ceil(win.size())) : nfft;
    const keel::usize nOut = nfftEff / 2u + 1u;

    Value Pxy = Value::complexMatrix(nOut, 1u, mr);
    Value F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::cpsd(
        x.viewDouble(scratch), y.viewDouble(scratch),
        win.as_ref(), noverlap, nfftEff, fs,
        keel::MutArrayRef<keel::c64>(Pxy.complexDataMut(), nOut),
        keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nOut),
        scratch.allocator()));
    outs[0] = keel::move(Pxy);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

void mscohere(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "mscohere");
    if (x.numel() != y.numel())
        throw Error("mscohere: x and y must have the same length", 0, 0, "mscohere", "", "numkit:mscohere:size");

    Value window;
    keel::usize noverlap = 0u, nfft = 0u;
    keel::f64 fs = kDefaultFs;
    bool twoSided = false;
    parseWelchArgs(opts, "mscohere", 3u, window, noverlap, nfft, fs, twoSided);

    const keel::usize nx = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto win = resolveWelchWindow(window, nx, scratch.allocator());
    if (noverlap == 0u) noverlap = win.size() / 2u;
    const keel::usize nfftEff = (nfft == 0u) ? keel::max<keel::usize>(256u, keel::bit_ceil(win.size())) : nfft;
    const keel::usize nOut = nfftEff / 2u + 1u;

    Value Cxy = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    Value F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::mscohere(
        x.viewDouble(scratch), y.viewDouble(scratch),
        win.as_ref(), noverlap, nfftEff, fs,
        keel::MutArrayRef<keel::f64>(Cxy.doubleDataMut(), nOut),
        keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nOut),
        scratch.allocator()));
    outs[0] = keel::move(Cxy);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

void tfestimate(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "tfestimate");
    if (x.numel() != y.numel())
        throw Error("tfestimate: x and y must have the same length", 0, 0, "tfestimate", "", "numkit:tfestimate:size");

    Value window;
    keel::usize noverlap = 0u, nfft = 0u;
    keel::f64 fs = kDefaultFs;
    bool twoSided = false;
    parseWelchArgs(opts, "tfestimate", 3u, window, noverlap, nfft, fs, twoSided);

    const keel::usize nx = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto win = resolveWelchWindow(window, nx, scratch.allocator());
    if (noverlap == 0u) noverlap = win.size() / 2u;
    const keel::usize nfftEff = (nfft == 0u) ? keel::max<keel::usize>(256u, keel::bit_ceil(win.size())) : nfft;
    const keel::usize nOut = nfftEff / 2u + 1u;

    Value Txy = Value::complexMatrix(nOut, 1u, mr);
    Value F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::tfestimate(
        x.viewDouble(scratch), y.viewDouble(scratch),
        win.as_ref(), noverlap, nfftEff, fs,
        keel::MutArrayRef<keel::c64>(Txy.complexDataMut(), nOut),
        keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nOut),
        scratch.allocator()));
    outs[0] = keel::move(Txy);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

void pyulear(const Value &x, const Value &order, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runArPsd(x, order, opts, outs, "pyulear",
             [](keel::ArrayRef<keel::f64> xv, keel::usize p, keel::usize nf,
                keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                 return stem::signal::pyulear(xv, p, nf, po, fo, a);
             }, mr);
}

void pburg(const Value &x, const Value &order, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runArPsd(x, order, opts, outs, "pburg",
             [](keel::ArrayRef<keel::f64> xv, keel::usize p, keel::usize nf,
                keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                 return stem::signal::pburg(xv, p, nf, po, fo, a);
             }, mr);
}

void pmusic(const Value &x, const Value &p, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runPseudospectrum(x, p, opts, outs, "pmusic",
                      [](keel::ArrayRef<keel::f64> xv, keel::i32 ord, keel::i32 nf, keel::f64 fs,
                         keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                          return stem::signal::pmusic(xv, ord, nf, fs, po, fo, a);
                      }, mr);
}

void peig(const Value &x, const Value &p, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 9u, "peig");
    runPseudospectrum(x, p, opts, outs, "peig",
                      [](keel::ArrayRef<keel::f64> xv, keel::i32 ord, keel::i32 nf, keel::f64 fs,
                         keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                          return stem::signal::peig(xv, ord, nf, fs, po, fo, a);
                      }, mr);
}

} // namespace numkit::signal
