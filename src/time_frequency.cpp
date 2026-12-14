// src/time_frequency.cpp — spectrogram, stft, istft, and iscola.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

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

void resolveStftWindow(const Value &win, keel::Array<keel::f64> &out, keel::ArenaTemp &scratch)
{
    if (!win.isUnset() && !win.isEmpty() && win.numel() > 0u) {
        out = win.toDoubleArray(scratch.allocator());
        return;
    }
    out.resize(128u);
    stem::signal::hann_periodic(out.as_mut_ref());
}

stem::signal::StftRange parseStftRange(keel::StringRef range, const char *fn)
{
    if (range.equals_ignore_ascii_case("twosided")) return stem::signal::StftRange::TwoSided;
    if (range.equals_ignore_ascii_case("onesided")) return stem::signal::StftRange::OneSided;
    if (range.equals_ignore_ascii_case("centered")) return stem::signal::StftRange::Centered;
    throw Error(keel::format("{}: FrequencyRange must be 'twosided', 'centered' or 'onesided'", fn),
                0, 0, fn, "", keel::format("numkit:{}:badRange", fn));
}

void parseStftArgs(keel::ArrayRef<Value> opts, const char *fn, bool &fsGiven, keel::f64 &fs,
                   Value &window, keel::usize &overlap, keel::usize &fftLength, keel::String &range)
{
    argcheck::ArgParser ap(opts, fn, 2u);
    fsGiven = false;
    fs = 1.0;
    if (const Value *a = ap.consumePositionalNonText(); a && !a->isEmpty()) {
        if (a->numel() == 1u) {
            fs = argcheck::expectedReal(*a, 2, "fs", fn);
            fsGiven = true;
        }
    }
    ap.parse(
        argcheck::optValue(window, "Window"),
        argcheck::optSize(overlap, "OverlapLength", 0.0),
        argcheck::optSize(fftLength, "FFTLength", 1.0),
        argcheck::optString(range, "FrequencyRange"));
}

Value buildStftFreqAxis(keel::usize nfft, stem::signal::StftRange rng,
                        bool fsGiven, keel::f64 fs, keel::Allocator *mr)
{
    const keel::f64 df = (fsGiven ? fs : keel::kTau) / keel::as<keel::f64>(nfft);
    if (rng == stem::signal::StftRange::OneSided) {
        const keel::usize nF = nfft / 2u + 1u;
        Value f = Value::matrix(nF, 1u, ValueType::DOUBLE, mr);
        stem::signal::lin_grid(0.0, df, keel::MutArrayRef<keel::f64>(f.doubleDataMut(), nF));
        return f;
    }
    Value f = Value::matrix(nfft, 1u, ValueType::DOUBLE, mr);
    if (rng == stem::signal::StftRange::Centered) {
        const keel::i64 nll = keel::as<keel::i64>(nfft);
        const keel::i64 lo = (nll % 2 == 0) ? -(nll / 2 - 1) : -((nll - 1) / 2);
        stem::signal::lin_grid(keel::as<keel::f64>(lo) * df, df,
                               keel::MutArrayRef<keel::f64>(f.doubleDataMut(), nfft));
    } else {
        stem::signal::lin_grid(0.0, df, keel::MutArrayRef<keel::f64>(f.doubleDataMut(), nfft));
    }
    return f;
}

keel::Array<keel::f64> resolveSpectrogramWin(const Value *winArg, keel::usize nx,
                                             keel::ArenaTemp &scratch)
{
    if (winArg && !winArg->isEmpty()) {
        if (winArg->numel() == 1u) {
            const keel::usize wLen = keel::as<keel::usize>(
                argcheck::expectedPositiveInteger(argcheck::expectedReal(*winArg, 2, "window", "spectrogram"),
                                                  2, "window", "spectrogram"));
            keel::Array<keel::f64> w(wLen, 0.0, scratch.allocator());
            stem::signal::hamming_sym(w.as_mut_ref());
            return w;
        }
        return winArg->toDoubleArray(scratch.allocator());
    }
    keel::usize winLen = keel::max<keel::usize>(
        1u, keel::as<keel::usize>(keel::floor(keel::as<keel::f64>(nx) / 4.5)));
    if (nx > 0u && winLen > nx) winLen = nx;
    keel::Array<keel::f64> w(winLen, 0.0, scratch.allocator());
    stem::signal::hamming_sym(w.as_mut_ref());
    return w;
}

} // namespace

void spectrogram(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
                 keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 6u, "spectrogram");
    argcheck::requireFloat(x, "spectrogram", "x", 1);

    argcheck::ArgParser ap(opts, "spectrogram", 2u);
    const Value *winArg = ap.consumePositionalNonText();
    const Value *novArg = ap.consumePositionalNonText();
    const Value *nfArg = ap.consumePositionalNonText();
    const Value *fsArg = ap.consumePositionalNonText();

    const keel::usize noverlapIn = (novArg && !novArg->isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedInteger(
              argcheck::expectedReal(*novArg, 3, "noverlap", "spectrogram"), 3, "noverlap", "spectrogram"))
        : 0u;
    const keel::usize nfftIn = (nfArg && !nfArg->isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
              argcheck::expectedReal(*nfArg, 4, "nfft", "spectrogram"), 4, "nfft", "spectrogram"))
        : 0u;
    const keel::f64 fs = (fsArg && !fsArg->isEmpty()) ? argcheck::expectedReal(*fsArg, 5, "fs", "spectrogram")
                                                       : keel::kTau;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize nx = x.numel();
    keel::Array<keel::f64> win = resolveSpectrogramWin(winArg, nx, scratch);
    const keel::usize winLen = keel::min(win.size(), nx);
    const keel::ArrayRef<keel::f64> winRef(win.data(), winLen);
    const keel::usize noverlap = (noverlapIn == 0u) ? (winLen / 2u) : noverlapIn;
    const keel::usize nfft = (nfftIn == 0u) ? keel::max<keel::usize>(256u, keel::bit_ceil(winLen)) : nfftIn;

    const keel::usize nFreqs = nfft / 2u + 1u;
    const keel::usize step = (winLen > noverlap) ? (winLen - noverlap) : 1u;
    const keel::usize nSegments = (winLen <= nx && winLen > 0u) ? ((nx - winLen) / step + 1u) : 0u;

    Value S = Value::complexMatrix(nFreqs, nSegments, mr);
    Value F = Value::matrix(nFreqs, 1u, ValueType::DOUBLE, mr);
    Value T = Value::matrix(1u, nSegments, ValueType::DOUBLE, mr);

    const auto xv = x.viewDouble(scratch);
    const keel::MutMatRef<keel::c64> sMat = (nFreqs > 0u && nSegments > 0u)
        ? keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(S.complexDataMut(), nFreqs * nSegments),
                                     nFreqs, nSegments)
        : keel::MutMatRef<keel::c64>{};
    keel::discard(stem::signal::spectrogram(
        xv, winRef, noverlap, nfft, sMat,
        keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nFreqs),
        keel::MutArrayRef<keel::f64>(T.doubleDataMut(), nSegments),
        scratch.allocator()));

    stem::signal::scale_freq_time_axes(
        keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nFreqs),
        keel::MutArrayRef<keel::f64>(T.doubleDataMut(), nSegments), fs);

    if (outs.size() > 3u) {
        Value PS = Value::matrix(nFreqs, nSegments, ValueType::DOUBLE, mr);
        stem::signal::spectrogram_psd(
            keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(S.complexData(), nFreqs * nSegments),
                                    nFreqs, nSegments),
            winRef, fs,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(PS.doubleDataMut(), nFreqs * nSegments),
                                       nFreqs, nSegments));
        outs[3] = keel::move(PS);
    }
    if (outs.size() > 4u) {
        Value FC = Value::matrix(nFreqs, nSegments, ValueType::DOUBLE, mr);
        Value TC = Value::matrix(nFreqs, nSegments, ValueType::DOUBLE, mr);
        const keel::usize nfftEff = (nFreqs > 1u) ? ((nFreqs - 1u) * 2u) : 1u;
        keel::discard(stem::signal::spectrogram_reassigned(
            xv, winRef, noverlap, nfftEff, fs,
            keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(S.complexData(), nFreqs * nSegments),
                                    nFreqs, nSegments),
            keel::ArrayRef<keel::f64>(F.doubleData(), nFreqs),
            keel::ArrayRef<keel::f64>(T.doubleData(), nSegments),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(FC.doubleDataMut(), nFreqs * nSegments),
                                       nFreqs, nSegments),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(TC.doubleDataMut(), nFreqs * nSegments),
                                       nFreqs, nSegments),
            scratch.allocator()));
        outs[4] = keel::move(FC);
        if (outs.size() > 5u) outs[5] = keel::move(TC);
    }

    outs[0] = keel::move(S);
    if (outs.size() > 1u) outs[1] = keel::move(F);
    if (outs.size() > 2u) outs[2] = keel::move(T);
}

void stft(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "stft");
    argcheck::requireFloat(x, "stft", "x", 1);
    if (x.dims().ndim() > 2u)
        throw Error("stft: X must be two-dimensional", 0, 0, "stft", "", "numkit:stft:expected2D");

    bool fsGiven = false;
    keel::f64 fs = 1.0;
    Value window;
    keel::usize overlap = keel::Limits<keel::usize>::kMax;
    keel::usize fftLength = 0u;
    keel::String rangeStr = keel::String::from("centered");
    parseStftArgs(opts, "stft", fsGiven, fs, window, overlap, fftLength, rangeStr);

    const bool isMatrix = (x.dims().rows() > 1u && x.dims().cols() > 1u);
    const keel::usize N = isMatrix ? x.dims().rows() : x.numel();
    const keel::usize nCh = isMatrix ? x.dims().cols() : 1u;
    if (N == 0u || x.numel() == 0u) {
        outs[0] = Value::complexMatrix(0u, 0u, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        if (outs.size() > 2u) outs[2] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> win(scratch.allocator());
    resolveStftWindow(window, win, scratch);
    const keel::usize M = win.size();
    if (M == 0u) throw Error("stft: window must be non-empty", 0, 0, "stft", "", "numkit:stft:badWindow");
    if (M > N) throw Error("stft: signal shorter than window length", 0, 0, "stft", "", "numkit:stft:shortSignal");

    const keel::usize OL = (overlap == keel::Limits<keel::usize>::kMax) ? ((3u * M) / 4u) : overlap;
    if (OL >= M) throw Error("stft: OverlapLength must be < window length", 0, 0, "stft", "", "numkit:stft:badOverlap");
    const keel::usize NFFT = (fftLength == 0u) ? M : fftLength;
    if (NFFT < M) throw Error("stft: FFTLength must be >= window length", 0, 0, "stft", "", "numkit:stft:badNfft");

    const stem::signal::StftRange rng = parseStftRange(rangeStr, "stft");
    const keel::usize hop = M - OL;
    const keel::usize K = (N - M) / hop + 1u;
    const keel::usize outRows = (rng == stem::signal::StftRange::OneSided) ? (NFFT / 2u + 1u) : NFFT;

    Value S = (nCh > 1u)
        ? Value::matrix3d(outRows, K, nCh, ValueType::COMPLEX, mr)
        : Value::complexMatrix(outRows, K, mr);
    keel::MutArrayRef<keel::c64> sRef(S.complexDataMut(), outRows * K * nCh);
    if (x.isComplex()) {
        keel::discard(stem::signal::stft_batch(
            keel::MatRef<keel::c64>(x.viewComplex(scratch), N, nCh),
            win.as_ref(), OL, NFFT, rng, sRef, scratch.allocator()));
    } else {
        keel::discard(stem::signal::stft_batch(
            keel::MatRef<keel::f64>(x.viewDouble(scratch), N, nCh),
            win.as_ref(), OL, NFFT, rng, sRef, scratch.allocator()));
    }

    const bool anySingle = (x.type() == ValueType::SINGLE) || (!window.isUnset() && window.type() == ValueType::SINGLE);
    outs[0] = keel::move(S);
    if (outs.size() > 1u)
        outs[1] = numkit::narrowDoubleToSingleIf(buildStftFreqAxis(NFFT, rng, fsGiven, fs, mr), anySingle, mr);
    if (outs.size() > 2u) {
        const keel::f64 tscale = fsGiven ? fs : 1.0;
        Value T = Value::matrix(K, 1u, ValueType::DOUBLE, mr);
        stem::signal::lin_grid(0.5 * keel::as<keel::f64>(M) / tscale,
                               keel::as<keel::f64>(hop) / tscale,
                               keel::MutArrayRef<keel::f64>(T.doubleDataMut(), K));
        outs[2] = numkit::narrowDoubleToSingleIf(keel::move(T), anySingle, mr);
    }
}

void istft(const Value &s, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "istft");
    bool fsGiven = false;
    keel::f64 fs = 1.0;
    Value window;
    keel::usize overlap = keel::Limits<keel::usize>::kMax;
    keel::usize fftLength = 0u;
    keel::String rangeStr = keel::String::from("centered");
    parseStftArgs(opts, "istft", fsGiven, fs, window, overlap, fftLength, rangeStr);

    const auto &d = s.dims();
    const keel::usize inRows = d.rows();
    const keel::usize K = d.cols();
    if (K == 0u || inRows == 0u) {
        outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> win(scratch.allocator());
    resolveStftWindow(window, win, scratch);
    const keel::usize M = win.size();
    if (M == 0u) throw Error("istft: window must be non-empty", 0, 0, "istft", "", "numkit:istft:badWindow");

    const keel::usize OL = (overlap == keel::Limits<keel::usize>::kMax) ? ((3u * M) / 4u) : overlap;
    if (OL >= M) throw Error("istft: OverlapLength must be < window length", 0, 0, "istft", "", "numkit:istft:badOverlap");

    const stem::signal::StftRange rng = parseStftRange(rangeStr, "istft");
    const bool isOneSided = (rng == stem::signal::StftRange::OneSided);
    const keel::usize NFFT = (fftLength == 0u) ? (isOneSided ? 2u * (inRows - 1u) : inRows) : fftLength;
    if (!isOneSided && inRows != NFFT)
        throw Error("istft: STFT row count does not match FFTLength", 0, 0, "istft", "", "numkit:istft:badShape");
    if (isOneSided && inRows != NFFT / 2u + 1u)
        throw Error("istft: one-sided STFT row count must equal FFTLength/2 + 1", 0, 0, "istft", "", "numkit:istft:badShape");
    if (NFFT < M) throw Error("istft: FFTLength must be >= window length", 0, 0, "istft", "", "numkit:istft:badNfft");

    const keel::usize hop = M - OL;
    const keel::usize Nout = (K - 1u) * hop + M;
    Value out = Value::matrix(Nout, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::istft(
        keel::MatRef<keel::c64>(s.toComplexArray(scratch.allocator()).as_ref(), inRows, K),
        win.as_ref(), OL, NFFT, rng,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), Nout),
        scratch.allocator()));
    outs[0] = keel::move(out);
    if (outs.size() > 1u) {
        const keel::f64 tscale = fsGiven ? fs : 1.0;
        Value T = Value::matrix(Nout, 1u, ValueType::DOUBLE, mr);
        stem::signal::lin_grid(0.0, 1.0 / tscale, keel::MutArrayRef<keel::f64>(T.doubleDataMut(), Nout));
        outs[1] = keel::move(T);
    }
}

void iscola(const Value &win, const Value &noverlapVal, const Value &methodVal,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "iscola");
    if (noverlapVal.numel() != 1u)
        throw Error("iscola: noverlap must be a scalar", 0, 0, "iscola", "", "numkit:iscola:badOverlap");
    const keel::f64 novS = noverlapVal.toScalar();
    if (!(novS >= 0.0))
        throw Error("iscola: noverlap must be non-negative", 0, 0, "iscola", "", "numkit:iscola:badOverlap");
    const keel::usize noverlap = keel::as<keel::usize>(novS);

    keel::String method = keel::String::from("wola");
    if (!methodVal.isUnset() && !methodVal.isEmpty()) {
        if (!methodVal.isText())
            throw Error("iscola: method must be a string", 0, 0, "iscola", "", "numkit:iscola:badMethod");
        method = methodVal.toString();
        method.to_ascii_lower_in_place();
    }

    const keel::usize M = win.numel();
    if (M == 0u) throw Error("iscola: window must be non-empty", 0, 0, "iscola", "", "numkit:iscola:badWindow");
    if (noverlap >= M) throw Error("iscola: noverlap must be < window length", 0, 0, "iscola", "", "numkit:iscola:badOverlap");
    if (method != "ola" && method != "wola")
        throw Error("iscola: method must be 'ola' or 'wola'", 0, 0, "iscola", "", "numkit:iscola:badMethod");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto w = win.viewDouble(scratch);
    const auto res = stem::signal::iscola(w, noverlap, method == "wola", scratch.allocator())
        .value_or(stem::signal::ColaResult{});
    outs[0] = Value::scalar(res.is_cola ? 1.0 : 0.0, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.median, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(res.max_dev, mr);
}

} // namespace numkit::signal
