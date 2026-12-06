// toolboxes/signal/src/time_frequency/spectrogram.cpp
//
// spectrogram, stft, istft, and iscola delegating numerical kernels to stem::signal.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>
#include <numkit/signal/time_frequency/spectrogram.hpp>

#include <keel/bits.h>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/dsp/detail/signal_detail.hpp>

#include <keel/tuple.h>

namespace numkit::signal {

namespace {

inline keel::usize nextPow2(keel::usize n) noexcept {
    return keel::bit_ceil(n == 0u ? 1u : n);
}

void fillHannPeriodic(keel::f64 *w, keel::usize N) {
    if (N == 1) { w[0] = 1.0; return; }
    for (keel::usize i = 0; i < N; ++i)
        w[i] = 0.5 * (1.0 - keel::cos(keel::kTau * keel::as<keel::f64>(i) / keel::as<keel::f64>(N)));
}

void resolveStftWindow(const Value &win, keel::Array<keel::f64> &out) {
    if (win.numel() > 0) {
        out.resize(win.numel());
        win.copyAsDouble(out.data());
        return;
    }
    out.resize(128);
    fillHannPeriodic(out.data(), 128);
}

stem::signal::StftRange parseStftRange(keel::StringRef range, const char *fn) {
    if (range == "twosided") return stem::signal::StftRange::TwoSided;
    if (range == "onesided") return stem::signal::StftRange::OneSided;
    if (range == "centered") return stem::signal::StftRange::Centered;
    throw Error(keel::String::from(fn) == "stft"
                    ? "stft: FrequencyRange must be 'twosided', 'centered' or 'onesided'"
                    : "istft: FrequencyRange must be 'twosided', 'centered' or 'onesided'",
                0, 0, fn, "", keel::String::from(fn) == "stft" ? "numkit:stft:badRange" : "numkit:istft:badRange");
}

} // anonymous namespace

keel::Tuple<Value, Value, Value>
spectrogram(const Value &x, const Value &window, keel::usize noverlap, keel::usize nfft,
            keel::Allocator *mr) {
    Value xD = detail::widenSingleToDouble(x, mr);
    const keel::usize nx = xD.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    keel::usize winLen;
    keel::Array<keel::f64> win(scratch.allocator());
    if (window.numel() > 0) {
        winLen = keel::min(window.numel(), nx);
        win.resize(winLen);
        for (keel::usize i = 0; i < winLen; ++i) win[i] = window.elemAsDouble(i);
    } else {
        winLen = keel::max<keel::usize>(
            1, keel::as<keel::usize>(keel::floor(keel::as<keel::f64>(nx) / 4.5)));
        if (winLen > nx) winLen = nx;
        win.resize(winLen);
        stem::signal::hamming(win.as_mut_ref());
    }
    if (noverlap == 0) noverlap = winLen / 2;
    if (nfft == 0)     nfft = keel::max<keel::usize>(256, nextPow2(winLen));

    const keel::usize nFreqs = nfft / 2 + 1;
    const keel::usize step = winLen - noverlap;
    const keel::usize nSegments = (winLen <= nx) ? ((nx - winLen) / step + 1) : 0;

    auto S = Value::complexMatrix(nFreqs, nSegments, mr);
    auto F = Value::matrix(nFreqs, 1, ValueType::DOUBLE, mr);
    auto T = Value::matrix(1, nSegments, ValueType::DOUBLE, mr);

    const keel::MutMatRef<keel::c64> sMat =
        (nFreqs > 0 && nSegments > 0)
            ? keel::MutMatRef<keel::c64>(
                  keel::MutArrayRef<keel::c64>(S.complexDataMut(), nFreqs * nSegments),
                  nFreqs, nSegments)
            : keel::MutMatRef<keel::c64>{};
    (void)stem::signal::spectrogram(
        keel::ArrayRef<keel::f64>(xD.doubleData(), nx), win.as_ref(), noverlap, nfft,
        sMat,
        keel::MutArrayRef<keel::f64>(F.doubleDataMut(), nFreqs),
        keel::MutArrayRef<keel::f64>(T.doubleDataMut(), nSegments),
        scratch.allocator());

    return keel::make_tuple(keel::move(S), keel::move(F), keel::move(T));
}

Value stft(const Value &x, const Value &window, keel::usize overlap, keel::usize fftLength,
           keel::StringRef range, keel::Allocator *mr) {
    detail::requireFloatInput(x, "stft");
    if (x.dims().ndim() > 2)
        throw Error("stft: X must be two-dimensional",
                    0, 0, "stft", "", "numkit:stft:expected2D");
    const bool isMatrix = (x.dims().rows() > 1 && x.dims().cols() > 1);
    const keel::usize N   = isMatrix ? x.dims().rows() : x.numel();
    const keel::usize nCh = isMatrix ? x.dims().cols() : 1;
    if (N == 0 || x.numel() == 0)
        return Value::complexMatrix(0, 0, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> win(scratch.allocator());
    resolveStftWindow(window, win);
    const keel::usize M = win.size();
    if (M == 0)
        throw Error("stft: window must be non-empty", 0, 0, "stft", "", "numkit:stft:badWindow");
    if (M > N)
        throw Error("stft: signal shorter than window length", 0, 0, "stft", "", "numkit:stft:shortSignal");

    const keel::usize OL = (overlap == keel::Limits<keel::usize>::kMax) ? (3 * M) / 4 : overlap;
    if (OL >= M)
        throw Error("stft: OverlapLength must be < window length", 0, 0, "stft", "", "numkit:stft:badOverlap");
    const keel::usize NFFT = (fftLength == 0) ? M : fftLength;
    if (NFFT < M)
        throw Error("stft: FFTLength must be >= window length", 0, 0, "stft", "", "numkit:stft:badNfft");

    const stem::signal::StftRange rng = parseStftRange(range, "stft");
    const keel::usize hop = M - OL;
    const keel::usize K   = (N - M) / hop + 1;
    const keel::usize outRows = (rng == stem::signal::StftRange::OneSided) ? (NFFT / 2 + 1) : NFFT;

    const bool xCplx = x.isComplex();
    Value xD = xCplx ? Value() : detail::widenSingleToDouble(x, mr);

    Value S = (nCh > 1)
        ? Value::matrix3d(outRows, K, nCh, ValueType::COMPLEX, mr)
        : Value::complexMatrix(outRows, K, mr);
    keel::c64 *Sd = S.complexDataMut();

    for (keel::usize ch = 0; ch < nCh; ++ch) {
        keel::MutMatRef<keel::c64> sCh(
            keel::MutArrayRef<keel::c64>(Sd + ch * (outRows * K), outRows * K), outRows, K);
        if (xCplx) {
            (void)stem::signal::stft(keel::ArrayRef<keel::c64>(x.complexData() + ch * N, N),
                                     win.as_ref(), OL, NFFT, rng, sCh, scratch.allocator());
        } else {
            (void)stem::signal::stft(keel::ArrayRef<keel::f64>(xD.doubleData() + ch * N, N),
                                     win.as_ref(), OL, NFFT, rng, sCh, scratch.allocator());
        }
    }
    return S;
}

Value istft(const Value &S, const Value &window, keel::usize overlap, keel::usize fftLength,
            keel::StringRef range, keel::Allocator *mr) {
    const auto &d = S.dims();
    const keel::usize inRows = d.rows();
    const keel::usize K      = d.cols();
    if (K == 0 || inRows == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> win(scratch.allocator());
    resolveStftWindow(window, win);
    const keel::usize M = win.size();
    if (M == 0)
        throw Error("istft: window must be non-empty", 0, 0, "istft", "", "numkit:istft:badWindow");

    const keel::usize OL = (overlap == keel::Limits<keel::usize>::kMax) ? (3 * M) / 4 : overlap;
    if (OL >= M)
        throw Error("istft: OverlapLength must be < window length", 0, 0, "istft", "", "numkit:istft:badOverlap");

    const stem::signal::StftRange rng = parseStftRange(range, "istft");
    const bool isOneSided = (rng == stem::signal::StftRange::OneSided);
    const keel::usize NFFT = (fftLength == 0)
        ? (isOneSided ? 2 * (inRows - 1) : inRows)
        : fftLength;
    if (!isOneSided && inRows != NFFT)
        throw Error("istft: STFT row count does not match FFTLength", 0, 0, "istft", "", "numkit:istft:badShape");
    if (isOneSided && inRows != NFFT / 2 + 1)
        throw Error("istft: one-sided STFT row count must equal FFTLength/2 + 1", 0, 0, "istft", "", "numkit:istft:badShape");
    if (NFFT < M)
        throw Error("istft: FFTLength must be >= window length", 0, 0, "istft", "", "numkit:istft:badNfft");

    const keel::usize hop = M - OL;
    const keel::usize Nout = (K - 1) * hop + M;
    Value out = Value::matrix(Nout, 1, ValueType::DOUBLE, mr);
    (void)stem::signal::istft(
        keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(S.complexData(), inRows * K), inRows, K),
        win.as_ref(), OL, NFFT, rng,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), Nout),
        scratch.allocator());
    return out;
}

keel::Tuple<Value, Value, Value>
iscola(const Value &window, keel::usize noverlap, keel::StringRef method, keel::Allocator *mr) {
    const keel::usize M = window.numel();
    if (M == 0)
        throw Error("iscola: window must be non-empty", 0, 0, "iscola", "", "numkit:iscola:badWindow");
    if (noverlap >= M)
        throw Error("iscola: noverlap must be < window length", 0, 0, "iscola", "", "numkit:iscola:badOverlap");
    if (method != "ola" && method != "wola")
        throw Error("iscola: method must be 'ola' or 'wola'", 0, 0, "iscola", "", "numkit:iscola:badMethod");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> w(M, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < M; ++i) w[i] = window.elemAsDouble(i);

    const auto res_opt = stem::signal::iscola(w.as_ref(), noverlap, method == "wola", scratch.allocator());
    const stem::signal::ColaResult res = res_opt.value_or(stem::signal::ColaResult{});
    return {Value::scalar(res.is_cola ? 1.0 : 0.0, mr),
            Value::scalar(res.median, mr),
            Value::scalar(res.max_dev, mr)};
}

} // namespace numkit::signal
