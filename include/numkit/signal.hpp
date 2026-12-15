/// @file signal.hpp
/// @defgroup group_signal Signal Processing Toolbox
/// @brief Transforms, digital/analog filter design & analysis, multirate, spectral, time-frequency, windows, waveforms, measurements, and DSP System Objects.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_SIGNAL_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_PLUGIN_BUILD)
#      define NUMKIT_SIGNAL_API __declspec(dllexport)
#    elif defined(NUMKIT_SIGNAL_STATIC)
#      define NUMKIT_SIGNAL_API
#    else
#      define NUMKIT_SIGNAL_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_SIGNAL_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_SIGNAL_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::signal {

/// @addtogroup group_signal
/// @{

/// @brief Register all `signal` builtins and `dsp.*` System Objects into a plugin context.
/// @param ctx  Target plugin context receiving the signal functions and classes.
NUMKIT_SIGNAL_API void install(PluginContext &ctx);

// ── Transforms ────────────────────────────────────────────────────────────────

/// @brief Discrete cosine transform (`dct(x[, n[, dim]][, 'Type', t])`).
/// @param x            Input vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Discrete cosine transform coefficients.
[[nodiscard]] NUMKIT_SIGNAL_API Value dct(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Inverse discrete cosine transform (`idct(y[, n[, dim]][, 'Type', t])`).
/// @param y            DCT coefficient vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reconstructed signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value idct(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Fast Walsh-Hadamard transform (`fwht(x[, n[, ordering]])`).
/// @param x            Input signal vector or matrix.
/// @param n            Optional power-of-two transform length.
/// @param ordering     Optional ordering (`'sequency'`, `'hadamard'`, `'dyadic'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Walsh-Hadamard transform coefficients.
[[nodiscard]] NUMKIT_SIGNAL_API Value fwht(const Value &x, const Value &n = Value(), const Value &ordering = Value(), keel::Allocator *mr = nullptr);

/// @brief Inverse fast Walsh-Hadamard transform (`ifwht(y[, n[, ordering]])`).
/// @param y            WHT coefficient vector or matrix.
/// @param n            Optional power-of-two transform length.
/// @param ordering     Optional ordering (`'sequency'`, `'hadamard'`, `'dyadic'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reconstructed signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value ifwht(const Value &y, const Value &n = Value(), const Value &ordering = Value(), keel::Allocator *mr = nullptr);

/// @brief Discrete-time analytic signal via Hilbert transform (`hilbert(xr[, n])`).
/// @param xr           Real input vector or matrix.
/// @param n            Optional FFT transform length.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Complex analytic signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value hilbert(const Value &xr, const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Signal envelope (`[yupper, ylower] = envelope(x[, np[, method]])`).
/// @param x            Input vector or matrix.
/// @param fl           Filter length, peak separation, or method name.
/// @param method       Envelope method (`'analytic'`, `'rms'`, `'peak'`).
/// @param outs         Output slice `[yupper[, ylower]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void envelope(const Value &x, const Value &fl, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input vector or matrix.
/// @param fl           Filter length, peak separation, or method name.
/// @param method       Envelope method (`'analytic'`, `'rms'`, `'peak'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Upper envelope.
[[nodiscard]] inline Value envelope(const Value &x, const Value &fl = Value(), const Value &method = Value(), keel::Allocator *mr = nullptr) { Value o; envelope(x, fl, method, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref envelope.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input vector or matrix.
/// @param fl           Filter length, peak separation, or method name.
/// @param method       Envelope method (`'analytic'`, `'rms'`, `'peak'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[yupper[, ylower]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> envelope(const Value &x, const Value &fl = Value(), const Value &method = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; envelope(x, fl, method, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Second-order Goertzel DFT (`goertzel(x[, ind[, dim]])`).
/// @param x            Input vector, matrix, or N-D array.
/// @param ind          Optional 1-based frequency bin indices.
/// @param dim          Optional dimension along which to transform.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Complex DFT bins at requested indices.
[[nodiscard]] NUMKIT_SIGNAL_API Value goertzel(const Value &x, const Value &ind = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Unwrap phase angles (`unwrap(p[, tol[, dim]])`).
/// @param p            Phase array in radians.
/// @param tol          Optional jump threshold (`pi` default).
/// @param dim          Optional operating dimension.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Continuous unwrapped phase array.
[[nodiscard]] NUMKIT_SIGNAL_API Value unwrap(const Value &p, const Value &tol = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Discrete Fourier transform matrix (`dftmtx(n)`).
/// @param n            Transform size.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             `n x n` complex DFT matrix.
[[nodiscard]] NUMKIT_SIGNAL_API Value dftmtx(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Permute array to bit-reversed order (`[y, idx] = bitrevorder(x)`).
/// @param x            Power-of-two length vector or matrix.
/// @param outs         Output slice `[y[, idx]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void bitrevorder(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Power-of-two length vector or matrix.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Bit-reversed reordered array.
[[nodiscard]] inline Value bitrevorder(const Value &x, keel::Allocator *mr = nullptr) { Value o; bitrevorder(x, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref bitrevorder.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Power-of-two length vector or matrix.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[y[, idx]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> bitrevorder(const Value &x, keel::Allocator *mr = nullptr) { Value outBuf_[N]; bitrevorder(x, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Discrete sine transform (`dst(x[, n])`).
/// @param x            Input vector or matrix.
/// @param n            Optional transform length.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             DST-I transform coefficients.
[[nodiscard]] NUMKIT_SIGNAL_API Value dst(const Value &x, const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Inverse discrete sine transform (`idst(y[, n])`).
/// @param y            DST coefficient vector or matrix.
/// @param n            Optional transform length.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reconstructed signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value idst(const Value &y, const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Real cepstrum and minimum-phase reconstruction (`[y, ym] = rceps(x)`).
/// @param x            Real input vector.
/// @param outs         Output slice `[y[, ym]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void rceps(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Real input vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Real cepstrum vector.
[[nodiscard]] inline Value rceps(const Value &x, keel::Allocator *mr = nullptr) { Value o; rceps(x, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref rceps.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Real input vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[y[, ym]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> rceps(const Value &x, keel::Allocator *mr = nullptr) { Value outBuf_[N]; rceps(x, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Complex cepstrum (`[xhat, nd] = cceps(x[, nd])`).
/// @param x            Input vector.
/// @param nd           Optional initial delay samples.
/// @param outs         Output slice `[xhat[, nd]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cceps(const Value &x, const Value &nd, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input vector.
/// @param nd           Optional initial delay samples.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Complex cepstrum vector.
[[nodiscard]] inline Value cceps(const Value &x, const Value &nd = Value(), keel::Allocator *mr = nullptr) { Value o; cceps(x, nd, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cceps.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input vector.
/// @param nd           Optional initial delay samples.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[xhat[, nd]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> cceps(const Value &x, const Value &nd = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; cceps(x, nd, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Inverse complex cepstrum (`icceps(xhat[, nd])`).
/// @param xhat         Complex cepstrum vector.
/// @param nd           Delay samples introduced by @ref cceps (`0` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reconstructed real sequence.
[[nodiscard]] NUMKIT_SIGNAL_API Value icceps(const Value &xhat, const Value &nd = Value(), keel::Allocator *mr = nullptr);

// ── Convolution & Correlation ─────────────────────────────────────────────────

/// @brief Modulo-N circular convolution (`cconv(a, b[, n])`).
/// @param a            First input vector.
/// @param b            Second input vector.
/// @param n            Optional circular convolution length.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Circular convolution vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value cconv(const Value &a, const Value &b, const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Convolution Toeplitz matrix (`convmtx(h, n)`).
/// @param h            Impulse response vector.
/// @param n            Input signal length.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Convolution matrix.
[[nodiscard]] NUMKIT_SIGNAL_API Value convmtx(const Value &h, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Two-dimensional cross-correlation (`xcorr2(a[, b])`).
/// @param a            First matrix.
/// @param b            Optional second matrix (`a` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             2-D cross-correlation matrix.
[[nodiscard]] NUMKIT_SIGNAL_API Value xcorr2(const Value &a, const Value &b = Value(), keel::Allocator *mr = nullptr);

/// @brief Estimate delay between signals (`finddelay(x, y[, maxlag])`).
/// @param x            First signal.
/// @param y            Second signal.
/// @param maxlag       Optional maximum lag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Estimated integer sample delay.
[[nodiscard]] NUMKIT_SIGNAL_API Value finddelay(const Value &x, const Value &y, const Value &maxlag = Value(), keel::Allocator *mr = nullptr);

/// @brief Align two signals by delaying earliest (`[xa, ya, d] = alignsignals(x, y[, maxlag[, method]])`).
/// @param x            First signal.
/// @param y            Second signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[xa[, ya[, d]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void alignsignals(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            First signal.
/// @param y            Second signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Aligned first signal.
[[nodiscard]] inline Value alignsignals(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; alignsignals(x, y, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref alignsignals.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            First signal.
/// @param y            Second signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[xa[, ya[, d]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> alignsignals(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; alignsignals(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Digital Filtering & Smoothing ─────────────────────────────────────────────

/// @brief Partition signal into overlapping frames (`[y, z] = buffer(x, n[, p[, opt]])`).
/// @param x            Input vector.
/// @param n            Frame length.
/// @param p            Optional overlap/underlap sample count (`0` default).
/// @param opt          Optional initial condition vector or `'nodelay'`.
/// @param outs         Output slice `[y[, z]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void buffer(const Value &x, const Value &n, const Value &p, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input vector.
/// @param n            Frame length.
/// @param p            Optional overlap/underlap sample count (`0` default).
/// @param opt          Optional initial condition vector or `'nodelay'`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Framed output matrix.
[[nodiscard]] inline Value buffer(const Value &x, const Value &n, const Value &p = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; buffer(x, n, p, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref buffer.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input vector.
/// @param n            Frame length.
/// @param p            Optional overlap/underlap sample count (`0` default).
/// @param opt          Optional initial condition vector or `'nodelay'`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[y[, z]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> buffer(const Value &x, const Value &n, const Value &p = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; buffer(x, n, p, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Uniform quantization and encoding (`uencode(u, n[, v[, signedFlag]])`).
/// @param u            Real input array.
/// @param n            Quantization bits (`2..32`).
/// @param v            Optional peak magnitude (`1` default).
/// @param signedFlag   Optional `'signed'`/`'unsigned'` mode.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Quantized integer output.
[[nodiscard]] NUMKIT_SIGNAL_API Value uencode(const Value &u, const Value &n, const Value &v = Value(), const Value &signedFlag = Value(), keel::Allocator *mr = nullptr);

/// @brief Uniform decoding of quantized integers (`udecode(u, n[, v[, saturateFlag]])`).
/// @param u            Quantized integer array.
/// @param n            Quantization bits (`2..32`).
/// @param v            Optional peak magnitude (`1` default).
/// @param saturateFlag Optional `'saturate'`/`'wrap'` mode.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Decoded floating-point array.
[[nodiscard]] NUMKIT_SIGNAL_API Value udecode(const Value &u, const Value &n, const Value &v = Value(), const Value &saturateFlag = Value(), keel::Allocator *mr = nullptr);

/// @brief Scale polynomial roots (`polyscale(p, alpha)`).
/// @param p            Polynomial vector or matrix.
/// @param alpha        Radial scaling factor.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Scaled polynomial coefficients.
[[nodiscard]] NUMKIT_SIGNAL_API Value polyscale(const Value &p, const Value &alpha, keel::Allocator *mr = nullptr);

/// @brief Stabilize polynomial by reflecting roots (`polystab(a)`).
/// @param a            Polynomial coefficient vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Stabilized minimum-phase polynomial.
[[nodiscard]] NUMKIT_SIGNAL_API Value polystab(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Shift dimension to first non-singleton axis (`[x, perm, nshifts] = shiftdata(x[, dim])`).
/// @param x            Input array.
/// @param dim          Optional dimension to shift to dim 1.
/// @param outs         Output slice `[y[, perm[, nshifts]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void shiftdata(const Value &x, const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input array.
/// @param dim          Optional dimension to shift to dim 1.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Permuted/shifted array.
[[nodiscard]] inline Value shiftdata(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr) { Value o; shiftdata(x, dim, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref shiftdata.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Input array.
/// @param dim          Optional dimension to shift to dim 1.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[y[, perm[, nshifts]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> shiftdata(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; shiftdata(x, dim, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Restore dimensions shifted by @ref shiftdata (`unshiftdata(x, perm, nshifts)`).
/// @param x            Shifted array.
/// @param perm         Permutation vector.
/// @param nshifts      Shift count from @ref shiftdata.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Restored array.
[[nodiscard]] NUMKIT_SIGNAL_API Value unshiftdata(const Value &x, const Value &perm, const Value &nshifts, keel::Allocator *mr = nullptr);

/// @brief Apply second-order sections IIR filter (`sosfilt(sos, x[, dim])`).
/// @param sos          `L x 6` SOS matrix.
/// @param x            Input signal vector or matrix.
/// @param dim          Optional operating dimension.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Filtered signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value sosfilt(const Value &sos, const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Zero-phase SOS digital filtering (`sosfiltfilt(sos, x)`).
/// @param sos          `L x 6` SOS matrix.
/// @param x            Input signal vector or matrix.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Zero-phase filtered signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value sosfiltfilt(const Value &sos, const Value &x, keel::Allocator *mr = nullptr);

/// @brief One-dimensional median filter (`medfilt1(x[, n[, blksz[, dim[, padopt]]]])`).
/// @param x            Real input array.
/// @param n            Window order (`3` default).
/// @param blksz        Optional block size.
/// @param dim          Optional operating dimension.
/// @param padopt       Optional boundary padding (`'zeropad'` or `'truncate'`).
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Median-filtered signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value medfilt1(const Value &x, const Value &n = Value(), const Value &blksz = Value(), const Value &dim = Value(), const Value &padopt = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Autoregressive gap filling (`fillgaps(x[, maxlen[, order]])`).
/// @param x            Signal with `NaN` gaps.
/// @param maxlen       Optional maximum context samples.
/// @param order        Optional AR model order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Gap-filled signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value fillgaps(const Value &x, const Value &maxlen = Value(), const Value &order = Value(), keel::Allocator *mr = nullptr);

/// @brief Filter signals with lowpass spec (`lowpass(x, fpass, ...)`).
/// @param x            Input signal.
/// @param fpass        Passband frequency.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Lowpass-filtered signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value lowpass(const Value &x, const Value &fpass, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Filter signals with highpass spec (`highpass(x, fpass, ...)`).
/// @param x            Input signal.
/// @param fpass        Passband frequency.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Highpass-filtered signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value highpass(const Value &x, const Value &fpass, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Filter signals with bandpass spec (`bandpass(x, fpass, ...)`).
/// @param x            Input signal.
/// @param fpass        Two-element passband frequency vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Bandpass-filtered signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value bandpass(const Value &x, const Value &fpass, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Filter signals with bandstop spec (`bandstop(x, fstop, ...)`).
/// @param x            Input signal.
/// @param fstop        Two-element stopband frequency vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Bandstop-filtered signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value bandstop(const Value &x, const Value &fstop, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Filter Analysis ───────────────────────────────────────────────────────────

/// @brief Frequency response of digital filter (`[h, w] = freqz(b[, a[, n[, fs[, 'whole']]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Number of points or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt          Optional `'whole'` flag.
/// @param outs         Output slice `[h[, w]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void freqz(const Value &b, const Value &a, const Value &wOrN, const Value &fs, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Number of points or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt          Optional `'whole'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Complex frequency response.
[[nodiscard]] inline Value freqz(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; freqz(b, a, wOrN, fs, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref freqz.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Number of points or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt          Optional `'whole'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[h[, w]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> freqz(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; freqz(b, a, wOrN, fs, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Unwrapped phase response of digital filter (`[phi, w] = phasez(b[, a[, n[, fs]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt1         Optional `'whole'` flag.
/// @param opt2         Optional trailing option.
/// @param outs         Output slice `[phi[, w]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void phasez(const Value &b, const Value &a, const Value &wOrN, const Value &fs, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt1         Optional `'whole'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Unwrapped phase response in radians.
[[nodiscard]] inline Value phasez(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value o; phasez(b, a, wOrN, fs, opt1, opt2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref phasez.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt1         Optional `'whole'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[phi[, w]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> phasez(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; phasez(b, a, wOrN, fs, opt1, opt2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Average group delay of digital filter (`[gd, w] = grpdelay(b[, a[, n[, fs]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt1         Optional `'whole'` flag.
/// @param opt2         Optional trailing option.
/// @param outs         Output slice `[gd[, w]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void grpdelay(const Value &b, const Value &a, const Value &wOrN, const Value &fs, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt1         Optional `'whole'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Group delay in samples.
[[nodiscard]] inline Value grpdelay(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value o; grpdelay(b, a, wOrN, fs, opt1, opt2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref grpdelay.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt1         Optional `'whole'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[gd[, w]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> grpdelay(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; grpdelay(b, a, wOrN, fs, opt1, opt2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Impulse response of digital filter (`[h, t] = impz(b[, a[, n[, fs[, opt]]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param n            Number of samples or sample indices.
/// @param fs           Optional sample rate.
/// @param opt          Optional trailing flag.
/// @param outs         Output slice `[h[, t]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void impz(const Value &b, const Value &a, const Value &n, const Value &fs, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param n            Number of samples or sample indices.
/// @param fs           Optional sample rate.
/// @param opt          Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Impulse response samples.
[[nodiscard]] inline Value impz(const Value &b, const Value &a = Value(), const Value &n = Value(), const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; impz(b, a, n, fs, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref impz.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param n            Number of samples or sample indices.
/// @param fs           Optional sample rate.
/// @param opt          Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[h[, t]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> impz(const Value &b, const Value &a = Value(), const Value &n = Value(), const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; impz(b, a, n, fs, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Effective impulse response length (`impzlength(b[, a[, tol[, opt]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param tol          Optional decay tolerance.
/// @param opt          Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Estimated impulse response length.
[[nodiscard]] NUMKIT_SIGNAL_API Value impzlength(const Value &b, const Value &a = Value(), const Value &tol = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Step response of digital filter (`[s, t] = stepz(b[, a[, n[, fs[, opt]]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param n            Number of samples.
/// @param fs           Optional sample rate.
/// @param opt          Optional trailing flag.
/// @param outs         Output slice `[s[, t]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void stepz(const Value &b, const Value &a, const Value &n, const Value &fs, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param n            Number of samples.
/// @param fs           Optional sample rate.
/// @param opt          Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Step response samples.
[[nodiscard]] inline Value stepz(const Value &b, const Value &a = Value(), const Value &n = Value(), const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; stepz(b, a, n, fs, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref stepz.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param n            Number of samples.
/// @param fs           Optional sample rate.
/// @param opt          Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[s[, t]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> stepz(const Value &b, const Value &a = Value(), const Value &n = Value(), const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; stepz(b, a, n, fs, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Phase delay of digital filter (`[phi, w] = phasedelay(b[, a[, n[, fs[, opt]]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt          Optional `'whole'` flag.
/// @param outs         Output slice `[phi[, w]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void phasedelay(const Value &b, const Value &a, const Value &wOrN, const Value &fs, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt          Optional `'whole'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Phase delay in samples.
[[nodiscard]] inline Value phasedelay(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; phasedelay(b, a, wOrN, fs, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref phasedelay.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt          Optional `'whole'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[phi[, w]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> phasedelay(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; phasedelay(b, a, wOrN, fs, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Zero-phase response of real filter (`[hr, w, phi] = zerophase(b[, a[, n[, fs]]])`).
/// @param b            Numerator coefficients.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt1         Optional `'whole'` flag.
/// @param opt2         Optional trailing option.
/// @param outs         Output slice `[hr[, w[, phi]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void zerophase(const Value &b, const Value &a, const Value &wOrN, const Value &fs, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator coefficients.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt1         Optional `'whole'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Zero-phase amplitude response.
[[nodiscard]] inline Value zerophase(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value o; zerophase(b, a, wOrN, fs, opt1, opt2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref zerophase.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param b            Numerator coefficients.
/// @param a            Denominator (`1` default).
/// @param wOrN         Point count or frequency vector.
/// @param fs           Optional sample rate.
/// @param opt1         Optional `'whole'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[hr[, w[, phi]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> zerophase(const Value &b, const Value &a = Value(), const Value &wOrN = Value(), const Value &fs = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; zerophase(b, a, wOrN, fs, opt1, opt2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Determine whether filter is FIR (`isfir(b[, a])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Logical scalar true for FIR filters.
[[nodiscard]] NUMKIT_SIGNAL_API Value isfir(const Value &b, const Value &a = Value(), keel::Allocator *mr = nullptr);

/// @brief Determine whether filter is stable (`isstable(b[, a[, tol]])`).
/// @param b            Numerator, SOS matrix, or LTI model.
/// @param a            Denominator (`1` default).
/// @param tol          Optional root tolerance.
/// @param ctx          Optional plugin context for callback/class dispatch (`nullptr` standalone).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Logical scalar true if stable.
[[nodiscard]] NUMKIT_SIGNAL_API Value isstable(const Value &b, const Value &a = Value(), const Value &tol = Value(), PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Determine whether filter is minimum-phase (`isminphase(b[, a[, tol[, opt]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param tol          Optional tolerance.
/// @param opt          Optional flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Logical scalar true if minimum-phase.
[[nodiscard]] NUMKIT_SIGNAL_API Value isminphase(const Value &b, const Value &a = Value(), const Value &tol = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Determine whether filter is maximum-phase (`ismaxphase(b[, a[, tol[, opt]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param tol          Optional tolerance.
/// @param opt          Optional flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Logical scalar true if maximum-phase.
[[nodiscard]] NUMKIT_SIGNAL_API Value ismaxphase(const Value &b, const Value &a = Value(), const Value &tol = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Determine whether filter has linear phase (`islinphase(b[, a[, tol[, opt]]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param tol          Optional symmetry tolerance.
/// @param opt          Optional flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Logical scalar true if linear-phase.
[[nodiscard]] NUMKIT_SIGNAL_API Value islinphase(const Value &b, const Value &a = Value(), const Value &tol = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Determine whether filter is allpass (`isallpass(b[, a[, tol]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param tol          Optional magnitude tolerance.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Logical scalar true if allpass.
[[nodiscard]] NUMKIT_SIGNAL_API Value isallpass(const Value &b, const Value &a = Value(), const Value &tol = Value(), keel::Allocator *mr = nullptr);

/// @brief Filter order (`filtord(b[, a[, dim]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator (`1` default).
/// @param dim          Optional dimension.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Integer filter order.
[[nodiscard]] NUMKIT_SIGNAL_API Value filtord(const Value &b, const Value &a = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Determine linear-phase FIR filter type 1..4 (`firtype(b)`).
/// @param b            FIR filter coefficients.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             FIR type code (`1..4`).
[[nodiscard]] NUMKIT_SIGNAL_API Value firtype(const Value &b, keel::Allocator *mr = nullptr);

/// @brief Compute 2-norm or inf-norm of digital filter (`filternorm(b, a[, pnorm[, tol]])`).
/// @param b            Numerator or SOS matrix.
/// @param a            Denominator.
/// @param pnorm        Norm order (`2` default, or `Inf`).
/// @param tol          Optional tolerance.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Computed filter norm.
[[nodiscard]] NUMKIT_SIGNAL_API Value filternorm(const Value &b, const Value &a, const Value &pnorm = Value(), const Value &tol = Value(), keel::Allocator *mr = nullptr);

// ── Filter Design & Smoothing ─────────────────────────────────────────────────

/// @brief Butterworth digital/analog filter design (`[b, a] = butter(n, Wn[, ftype[, 's']])`).
/// @param n            Filter order.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional type (`'low'`, `'high'`, `'bandpass'`, `'stop'`).
/// @param opt1         Optional `'s'` or second flag.
/// @param opt2         Optional trailing flag.
/// @param outs         Output slice `[b[, a]]` or `[z, p, k]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void butter(const Value &n, const Value &wn, const Value &ftype, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Filter order.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional type (`'low'`, `'high'`, `'bandpass'`, `'stop'`).
/// @param opt1         Optional `'s'` or second flag.
/// @param opt2         Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Filter numerator or zeros.
[[nodiscard]] inline Value butter(const Value &n, const Value &wn, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value o; butter(n, wn, ftype, opt1, opt2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref butter.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param n            Filter order.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional type (`'low'`, `'high'`, `'bandpass'`, `'stop'`).
/// @param opt1         Optional `'s'` or second flag.
/// @param opt2         Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b[, a]]`, `[z, p, k]`, or `[A, B, C, D]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> butter(const Value &n, const Value &wn, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; butter(n, wn, ftype, opt1, opt2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Window-based FIR filter design (`fir1(n, Wn[, ftype[, window[, scale]]])`).
/// @param n            Filter order.
/// @param wn           Normalized cutoff frequency vector.
/// @param ftype        Optional type (`'low'`, `'high'`, `'bandpass'`, `'stop'`, `'DC-0'`, `'DC-1'`).
/// @param window       Optional window vector.
/// @param scale        Optional scaling (`'scale'` or `'noscale'`).
/// @param opt6         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Designed FIR impulse response.
[[nodiscard]] NUMKIT_SIGNAL_API Value fir1(const Value &n, const Value &wn, const Value &ftype = Value(), const Value &window = Value(), const Value &scale = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr);

/// @brief Least-squares linear-phase FIR design (`firls(n, f, a[, w[, ftype]])`).
/// @param n            Filter order.
/// @param f            Normalized frequency band edges.
/// @param a            Desired amplitudes.
/// @param w            Optional band weights.
/// @param ftype        Optional `'hilbert'` or `'differentiator'`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Designed FIR impulse response.
[[nodiscard]] NUMKIT_SIGNAL_API Value firls(const Value &n, const Value &f, const Value &a, const Value &w = Value(), const Value &ftype = Value(), keel::Allocator *mr = nullptr);

/// @brief Frequency sampling FIR filter design (`fir2(n, f, m[, npt[, lap[, window]]])`).
/// @param n            Filter order.
/// @param f            Normalized frequency grid.
/// @param m            Desired magnitude response.
/// @param npt          Optional grid size.
/// @param lap          Optional transition width.
/// @param window       Optional window vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Designed FIR impulse response.
[[nodiscard]] NUMKIT_SIGNAL_API Value fir2(const Value &n, const Value &f, const Value &m, const Value &npt = Value(), const Value &lap = Value(), const Value &window = Value(), keel::Allocator *mr = nullptr);

/// @brief Parks-McClellan optimal equiripple FIR design (`[b, err] = firpm(n, f, a[, w[, ftype[, lgrid]]])`).
/// @param n            Filter order.
/// @param f            Normalized frequency band edges.
/// @param a            Desired band amplitudes.
/// @param w            Optional band weights.
/// @param ftype        Optional `'hilbert'` or `'differentiator'`.
/// @param opt6         Optional grid density option.
/// @param outs         Output slice `[b[, err]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void firpm(const Value &n, const Value &f, const Value &a, const Value &w, const Value &ftype, const Value &opt6, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Filter order.
/// @param f            Normalized frequency band edges.
/// @param a            Desired band amplitudes.
/// @param w            Optional band weights.
/// @param ftype        Optional `'hilbert'` or `'differentiator'`.
/// @param opt6         Optional grid density option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Designed equiripple FIR coefficients.
[[nodiscard]] inline Value firpm(const Value &n, const Value &f, const Value &a, const Value &w = Value(), const Value &ftype = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr) { Value o; firpm(n, f, a, w, ftype, opt6, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref firpm.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param n            Filter order.
/// @param f            Normalized frequency band edges.
/// @param a            Desired band amplitudes.
/// @param w            Optional band weights.
/// @param ftype        Optional `'hilbert'` or `'differentiator'`.
/// @param opt6         Optional grid density option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b[, err]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> firpm(const Value &n, const Value &f, const Value &a, const Value &w = Value(), const Value &ftype = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; firpm(n, f, a, w, ftype, opt6, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Savitzky-Golay differentiation filters (`[b, g] = sgolay(order, framelen[, weights])`).
/// @param order        Polynomial order.
/// @param framelen     Odd frame length.
/// @param weights      Optional weighting vector.
/// @param outs         Output slice `[b[, g]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void sgolay(const Value &order, const Value &framelen, const Value &weights, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param order        Polynomial order.
/// @param framelen     Odd frame length.
/// @param weights      Optional weighting vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Smoothing filter matrix.
[[nodiscard]] inline Value sgolay(const Value &order, const Value &framelen, const Value &weights = Value(), keel::Allocator *mr = nullptr) { Value o; sgolay(order, framelen, weights, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref sgolay.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param order        Polynomial order.
/// @param framelen     Odd frame length.
/// @param weights      Optional weighting vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b[, g]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> sgolay(const Value &order, const Value &framelen, const Value &weights = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; sgolay(order, framelen, weights, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Savitzky-Golay polynomial smoothing filter (`sgolayfilt(x, order, framelen[, weights[, dim]])`).
/// @param x            Input vector or matrix.
/// @param order        Polynomial order.
/// @param framelen     Odd frame length.
/// @param weights      Optional weighting vector.
/// @param dim          Optional operating dimension.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Smoothed signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value sgolayfilt(const Value &x, const Value &order, const Value &framelen, const Value &weights = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Butterworth analog lowpass prototype (`[z, p, k] = buttap(n)`).
/// @param n            Prototype order.
/// @param outs         Output slice `[z[, p[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void buttap(const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Prototype order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Prototype zeros.
[[nodiscard]] inline Value buttap(const Value &n, keel::Allocator *mr = nullptr) { Value o; buttap(n, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref buttap.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param n            Prototype order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[z[, p[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> buttap(const Value &n, keel::Allocator *mr = nullptr) { Value outBuf_[N]; buttap(n, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Chebyshev Type I analog prototype (`[z, p, k] = cheb1ap(n, Rp)`).
/// @param n            Prototype order.
/// @param rp           Passband ripple in dB.
/// @param outs         Output slice `[z[, p[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cheb1ap(const Value &n, const Value &rp, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Prototype order.
/// @param rp           Passband ripple in dB.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Prototype zeros.
[[nodiscard]] inline Value cheb1ap(const Value &n, const Value &rp, keel::Allocator *mr = nullptr) { Value o; cheb1ap(n, rp, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cheb1ap.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param n            Prototype order.
/// @param rp           Passband ripple in dB.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[z[, p[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> cheb1ap(const Value &n, const Value &rp, keel::Allocator *mr = nullptr) { Value outBuf_[N]; cheb1ap(n, rp, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Chebyshev Type II analog prototype (`[z, p, k] = cheb2ap(n, Rs)`).
/// @param n            Prototype order.
/// @param rs           Stopband attenuation in dB.
/// @param outs         Output slice `[z[, p[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cheb2ap(const Value &n, const Value &rs, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Prototype order.
/// @param rs           Stopband attenuation in dB.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Prototype zeros.
[[nodiscard]] inline Value cheb2ap(const Value &n, const Value &rs, keel::Allocator *mr = nullptr) { Value o; cheb2ap(n, rs, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cheb2ap.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param n            Prototype order.
/// @param rs           Stopband attenuation in dB.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[z[, p[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> cheb2ap(const Value &n, const Value &rs, keel::Allocator *mr = nullptr) { Value outBuf_[N]; cheb2ap(n, rs, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Elliptic analog lowpass prototype (`[z, p, k] = ellipap(n, Rp, Rs)`).
/// @param n            Prototype order.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param outs         Output slice `[z[, p[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void ellipap(const Value &n, const Value &rp, const Value &rs, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Prototype order.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Prototype zeros.
[[nodiscard]] inline Value ellipap(const Value &n, const Value &rp, const Value &rs, keel::Allocator *mr = nullptr) { Value o; ellipap(n, rp, rs, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ellipap.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param n            Prototype order.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[z[, p[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> ellipap(const Value &n, const Value &rp, const Value &rs, keel::Allocator *mr = nullptr) { Value outBuf_[N]; ellipap(n, rp, rs, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Bessel analog lowpass prototype (`[z, p, k] = besselap(n)`).
/// @param n            Prototype order.
/// @param outs         Output slice `[z[, p[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void besselap(const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Prototype order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Prototype zeros.
[[nodiscard]] inline Value besselap(const Value &n, keel::Allocator *mr = nullptr) { Value o; besselap(n, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref besselap.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param n            Prototype order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[z[, p[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> besselap(const Value &n, keel::Allocator *mr = nullptr) { Value outBuf_[N]; besselap(n, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lowpass-to-lowpass analog frequency transformation (`lp2lp(b_or_z, a_or_p, k_or_wo[, ...])`).
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or cutoff frequency `Wo`.
/// @param d            Optional cutoff frequency `Wo` (ZPK form).
/// @param e            Optional trailing argument.
/// @param outs         Output slice `[bt, at]` or `[z, p, k]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void lp2lp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or cutoff frequency `Wo`.
/// @param d            Optional cutoff frequency `Wo` (ZPK form).
/// @param e            Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Transformed numerator or zeros.
[[nodiscard]] inline Value lp2lp(const Value &a, const Value &b, const Value &c, const Value &d = Value(), const Value &e = Value(), keel::Allocator *mr = nullptr) { Value o; lp2lp(a, b, c, d, e, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref lp2lp.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or cutoff frequency `Wo`.
/// @param d            Optional cutoff frequency `Wo` (ZPK form).
/// @param e            Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[bt, at]` or `[z, p, k]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> lp2lp(const Value &a, const Value &b, const Value &c, const Value &d = Value(), const Value &e = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; lp2lp(a, b, c, d, e, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lowpass-to-highpass analog frequency transformation (`lp2hp(b_or_z, a_or_p, k_or_wo[, ...])`).
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or cutoff frequency `Wo`.
/// @param d            Optional cutoff frequency `Wo` (ZPK form).
/// @param e            Optional trailing argument.
/// @param outs         Output slice `[bt, at]` or `[z, p, k]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void lp2hp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or cutoff frequency `Wo`.
/// @param d            Optional cutoff frequency `Wo` (ZPK form).
/// @param e            Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Transformed numerator or zeros.
[[nodiscard]] inline Value lp2hp(const Value &a, const Value &b, const Value &c, const Value &d = Value(), const Value &e = Value(), keel::Allocator *mr = nullptr) { Value o; lp2hp(a, b, c, d, e, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref lp2hp.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or cutoff frequency `Wo`.
/// @param d            Optional cutoff frequency `Wo` (ZPK form).
/// @param e            Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[bt, at]` or `[z, p, k]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> lp2hp(const Value &a, const Value &b, const Value &c, const Value &d = Value(), const Value &e = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; lp2hp(a, b, c, d, e, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lowpass-to-bandpass analog frequency transformation (`lp2bp(b_or_z, a_or_p, k_or_wo, wo_or_bw[, ...])`).
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or center frequency `Wo`.
/// @param d            Bandwidth `Bw` or center frequency `Wo`.
/// @param e            Optional bandwidth `Bw` (ZPK form).
/// @param f            Optional trailing argument.
/// @param outs         Output slice `[bt, at]` or `[z, p, k]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void lp2bp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e, const Value &f, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or center frequency `Wo`.
/// @param d            Bandwidth `Bw` or center frequency `Wo`.
/// @param e            Optional bandwidth `Bw` (ZPK form).
/// @param f            Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Transformed numerator or zeros.
[[nodiscard]] inline Value lp2bp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e = Value(), const Value &f = Value(), keel::Allocator *mr = nullptr) { Value o; lp2bp(a, b, c, d, e, f, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref lp2bp.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or center frequency `Wo`.
/// @param d            Bandwidth `Bw` or center frequency `Wo`.
/// @param e            Optional bandwidth `Bw` (ZPK form).
/// @param f            Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[bt, at]` or `[z, p, k]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> lp2bp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e = Value(), const Value &f = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; lp2bp(a, b, c, d, e, f, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lowpass-to-bandstop analog frequency transformation (`lp2bs(b_or_z, a_or_p, k_or_wo, wo_or_bw[, ...])`).
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or center frequency `Wo`.
/// @param d            Bandwidth `Bw` or center frequency `Wo`.
/// @param e            Optional bandwidth `Bw` (ZPK form).
/// @param f            Optional trailing argument.
/// @param outs         Output slice `[bt, at]` or `[z, p, k]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void lp2bs(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e, const Value &f, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or center frequency `Wo`.
/// @param d            Bandwidth `Bw` or center frequency `Wo`.
/// @param e            Optional bandwidth `Bw` (ZPK form).
/// @param f            Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Transformed numerator or zeros.
[[nodiscard]] inline Value lp2bs(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e = Value(), const Value &f = Value(), keel::Allocator *mr = nullptr) { Value o; lp2bs(a, b, c, d, e, f, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref lp2bs.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param a            Numerator or zeros.
/// @param b            Denominator or poles.
/// @param c            Gain or center frequency `Wo`.
/// @param d            Bandwidth `Bw` or center frequency `Wo`.
/// @param e            Optional bandwidth `Bw` (ZPK form).
/// @param f            Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[bt, at]` or `[z, p, k]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> lp2bs(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e = Value(), const Value &f = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; lp2bs(a, b, c, d, e, f, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Bilinear transformation from s-plane to z-plane (`bilinear(b_or_z, a_or_p, fs[, fp[, ...]])`).
/// @param b            Numerator or zeros.
/// @param a            Denominator or poles.
/// @param fs           Sample frequency or ZPK gain.
/// @param fp           Optional prewarp frequency or sample frequency.
/// @param p5           Optional trailing argument.
/// @param p6           Optional trailing argument.
/// @param outs         Output slice `[zd, pd, kd]`, `[Ad, Bd, Cd, Dd]`, or `[bd, ad]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void bilinear(const Value &b, const Value &a, const Value &fs, const Value &fp, const Value &p5, const Value &p6, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator or zeros.
/// @param a            Denominator or poles.
/// @param fs           Sample frequency or ZPK gain.
/// @param fp           Optional prewarp frequency or sample frequency.
/// @param p5           Optional trailing argument.
/// @param p6           Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Discrete numerator or zeros.
[[nodiscard]] inline Value bilinear(const Value &b, const Value &a, const Value &fs, const Value &fp = Value(), const Value &p5 = Value(), const Value &p6 = Value(), keel::Allocator *mr = nullptr) { Value o; bilinear(b, a, fs, fp, p5, p6, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref bilinear.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param b            Numerator or zeros.
/// @param a            Denominator or poles.
/// @param fs           Sample frequency or ZPK gain.
/// @param fp           Optional prewarp frequency or sample frequency.
/// @param p5           Optional trailing argument.
/// @param p6           Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[zd, pd, kd]`, `[Ad, Bd, Cd, Dd]`, or `[bd, ad]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> bilinear(const Value &b, const Value &a, const Value &fs, const Value &fp = Value(), const Value &p5 = Value(), const Value &p6 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; bilinear(b, a, fs, fp, p5, p6, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Impulse invariance analog-to-digital conversion (`[bz, az] = impinvar(b, a[, fs[, tol]])`).
/// @param b            Analog numerator coefficients.
/// @param a            Analog denominator coefficients.
/// @param fs           Optional sample frequency (`1` default).
/// @param tol          Optional pole multiplicity tolerance.
/// @param outs         Output slice `[bz[, az]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void impinvar(const Value &b, const Value &a, const Value &fs, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Analog numerator coefficients.
/// @param a            Analog denominator coefficients.
/// @param fs           Optional sample frequency (`1` default).
/// @param tol          Optional pole multiplicity tolerance.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Discrete numerator coefficients.
[[nodiscard]] inline Value impinvar(const Value &b, const Value &a, const Value &fs = Value(), const Value &tol = Value(), keel::Allocator *mr = nullptr) { Value o; impinvar(b, a, fs, tol, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref impinvar.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param b            Analog numerator coefficients.
/// @param a            Analog denominator coefficients.
/// @param fs           Optional sample frequency (`1` default).
/// @param tol          Optional pole multiplicity tolerance.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[bz[, az]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> impinvar(const Value &b, const Value &a, const Value &fs = Value(), const Value &tol = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; impinvar(b, a, fs, tol, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Laplace-transform frequency response (`[h, w] = freqs(b, a[, w])`).
/// @param b            Analog numerator coefficients.
/// @param a            Analog denominator coefficients.
/// @param w            Optional angular frequency vector or point count.
/// @param outs         Output slice `[h[, w]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void freqs(const Value &b, const Value &a, const Value &w, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Analog numerator coefficients.
/// @param a            Analog denominator coefficients.
/// @param w            Optional angular frequency vector or point count.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Analog frequency response vector.
[[nodiscard]] inline Value freqs(const Value &b, const Value &a, const Value &w = Value(), keel::Allocator *mr = nullptr) { Value o; freqs(b, a, w, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref freqs.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param b            Analog numerator coefficients.
/// @param a            Analog denominator coefficients.
/// @param w            Optional angular frequency vector or point count.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[h[, w]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> freqs(const Value &b, const Value &a, const Value &w = Value(), keel::Allocator *mr = nullptr) { Value b_[N]; freqs(b, a, w, keel::MutArrayRef<Value>(b_, N), mr); return moveValueOut<N>(b_); }

/// @brief Chebyshev Type I filter design (`[b, a] = cheby1(n, Rp, Wn[, ftype[, 's']])`).
/// @param n            Filter order.
/// @param rp           Passband ripple in dB.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional filter type.
/// @param opt1         Optional `'s'` flag.
/// @param opt2         Optional trailing option.
/// @param outs         Output slice `[b, a]` or `[z, p, k]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cheby1(const Value &n, const Value &rp, const Value &wn, const Value &ftype, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Filter order.
/// @param rp           Passband ripple in dB.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional filter type.
/// @param opt1         Optional `'s'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Filter numerator or zeros.
[[nodiscard]] inline Value cheby1(const Value &n, const Value &rp, const Value &wn, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value o; cheby1(n, rp, wn, ftype, opt1, opt2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cheby1.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param n            Filter order.
/// @param rp           Passband ripple in dB.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional filter type.
/// @param opt1         Optional `'s'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b, a]`, `[z, p, k]`, or `[A, B, C, D]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> cheby1(const Value &n, const Value &rp, const Value &wn, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; cheby1(n, rp, wn, ftype, opt1, opt2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Chebyshev Type II filter design (`[b, a] = cheby2(n, Rs, Wn[, ftype[, 's']])`).
/// @param n            Filter order.
/// @param rs           Stopband attenuation in dB.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional filter type.
/// @param opt1         Optional `'s'` flag.
/// @param opt2         Optional trailing option.
/// @param outs         Output slice `[b, a]` or `[z, p, k]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cheby2(const Value &n, const Value &rs, const Value &wn, const Value &ftype, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Filter order.
/// @param rs           Stopband attenuation in dB.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional filter type.
/// @param opt1         Optional `'s'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Filter numerator or zeros.
[[nodiscard]] inline Value cheby2(const Value &n, const Value &rs, const Value &wn, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value o; cheby2(n, rs, wn, ftype, opt1, opt2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cheby2.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param n            Filter order.
/// @param rs           Stopband attenuation in dB.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional filter type.
/// @param opt1         Optional `'s'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b, a]`, `[z, p, k]`, or `[A, B, C, D]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> cheby2(const Value &n, const Value &rs, const Value &wn, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; cheby2(n, rs, wn, ftype, opt1, opt2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Elliptic (Cauer) filter design (`[b, a] = ellip(n, Rp, Rs, Wn[, ftype[, 's']])`).
/// @param n            Filter order.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional filter type.
/// @param opt1         Optional `'s'` flag.
/// @param opt2         Optional trailing option.
/// @param outs         Output slice `[b, a]` or `[z, p, k]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void ellip(const Value &n, const Value &rp, const Value &rs, const Value &wn, const Value &ftype, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Filter order.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional filter type.
/// @param opt1         Optional `'s'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Filter numerator or zeros.
[[nodiscard]] inline Value ellip(const Value &n, const Value &rp, const Value &rs, const Value &wn, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value o; ellip(n, rp, rs, wn, ftype, opt1, opt2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ellip.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param n            Filter order.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param wn           Normalized or analog cutoff frequency.
/// @param ftype        Optional filter type.
/// @param opt1         Optional `'s'` flag.
/// @param opt2         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b, a]`, `[z, p, k]`, or `[A, B, C, D]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> ellip(const Value &n, const Value &rp, const Value &rs, const Value &wn, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; ellip(n, rp, rs, wn, ftype, opt1, opt2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Bessel analog filter design (`[b, a] = besself(n, Wo[, ftype])`).
/// @param n            Filter order.
/// @param wo           Angular cutoff frequency vector.
/// @param ftype        Optional filter type.
/// @param opt1         Optional trailing argument.
/// @param opt2         Optional trailing argument.
/// @param outs         Output slice `[b[, a]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void besself(const Value &n, const Value &wo, const Value &ftype, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Filter order.
/// @param wo           Angular cutoff frequency vector.
/// @param ftype        Optional filter type.
/// @param opt1         Optional trailing argument.
/// @param opt2         Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Analog filter numerator.
[[nodiscard]] inline Value besself(const Value &n, const Value &wo, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value o; besself(n, wo, ftype, opt1, opt2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref besself.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param n            Filter order.
/// @param wo           Angular cutoff frequency vector.
/// @param ftype        Optional filter type.
/// @param opt1         Optional trailing argument.
/// @param opt2         Optional trailing argument.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b, a]`, `[z, p, k]`, or `[A, B, C, D]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> besself(const Value &n, const Value &wo, const Value &ftype = Value(), const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; besself(n, wo, ftype, opt1, opt2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Butterworth filter minimum order (`[n, Wn] = buttord(Wp, Ws, Rp, Rs[, 's'])`).
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param outs         Output slice `[n[, Wn]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void buttord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Minimum filter order scalar.
[[nodiscard]] inline Value buttord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; buttord(wp, ws, rp, rs, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref buttord.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[n[, Wn]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> buttord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; buttord(wp, ws, rp, rs, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Chebyshev Type I filter minimum order (`[n, Wn] = cheb1ord(Wp, Ws, Rp, Rs[, 's'])`).
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param outs         Output slice `[n[, Wn]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cheb1ord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Minimum filter order scalar.
[[nodiscard]] inline Value cheb1ord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; cheb1ord(wp, ws, rp, rs, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cheb1ord.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[n[, Wn]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> cheb1ord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; cheb1ord(wp, ws, rp, rs, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Chebyshev Type II filter minimum order (`[n, Wn] = cheb2ord(Wp, Ws, Rp, Rs[, 's'])`).
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param outs         Output slice `[n[, Wn]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cheb2ord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Minimum filter order scalar.
[[nodiscard]] inline Value cheb2ord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; cheb2ord(wp, ws, rp, rs, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cheb2ord.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[n[, Wn]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> cheb2ord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; cheb2ord(wp, ws, rp, rs, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Kaiser window FIR order estimation (`[n, Wn, beta, ftype] = kaiserord(f, a, dev[, fs[, 'cell']])`).
/// @param f            Band edge frequencies.
/// @param a            Band amplitudes.
/// @param dev          Maximum band deviations.
/// @param fs           Optional sample rate.
/// @param cellFlag     Optional `'cell'` output flag.
/// @param outs         Output slice `[n[, Wn[, beta[, ftype]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void kaiserord(const Value &f, const Value &a, const Value &dev, const Value &fs, const Value &cellFlag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param f            Band edge frequencies.
/// @param a            Band amplitudes.
/// @param dev          Maximum band deviations.
/// @param fs           Optional sample rate.
/// @param cellFlag     Optional `'cell'` output flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Estimated FIR filter order.
[[nodiscard]] inline Value kaiserord(const Value &f, const Value &a, const Value &dev, const Value &fs = Value(), const Value &cellFlag = Value(), keel::Allocator *mr = nullptr) { Value o; kaiserord(f, a, dev, fs, cellFlag, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref kaiserord.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param f            Band edge frequencies.
/// @param a            Band amplitudes.
/// @param dev          Maximum band deviations.
/// @param fs           Optional sample rate.
/// @param cellFlag     Optional `'cell'` output flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[n[, Wn[, beta[, ftype]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> kaiserord(const Value &f, const Value &a, const Value &dev, const Value &fs = Value(), const Value &cellFlag = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; kaiserord(f, a, dev, fs, cellFlag, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Elliptic filter minimum order (`[n, Wn] = ellipord(Wp, Ws, Rp, Rs[, 's'])`).
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param outs         Output slice `[n[, Wn]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void ellipord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Minimum filter order scalar.
[[nodiscard]] inline Value ellipord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; ellipord(wp, ws, rp, rs, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ellipord.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param wp           Passband corner frequency.
/// @param ws           Stopband corner frequency.
/// @param rp           Passband ripple in dB.
/// @param rs           Stopband attenuation in dB.
/// @param opt          Optional `'s'` analog flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[n[, Wn]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> ellipord(const Value &wp, const Value &ws, const Value &rp, const Value &rs, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; ellipord(wp, ws, rp, rs, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Parks-McClellan FIR order estimation (`[n, fo, ao, w] = firpmord(f, a, dev[, fs[, 'cell']])`).
/// @param f            Band edge frequencies.
/// @param a            Band amplitudes.
/// @param dev          Maximum band deviations.
/// @param fs           Optional sample rate.
/// @param cellFlag     Optional `'cell'` output flag.
/// @param outs         Output slice `[n[, fo[, ao[, w]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void firpmord(const Value &f, const Value &a, const Value &dev, const Value &fs, const Value &cellFlag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param f            Band edge frequencies.
/// @param a            Band amplitudes.
/// @param dev          Maximum band deviations.
/// @param fs           Optional sample rate.
/// @param cellFlag     Optional `'cell'` output flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Estimated FIR filter order.
[[nodiscard]] inline Value firpmord(const Value &f, const Value &a, const Value &dev, const Value &fs = Value(), const Value &cellFlag = Value(), keel::Allocator *mr = nullptr) { Value o; firpmord(f, a, dev, fs, cellFlag, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref firpmord.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param f            Band edge frequencies.
/// @param a            Band amplitudes.
/// @param dev          Maximum band deviations.
/// @param fs           Optional sample rate.
/// @param cellFlag     Optional `'cell'` output flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[n[, fo[, ao[, w]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> firpmord(const Value &f, const Value &a, const Value &dev, const Value &fs = Value(), const Value &cellFlag = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; firpmord(f, a, dev, fs, cellFlag, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Filter Implementation & Conversions ───────────────────────────────────────

/// @brief Convert filter section cell array to SOS (`[sos, g] = cell2sos(c)`).
/// @param c            Cell array of second-order section pairs.
/// @param outs         Output slice `[sos[, g]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cell2sos(const Value &c, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param c            Cell array of second-order section pairs.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Second-order sections matrix.
[[nodiscard]] inline Value cell2sos(const Value &c, keel::Allocator *mr = nullptr) { Value o; cell2sos(c, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cell2sos.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param c            Cell array of second-order section pairs.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[sos[, g]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> cell2sos(const Value &c, keel::Allocator *mr = nullptr) { Value outBuf_[N]; cell2sos(c, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Cascaded transfer function to zero-pole-gain (`[z, p, k] = ctf2zp(num[, den[, sv]])`).
/// @param num          Section numerators matrix.
/// @param den          Optional section denominators matrix (`1` default).
/// @param sv           Optional section scale values.
/// @param outs         Output slice `[z[, p[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void ctf2zp(const Value &num, const Value &den, const Value &sv, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param num          Section numerators matrix.
/// @param den          Optional section denominators matrix (`1` default).
/// @param sv           Optional section scale values.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Zeros column vector.
[[nodiscard]] inline Value ctf2zp(const Value &num, const Value &den = Value(), const Value &sv = Value(), keel::Allocator *mr = nullptr) { Value o; ctf2zp(num, den, sv, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ctf2zp.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param num          Section numerators matrix.
/// @param den          Optional section denominators matrix (`1` default).
/// @param sv           Optional section scale values.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[z[, p[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> ctf2zp(const Value &num, const Value &den = Value(), const Value &sv = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; ctf2zp(num, den, sv, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Scale cascaded transfer function numerators (`scaleFilterSections(num, sv)`).
/// @param num          Section numerators matrix.
/// @param sv           Scale values scalar or vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Scaled numerator sections matrix.
[[nodiscard]] NUMKIT_SIGNAL_API Value scaleFilterSections(const Value &num, const Value &sv, keel::Allocator *mr = nullptr);

/// @brief Convert transfer function to SOS (`[sos, g] = tf2sos(b, a[, order[, scale]])`).
/// @param b            Numerator polynomial.
/// @param a            Denominator polynomial.
/// @param order        Optional `'up'` or `'down'` ordering.
/// @param scale        Optional norm scaling (`'none'`, `'inf'`, `'two'`).
/// @param outs         Output slice `[sos[, g]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void tf2sos(const Value &b, const Value &a, const Value &order, const Value &scale, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator polynomial.
/// @param a            Denominator polynomial.
/// @param order        Optional `'up'` or `'down'` ordering.
/// @param scale        Optional norm scaling (`'none'`, `'inf'`, `'two'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Second-order sections matrix.
[[nodiscard]] inline Value tf2sos(const Value &b, const Value &a, const Value &order = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr) { Value o; tf2sos(b, a, order, scale, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref tf2sos.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param b            Numerator polynomial.
/// @param a            Denominator polynomial.
/// @param order        Optional `'up'` or `'down'` ordering.
/// @param scale        Optional norm scaling (`'none'`, `'inf'`, `'two'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[sos[, g]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> tf2sos(const Value &b, const Value &a, const Value &order = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; tf2sos(b, a, order, scale, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert zero-pole-gain to SOS (`[sos, g] = zp2sos(z, p[, k[, order[, scale[, zeroflag]]]])`).
/// @param z            Zeros vector.
/// @param p            Poles vector.
/// @param k            Optional scalar gain (`1` default).
/// @param order        Optional ordering string.
/// @param scale        Optional scaling string.
/// @param zeroflag     Optional trailing flag.
/// @param outs         Output slice `[sos[, g]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void zp2sos(const Value &z, const Value &p, const Value &k, const Value &order, const Value &scale, const Value &zeroflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param z            Zeros vector.
/// @param p            Poles vector.
/// @param k            Optional scalar gain (`1` default).
/// @param order        Optional ordering string.
/// @param scale        Optional scaling string.
/// @param zeroflag     Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Second-order sections matrix.
[[nodiscard]] inline Value zp2sos(const Value &z, const Value &p, const Value &k = Value(), const Value &order = Value(), const Value &scale = Value(), const Value &zeroflag = Value(), keel::Allocator *mr = nullptr) { Value o; zp2sos(z, p, k, order, scale, zeroflag, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref zp2sos.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param z            Zeros vector.
/// @param p            Poles vector.
/// @param k            Optional scalar gain (`1` default).
/// @param order        Optional ordering string.
/// @param scale        Optional scaling string.
/// @param zeroflag     Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[sos[, g]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> zp2sos(const Value &z, const Value &p, const Value &k = Value(), const Value &order = Value(), const Value &scale = Value(), const Value &zeroflag = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; zp2sos(z, p, k, order, scale, zeroflag, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert SOS matrix to transfer function (`[b, a] = sos2tf(sos[, g])`).
/// @param sos          `L x 6` SOS matrix.
/// @param g            Optional overall scalar gain (`1` default).
/// @param outs         Output slice `[b[, a]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void sos2tf(const Value &sos, const Value &g, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sos          `L x 6` SOS matrix.
/// @param g            Optional overall scalar gain (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Numerator polynomial.
[[nodiscard]] inline Value sos2tf(const Value &sos, const Value &g = Value(), keel::Allocator *mr = nullptr) { Value o; sos2tf(sos, g, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref sos2tf.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param sos          `L x 6` SOS matrix.
/// @param g            Optional overall scalar gain (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b[, a]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> sos2tf(const Value &sos, const Value &g = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; sos2tf(sos, g, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert SOS matrix to zero-pole-gain (`[z, p, k] = sos2zp(sos[, g])`).
/// @param sos          `L x 6` SOS matrix.
/// @param g            Optional overall scalar gain (`1` default).
/// @param outs         Output slice `[z[, p[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void sos2zp(const Value &sos, const Value &g, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sos          `L x 6` SOS matrix.
/// @param g            Optional overall scalar gain (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Zeros column vector.
[[nodiscard]] inline Value sos2zp(const Value &sos, const Value &g = Value(), keel::Allocator *mr = nullptr) { Value o; sos2zp(sos, g, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref sos2zp.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param sos          `L x 6` SOS matrix.
/// @param g            Optional overall scalar gain (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[z[, p[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> sos2zp(const Value &sos, const Value &g = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; sos2zp(sos, g, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert transfer function to zero-pole-gain (`[z, p, k] = tf2zpk(b[, a])`).
/// @param b            Numerator polynomial.
/// @param a            Optional denominator polynomial (`1` default).
/// @param outs         Output slice `[z[, p[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void tf2zpk(const Value &b, const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator polynomial.
/// @param a            Optional denominator polynomial (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Zeros vector.
[[nodiscard]] inline Value tf2zpk(const Value &b, const Value &a = Value(), keel::Allocator *mr = nullptr) { Value o; tf2zpk(b, a, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref tf2zpk.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param b            Numerator polynomial.
/// @param a            Optional denominator polynomial (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[z[, p[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> tf2zpk(const Value &b, const Value &a = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; tf2zpk(b, a, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert transfer function to state-space (`[A, B, C, D] = tf2ss(b, a)`).
/// @param b            Numerator polynomial.
/// @param a            Denominator polynomial.
/// @param outs         Output slice `[A[, B[, C[, D]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void tf2ss(const Value &b, const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b            Numerator polynomial.
/// @param a            Denominator polynomial.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             State transition matrix `A`.
[[nodiscard]] inline Value tf2ss(const Value &b, const Value &a, keel::Allocator *mr = nullptr) { Value o; tf2ss(b, a, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref tf2ss.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param b            Numerator polynomial.
/// @param a            Denominator polynomial.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[A[, B[, C[, D]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> tf2ss(const Value &b, const Value &a, keel::Allocator *mr = nullptr) { Value outBuf_[N]; tf2ss(b, a, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert state-space to transfer function (`[b, a] = ss2tf(A, B, C, D[, iu])`).
/// @param a            State matrix `A`.
/// @param b            Input matrix `B`.
/// @param c            Output matrix `C`.
/// @param d            Feedthrough matrix `D`.
/// @param iu           Optional 1-based input index (`1` default).
/// @param outs         Output slice `[b[, a]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void ss2tf(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a            State matrix `A`.
/// @param b            Input matrix `B`.
/// @param c            Output matrix `C`.
/// @param d            Feedthrough matrix `D`.
/// @param iu           Optional 1-based input index (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Numerator polynomial.
[[nodiscard]] inline Value ss2tf(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu = Value(), keel::Allocator *mr = nullptr) { Value o; ss2tf(a, b, c, d, iu, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ss2tf.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param a            State matrix `A`.
/// @param b            Input matrix `B`.
/// @param c            Output matrix `C`.
/// @param d            Feedthrough matrix `D`.
/// @param iu           Optional 1-based input index (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b[, a]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> ss2tf(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; ss2tf(a, b, c, d, iu, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert state-space to zero-pole-gain (`[z, p, k] = ss2zp(A, B, C, D[, iu])`).
/// @param a            State matrix `A`.
/// @param b            Input matrix `B`.
/// @param c            Output matrix `C`.
/// @param d            Feedthrough matrix `D`.
/// @param iu           Optional 1-based input index (`1` default).
/// @param outs         Output slice `[z[, p[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void ss2zp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a            State matrix `A`.
/// @param b            Input matrix `B`.
/// @param c            Output matrix `C`.
/// @param d            Feedthrough matrix `D`.
/// @param iu           Optional 1-based input index (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Zeros vector.
[[nodiscard]] inline Value ss2zp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu = Value(), keel::Allocator *mr = nullptr) { Value o; ss2zp(a, b, c, d, iu, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ss2zp.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param a            State matrix `A`.
/// @param b            Input matrix `B`.
/// @param c            Output matrix `C`.
/// @param d            Feedthrough matrix `D`.
/// @param iu           Optional 1-based input index (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[z[, p[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> ss2zp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; ss2zp(a, b, c, d, iu, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert zero-pole-gain to state-space (`[A, B, C, D] = zp2ss(z, p, k)`).
/// @param z            Zeros vector.
/// @param p            Poles vector.
/// @param k            Scalar gain.
/// @param outs         Output slice `[A[, B[, C[, D]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void zp2ss(const Value &z, const Value &p, const Value &k, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param z            Zeros vector.
/// @param p            Poles vector.
/// @param k            Scalar gain.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             State transition matrix `A`.
[[nodiscard]] inline Value zp2ss(const Value &z, const Value &p, const Value &k, keel::Allocator *mr = nullptr) { Value o; zp2ss(z, p, k, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref zp2ss.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param z            Zeros vector.
/// @param p            Poles vector.
/// @param k            Scalar gain.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[A[, B[, C[, D]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> zp2ss(const Value &z, const Value &p, const Value &k, keel::Allocator *mr = nullptr) { Value outBuf_[N]; zp2ss(z, p, k, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert SOS matrix to state-space (`[A, B, C, D] = sos2ss(sos[, g])`).
/// @param sos          `L x 6` SOS matrix.
/// @param g            Optional overall scalar gain (`1` default).
/// @param outs         Output slice `[A[, B[, C[, D]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void sos2ss(const Value &sos, const Value &g, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sos          `L x 6` SOS matrix.
/// @param g            Optional overall scalar gain (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             State transition matrix `A`.
[[nodiscard]] inline Value sos2ss(const Value &sos, const Value &g = Value(), keel::Allocator *mr = nullptr) { Value o; sos2ss(sos, g, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref sos2ss.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param sos          `L x 6` SOS matrix.
/// @param g            Optional overall scalar gain (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[A[, B[, C[, D]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> sos2ss(const Value &sos, const Value &g = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; sos2ss(sos, g, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert state-space to SOS matrix (`[sos, g] = ss2sos(A, B, C, D[, iu[, order[, scale]]])`).
/// @param a            State matrix `A`.
/// @param b            Input matrix `B`.
/// @param c            Output matrix `C`.
/// @param d            Feedthrough matrix `D`.
/// @param iu           Optional 1-based input index.
/// @param order        Optional section ordering.
/// @param scale        Optional scaling norm.
/// @param outs         Output slice `[sos[, g]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void ss2sos(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu, const Value &order, const Value &scale, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a            State matrix `A`.
/// @param b            Input matrix `B`.
/// @param c            Output matrix `C`.
/// @param d            Feedthrough matrix `D`.
/// @param iu           Optional 1-based input index.
/// @param order        Optional section ordering.
/// @param scale        Optional scaling norm.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Second-order sections matrix.
[[nodiscard]] inline Value ss2sos(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu = Value(), const Value &order = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr) { Value o; ss2sos(a, b, c, d, iu, order, scale, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ss2sos.
/// @tparam N            Number of outputs (`N >= 2u && N <= 2u`).
/// @param a            State matrix `A`.
/// @param b            Input matrix `B`.
/// @param c            Output matrix `C`.
/// @param d            Feedthrough matrix `D`.
/// @param iu           Optional 1-based input index.
/// @param order        Optional section ordering.
/// @param scale        Optional scaling norm.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[sos[, g]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 2u) [[nodiscard]] inline ValueOut<N> ss2sos(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu = Value(), const Value &order = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; ss2sos(a, b, c, d, iu, order, scale, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Multirate Signal Processing ───────────────────────────────────────────────

/// @brief Decrease sample rate by integer factor (`downsample(x, n[, phase])`).
/// @param x            Input vector or matrix.
/// @param n            Positive integer downsampling factor.
/// @param phase        Optional sample phase offset (`0` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Downsampled signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value downsample(const Value &x, const Value &n, const Value &phase = Value(), keel::Allocator *mr = nullptr);

/// @brief Increase sample rate by inserting zeros (`upsample(x, n[, phase])`).
/// @param x            Input vector or matrix.
/// @param n            Positive integer upsampling factor.
/// @param phase        Optional sample phase offset (`0` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Upsampled signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value upsample(const Value &x, const Value &n, const Value &phase = Value(), keel::Allocator *mr = nullptr);

/// @brief Lowpass filter and downsample (`decimate(x, r[, n[, ftype]])`).
/// @param x            Input signal vector.
/// @param r            Positive integer decimation factor.
/// @param n            Optional filter order (`8` for IIR, `30` for FIR).
/// @param ftype        Optional `'fir'` or `'iir'` method.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Decimated signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value decimate(const Value &x, const Value &r, const Value &n = Value(), const Value &ftype = Value(), keel::Allocator *mr = nullptr);

/// @brief Change sample rate by rational factor or nonuniform time vector (`[y, ty, b] = resample(x, ...)`).
/// @param x            Input signal.
/// @param p            Upsampling factor or nonuniform time vector.
/// @param q            Downsampling factor.
/// @param n            Optional filter half-length (`10` default).
/// @param beta         Optional Kaiser parameter (`5` default).
/// @param outs         Output slice `[y[, b]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void resample(const Value &x, const Value &p, const Value &q, const Value &n, const Value &beta, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal.
/// @param pOrTx        Upsampling factor or nonuniform sample times.
/// @param opts         Trailing optional arguments (`q, n, beta`, `fs, method`, `'Dimension', dim`).
/// @param outs         Output slice `[y[, b_or_ty[, b]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void resample(const Value &x, const Value &pOrTx, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal.
/// @param p            Upsampling factor.
/// @param q            Downsampling factor.
/// @param n            Optional filter half-length (`10` default).
/// @param beta         Optional Kaiser parameter (`5` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Resampled signal.
[[nodiscard]] inline Value resample(const Value &x, const Value &p, const Value &q, const Value &n = Value(), const Value &beta = Value(), keel::Allocator *mr = nullptr) { Value o; resample(x, p, q, n, beta, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @overload
/// @param x            Input signal.
/// @param pOrTx        Upsampling factor or nonuniform sample times.
/// @param opts         Trailing optional arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Resampled signal.
[[nodiscard]] inline Value resample(const Value &x, const Value &pOrTx, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr) { Value o; resample(x, pOrTx, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref resample.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal.
/// @param p            Upsampling factor.
/// @param q            Downsampling factor.
/// @param n            Optional filter half-length (`10` default).
/// @param beta         Optional Kaiser parameter (`5` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[y[, b]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> resample(const Value &x, const Value &p, const Value &q, const Value &n = Value(), const Value &beta = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; resample(x, p, q, n, beta, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Typed multi-output variadic @ref resample.
/// @tparam N            Number of outputs (`2u <= N <= 3u`).
/// @param x            Input signal.
/// @param pOrTx        Upsampling factor or nonuniform sample times.
/// @param opts         Trailing optional arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[y[, b_or_ty[, b]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> resample(const Value &x, const Value &pOrTx, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr) { Value outBuf_[N]; resample(x, pOrTx, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Upsample, FIR filter, and downsample (`upfirdn(x, h[, p[, q]])`).
/// @param x            Input signal vector or matrix.
/// @param h            FIR impulse response vector.
/// @param p            Optional upsampling factor (`1` default).
/// @param q            Optional downsampling factor (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Multirate-filtered output.
[[nodiscard]] NUMKIT_SIGNAL_API Value upfirdn(const Value &x, const Value &h, const Value &p = Value(), const Value &q = Value(), keel::Allocator *mr = nullptr);

/// @brief Insert zeros and lowpass-interpolate (`[y, b] = interp(x, r[, l[, alpha]])`).
/// @param x            Input signal vector.
/// @param r            Positive integer interpolation factor.
/// @param l            Optional filter order parameter (`4` default).
/// @param alpha        Optional normalized cutoff (`0.5` default).
/// @param outs         Output slice `[y[, b]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void interp(const Value &x, const Value &r, const Value &l, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector.
/// @param r            Positive integer interpolation factor.
/// @param l            Optional filter order parameter (`4` default).
/// @param alpha        Optional normalized cutoff (`0.5` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Interpolated signal.
[[nodiscard]] inline Value interp(const Value &x, const Value &r, const Value &l = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr) { Value o; interp(x, r, l, alpha, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref interp.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal vector.
/// @param r            Positive integer interpolation factor.
/// @param l            Optional filter order parameter (`4` default).
/// @param alpha        Optional normalized cutoff (`0.5` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[y[, b]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> interp(const Value &x, const Value &r, const Value &l = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; interp(x, r, l, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Interpolation FIR filter design (`intfilt(r, l, alpha)`).
/// @param r            Interpolation factor.
/// @param l            Half-filter length or Lagrange order.
/// @param alpha        Normalized cutoff frequency or `'Lagrange'`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Interpolation filter coefficients.
[[nodiscard]] NUMKIT_SIGNAL_API Value intfilt(const Value &r, const Value &l, const Value &alpha, keel::Allocator *mr = nullptr);

/// @brief Overlap-add FFT-based FIR filtering (`fftfilt(b, x[, nfft])`).
/// @param b            FIR filter coefficients.
/// @param x            Input signal vector or matrix.
/// @param nfft         Optional FFT block size.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Filtered signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value fftfilt(const Value &b, const Value &x, const Value &nfft = Value(), keel::Allocator *mr = nullptr);

// ── Spectral Analysis ─────────────────────────────────────────────────────────

/// @brief Analyze signals in time and frequency (`[p, f, t] = pspectrum(x, ...)`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[p[, f[, t]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void pspectrum(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Power spectrum or spectrogram.
[[nodiscard]] inline Value pspectrum(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; pspectrum(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref pspectrum.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[p[, f[, t]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> pspectrum(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; pspectrum(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Periodogram power spectral density estimate (`[pxx, f, conf] = periodogram(x, ...)`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[pxx[, f[, conf]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void periodogram(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Power spectral density estimate.
[[nodiscard]] inline Value periodogram(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; periodogram(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref periodogram.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[pxx[, f[, conf]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> periodogram(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; periodogram(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief MUSIC pseudospectrum estimate (`[pxx, w] = pmusic(x, p, ...)`).
/// @param x            Signal vector or correlation matrix.
/// @param p            Signal subspace dimension or threshold.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[pxx[, w]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void pmusic(const Value &x, const Value &p, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Signal vector or correlation matrix.
/// @param p            Signal subspace dimension or threshold.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             MUSIC pseudospectrum.
[[nodiscard]] inline Value pmusic(const Value &x, const Value &p, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; pmusic(x, p, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref pmusic.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Signal vector or correlation matrix.
/// @param p            Signal subspace dimension or threshold.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[pxx[, w]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> pmusic(const Value &x, const Value &p, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; pmusic(x, p, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Eigenvector pseudospectrum estimate (`[pxx, w] = peig(x, p, ...)`).
/// @param x            Signal vector or correlation matrix.
/// @param p            Signal subspace dimension or threshold.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[pxx[, w]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void peig(const Value &x, const Value &p, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Signal vector or correlation matrix.
/// @param p            Signal subspace dimension or threshold.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Eigenvector pseudospectrum.
[[nodiscard]] inline Value peig(const Value &x, const Value &p, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; peig(x, p, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref peig.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Signal vector or correlation matrix.
/// @param p            Signal subspace dimension or threshold.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[pxx[, w]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> peig(const Value &x, const Value &p, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; peig(x, p, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Welch power spectral density estimate (`[pxx, f, pxxc] = pwelch(x, ...)`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[pxx[, f[, pxxc]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void pwelch(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Welch PSD estimate.
[[nodiscard]] inline Value pwelch(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; pwelch(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref pwelch.
/// @tparam N            Number of outputs (`2u <= N <= 3u`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[pxx[, f[, pxxc]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> pwelch(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; pwelch(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Cross power spectral density (`[pxy, f] = cpsd(x, y, ...)`).
/// @param x            First signal.
/// @param y            Second signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[pxy[, f]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cpsd(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            First signal.
/// @param y            Second signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Cross power spectral density.
[[nodiscard]] inline Value cpsd(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; cpsd(x, y, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cpsd.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            First signal.
/// @param y            Second signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[pxy[, f]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> cpsd(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; cpsd(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Magnitude-squared coherence (`[cxy, f] = mscohere(x, y, ...)`).
/// @param x            First signal.
/// @param y            Second signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[cxy[, f]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void mscohere(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            First signal.
/// @param y            Second signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Magnitude-squared coherence estimate.
[[nodiscard]] inline Value mscohere(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; mscohere(x, y, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref mscohere.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            First signal.
/// @param y            Second signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[cxy[, f]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> mscohere(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; mscohere(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Transfer function estimate (`[txy, f] = tfestimate(x, y, ...)`).
/// @param x            Input signal.
/// @param y            Output signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[txy[, f]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void tfestimate(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal.
/// @param y            Output signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Transfer function estimate.
[[nodiscard]] inline Value tfestimate(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; tfestimate(x, y, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref tfestimate.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal.
/// @param y            Output signal.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[txy[, f]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> tfestimate(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; tfestimate(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Yule-Walker AR PSD estimate (`[pxx, f, pxxc] = pyulear(x, order, ...)`).
/// @param x            Input signal vector or matrix.
/// @param order        AR model order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[pxx[, f[, pxxc]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void pyulear(const Value &x, const Value &order, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param order        AR model order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Yule-Walker PSD estimate.
[[nodiscard]] inline Value pyulear(const Value &x, const Value &order, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; pyulear(x, order, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref pyulear.
/// @tparam N            Number of outputs (`2u <= N <= 3u`).
/// @param x            Input signal vector or matrix.
/// @param order        AR model order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[pxx[, f[, pxxc]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> pyulear(const Value &x, const Value &order, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; pyulear(x, order, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Burg AR PSD estimate (`[pxx, f, pxxc] = pburg(x, order, ...)`).
/// @param x            Input signal vector or matrix.
/// @param order        AR model order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[pxx[, f[, pxxc]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void pburg(const Value &x, const Value &order, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param order        AR model order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Burg PSD estimate.
[[nodiscard]] inline Value pburg(const Value &x, const Value &order, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; pburg(x, order, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref pburg.
/// @tparam N            Number of outputs (`2u <= N <= 3u`).
/// @param x            Input signal vector or matrix.
/// @param order        AR model order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[pxx[, f[, pxxc]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> pburg(const Value &x, const Value &order, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; pburg(x, order, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Average power in frequency band (`bandpower(x[, fs_or_f[, freqrange[, ...]]])`).
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional two-element frequency band or `'psd'`.
/// @param arg4         Optional `'psd'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Average band power.
[[nodiscard]] NUMKIT_SIGNAL_API Value bandpower(const Value &x, const Value &arg2 = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr);

/// @brief Mean normalized or Hz frequency (`[freq, power] = meanfreq(x[, fs_or_f[, freqrange[, opt]]])`).
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional frequency range or `'psd'`.
/// @param arg4         Optional `'psd'` flag.
/// @param outs         Output slice `[freq[, power]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void meanfreq(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional frequency range or `'psd'`.
/// @param arg4         Optional `'psd'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Mean frequency.
[[nodiscard]] inline Value meanfreq(const Value &x, const Value &arg2 = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value o; meanfreq(x, arg2, arg3, arg4, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref meanfreq.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional frequency range or `'psd'`.
/// @param arg4         Optional `'psd'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[freq, power]`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> meanfreq(const Value &x, const Value &arg2 = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; meanfreq(x, arg2, arg3, arg4, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Median normalized or Hz frequency (`[freq, power] = medfreq(x[, fs_or_f[, freqrange[, opt]]])`).
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional frequency range or `'psd'`.
/// @param arg4         Optional `'psd'` flag.
/// @param outs         Output slice `[freq[, power]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void medfreq(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional frequency range or `'psd'`.
/// @param arg4         Optional `'psd'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Median frequency.
[[nodiscard]] inline Value medfreq(const Value &x, const Value &arg2 = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value o; medfreq(x, arg2, arg3, arg4, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref medfreq.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional frequency range or `'psd'`.
/// @param arg4         Optional `'psd'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[freq, power]`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> medfreq(const Value &x, const Value &arg2 = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; medfreq(x, arg2, arg3, arg4, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Equivalent noise bandwidth (`enbw(win[, fs])`).
/// @param win          Window vector.
/// @param fs           Optional sample rate.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Equivalent noise bandwidth.
[[nodiscard]] NUMKIT_SIGNAL_API Value enbw(const Value &win, const Value &fs = Value(), keel::Allocator *mr = nullptr);

/// @brief Occupied bandwidth (`[bw, flo, fhi, power] = obw(x, ...)`).
/// @param x            Input signal or PSD estimate.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[bw[, flo[, fhi[, power]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void obw(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal or PSD estimate.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Occupied bandwidth.
[[nodiscard]] inline Value obw(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; obw(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref obw.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param x            Input signal or PSD estimate.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[bw[, flo[, fhi[, power]]]]`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> obw(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; obw(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief 3-dB power bandwidth (`[bw, flo, fhi, power] = powerbw(x[, fs_or_f[, ...]])`).
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional frequency range or `'psd'`.
/// @param arg4         Optional reference level or dB drop.
/// @param arg5         Optional trailing option.
/// @param outs         Output slice `[bw[, flo[, fhi[, power]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void powerbw(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4, const Value &arg5, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional frequency range or `'psd'`.
/// @param arg4         Optional reference level or dB drop.
/// @param arg5         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Half-power bandwidth.
[[nodiscard]] inline Value powerbw(const Value &x, const Value &arg2 = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), const Value &arg5 = Value(), keel::Allocator *mr = nullptr) { Value o; powerbw(x, arg2, arg3, arg4, arg5, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref powerbw.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param x            Input signal or PSD estimate.
/// @param arg2         Optional sample rate or frequency vector.
/// @param arg3         Optional frequency range or `'psd'`.
/// @param arg4         Optional reference level or dB drop.
/// @param arg5         Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[bw[, flo[, fhi[, power]]]]`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> powerbw(const Value &x, const Value &arg2 = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), const Value &arg5 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; powerbw(x, arg2, arg3, arg4, arg5, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Spectral crest factor (`spectralcrest(x, ...)`).
/// @param x            Input signal or spectrum.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Spectral crest factor.
[[nodiscard]] NUMKIT_SIGNAL_API Value spectralcrest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Spectral flatness / Wiener entropy (`spectralflatness(x, ...)`).
/// @param x            Input signal or spectrum.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Spectral flatness.
[[nodiscard]] NUMKIT_SIGNAL_API Value spectralflatness(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Spectral Shannon entropy (`spectralentropy(x, ...)`).
/// @param x            Input signal or spectrum.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Spectral entropy.
[[nodiscard]] NUMKIT_SIGNAL_API Value spectralentropy(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Spectral kurtosis (`spectralkurtosis(x, ...)`).
/// @param x            Input signal or spectrum.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Spectral kurtosis.
[[nodiscard]] NUMKIT_SIGNAL_API Value spectralkurtosis(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Spectral skewness (`spectralskewness(x, ...)`).
/// @param x            Input signal or spectrum.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Spectral skewness.
[[nodiscard]] NUMKIT_SIGNAL_API Value spectralskewness(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Signal-to-noise ratio in dB (`[r, noisepow] = snr(x[, fs[, n[, ...]]])`).
/// @param x            Time-domain signal or spectrum.
/// @param fs           Optional sample rate or frequency vector.
/// @param n            Optional harmonic count or RBW.
/// @param opt4         Optional trailing argument.
/// @param opt5         Optional trailing flag.
/// @param opt6         Optional trailing flag.
/// @param outs         Output slice `[r[, noisepow]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void snr(const Value &x, const Value &fs, const Value &n, const Value &opt4, const Value &opt5, const Value &opt6, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Time-domain signal or spectrum.
/// @param fs           Optional sample rate or frequency vector.
/// @param n            Optional harmonic count or RBW.
/// @param opt4         Optional trailing argument.
/// @param opt5         Optional trailing flag.
/// @param opt6         Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             SNR in dBc/dB.
[[nodiscard]] inline Value snr(const Value &x, const Value &fs = Value(), const Value &n = Value(), const Value &opt4 = Value(), const Value &opt5 = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr) { Value o; snr(x, fs, n, opt4, opt5, opt6, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref snr.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Time-domain signal or spectrum.
/// @param fs           Optional sample rate or frequency vector.
/// @param n            Optional harmonic count or RBW.
/// @param opt4         Optional trailing argument.
/// @param opt5         Optional trailing flag.
/// @param opt6         Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[r, noisepow]`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> snr(const Value &x, const Value &fs = Value(), const Value &n = Value(), const Value &opt4 = Value(), const Value &opt5 = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; snr(x, fs, n, opt4, opt5, opt6, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Signal-to-noise-and-distortion ratio (`[r, totdistpow] = sinad(x[, fs[, arg3[, opt]]])`).
/// @param x            Time-domain signal or spectrum.
/// @param fs           Optional sample rate or frequency vector.
/// @param arg3         Optional RBW or `'psd'`.
/// @param arg4         Optional `'power'` flag.
/// @param outs         Output slice `[r[, totdistpow]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void sinad(const Value &x, const Value &fs, const Value &arg3, const Value &arg4, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Time-domain signal or spectrum.
/// @param fs           Optional sample rate or frequency vector.
/// @param arg3         Optional RBW or `'psd'`.
/// @param arg4         Optional `'power'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             SINAD in dBc/dB.
[[nodiscard]] inline Value sinad(const Value &x, const Value &fs = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value o; sinad(x, fs, arg3, arg4, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref sinad.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Time-domain signal or spectrum.
/// @param fs           Optional sample rate or frequency vector.
/// @param arg3         Optional RBW or `'psd'`.
/// @param arg4         Optional `'power'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[r, totdistpow]`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> sinad(const Value &x, const Value &fs = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; sinad(x, fs, arg3, arg4, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Total harmonic distortion in dB (`[r, harmpow, harmfreq] = thd(x[, fs[, n[, ...]]])`).
/// @param x            Time-domain signal or spectrum.
/// @param fs           Optional sample rate or frequency vector.
/// @param n            Optional number of harmonics or RBW.
/// @param opt4         Optional trailing argument.
/// @param opt5         Optional trailing flag.
/// @param opt6         Optional trailing flag.
/// @param outs         Output slice `[r[, harmpow[, harmfreq]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void thd(const Value &x, const Value &fs, const Value &n, const Value &opt4, const Value &opt5, const Value &opt6, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Time-domain signal or spectrum.
/// @param fs           Optional sample rate or frequency vector.
/// @param n            Optional number of harmonics or RBW.
/// @param opt4         Optional trailing argument.
/// @param opt5         Optional trailing flag.
/// @param opt6         Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             THD in dBc/dB.
[[nodiscard]] inline Value thd(const Value &x, const Value &fs = Value(), const Value &n = Value(), const Value &opt4 = Value(), const Value &opt5 = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr) { Value o; thd(x, fs, n, opt4, opt5, opt6, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref thd.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Time-domain signal or spectrum.
/// @param fs           Optional sample rate or frequency vector.
/// @param n            Optional number of harmonics or RBW.
/// @param opt4         Optional trailing argument.
/// @param opt5         Optional trailing flag.
/// @param opt6         Optional trailing flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[r[, harmpow[, harmfreq]]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> thd(const Value &x, const Value &fs = Value(), const Value &n = Value(), const Value &opt4 = Value(), const Value &opt5 = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; thd(x, fs, n, opt4, opt5, opt6, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Spurious-free dynamic range (`[r, spurpow, spurfreq] = sfdr(x[, fs[, msd[, rbh]]])`).
/// @param x            Input signal.
/// @param fs           Optional sample rate.
/// @param msd          Optional minimum spur distance.
/// @param rbh          Optional RBW option.
/// @param outs         Output slice `[r[, spurpow[, spurfreq]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void sfdr(const Value &x, const Value &fs, const Value &msd, const Value &rbh, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal.
/// @param fs           Optional sample rate.
/// @param msd          Optional minimum spur distance.
/// @param rbh          Optional RBW option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             SFDR in dBc.
[[nodiscard]] inline Value sfdr(const Value &x, const Value &fs = Value(), const Value &msd = Value(), const Value &rbh = Value(), keel::Allocator *mr = nullptr) { Value o; sfdr(x, fs, msd, rbh, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref sfdr.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Input signal.
/// @param fs           Optional sample rate.
/// @param msd          Optional minimum spur distance.
/// @param rbh          Optional RBW option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[r[, spurpow[, spurfreq]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> sfdr(const Value &x, const Value &fs = Value(), const Value &msd = Value(), const Value &rbh = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; sfdr(x, fs, msd, rbh, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Instantaneous frequency estimate (`[ifreq, t] = instfreq(x, ...)`).
/// @param x            Input signal or spectrogram.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[ifreq[, t]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void instfreq(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal or spectrogram.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Instantaneous frequency.
[[nodiscard]] inline Value instfreq(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; instfreq(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref instfreq.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal or spectrogram.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[ifreq[, t]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> instfreq(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; instfreq(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Instantaneous bandwidth estimate (`[ibw, t] = instbw(x, ...)`).
/// @param x            Input signal or spectrogram.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[ibw[, t]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void instbw(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal or spectrogram.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Instantaneous bandwidth.
[[nodiscard]] inline Value instbw(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; instbw(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref instbw.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal or spectrogram.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[ibw[, t]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> instbw(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; instbw(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Time-Frequency Analysis ───────────────────────────────────────────────────

/// @brief Short-time Fourier spectrogram (`[s, f, t, ps, fc, tc] = spectrogram(x, ...)`).
/// @param x            Input signal vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[s[, f[, t[, ps[, fc[, tc]]]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void spectrogram(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Short-time Fourier transform matrix `s`.
[[nodiscard]] inline Value spectrogram(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; spectrogram(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref spectrogram.
/// @tparam N            Number of outputs (`N >= 2u && N <= 5u`).
/// @param x            Input signal vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[s[, f[, t[, ps[, fc[, tc]]]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 5u) [[nodiscard]] inline ValueOut<N> spectrogram(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; spectrogram(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Short-time Fourier transform (`[s, f, t] = stft(x, ...)`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[s[, f[, t]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void stft(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             STFT coefficient array.
[[nodiscard]] inline Value stft(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; stft(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref stft.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[s[, f[, t]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> stft(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; stft(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Inverse short-time Fourier transform (`[x, t] = istft(s, ...)`).
/// @param s            STFT array.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[x[, t]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void istft(const Value &s, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param s            STFT array.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reconstructed time-domain signal.
[[nodiscard]] inline Value istft(const Value &s, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; istft(s, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref istft.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param s            STFT array.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[x[, t]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> istft(const Value &s, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; istft(s, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Check constant overlap-add compliance (`[tf, maxdev, mindev] = iscola(win, noverlap[, method])`).
/// @param win          Analysis window vector.
/// @param noverlap     Overlap sample count.
/// @param method       Optional `'wola'` or `'ola'` method.
/// @param outs         Output slice `[tf[, maxdev[, mindev]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void iscola(const Value &win, const Value &noverlap, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param win          Analysis window vector.
/// @param noverlap     Overlap sample count.
/// @param method       Optional `'wola'` or `'ola'` method.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Logical scalar true if COLA holds.
[[nodiscard]] inline Value iscola(const Value &win, const Value &noverlap, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value o; iscola(win, noverlap, method, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref iscola.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param win          Analysis window vector.
/// @param noverlap     Overlap sample count.
/// @param method       Optional `'wola'` or `'ola'` method.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[tf[, maxdev[, mindev]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> iscola(const Value &win, const Value &noverlap, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; iscola(win, noverlap, method, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Windows ───────────────────────────────────────────────────────────────────

/// @brief Hamming window (`hamming(L[, sflag])`).
/// @param l            Window length.
/// @param sflag        Optional sampling (`'symmetric'` or `'periodic'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Hamming window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value hamming(const Value &l, const Value &sflag = Value(), keel::Allocator *mr = nullptr);

/// @brief Hann (raised cosine) window (`hann(L[, sflag])`).
/// @param l            Window length.
/// @param sflag        Optional sampling mode.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Hann window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value hann(const Value &l, const Value &sflag = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Blackman three-term window (`blackman(L[, sflag])`).
/// @param l            Window length.
/// @param sflag        Optional sampling mode.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Blackman window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value blackman(const Value &l, const Value &sflag = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Kaiser-Bessel window (`kaiser(L[, beta])`).
/// @param l            Window length.
/// @param beta         Optional shape factor (`0.5` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Kaiser window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value kaiser(const Value &l, const Value &beta = Value(), keel::Allocator *mr = nullptr);

/// @brief Rectangular window (`rectwin(L)`).
/// @param l            Window length.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Rectangular window of ones.
[[nodiscard]] NUMKIT_SIGNAL_API Value rectwin(const Value &l, keel::Allocator *mr = nullptr);

/// @brief Bartlett triangular window (`bartlett(L[, opt])`).
/// @param l            Window length.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Bartlett window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value bartlett(const Value &l, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Triangular window (`triang(L[, opt])`).
/// @param l            Window length.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Triangular window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value triang(const Value &l, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Tukey tapered-cosine window (`tukeywin(L[, r])`).
/// @param l            Window length.
/// @param r            Optional cosine fraction (`0.5` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Tukey window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value tukeywin(const Value &l, const Value &r = Value(), keel::Allocator *mr = nullptr);

/// @brief Flat-top minimum-scalloping window (`flattopwin(L[, sflag])`).
/// @param l            Window length.
/// @param sflag        Optional sampling mode.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Flat-top window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value flattopwin(const Value &l, const Value &sflag = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Gaussian window (`gausswin(L[, alpha])`).
/// @param l            Window length.
/// @param alpha        Optional reciprocal standard deviation (`2.5` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Gaussian window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value gausswin(const Value &l, const Value &alpha = Value(), keel::Allocator *mr = nullptr);

/// @brief Dolph-Chebyshev window (`chebwin(L[, r[, opt]])`).
/// @param l            Window length.
/// @param r            Optional sidelobe attenuation in dB (`100` default).
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Chebyshev window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value chebwin(const Value &l, const Value &r = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Parzen (de la Vallee Poussin) window (`parzenwin(L[, opt])`).
/// @param l            Window length.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Parzen window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value parzenwin(const Value &l, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Nuttall four-term Blackman-Harris window (`nuttallwin(L[, opt])`).
/// @param l            Window length.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Nuttall window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value nuttallwin(const Value &l, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Taylor window with nearly constant sidelobes (`taylorwin(L[, nbar[, sll]])`).
/// @param l            Window length.
/// @param nbar         Optional number of nearly constant sidelobes (`4` default).
/// @param sll          Optional sidelobe level in dB (`-30` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Taylor window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value taylorwin(const Value &l, const Value &nbar = Value(), const Value &sll = Value(), keel::Allocator *mr = nullptr);

/// @brief Minimum four-term Blackman-Harris window (`blackmanharris(L[, sflag])`).
/// @param l            Window length.
/// @param sflag        Optional sampling mode.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Blackman-Harris window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value blackmanharris(const Value &l, const Value &sflag = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Bohman window (`bohmanwin(L[, opt])`).
/// @param l            Window length.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Bohman window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value bohmanwin(const Value &l, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Modified Bartlett-Hann window (`barthannwin(L[, opt])`).
/// @param l            Window length.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Bartlett-Hann window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value barthannwin(const Value &l, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Discrete prolate spheroidal sequences (`[E, V] = dpss(N, NW[, k[, method]])`).
/// @param n            Sequence length.
/// @param nw           Time-half-bandwidth product.
/// @param k            Optional number or range of sequences.
/// @param method       Optional `'trace'` / interpolation method.
/// @param outs         Output slice `[E[, V]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void dpss(const Value &n, const Value &nw, const Value &k, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n            Sequence length.
/// @param nw           Time-half-bandwidth product.
/// @param k            Optional number or range of sequences.
/// @param method       Optional `'trace'` / interpolation method.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Matrix of Slepian taper columns.
[[nodiscard]] inline Value dpss(const Value &n, const Value &nw, const Value &k = Value(), const Value &method = Value(), keel::Allocator *mr = nullptr) { Value o; dpss(n, nw, k, method, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref dpss.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param n            Sequence length.
/// @param nw           Time-half-bandwidth product.
/// @param k            Optional number or range of sequences.
/// @param method       Optional `'trace'` / interpolation method.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[E[, V]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> dpss(const Value &n, const Value &nw, const Value &k = Value(), const Value &method = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; dpss(n, nw, k, method, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Legacy symmetric Hann window (`hanning(L[, sflag])`).
/// @param l            Window length.
/// @param sflag        Optional `'symmetric'` or `'periodic'`.
/// @param opt          Optional trailing option.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Hann window column vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value hanning(const Value &l, const Value &sflag = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

// ── Waveform Generation ───────────────────────────────────────────────────────

/// @brief Swept-frequency cosine generator (`chirp(t[, f0[, t1[, f1[, method[, ...]]]]])`).
/// @param t            Time vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Swept-frequency cosine signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value chirp(const Value &t, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Voltage-controlled oscillator (`vco(x[, fc_or_range[, fs]])`).
/// @param x            Modulating signal.
/// @param fcOrRange    Optional `[fmin, fmax]` or carrier frequency.
/// @param fs           Optional sample frequency.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Frequency-modulated output signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value vco(const Value &x, const Value &fcOrRange = Value(), const Value &fs = Value(), keel::Allocator *mr = nullptr);

/// @brief Carrier modulation (`[y, t] = modulate(x, fc, fs[, method[, opt]])`).
/// @param x            Message signal.
/// @param fc           Carrier frequency.
/// @param fs           Sample frequency.
/// @param method       Optional `'am'`, `'amdsb-sc'`, `'amdsb-tc'`, `'amssb'`, `'fm'`, `'pm'`, `'qam'`.
/// @param opt          Optional modulation index or quadrature signal.
/// @param outs         Output slice `[y[, t]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void modulate(const Value &x, const Value &fc, const Value &fs, const Value &method, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Message signal.
/// @param fc           Carrier frequency.
/// @param fs           Sample frequency.
/// @param method       Optional `'am'`, `'amdsb-sc'`, `'amdsb-tc'`, `'amssb'`, `'fm'`, `'pm'`, `'qam'`.
/// @param opt          Optional modulation index or quadrature signal.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Modulated passband waveform.
[[nodiscard]] inline Value modulate(const Value &x, const Value &fc, const Value &fs, const Value &method = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; modulate(x, fc, fs, method, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref modulate.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Message signal.
/// @param fc           Carrier frequency.
/// @param fs           Sample frequency.
/// @param method       Optional `'am'`, `'amdsb-sc'`, `'amdsb-tc'`, `'amssb'`, `'fm'`, `'pm'`, `'qam'`.
/// @param opt          Optional modulation index or quadrature signal.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[y[, t]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> modulate(const Value &x, const Value &fc, const Value &fs, const Value &method = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; modulate(x, fc, fs, method, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Carrier demodulation (`[x1, x2] = demod(y, fc, fs[, method[, opt]])`).
/// @param y            Modulated signal.
/// @param fc           Carrier frequency.
/// @param fs           Sample frequency.
/// @param method       Optional demodulation method.
/// @param opt          Optional demodulation parameter.
/// @param outs         Output slice `[x1[, x2]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void demod(const Value &y, const Value &fc, const Value &fs, const Value &method, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param y            Modulated signal.
/// @param fc           Carrier frequency.
/// @param fs           Sample frequency.
/// @param method       Optional demodulation method.
/// @param opt          Optional demodulation parameter.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Recovered baseband signal.
[[nodiscard]] inline Value demod(const Value &y, const Value &fc, const Value &fs, const Value &method = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; demod(y, fc, fs, method, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref demod.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param y            Modulated signal.
/// @param fc           Carrier frequency.
/// @param fs           Sample frequency.
/// @param method       Optional demodulation method.
/// @param opt          Optional demodulation parameter.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[x1[, x2]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> demod(const Value &y, const Value &fc, const Value &fs, const Value &method = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; demod(y, fc, fs, method, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Sampled aperiodic rectangular pulse (`rectpuls(t[, w])`).
/// @param t            Time array.
/// @param w            Optional pulse width (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Rectangular pulse values.
[[nodiscard]] NUMKIT_SIGNAL_API Value rectpuls(const Value &t, const Value &w = Value(), keel::Allocator *mr = nullptr);

/// @brief Sampled aperiodic triangular pulse (`tripuls(t[, w[, s]])`).
/// @param t            Time array.
/// @param w            Optional pulse width (`1` default).
/// @param s            Optional skew in `[-1, 1]` (`0` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Triangular pulse values.
[[nodiscard]] NUMKIT_SIGNAL_API Value tripuls(const Value &t, const Value &w = Value(), const Value &s = Value(), keel::Allocator *mr = nullptr);

/// @brief Gaussian-modulated sinusoidal pulse (`[yi, yq, ye] = gauspuls(t[, fc[, bw[, bwr[, tpe]]]])`).
/// @param t            Time array or `'cutoff'`.
/// @param fc           Optional center frequency (`1000` Hz default).
/// @param bw           Optional fractional bandwidth (`0.5` default).
/// @param bwr          Optional reference level (`-6` dB default).
/// @param tpe          Optional truncation level (`-60` dB default).
/// @param outs         Output slice `[yi[, yq[, ye]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void gauspuls(const Value &t, const Value &fc, const Value &bw, const Value &bwr, const Value &tpe, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param t            Time array or `'cutoff'`.
/// @param fc           Optional center frequency (`1000` Hz default).
/// @param bw           Optional fractional bandwidth (`0.5` default).
/// @param bwr          Optional reference level (`-6` dB default).
/// @param tpe          Optional truncation level (`-60` dB default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Gaussian pulse waveform or cutoff time.
[[nodiscard]] inline Value gauspuls(const Value &t, const Value &fc = Value(), const Value &bw = Value(), const Value &bwr = Value(), const Value &tpe = Value(), keel::Allocator *mr = nullptr) { Value o; gauspuls(t, fc, bw, bwr, tpe, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref gauspuls.
/// @tparam N            Number of outputs (`2u <= N <= 3u`).
/// @param t            Time array or `'cutoff'`.
/// @param fc           Optional center frequency (`1000` Hz default).
/// @param bw           Optional fractional bandwidth (`0.5` default).
/// @param bwr          Optional reference level (`-6` dB default).
/// @param tpe          Optional truncation level (`-60` dB default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[yi[, yq[, ye]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> gauspuls(const Value &t, const Value &fc = Value(), const Value &bw = Value(), const Value &bwr = Value(), const Value &tpe = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; gauspuls(t, fc, bw, bwr, tpe, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Pulse train generator (`pulstran(t, d, func, ...)`).
/// @param t            Evaluation time vector.
/// @param d            Pulse delay vector or delay/gain matrix.
/// @param func         Pulse shape name (`'rectpuls'`, `'gauspuls'`, `'tripuls'`) or function handle.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param ctx          Optional plugin context for callback/class dispatch (`nullptr` standalone).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Synthesized pulse train signal.
[[nodiscard]] NUMKIT_SIGNAL_API Value pulstran(const Value &t, const Value &d, const Value &func, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Square wave generator (`square(t[, duty])`).
/// @param t            Time/phase array in radians.
/// @param duty         Optional duty cycle percent (`50` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Square wave values in `[-1, 1]`.
[[nodiscard]] NUMKIT_SIGNAL_API Value square(const Value &t, const Value &duty = Value(), keel::Allocator *mr = nullptr);

/// @brief Sawtooth and triangle wave generator (`sawtooth(t[, xmax])`).
/// @param t            Time/phase array in radians.
/// @param xmax         Optional peak position fraction (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Sawtooth wave values in `[-1, 1]`.
[[nodiscard]] NUMKIT_SIGNAL_API Value sawtooth(const Value &t, const Value &xmax = Value(), keel::Allocator *mr = nullptr);

/// @brief Normalized sinc function (`sinc(x)`).
/// @param x            Real or complex array.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Normalized `sin(pi*x)/(pi*x)` array.
[[nodiscard]] NUMKIT_SIGNAL_API Value sinc(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Gaussian monopulse (`gmonopuls(t[, fc])`).
/// @param t            Time array or `'cutoff'`.
/// @param fc           Optional center frequency (`1000` Hz default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Gaussian monopulse waveform or cutoff time.
[[nodiscard]] NUMKIT_SIGNAL_API Value gmonopuls(const Value &t, const Value &fc = Value(), keel::Allocator *mr = nullptr);

/// @brief Dirichlet (periodic sinc) function (`diric(x, n)`).
/// @param x            Phase array.
/// @param n            Positive integer order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Dirichlet kernel values.
[[nodiscard]] NUMKIT_SIGNAL_API Value diric(const Value &x, const Value &n, keel::Allocator *mr = nullptr);

// ── Parametric Modeling ───────────────────────────────────────────────────────

/// @brief Levinson-Durbin recursion (`[a, e, k] = levinson(r[, n])`).
/// @param r            Autocorrelation sequence or matrix.
/// @param n            Optional AR model order.
/// @param outs         Output slice `[a[, e[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void levinson(const Value &r, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param r            Autocorrelation sequence or matrix.
/// @param n            Optional AR model order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             AR polynomial coefficients.
[[nodiscard]] inline Value levinson(const Value &r, const Value &n = Value(), keel::Allocator *mr = nullptr) { Value o; levinson(r, n, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref levinson.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param r            Autocorrelation sequence or matrix.
/// @param n            Optional AR model order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[a[, e[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> levinson(const Value &r, const Value &n = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; levinson(r, n, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Reverse Levinson-Durbin recursion (`[r, u, kr, e] = rlevinson(a, efinal)`).
/// @param a            AR polynomial coefficients.
/// @param efinal       Final prediction error variance.
/// @param outs         Output slice `[r[, u[, kr[, e]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void rlevinson(const Value &a, const Value &efinal, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a            AR polynomial coefficients.
/// @param efinal       Final prediction error variance.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Autocorrelation sequence.
[[nodiscard]] inline Value rlevinson(const Value &a, const Value &efinal, keel::Allocator *mr = nullptr) { Value o; rlevinson(a, efinal, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref rlevinson.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param a            AR polynomial coefficients.
/// @param efinal       Final prediction error variance.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[r[, u[, kr[, e]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> rlevinson(const Value &a, const Value &efinal, keel::Allocator *mr = nullptr) { Value outBuf_[N]; rlevinson(a, efinal, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief AR parameters via Yule-Walker method (`[a, e, k] = aryule(x, p)`).
/// @param x            Input signal vector or matrix.
/// @param p            Positive integer AR order.
/// @param outs         Output slice `[a[, e[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void aryule(const Value &x, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param p            Positive integer AR order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Estimated AR polynomial.
[[nodiscard]] inline Value aryule(const Value &x, const Value &p, keel::Allocator *mr = nullptr) { Value o; aryule(x, p, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref aryule.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Input signal vector or matrix.
/// @param p            Positive integer AR order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[a[, e[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> aryule(const Value &x, const Value &p, keel::Allocator *mr = nullptr) { Value outBuf_[N]; aryule(x, p, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief AR parameters via Burg method (`[a, e, k] = arburg(x, p)`).
/// @param x            Input signal vector or matrix.
/// @param p            Positive integer AR order.
/// @param outs         Output slice `[a[, e[, k]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void arburg(const Value &x, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param p            Positive integer AR order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Estimated AR polynomial.
[[nodiscard]] inline Value arburg(const Value &x, const Value &p, keel::Allocator *mr = nullptr) { Value o; arburg(x, p, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref arburg.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Input signal vector or matrix.
/// @param p            Positive integer AR order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[a[, e[, k]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> arburg(const Value &x, const Value &p, keel::Allocator *mr = nullptr) { Value outBuf_[N]; arburg(x, p, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Linear prediction filter coefficients (`[a, g] = lpc(x[, p])`).
/// @param x            Input signal vector or matrix.
/// @param p            Optional prediction order.
/// @param outs         Output slice `[a[, g]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void lpc(const Value &x, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param p            Optional prediction order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Linear prediction coefficients.
[[nodiscard]] inline Value lpc(const Value &x, const Value &p = Value(), keel::Allocator *mr = nullptr) { Value o; lpc(x, p, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref lpc.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal vector or matrix.
/// @param p            Optional prediction order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[a[, g]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> lpc(const Value &x, const Value &p = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; lpc(x, p, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Autocorrelation sequence to prediction polynomial (`[a, efinal] = ac2poly(r)`).
/// @param r            Autocorrelation vector.
/// @param outs         Output slice `[a[, efinal]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void ac2poly(const Value &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param r            Autocorrelation vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Prediction polynomial.
[[nodiscard]] inline Value ac2poly(const Value &r, keel::Allocator *mr = nullptr) { Value o; ac2poly(r, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ac2poly.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param r            Autocorrelation vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[a[, efinal]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> ac2poly(const Value &r, keel::Allocator *mr = nullptr) { Value outBuf_[N]; ac2poly(r, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Prediction polynomial to autocorrelation (`poly2ac(a[, efinal])`).
/// @param a            Prediction polynomial.
/// @param efinal       Optional prediction error variance (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Autocorrelation vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value poly2ac(const Value &a, const Value &efinal = Value(), keel::Allocator *mr = nullptr);

/// @brief Autocorrelation sequence to reflection coefficients (`[k, r0] = ac2rc(r)`).
/// @param r            Autocorrelation vector.
/// @param outs         Output slice `[k[, r0]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void ac2rc(const Value &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param r            Autocorrelation vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reflection coefficients vector.
[[nodiscard]] inline Value ac2rc(const Value &r, keel::Allocator *mr = nullptr) { Value o; ac2rc(r, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ac2rc.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param r            Autocorrelation vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[k[, r0]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> ac2rc(const Value &r, keel::Allocator *mr = nullptr) { Value outBuf_[N]; ac2rc(r, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Reflection coefficients via Schur algorithm (`[k, e] = schurrc(r)`).
/// @param r            Autocorrelation sequence or matrix.
/// @param outs         Output slice `[k[, e]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void schurrc(const Value &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param r            Autocorrelation sequence or matrix.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reflection coefficients.
[[nodiscard]] inline Value schurrc(const Value &r, keel::Allocator *mr = nullptr) { Value o; schurrc(r, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref schurrc.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param r            Autocorrelation sequence or matrix.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[k[, e]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> schurrc(const Value &r, keel::Allocator *mr = nullptr) { Value outBuf_[N]; schurrc(r, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Reflection coefficients to autocorrelation (`rc2ac(k, r0)`).
/// @param k            Reflection coefficients.
/// @param r0           Zero-lag autocorrelation.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Autocorrelation sequence.
[[nodiscard]] NUMKIT_SIGNAL_API Value rc2ac(const Value &k, const Value &r0, keel::Allocator *mr = nullptr);

/// @brief Prediction polynomial to reflection coefficients (`[k, r0] = poly2rc(a[, efinal])`).
/// @param a            Prediction polynomial.
/// @param efinal       Optional final prediction error variance.
/// @param outs         Output slice `[k[, r0]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void poly2rc(const Value &a, const Value &efinal, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a            Prediction polynomial.
/// @param efinal       Optional final prediction error variance.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reflection coefficients.
[[nodiscard]] inline Value poly2rc(const Value &a, const Value &efinal = Value(), keel::Allocator *mr = nullptr) { Value o; poly2rc(a, efinal, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref poly2rc.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param a            Prediction polynomial.
/// @param efinal       Optional final prediction error variance.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[k[, r0]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> poly2rc(const Value &a, const Value &efinal = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; poly2rc(a, efinal, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Reflection coefficients to prediction polynomial (`[a, efinal] = rc2poly(k[, r0])`).
/// @param k            Reflection coefficients.
/// @param r0           Optional zero-lag autocorrelation (`1` default).
/// @param outs         Output slice `[a[, efinal]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void rc2poly(const Value &k, const Value &r0, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param k            Reflection coefficients.
/// @param r0           Optional zero-lag autocorrelation (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Prediction polynomial.
[[nodiscard]] inline Value rc2poly(const Value &k, const Value &r0 = Value(), keel::Allocator *mr = nullptr) { Value o; rc2poly(k, r0, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref rc2poly.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param k            Reflection coefficients.
/// @param r0           Optional zero-lag autocorrelation (`1` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[a[, efinal]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> rc2poly(const Value &k, const Value &r0 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; rc2poly(k, r0, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Inverse sine parameters to reflection coefficients (`is2rc(inv_sin)`).
/// @param invSin       Inverse sine parameters vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reflection coefficients.
[[nodiscard]] NUMKIT_SIGNAL_API Value is2rc(const Value &invSin, keel::Allocator *mr = nullptr);

/// @brief Reflection coefficients to inverse sine parameters (`rc2is(k)`).
/// @param k            Reflection coefficients vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Inverse sine parameters.
[[nodiscard]] NUMKIT_SIGNAL_API Value rc2is(const Value &k, keel::Allocator *mr = nullptr);

/// @brief Log-area ratios to reflection coefficients (`lar2rc(g)`).
/// @param g            Log-area ratios vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Reflection coefficients.
[[nodiscard]] NUMKIT_SIGNAL_API Value lar2rc(const Value &g, keel::Allocator *mr = nullptr);

/// @brief Reflection coefficients to log-area ratios (`rc2lar(k)`).
/// @param k            Reflection coefficients vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Log-area ratios.
[[nodiscard]] NUMKIT_SIGNAL_API Value rc2lar(const Value &k, keel::Allocator *mr = nullptr);

/// @brief AR parameters via covariance method (`[a, e] = arcov(x, p)`).
/// @param x            Input signal vector.
/// @param p            Positive integer AR order.
/// @param outs         Output slice `[a[, e]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void arcov(const Value &x, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector.
/// @param p            Positive integer AR order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Estimated AR polynomial.
[[nodiscard]] inline Value arcov(const Value &x, const Value &p, keel::Allocator *mr = nullptr) { Value o; arcov(x, p, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref arcov.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal vector.
/// @param p            Positive integer AR order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[a[, e]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> arcov(const Value &x, const Value &p, keel::Allocator *mr = nullptr) { Value outBuf_[N]; arcov(x, p, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief AR parameters via modified covariance method (`[a, e] = armcov(x, p)`).
/// @param x            Input signal vector.
/// @param p            Positive integer AR order.
/// @param outs         Output slice `[a[, e]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void armcov(const Value &x, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector.
/// @param p            Positive integer AR order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Estimated AR polynomial.
[[nodiscard]] inline Value armcov(const Value &x, const Value &p, keel::Allocator *mr = nullptr) { Value o; armcov(x, p, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref armcov.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal vector.
/// @param p            Positive integer AR order.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[a[, e]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> armcov(const Value &x, const Value &p, keel::Allocator *mr = nullptr) { Value outBuf_[N]; armcov(x, p, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Prony's time-domain IIR filter modeling (`[b, a] = prony(h, nb[, na])`).
/// @param h            Impulse response vector.
/// @param nb           Numerator order.
/// @param na           Optional denominator order (`0` default).
/// @param outs         Output slice `[b[, a]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void prony(const Value &h, const Value &nb, const Value &na, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param h            Impulse response vector.
/// @param nb           Numerator order.
/// @param na           Optional denominator order (`0` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Numerator coefficients.
[[nodiscard]] inline Value prony(const Value &h, const Value &nb, const Value &na = Value(), keel::Allocator *mr = nullptr) { Value o; prony(h, nb, na, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref prony.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param h            Impulse response vector.
/// @param nb           Numerator order.
/// @param na           Optional denominator order (`0` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b[, a]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> prony(const Value &h, const Value &nb, const Value &na = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; prony(h, nb, na, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Steiglitz-McBride linear model (`[b, a] = stmcb(x, q_or_u, p[, niter[, a_in[, arg6]]])`).
/// @param x            Target impulse response or output.
/// @param qOrU         Input signal or numerator order.
/// @param p            Denominator or numerator order.
/// @param arg4         Optional denominator order or iterations.
/// @param arg5         Optional iteration count or initial denominator.
/// @param arg6         Optional initial denominator.
/// @param outs         Output slice `[b[, a]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void stmcb(const Value &x, const Value &qOrU, const Value &p, const Value &arg4, const Value &arg5, const Value &arg6, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Target impulse response or output.
/// @param qOrU         Input signal or numerator order.
/// @param p            Denominator or numerator order.
/// @param arg4         Optional denominator order or iterations.
/// @param arg5         Optional iteration count or initial denominator.
/// @param arg6         Optional initial denominator.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Estimated numerator coefficients.
[[nodiscard]] inline Value stmcb(const Value &x, const Value &qOrU, const Value &p, const Value &arg4 = Value(), const Value &arg5 = Value(), const Value &arg6 = Value(), keel::Allocator *mr = nullptr) { Value o; stmcb(x, qOrU, p, arg4, arg5, arg6, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref stmcb.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Target impulse response or output.
/// @param qOrU         Input signal or numerator order.
/// @param p            Denominator or numerator order.
/// @param arg4         Optional denominator order or iterations.
/// @param arg5         Optional iteration count or initial denominator.
/// @param arg6         Optional initial denominator.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b[, a]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> stmcb(const Value &x, const Value &qOrU, const Value &p, const Value &arg4 = Value(), const Value &arg5 = Value(), const Value &arg6 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; stmcb(x, qOrU, p, arg4, arg5, arg6, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Autocorrelation data matrix (`[X, R] = corrmtx(x, m[, method])`).
/// @param x            Input signal vector.
/// @param m            Model order.
/// @param method       Optional `'autocorrelation'`, `'prewindowed'`, `'postwindowed'`, `'covariance'`, `'modified'`.
/// @param outs         Output slice `[X[, R]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void corrmtx(const Value &x, const Value &m, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector.
/// @param m            Model order.
/// @param method       Optional `'autocorrelation'`, `'prewindowed'`, `'postwindowed'`, `'covariance'`, `'modified'`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Data matrix `X`.
[[nodiscard]] inline Value corrmtx(const Value &x, const Value &m, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value o; corrmtx(x, m, method, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref corrmtx.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal vector.
/// @param m            Model order.
/// @param method       Optional `'autocorrelation'`, `'prewindowed'`, `'postwindowed'`, `'covariance'`, `'modified'`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[X[, R]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> corrmtx(const Value &x, const Value &m, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; corrmtx(x, m, method, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Prediction polynomial to line spectral frequencies (`poly2lsf(a)`).
/// @param a            Minimum-phase prediction polynomial.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Line spectral frequencies in `(0, pi)`.
[[nodiscard]] NUMKIT_SIGNAL_API Value poly2lsf(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Line spectral frequencies to prediction polynomial (`lsf2poly(lsf)`).
/// @param lsf          Line spectral frequencies in `(0, pi)`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Prediction polynomial.
[[nodiscard]] NUMKIT_SIGNAL_API Value lsf2poly(const Value &lsf, keel::Allocator *mr = nullptr);

/// @brief Continuous-time filter from frequency response (`[b, a] = invfreqs(h, w, nb, na, ...)`).
/// @param h            Complex frequency response vector.
/// @param w            Angular frequencies in rad/s.
/// @param nb           Numerator order.
/// @param na           Denominator order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[b[, a]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void invfreqs(const Value &h, const Value &w, const Value &nb, const Value &na, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param h            Complex frequency response vector.
/// @param w            Angular frequencies in rad/s.
/// @param nb           Numerator order.
/// @param na           Denominator order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Fitted analog numerator.
[[nodiscard]] inline Value invfreqs(const Value &h, const Value &w, const Value &nb, const Value &na, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; invfreqs(h, w, nb, na, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref invfreqs.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param h            Complex frequency response vector.
/// @param w            Angular frequencies in rad/s.
/// @param nb           Numerator order.
/// @param na           Denominator order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b[, a]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> invfreqs(const Value &h, const Value &w, const Value &nb, const Value &na, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; invfreqs(h, w, nb, na, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Discrete-time filter from frequency response (`[b, a] = invfreqz(h, w, nb, na, ...)`).
/// @param h            Complex frequency response vector.
/// @param w            Normalized angular frequencies in `[0, pi]`.
/// @param nb           Numerator order.
/// @param na           Denominator order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[b[, a]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void invfreqz(const Value &h, const Value &w, const Value &nb, const Value &na, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param h            Complex frequency response vector.
/// @param w            Normalized angular frequencies in `[0, pi]`.
/// @param nb           Numerator order.
/// @param na           Denominator order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Fitted digital numerator.
[[nodiscard]] inline Value invfreqz(const Value &h, const Value &w, const Value &nb, const Value &na, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; invfreqz(h, w, nb, na, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref invfreqz.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param h            Complex frequency response vector.
/// @param w            Normalized angular frequencies in `[0, pi]`.
/// @param nb           Numerator order.
/// @param na           Denominator order.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[b[, a]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> invfreqz(const Value &h, const Value &w, const Value &nb, const Value &na, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; invfreqz(h, w, nb, na, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Measurements & Vibration ──────────────────────────────────────────────────

/// @brief Find local maxima (`[pks, locs, w, p] = findpeaks(y, ...)`).
/// @param y            Real input data vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[pks[, locs[, w[, p]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void findpeaks(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param y            Real input data vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Peak amplitudes.
[[nodiscard]] inline Value findpeaks(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; findpeaks(y, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref findpeaks.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param y            Real input data vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[pks[, locs[, w[, p]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> findpeaks(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; findpeaks(y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert amplitude or power to decibels (`db(x[, signaltype[, r]])`).
/// @param x            Input voltage, current, or power array.
/// @param signaltype   Optional `'voltage'` or `'power'`.
/// @param r            Optional reference resistance (`1` ohm default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Decibel values.
[[nodiscard]] NUMKIT_SIGNAL_API Value db(const Value &x, const Value &signaltype = Value(), const Value &r = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert decibels to amplitude ratio (`db2mag(ydb)`).
/// @param ydb          Input values in dB.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Amplitude magnitudes.
[[nodiscard]] NUMKIT_SIGNAL_API Value db2mag(const Value &ydb, keel::Allocator *mr = nullptr);

/// @brief Convert amplitude magnitude to decibels (`mag2db(y)`).
/// @param y            Amplitude magnitude array.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Decibel values.
[[nodiscard]] NUMKIT_SIGNAL_API Value mag2db(const Value &y, keel::Allocator *mr = nullptr);

/// @brief Convert decibels to power ratio (`db2pow(ydb)`).
/// @param ydb          Input values in dB.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Power ratios.
[[nodiscard]] NUMKIT_SIGNAL_API Value db2pow(const Value &ydb, keel::Allocator *mr = nullptr);

/// @brief Convert power ratio to decibels (`pow2db(y)`).
/// @param y            Power ratio array.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Decibel values.
[[nodiscard]] NUMKIT_SIGNAL_API Value pow2db(const Value &y, keel::Allocator *mr = nullptr);

/// @brief Estimate histogram state levels (`[levels, hist, binlevels] = statelevels(x[, nbins[, method[, bounds]]])`).
/// @param x            Bilevel waveform vector.
/// @param nbins        Optional histogram bin count.
/// @param method       Optional `'mode'` or `'mean'`.
/// @param bounds       Optional two-element `[lo, hi]` bounds.
/// @param outs         Output slice `[levels[, hist[, binlevels]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void statelevels(const Value &x, const Value &nbins, const Value &method, const Value &bounds, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Bilevel waveform vector.
/// @param nbins        Optional histogram bin count.
/// @param method       Optional `'mode'` or `'mean'`.
/// @param bounds       Optional two-element `[lo, hi]` bounds.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Two-element `[low, high]` state levels.
[[nodiscard]] inline Value statelevels(const Value &x, const Value &nbins = Value(), const Value &method = Value(), const Value &bounds = Value(), keel::Allocator *mr = nullptr) { Value o; statelevels(x, nbins, method, bounds, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref statelevels.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Bilevel waveform vector.
/// @param nbins        Optional histogram bin count.
/// @param method       Optional `'mode'` or `'mean'`.
/// @param bounds       Optional two-element `[lo, hi]` bounds.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[levels, hist, binlevels]`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> statelevels(const Value &x, const Value &nbins = Value(), const Value &method = Value(), const Value &bounds = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; statelevels(x, nbins, method, bounds, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Mid-reference level crossing instants (`[c, midlev] = midcross(x, ...)`).
/// @param x            Bilevel waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[c[, midlev]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void midcross(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Bilevel waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Mid-reference crossing times.
[[nodiscard]] inline Value midcross(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; midcross(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref midcross.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Bilevel waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[c, midlev]`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> midcross(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; midcross(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Positive-transition rise times (`[r, lt, ut, ll, ul] = risetime(x, ...)`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[r[, lt[, ut[, ll[, ul]]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void risetime(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Rise durations.
[[nodiscard]] inline Value risetime(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; risetime(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref risetime.
/// @tparam N            Number of outputs (`N >= 2u && N <= 5u`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[r[, lt[, ut[, ll[, ul]]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 5u) [[nodiscard]] inline ValueOut<N> risetime(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; risetime(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Negative-transition fall times (`[f, lt, ut, ll, ul] = falltime(x, ...)`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[f[, lt[, ut[, ll[, ul]]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void falltime(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Fall durations.
[[nodiscard]] inline Value falltime(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; falltime(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref falltime.
/// @tparam N            Number of outputs (`N >= 2u && N <= 5u`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[f[, lt[, ut[, ll[, ul]]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 5u) [[nodiscard]] inline ValueOut<N> falltime(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; falltime(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Transition slew rate (`[s, lt, ut, ll, ul] = slewrate(x, ...)`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[s[, lt[, ut[, ll[, ul]]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void slewrate(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Slew rates.
[[nodiscard]] inline Value slewrate(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; slewrate(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref slewrate.
/// @tparam N            Number of outputs (`N >= 2u && N <= 5u`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[s, lt, ut, ll, ul]`.
template <keel::usize N> requires (N >= 2u && N <= 5u) [[nodiscard]] inline ValueOut<N> slewrate(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; slewrate(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Post-transition overshoot percentage (`[os, oslev, osinst] = overshoot(x, ...)`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[os[, oslev[, osinst]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void overshoot(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Overshoot percentages.
[[nodiscard]] inline Value overshoot(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; overshoot(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref overshoot.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[os, oslev, osinst]`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> overshoot(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; overshoot(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Pre-/post-transition undershoot percentage (`[us, uslev, usinst] = undershoot(x, ...)`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[us[, uslev[, usinst]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void undershoot(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Undershoot percentages.
[[nodiscard]] inline Value undershoot(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; undershoot(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref undershoot.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[us, uslev, usinst]`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> undershoot(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; undershoot(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Time to settle within tolerance (`[s, slev, sinst] = settlingtime(x, ...)`).
/// @param x            Step-response waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[s[, slev[, sinst]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void settlingtime(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Step-response waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Settling time durations.
[[nodiscard]] inline Value settlingtime(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; settlingtime(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref settlingtime.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Step-response waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[s, slev, sinst]`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> settlingtime(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; settlingtime(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Pulse duration between mid-crossings (`[w, initcross, finalcross, midlev] = pulsewidth(x, ...)`).
/// @param x            Pulse waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[w[, initcross[, finalcross[, midlev]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void pulsewidth(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Pulse waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Pulse widths.
[[nodiscard]] inline Value pulsewidth(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; pulsewidth(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref pulsewidth.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param x            Pulse waveform vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[w, initcross, finalcross, midlev]`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> pulsewidth(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; pulsewidth(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Period between consecutive like transitions (`[p, initcross, finalcross, nextcross, midlev] = pulseperiod(x, ...)`).
/// @param x            Pulse train vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[p[, initcross[, finalcross[, nextcross[, midlev]]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void pulseperiod(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Pulse train vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Pulse periods.
[[nodiscard]] inline Value pulseperiod(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; pulseperiod(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref pulseperiod.
/// @tparam N            Number of outputs (`N >= 2u && N <= 5u`).
/// @param x            Pulse train vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[p, initcross, finalcross, nextcross, midlev]`.
template <keel::usize N> requires (N >= 2u && N <= 5u) [[nodiscard]] inline ValueOut<N> pulseperiod(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; pulseperiod(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Time separation between consecutive pulses (`[s, initcross, finalcross, nextcross, midlev] = pulsesep(x, ...)`).
/// @param x            Pulse train vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[s[, initcross[, finalcross[, nextcross[, midlev]]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void pulsesep(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Pulse train vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Pulse separations.
[[nodiscard]] inline Value pulsesep(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; pulsesep(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref pulsesep.
/// @tparam N            Number of outputs (`N >= 2u && N <= 5u`).
/// @param x            Pulse train vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[s, initcross, finalcross, nextcross, midlev]`.
template <keel::usize N> requires (N >= 2u && N <= 5u) [[nodiscard]] inline ValueOut<N> pulsesep(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; pulsesep(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Ratio of pulse width to pulse period (`[d, initcross, finalcross, nextcross, midlev] = dutycycle(x, ...)`).
/// @param x            Pulse train vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[d[, initcross[, finalcross[, nextcross[, midlev]]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void dutycycle(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Pulse train vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Duty cycle ratios.
[[nodiscard]] inline Value dutycycle(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; dutycycle(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref dutycycle.
/// @tparam N            Number of outputs (`N >= 2u && N <= 5u`).
/// @param x            Pulse train vector.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[d, initcross, finalcross, nextcross, midlev]`.
template <keel::usize N> requires (N >= 2u && N <= 5u) [[nodiscard]] inline ValueOut<N> dutycycle(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; dutycycle(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert binary mask to ROI `[start, stop]` index matrix (`binmask2sigroi(msk)`).
/// @param msk          Logical or binary mask vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             `K x 2` ROI bounds matrix.
[[nodiscard]] NUMKIT_SIGNAL_API Value binmask2sigroi(const Value &msk, keel::Allocator *mr = nullptr);

/// @brief Convert ROI bounds matrix to logical mask (`sigroi2binmask(roi[, siglen])`).
/// @param roi          `K x 2` ROI bounds matrix.
/// @param siglen       Optional mask output length.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Logical column mask.
[[nodiscard]] NUMKIT_SIGNAL_API Value sigroi2binmask(const Value &roi, const Value &siglen = Value(), keel::Allocator *mr = nullptr);

/// @brief Extend ROI bounds symmetrically or per side (`extendsigroi(roi, left, right)`).
/// @param roi          `K x 2` ROI bounds matrix.
/// @param left         Left extension samples.
/// @param right        Right extension samples.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Extended ROI bounds matrix.
[[nodiscard]] NUMKIT_SIGNAL_API Value extendsigroi(const Value &roi, const Value &left, const Value &right, keel::Allocator *mr = nullptr);

/// @brief Shorten ROI bounds from ends (`shortensigroi(roi, left, right)`).
/// @param roi          `K x 2` ROI bounds matrix.
/// @param left         Left trim samples.
/// @param right        Right trim samples.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Shortened ROI bounds matrix.
[[nodiscard]] NUMKIT_SIGNAL_API Value shortensigroi(const Value &roi, const Value &left, const Value &right, keel::Allocator *mr = nullptr);

/// @brief Merge ROI intervals within max gap (`mergesigroi(roi, maxdist)`).
/// @param roi          `K x 2` ROI bounds matrix.
/// @param maxdist      Maximum sample gap distance to merge.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Merged ROI bounds matrix.
[[nodiscard]] NUMKIT_SIGNAL_API Value mergesigroi(const Value &roi, const Value &maxdist, keel::Allocator *mr = nullptr);

/// @brief Remove ROI intervals outside duration constraint (`removesigroi(roi, dur)`).
/// @param roi          `K x 2` ROI bounds matrix.
/// @param dur          Length threshold or `[min, max]` bounds.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Filtered ROI bounds matrix.
[[nodiscard]] NUMKIT_SIGNAL_API Value removesigroi(const Value &roi, const Value &dur, keel::Allocator *mr = nullptr);

/// @brief Extract signal segments for each ROI (`extractsigroi(x, roi[, concat])`).
/// @param x            Input signal.
/// @param roi          `K x 2` ROI bounds matrix.
/// @param concat       Optional `true` to concatenate into one vector.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Cell array of segments or concatenated vector.
[[nodiscard]] NUMKIT_SIGNAL_API Value extractsigroi(const Value &x, const Value &roi, const Value &concat = Value(), keel::Allocator *mr = nullptr);

/// @brief Binary mask of samples within amplitude range (`sigrangebinmask(x, bounds)`).
/// @param x            Real input signal.
/// @param bounds       Two-element `[lo, hi]` amplitude bounds.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Logical amplitude-range mask.
[[nodiscard]] NUMKIT_SIGNAL_API Value sigrangebinmask(const Value &x, const Value &bounds, keel::Allocator *mr = nullptr);

/// @brief Minimum period of sequence (`[p, num] = seqperiod(x[, tol])`).
/// @param x            Input vector or matrix.
/// @param tol          Optional equality tolerance (`0` default).
/// @param outs         Output slice `[p[, num]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void seqperiod(const Value &x, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input vector or matrix.
/// @param tol          Optional equality tolerance (`0` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Sequence period.
[[nodiscard]] inline Value seqperiod(const Value &x, const Value &tol = Value(), keel::Allocator *mr = nullptr) { Value o; seqperiod(x, tol, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref seqperiod.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input vector or matrix.
/// @param tol          Optional equality tolerance (`0` default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[p[, num]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> seqperiod(const Value &x, const Value &tol = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; seqperiod(x, tol, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Zero-crossing rate and count (`[zcr, count] = zerocrossrate(x, ...)`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[zcr[, count]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void zerocrossrate(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Zero-crossing rate.
[[nodiscard]] inline Value zerocrossrate(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; zerocrossrate(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref zerocrossrate.
/// @tparam N            Number of outputs (`N == 2u`).
/// @param x            Input signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[zcr[, count]]`.`.
template <keel::usize N> requires (N == 2u) [[nodiscard]] inline ValueOut<N> zerocrossrate(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; zerocrossrate(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Cumulative sum control chart (`[iup, idn, up, dn] = cusum(x[, cl[, ms[, tm[, td[, opts]]]]])`).
/// @param x            Input process vector.
/// @param climit       Optional control limit in sigma (`5` default).
/// @param mshift       Optional detectable shift in sigma (`1` default).
/// @param tmean        Optional target mean.
/// @param tdev         Optional target standard deviation.
/// @param opt6         Optional plot mode string.
/// @param outs         Output slice `[iup[, idn[, up[, dn]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void cusum(const Value &x, const Value &climit, const Value &mshift, const Value &tmean, const Value &tdev, const Value &opt6, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Input process vector.
/// @param climit       Optional control limit in sigma (`5` default).
/// @param mshift       Optional detectable shift in sigma (`1` default).
/// @param tmean        Optional target mean.
/// @param tdev         Optional target standard deviation.
/// @param opt6         Optional plot mode string.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             First upper shift index or empty.
[[nodiscard]] inline Value cusum(const Value &x, const Value &climit = Value(), const Value &mshift = Value(), const Value &tmean = Value(), const Value &tdev = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr) { Value o; cusum(x, climit, mshift, tmean, tdev, opt6, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cusum.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param x            Input process vector.
/// @param climit       Optional control limit in sigma (`5` default).
/// @param mshift       Optional detectable shift in sigma (`1` default).
/// @param tmean        Optional target mean.
/// @param tdev         Optional target standard deviation.
/// @param opt6         Optional plot mode string.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[iup[, idn[, up[, dn]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> cusum(const Value &x, const Value &climit = Value(), const Value &mshift = Value(), const Value &tmean = Value(), const Value &tdev = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; cusum(x, climit, mshift, tmean, tdev, opt6, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Root-mean-square level (`rms(x[, dim|'all'[, nanflag]])`).
/// @param x            Input array (real or complex).
/// @param dim          Optional dimension scalar/vector, `'all'`, or missing flag.
/// @param nanflag      Optional missing-value flag (`'omitnan'` or `'includenan'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Root-mean-square values.
[[nodiscard]] NUMKIT_SIGNAL_API Value rms(const Value &x, const Value &dim = Value(), const Value &nanflag = Value(), keel::Allocator *mr = nullptr);

/// @brief Root-sum-of-squares level (`rssq(x[, dim])`).
/// @param x            Input array.
/// @param dim          Optional dimension.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Root-sum-of-squares values.
[[nodiscard]] NUMKIT_SIGNAL_API Value rssq(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Difference between maximum and minimum (`peak2peak(x[, dim])`).
/// @param x            Real input array.
/// @param dim          Optional dimension.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Peak-to-peak magnitudes.
[[nodiscard]] NUMKIT_SIGNAL_API Value peak2peak(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Peak-magnitude-to-RMS ratio / crest factor (`peak2rms(x[, dim])`).
/// @param x            Input array.
/// @param dim          Optional dimension.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Crest factor values.
[[nodiscard]] NUMKIT_SIGNAL_API Value peak2rms(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Envelope spectrum for bearing fault analysis (`[es, f] = envspectrum(x, ...)`).
/// @brief Envelope spectrum magnitude and envelope time signal (`[es, f, env, t] = envspectrum(x, ...)`).
/// @param x            Vibration signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[es[, f[, env[, t]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void envspectrum(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Vibration signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Envelope spectrum magnitude.
[[nodiscard]] inline Value envspectrum(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; envspectrum(x, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref envspectrum.
/// @tparam N            Number of outputs (`2u <= N <= 4u`).
/// @param x            Vibration signal vector or matrix.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `Output slice `[es[, f[, env[, t]]]]`.`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> envspectrum(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; envspectrum(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Extract rotational speed from tachometer pulses (`[rpm, t] = tachorpm(x, fs, ...)`).
/// @param x            Tachometer pulse signal.
/// @param fs           Sample rate in Hz.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[rpm[, t]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void tachorpm(const Value &x, const Value &fs, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Tachometer pulse signal.
/// @param fs           Sample rate in Hz.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Rotational speed in RPM.
[[nodiscard]] inline Value tachorpm(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; tachorpm(x, fs, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref tachorpm.
/// @tparam N            Number of outputs (`N >= 2u && N <= 3u`).
/// @param x            Tachometer pulse signal.
/// @param fs           Sample rate in Hz.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[rpm, t, tp]`.
template <keel::usize N> requires (N >= 2u && N <= 3u) [[nodiscard]] inline ValueOut<N> tachorpm(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; tachorpm(x, fs, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Rainflow cycle counts for fatigue analysis (`[c, rm, rmr, rmm, idx] = rainflow(c[, fs[, opt]])`).
/// @param c            Reversal time-history vector.
/// @param fs           Optional sample rate or time vector.
/// @param opt          Optional `'ext'` flag.
/// @param outs         Output slice `[c[, rm[, rmr[, rmm[, idx]]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void rainflow(const Value &c, const Value &fs, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param c            Reversal time-history vector.
/// @param fs           Optional sample rate or time vector.
/// @param opt          Optional `'ext'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Rainflow count matrix `[count, range, mean, start, end]`.
[[nodiscard]] inline Value rainflow(const Value &c, const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; rainflow(c, fs, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref rainflow.
/// @tparam N            Number of outputs (`N >= 2u && N <= 5u`).
/// @param c            Reversal time-history vector.
/// @param fs           Optional sample rate or time vector.
/// @param opt          Optional `'ext'` flag.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[c, rm, rmr, rmm, idx]`.
template <keel::usize N> requires (N >= 2u && N <= 5u) [[nodiscard]] inline ValueOut<N> rainflow(const Value &c, const Value &fs = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; rainflow(c, fs, opt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Time-synchronous averaging (`[ta, t, p, rpm] = tsa(x, fs, tpulse, ...)`).
/// @param x            Vibration signal.
/// @param fs           Sample rate in Hz or time vector.
/// @param tpulse       Tachometer pulse timestamps.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param outs         Output slice `[ta[, t[, p[, rpm]]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_SIGNAL_API void tsa(const Value &x, const Value &fs, const Value &tpulse, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x            Vibration signal.
/// @param fs           Sample rate in Hz or time vector.
/// @param tpulse       Tachometer pulse timestamps.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Time-synchronous averaged waveform.
[[nodiscard]] inline Value tsa(const Value &x, const Value &fs, const Value &tpulse, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; tsa(x, fs, tpulse, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref tsa.
/// @tparam N            Number of outputs (`N >= 2u && N <= 4u`).
/// @param x            Vibration signal.
/// @param fs           Sample rate in Hz or time vector.
/// @param tpulse       Tachometer pulse timestamps.
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[ta, t, p, rpm]`.
template <keel::usize N> requires (N >= 2u && N <= 4u) [[nodiscard]] inline ValueOut<N> tsa(const Value &x, const Value &fs, const Value &tpulse, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; tsa(x, fs, tpulse, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── DSP System Objects ────────────────────────────────────────────────────────

/// @brief Construct stateful `dsp.IIRFilter` System Object (`dsp.IIRFilter([num, den, ...])`).
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Configured `dsp.IIRFilter` object.
[[nodiscard]] NUMKIT_SIGNAL_API Value iirFilter(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct stateful `dsp.FIRInterpolator` System Object (`dsp.FIRInterpolator([factor, num, ...])`).
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Configured `dsp.FIRInterpolator` object.
[[nodiscard]] NUMKIT_SIGNAL_API Value firInterpolator(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct stateful `dsp.VariableFractionalDelay` System Object (`dsp.VariableFractionalDelay(...)`).
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Configured `dsp.VariableFractionalDelay` object.
[[nodiscard]] NUMKIT_SIGNAL_API Value variableFractionalDelay(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct `dsp.ArrayPlot` visualization System Object (`dsp.ArrayPlot(...)`).
/// @param opts         Trailing optional positional or Name-Value arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Configured `dsp.ArrayPlot` object.
[[nodiscard]] NUMKIT_SIGNAL_API Value arrayPlot(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @}

} // namespace numkit::signal
