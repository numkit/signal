// toolboxes/signal/tests/known_bugs_test.cpp
//
// One DISABLED_ test per OPEN bug catalogued in bugs/signal/*.md. These do
// NOT run in the normal suite (so they never break the green baseline), but
// they are visible ("YOU HAVE N DISABLED TESTS") and become live regression
// guards the moment the bug is fixed — just remove the `DISABLED_` prefix.
// Each test asserts the MATLAB R2025b-correct behaviour.
//
// Run: numkit_gtest.exe --gtest_also_run_disabled_tests --gtest_filter='SignalKnownBug*'

#include <numkit/bundle/standard_engine.hpp>
#include <numkit/bundle/standard_engine.hpp>
#include <gtest/gtest.h>

using namespace numkit;

class SignalKnownBug : public ::testing::Test
{
public:
    StandardEngine engine;
    void SetUp() override {}
    Value eval(const std::string &c) { return engine.eval(c); }
    double evalScalar(const std::string &c) { return eval(c).toScalar(); }
};

// bugs/signal/conv-integer-input.md — conv accepts integer/logical input
// (promotes to double; result is always double). FIXED 2026-06-05; deep
// coverage in toolboxes/signal/tests/conv_integer_input_test.cpp.
TEST_F(SignalKnownBug, ConvIntegerInput)
{
    eval("c = conv(int8([1 2 3]), int8([1 1]));");
    EXPECT_TRUE(eval("isa(c, 'double')").toBool());
    EXPECT_DOUBLE_EQ(evalScalar("c(2)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("c(3)"), 5.0);
    // mixed int+double and logical also promote to double.
    EXPECT_TRUE(eval("isa(conv(int8([1 2 3]), [1 1]), 'double')").toBool());
    EXPECT_TRUE(eval("isa(conv(logical([1 0 1]), [1 1]), 'double')").toBool());
}

// bugs/signal/deconv-integer-input.md — deconv accepts integer/logical input
// (promotes to double; quotient and remainder always double). FIXED
// 2026-06-05; deep coverage in toolboxes/signal/tests/deconv_integer_input_test.cpp.
TEST_F(SignalKnownBug, DeconvIntegerInput)
{
    eval("q = deconv(int8([1 3 5 3]), int8([1 1]));");
    EXPECT_TRUE(eval("isa(q, 'double')").toBool());
    EXPECT_DOUBLE_EQ(evalScalar("q(2)"), 2.0);
    eval("[q2, r2] = deconv(int8([1 3 5 3]), int8([1 1]));");
    EXPECT_TRUE(eval("isa(r2, 'double')").toBool());
    EXPECT_DOUBLE_EQ(evalScalar("q2(1)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("max(abs(r2))"), 0.0);
    EXPECT_TRUE(eval("isa(deconv([1 3 5 3], int8([1 1])), 'double')").toBool());
}

// bugs/closed/signal/instfreq-instbw.md & bugs/closed/signal/pspectrum.md —
// default (tfmoment) method for instfreq/instbw and pspectrum ('power' and 'spectrogram').
TEST_F(SignalKnownBug, InstfreqTfmomentDefault)
{
    eval("fs=1000; t=(0:1/fs:1-1/fs)'; x=chirp(t,10,1,40); [ifr, ti]=instfreq(x,fs);");
    EXPECT_EQ(static_cast<int>(evalScalar("numel(ifr)")), 30);
    EXPECT_EQ(static_cast<int>(evalScalar("numel(ti)")), 30);
    EXPECT_NEAR(evalScalar("ifr(1)"),   13.9633161563864, 1e-9);
    EXPECT_NEAR(evalScalar("ifr(end)"), 38.4588738370341, 1e-9);
    EXPECT_NEAR(evalScalar("ti(1)"),    0.0625,             1e-12);
    EXPECT_NEAR(evalScalar("ti(2)-ti(1)"), 0.031,           1e-12);

    // instbw on two-tone signal
    eval("fs2=100; tt=(0:1/fs2:1-1/fs2)'; y=cos(2*pi*10*tt)+0.5*cos(2*pi*25*tt); [ibw, tb]=instbw(y,fs2);");
    EXPECT_EQ(static_cast<int>(evalScalar("numel(ibw)")), 23);
    EXPECT_EQ(static_cast<int>(evalScalar("numel(tb)")),  23);
    EXPECT_NEAR(evalScalar("mean(ibw)"), 31.4126, 1e-3);

    // pspectrum power and spectrogram modes
    eval("[P, F] = pspectrum(x, fs);");
    EXPECT_EQ(static_cast<int>(evalScalar("size(P, 1)")), 4096);
    EXPECT_EQ(static_cast<int>(evalScalar("size(P, 2)")), 1);
    EXPECT_EQ(static_cast<int>(evalScalar("numel(F)")), 4096);
    EXPECT_DOUBLE_EQ(evalScalar("F(1)"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("F(end)"), 500.0);

    eval("[Ps, Fs_grid, Ts_grid] = pspectrum(x, fs, 'spectrogram');");
    EXPECT_EQ(static_cast<int>(evalScalar("size(Ps, 1)")), 1024);
    EXPECT_EQ(static_cast<int>(evalScalar("size(Ps, 2)")), 30);
    EXPECT_EQ(static_cast<int>(evalScalar("numel(Fs_grid)")), 1024);
    EXPECT_EQ(static_cast<int>(evalScalar("numel(Ts_grid)")), 30);
}

// instfreq 'hilbert' method — IF = fs/(2pi)*diff(unwrap(angle(hilbert(x)))).
TEST_F(SignalKnownBug, InstfreqHilbertMethodExact)
{
    eval("fs=1000; t=(0:1/fs:1-1/fs)'; x=chirp(t,10,1,40);");
    eval("ih = instfreq(x, fs, 'Method', 'hilbert');");
    EXPECT_NEAR(evalScalar("numel(ih)"), 999.0, 1e-12);
    EXPECT_NEAR(evalScalar("ih(2)"), 16.761585, 1e-5);
    EXPECT_NEAR(evalScalar("ih(500)"), 24.967185, 1e-5);
    EXPECT_NEAR(evalScalar("ih(end)"), 27.511913, 1e-5);
}

// NOTE: dct/idct Type 1/3/4 FIXED — live tests in
// toolboxes/signal/tests/dct_types_test.cpp.

// bugs/signal/cceps-nd-phase.md — non-2^n phase + 2nd output nd (FIXED; live guard).
TEST_F(SignalKnownBug, CcepsPhaseAndNd)
{
    eval("[xh, nd] = cceps([1 2 3 4 3 2 1]);");
    EXPECT_NEAR(evalScalar("xh(2)"), 0.523560, 1e-5);
    EXPECT_NEAR(evalScalar("xh(7)"), 1.222516, 1e-5);
    EXPECT_DOUBLE_EQ(evalScalar("nd"), -3.0);
}

// bugs/signal/risetime-falltime-outputs.md — [R,LT,UT] multi-output.
TEST_F(SignalKnownBug, RisetimeMultiOutput)
{
    eval("[R, LT, UT] = risetime([0 0 0 1 1 1 1], 4);");
    EXPECT_NEAR(evalScalar("R"),     0.1980, 1e-3);
    EXPECT_NEAR(evalScalar("LT(1)"), 0.5260, 1e-3);
    EXPECT_NEAR(evalScalar("UT(1)"), 0.7240, 1e-3);
}

// bugs/closed/signal/findpeaks-widthreference.md (FIXED 2026-09-17) —
// 'halfheight' on a pedestal. Full branch coverage lives in
// findpeaks_width_test.cpp (dual-engine).
TEST_F(SignalKnownBug, FindpeaksHalfHeightWidth)
{
    eval("[p,l,w] = findpeaks([5 5 5 6 9 6 5 5 5], 'WidthReference', 'halfheight');");
    EXPECT_NEAR(evalScalar("w(1)"), 6.0, 1e-6);
}

// bugs/closed/signal/fillgaps.md — AR interpolation of NaN gaps.
TEST_F(SignalKnownBug, Fillgaps)
{
    eval("y = fillgaps([1 2 NaN 4 5]);");
    EXPECT_NEAR(evalScalar("y(3)"), 3.0, 1e-6);

    // Sinusoid gap reconstruction with AIC order selection
    eval("n = (0:63)'; s = sin(2*pi*0.05*n); s_gap = s; s_gap(25:30) = NaN; s_rec = fillgaps(s_gap);");
    EXPECT_LT(evalScalar("max(abs(s_rec - s))"), 1e-3);

    // Leading and trailing gaps + explicit maxlen and order
    eval("s_edge = [NaN; NaN; s(3:60); NaN; NaN]; s_edge_rec = fillgaps(s_edge, 20, 4);");
    EXPECT_DOUBLE_EQ(evalScalar("all(isfinite(s_edge_rec))"), 1.0);
}

// bugs/closed/signal/findpeaks-width-options.md — Min/MaxPeakWidth filter
// on the chosen reference's widths (R2025b-probed 2026-09-17; the
// halfheight widths of this signal are [1.75 1.45833 1.2]).
TEST_F(SignalKnownBug, FindpeaksWidthOptions)
{
    eval("p1 = findpeaks([1 3 2 5 1 6 1], 'MinPeakWidth', 1.4, 'WidthReference', 'halfheight');");
    EXPECT_NEAR(evalScalar("numel(p1)"), 2.0, 1e-9);
    EXPECT_NEAR(evalScalar("p1(1)"), 3.0, 1e-9);
    EXPECT_NEAR(evalScalar("p1(2)"), 5.0, 1e-9);
    eval("p2 = findpeaks([1 3 2 5 1 6 1], 'MaxPeakWidth', 1.4, 'WidthReference', 'halfheight');");
    EXPECT_NEAR(evalScalar("numel(p2)"), 1.0, 1e-9);
    EXPECT_NEAR(evalScalar("p2(1)"), 6.0, 1e-9);
}

// bugs/signal/pmusic-peig.md — pseudospectrum estimators exist + return a
// positive-power column. (Verify exact values vs MATLAB when enabling.)
TEST_F(SignalKnownBug, PmusicExists)
{
    eval("[p,f] = pmusic([1 2 1 3 2 4 1 2 1 3], 4);");
    EXPECT_GT(evalScalar("numel(p)"), 0.0);
    EXPECT_GE(evalScalar("min(p)"), 0.0);
}

// bugs/signal/ellipord-bandstop.md — bandstop order estimate. FIXED
// 2026-06-05 (deep coverage in toolboxes/signal/tests/ellipord_test.cpp).
TEST_F(SignalKnownBug, EllipordBandstop)
{
    eval("[n, Wn] = ellipord([0.1 0.6], [0.2 0.5], 3, 40);");
    EXPECT_EQ(static_cast<int>(evalScalar("n")), 4);          // MATLAB n=4
    EXPECT_EQ(static_cast<int>(evalScalar("numel(Wn)")), 2);
    EXPECT_NEAR(evalScalar("Wn(1)"), 0.1, 1e-12);
    EXPECT_NEAR(evalScalar("Wn(2)"), 0.6, 1e-12);
}

// bugs/signal/impinvar-repeated-poles.md — repeated-pole numerator. FIXED
// 2026-06-05 (deep coverage in toolboxes/signal/tests/impinvar_test.cpp).
TEST_F(SignalKnownBug, ImpinvarRepeatedPoles)
{
    eval("[bz, az] = impinvar(1, [1 2 1], 10);");   // double pole at -1
    EXPECT_NEAR(evalScalar("bz(1)"), 0.0,         1e-9);
    EXPECT_NEAR(evalScalar("bz(2)"), 0.00904837,  1e-7);
}

// bugs/signal/stmcb.md — Steiglitz-McBride IIR identification missing.
TEST_F(SignalKnownBug, Stmcb)
{
    eval("[b, a] = stmcb([1 0.5 0.25 0.125 0.0625], 1, 1);");
    EXPECT_NEAR(evalScalar("a(2)"), -0.5, 1e-4);
}

// bugs/closed/signal/freqs-scalar-w.md (FIXED; live guard) — scalar n
// means N auto-spaced points (the freqint machinery, resampled to n),
// probed: n=2 -> w=[0.01 10], |h|=[0.01 0.1005].
TEST_F(SignalKnownBug, FreqsScalarIsNPoints)
{
    eval("[h, w] = freqs([1 0], [1 1 1], 2);");
    EXPECT_EQ(static_cast<int>(evalScalar("numel(h)")), 2);
    EXPECT_DOUBLE_EQ(evalScalar("w(1)"), 0.01);
    EXPECT_DOUBLE_EQ(evalScalar("w(2)"), 10.0);
    EXPECT_NEAR(evalScalar("abs(h(1))"), 0.010000, 1e-6);
    EXPECT_NEAR(evalScalar("abs(h(2))"), 0.100499, 1e-6);
}

// bugs/signal/resample-values.md — resample output values (FIXED, promoted live).
TEST_F(SignalKnownBug, ResampleValues)
{
    eval("y = resample([1 2 3 4 5 6], 3, 2);");
    EXPECT_EQ(static_cast<int>(evalScalar("numel(y)")), 9);     // ceil(6*3/2)
    EXPECT_NEAR(evalScalar("y(1)"),   1.0006061736, 1e-9);
    EXPECT_NEAR(evalScalar("y(5)"),   3.9409926893, 1e-9);
    EXPECT_NEAR(evalScalar("y(9)"),   4.2402907078, 1e-9);
    EXPECT_NEAR(evalScalar("sum(y)"), 31.6965, 1e-3);
}

// bugs/signal/obw-value-outputs.md — value + [bw,flo,fhi,power] (FIXED).
TEST_F(SignalKnownBug, ObwValueAndOutputs)
{
    eval("fs=1000; t=(0:fs-1)/fs; x=sin(2*pi*100*t)+0.5*sin(2*pi*200*t);");
    EXPECT_NEAR(evalScalar("obw(x,fs)"), 100.96875, 1e-4);   // was nk ~108.77
    eval("[bw,flo,fhi,p]=obw(x,fs);");                        // 4 outputs, was a throw
    EXPECT_NEAR(evalScalar("bw"),  100.96875,  1e-4);
    EXPECT_NEAR(evalScalar("flo"),  99.506250, 1e-4);
    EXPECT_NEAR(evalScalar("fhi"), 200.475000, 1e-4);
    EXPECT_NEAR(evalScalar("p"),     0.618750, 1e-6);
}

// bugs/signal/periodogram-pxxc.md — confidence-interval 3rd output (FIXED).
TEST_F(SignalKnownBug, PeriodogramPxxc)
{
    eval("[pxx,f,pxxc]=periodogram([1 2 3 4 5 6 7 8],[],[],1,'ConfidenceLevel',0.95);");
    EXPECT_EQ(static_cast<int>(evalScalar("size(pxxc,2)")), 2);
    EXPECT_EQ(static_cast<int>(evalScalar("size(pxxc,1)")),
              static_cast<int>(evalScalar("numel(pxx)")));
    // DC bin (real, 1 DOF): lower-bound ratio = 1/chi2inv(0.975,1) = 0.19905;
    // interior bins (2 DOF): 2/chi2inv(0.975,2) = 0.27108. Default nfft=256 is
    // even, so the Nyquist bin (pxx(end)) is also 1 DOF.
    EXPECT_NEAR(evalScalar("pxxc(1,1)/pxx(1)"),     0.1990490952, 1e-9);
    EXPECT_NEAR(evalScalar("pxxc(2,1)/pxx(2)"),     0.2710850307, 1e-9);
    EXPECT_NEAR(evalScalar("pxxc(end,1)/pxx(end)"), 0.1990490952, 1e-9);
}

// bugs/signal/periodogram-nonpow2-nfft.md — non-pow2 nfft via Bluestein (FIXED).
TEST_F(SignalKnownBug, PeriodogramNonPow2Nfft)
{
    eval("fs=1000; t=(0:fs-1)/fs; x=sin(2*pi*100*t)+0.5*sin(2*pi*200*t);");
    eval("[P,F]=periodogram(x,[],1000,fs);");   // nfft=1000 (non-power-of-two)
    EXPECT_EQ(eval("P").numel(), 501u);
    eval("[~,ix]=max(P);");
    EXPECT_NEAR(evalScalar("F(ix)"), 100.0,  1e-9);   // peak at the 100 Hz tone (was ~256)
    EXPECT_NEAR(evalScalar("P(101)"), 0.5,   1e-9);   // f=100
    EXPECT_NEAR(evalScalar("P(201)"), 0.125, 1e-9);   // f=200
    // Parseval: sum(P)*df = mean(x^2) = 0.625 (was ~21.5).
    EXPECT_NEAR(evalScalar("sum(P)*(F(2)-F(1))"), 0.625, 1e-9);
}

// bugs/builtin/complex-input-unsupported.md — conv/filter on complex input.
TEST_F(SignalKnownBug, ConvFilterComplex)
{
    eval("y = conv([1 1i],[1 1]);");             // MATLAB: [1, 1+1i, 1i]
    EXPECT_NEAR(evalScalar("imag(y(2))"), 1.0, 1e-12);
    eval("z = filter([1 1],1,[1i 1i]);");        // MATLAB: [1i, 2i]
    EXPECT_NEAR(evalScalar("imag(z(2))"), 2.0, 1e-12);
}

// bugs/closed/signal/spectrogram-fc-tc.md — 5th/6th outputs fc, tc (FIXED).
TEST_F(SignalKnownBug, SpectrogramFcTc)
{
    eval("x = sin(2*pi*0.1*(0:99));");
    eval("[s,f,t,ps,fc,tc] = spectrogram(x,16,8,16,1);");   // MATLAB tc(1)=8
    EXPECT_EQ(static_cast<int>(evalScalar("numel(fc)")),
              static_cast<int>(evalScalar("numel(s)")));
    EXPECT_NEAR(evalScalar("tc(1)"), 8.0, 1e-6);
    EXPECT_NEAR(evalScalar("fc(2,1)"), 0.100924585342006, 1e-12);
    EXPECT_NEAR(evalScalar("tc(2,2)"), 16.014974819493229, 1e-12);
}

// bugs/signal/butter-bandpass-vector-wn.md — butter accepts 2-element [W1 W2] for bandpass/stop.
// LIVE (was DISABLED_ while bugs/closed/signal/butter-bandpass-vector-wn.md
// was open). The original pinned values were WRONG (filed without MATLAB
// verification); below is the true R2025b ground truth, probed 2026-08-31.
TEST_F(SignalKnownBug, ButterBandpassVectorWn)
{
    eval("[b, a] = butter(2, [0.2, 0.5], 'bandpass');");
    EXPECT_EQ(eval("b").numel(), 5u);
    EXPECT_EQ(eval("a").numel(), 5u);
    EXPECT_NEAR(evalScalar("b(1)"),  0.131106439916626,  1e-12);
    EXPECT_NEAR(evalScalar("b(3)"), -0.262212879833252,  1e-12);
    EXPECT_NEAR(evalScalar("b(5)"),  0.131106439916626,  1e-12);
    EXPECT_NEAR(evalScalar("a(1)"),  1.0,                1e-12);
    EXPECT_NEAR(evalScalar("a(2)"), -1.400068516168091,  1e-12);
    EXPECT_NEAR(evalScalar("a(5)"),  0.2722149379250068, 1e-12);
}


// bugs/closed/signal/zp2sos-section-order.md (FIXED; live guard) —
// sections are emitted by ASCENDING |p|, ties by ascending |Re(p)|:
// buttap(4) row 1 = the 0.7654 pair (|Re|=0.3827), row 2 = 1.8478.
TEST_F(SignalKnownBug, Zp2sosSectionOrderButtap)
{
    eval("[~, p, k] = buttap(4); sos = zp2sos(zeros(0,0), p, k);");
    EXPECT_NEAR(evalScalar("sos(1,5)"), 0.765367, 1e-5);
    EXPECT_NEAR(evalScalar("sos(2,5)"), 1.847759, 1e-5);
    eval("[~, p6, k6] = buttap(6); s6 = zp2sos(zeros(0,0), p6, k6);");
    EXPECT_NEAR(evalScalar("s6(1,5)"), 0.517638, 1e-5);
    EXPECT_NEAR(evalScalar("s6(3,5)"), 1.931852, 1e-5);
}

// bugs/closed/signal/xcorr-negative-maxlag.md — a negative maxlag windows
// the lags symmetrically (±|maxlag|), not the full length.
TEST_F(SignalKnownBug, XcorrNegativeMaxlagWindow)
{
    eval("n = numel(xcorr(1:8, -3));");
    EXPECT_NEAR(evalScalar("n"), 7.0, 1e-9);
}

// bugs/closed/signal/interp-min-length.md — reference rejects data
// shorter than the filter (2n+1 with default n=4).
TEST_F(SignalKnownBug, InterpMinLength)
{
    eval("try, interp(1:8, 2); caught = false; catch, caught = true; end");
    eval("ok = caught;");
    EXPECT_NEAR(evalScalar("ok"), 1.0, 1e-9);
}

// bugs/closed/signal/fft2-two-arg.md — the reference accepts fft2(X) or
// fft2(X,m,n) but NEVER exactly 2 arguments (MATLAB:minrhs, probed
// R2025b); nk computes the 2-arg form. Assert the reference-correct
// rejection.
TEST_F(SignalKnownBug, Fft2TwoArgRejected)
{
    eval("try, fft2(ones(4), 3); t1 = false; catch, t1 = true; end");
    eval("try, ifft2(ones(4), 3); t2 = false; catch, t2 = true; end");
    EXPECT_NEAR(evalScalar("t1"), 1.0, 1e-9);
    EXPECT_NEAR(evalScalar("t2"), 1.0, 1e-9);
}

// bugs/closed/signal/arity-min-forms.md — documented short forms the
// reference accepts (FIXED).
TEST_F(SignalKnownBug, FewerArgForms)
{
    const char *calls[] = {
        "h = freqz([1 1 1]);",          // FIR form
        "h = freqs([1 1], [1 0.5]);",
        "h = phasez([1 1 1]);",
        "h = grpdelay([1 1 1]);",
        "r = isallpass([1 0.5]);",
        "[z, p, k] = tf2zpk([1 1]);",
        "a = lpc(ones(1, 100));",
        "b = prony(ones(1, 100), 4);",
        "a = rc2ac([0.5 0.3]);",
        "y = impinvar(1, [1 1]);",
        "y = upfirdn(1:10, [0.5 0.5]);",
        "y = gauspuls(0:0.01:1);",
        "y = gmonopuls(-1:0.01:1);",
        "y = chirp(0:0.01:1);",
        "y = lowpass(0:0.01:1, 'fc', 0.1);",
    };
    for (const char *c : calls) {
        std::string wrapped = std::string("try, ") + c + " ok = true; catch, ok = false; end";
        eval(wrapped);
        EXPECT_NEAR(evalScalar("ok"), 1.0, 1e-9) << c;
    }
}

// ── structural portion 2026-09-18: capability gaps with dedicated ids ──
// Each guard asserts the reference-correct behaviour for an input class
// nk currently rejects with nk:<fn>:singleUnsupported /
// integerUnsupported / complexUnsupported / a shape stub. Flip the guard
// live when the kernel lands.

// bugs/closed/signal/single-float-inputs.md (FIXED)
TEST_F(SignalKnownBug, ConvSingleResultClass)
{
    eval("y = conv(single([1 2]), [1 1]);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(y), 'single')"), 1.0);
    EXPECT_NEAR(evalScalar("y(2)"), 3.0, 1e-6);
    eval("c2 = conv2(single(ones(2)), ones(2));");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(c2), 'single')"), 1.0);
    eval("f2 = filter2(single(ones(2)), ones(3));");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(f2), 'single')"), 1.0);
    eval("cn = convn(single(ones(2,2,2)), ones(2));");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(cn), 'single')"), 1.0);
    eval("xc2 = xcorr2(single(ones(2)));");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(xc2), 'single')"), 1.0);
    eval("ps = polyscale(single([1 2 3]), 2);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(ps), 'single')"), 1.0);
    eval("pst = polystab(single([1 2 3]));");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(pst), 'single')"), 1.0);
    eval("sf = sosfilt(single([1 1 1 1 0.5 0.25]), 1:8);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(sf), 'single')"), 1.0);
    eval("[sos1, g1] = zp2sos(single([0.5; 0.6]), [0.2; 0.3], 1);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(sos1), 'single')"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(g1), 'single')"), 1.0);
    eval("[sos2, g2] = tf2sos(single([1 1]), [1 -0.5]);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(sos2), 'single')"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(g2), 'single')"), 1.0);
    eval("yd = decimate(single(1:20), 2);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(yd), 'single')"), 1.0);
    eval("yr = resample(single(1:20), 3, 2);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(yr), 'single')"), 1.0);
    eval("ym = medfilt1(single(1:8), 3);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(ym), 'single')"), 1.0);
    eval("bp = bandpower(single(1:100));");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(bp), 'single')"), 1.0);
    eval("[s, f, t] = stft(single(sin(1:128)));");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(f), 'single')"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(t), 'single')"), 1.0);
    eval("ymod = modulate(single(0:0.1:0.9), 10, 100, 'am');");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(ymod), 'single')"), 1.0);
    eval("ydem = demod(ymod, 10, 100, 'am');");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(ydem), 'single')"), 1.0);
}

// bugs/closed/signal/integer-class-outputs.md (FIXED)
TEST_F(SignalKnownBug, ConvmtxIntResultClass)
{
    eval("y = convmtx(int8([1 1]), 3);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(y), 'int8')"), 1.0);
}

TEST_F(SignalKnownBug, DownsampleIntResultClass)
{
    eval("y = downsample(int8(1:8), 2);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(y), 'int8')"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("y(2)"), 3.0);
    eval("yu = upsample(uint16(1:4), 2);");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(yu), 'uint16')"), 1.0);
    eval("yb = bitrevorder(int32(1:8));");
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(yb), 'int32')"), 1.0);
}

// bugs/closed/signal/complex-kernel-gaps.md (FIXED)
TEST_F(SignalKnownBug, Xcorr2Complex)
{
    eval("y = xcorr2(ones(2) + 1i);");
    EXPECT_NEAR(evalScalar("real(y(2,2))"), 8.0, 1e-12);   // 4 * (1+1i)*conj(1+1i) = 8
    EXPECT_NEAR(evalScalar("imag(y(2,2))"), 0.0, 1e-12);
    EXPECT_DOUBLE_EQ(evalScalar("strcmp(class(y), 'double') && ~isreal(y)"), 1.0);
    eval("c2 = conv2(ones(2) + 1i, ones(2));");
    EXPECT_NEAR(evalScalar("real(c2(2,2))"), 4.0, 1e-12);
    EXPECT_NEAR(evalScalar("imag(c2(2,2))"), 4.0, 1e-12);
    eval("f2 = filter2(ones(2), ones(2) + 1i);");
    EXPECT_NEAR(evalScalar("imag(f2(1,1))"), 4.0, 1e-12);
    eval("cn = convn(ones(2,2,2) + 1i, ones(2,2,2));");
    EXPECT_NEAR(evalScalar("imag(cn(2,2,2))"), 8.0, 1e-12);
}

TEST_F(SignalKnownBug, SosfiltComplexX)
{
    eval("sos = [1 1 1 1 0.5 0.25]; y = sosfilt(sos, (1:8)+1i);");
    // Reference-probed R2025b values.
    EXPECT_NEAR(evalScalar("real(y(2))"), 2.5, 1e-12);
    EXPECT_NEAR(evalScalar("imag(y(2))"), 1.5, 1e-12);
    EXPECT_NEAR(evalScalar("real(y(8))"), 12.9765625, 1e-12);
    eval("yd = decimate((1:20) + 1i, 2);");
    EXPECT_DOUBLE_EQ(evalScalar("~isreal(yd)"), 1.0);
    eval("yr = resample((1:20) + 1i, 3, 2);");
    EXPECT_DOUBLE_EQ(evalScalar("~isreal(yr)"), 1.0);
    eval("bp = bandpower(exp(1i*2*pi*100*(0:999)/1000), 1000, [50 150]);");
    EXPECT_NEAR(evalScalar("bp"), 1.0, 1e-2);
}

TEST_F(SignalKnownBug, PolystabComplex)
{
    eval("y = polystab(complex([1 2], [0 1]));");
    EXPECT_NEAR(evalScalar("real(y(1))"), 1.0, 1e-12);   // leading coeff preserved
    eval("s = tf2sos(complex([1 0 1], [0 0 0]), [1 -0.5]);");
    EXPECT_EQ(evalScalar("size(s, 2)"), 6.0);
}

// bugs/closed/signal/nd-and-matrix-gaps.md (FIXED)
TEST_F(SignalKnownBug, ConvnRank4)
{
    eval("y = convn(ones(2,2,2,2), ones(2));");
    EXPECT_DOUBLE_EQ(evalScalar("ndims(y)"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(y, 1)"), 3.0);
    eval("yd = downsample(ones(4, 3, 2), 2);");
    EXPECT_DOUBLE_EQ(evalScalar("ndims(yd)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(yd, 1)"), 2.0);
    eval("yc = czt(ones(4, 3, 2));");
    EXPECT_DOUBLE_EQ(evalScalar("ndims(yc)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(yc, 1)"), 4.0);
}

TEST_F(SignalKnownBug, StftMatrixChannels)
{
    eval("s = stft(ones(128, 2));");
    EXPECT_DOUBLE_EQ(evalScalar("ndims(s)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(s, 3)"), 2.0);       // two channels
}

// bugs/closed/signal/conv2-separable-form.md
TEST_F(SignalKnownBug, Conv2SeparableForm)
{
    eval("y = conv2([1 2], [3 4], ones(2));");
    eval("k = conv2([3 4; 6 8], ones(2));");
    EXPECT_DOUBLE_EQ(evalScalar("isequal(y, k)"), 1.0);
}

// bugs/closed/signal/decimate-algorithm.md
TEST_F(SignalKnownBug, DecimateChebyDefault)
{
    eval("d = decimate(1:100, 5);");
    // Reference-probed R2025b (order-8 Chebyshev I + filtfilt).
    EXPECT_NEAR(evalScalar("d(1)"), 4.902857522, 1e-6);
    EXPECT_NEAR(evalScalar("d(2)"), 9.917302047, 1e-6);
    EXPECT_NEAR(evalScalar("d(10)"), 49.41857222, 1e-6);
}

// bugs/closed/signal/bandpower-psd-forms.md
TEST_F(SignalKnownBug, BandpowerPsdForm)
{
    eval("[p, f] = periodogram(cos(0:0.1:2*pi), [], [], 100);");
    eval("bp = bandpower(p, f, 'psd');");
    EXPECT_NEAR(evalScalar("bp"), 0.5013320412, 1e-8);
}

// bugs/closed/signal/bandpower-fs-integration.md
TEST_F(SignalKnownBug, BandpowerFsIntegration)
{
    eval("x = sin(2*pi*100*(0:999)/1000); r2 = bandpower(x, 1000, [10 200]);");
    // Reference-probed R2025b: essentially all the signal power.
    EXPECT_NEAR(evalScalar("r2"), 0.499999998264, 1e-6);
}
