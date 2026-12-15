// signal/tests/argcheck_signal_test.cpp
//
// Guards for the argcheck migration of the signal pilot
// (dev-docs/todo/argcheck_separation.md):
//   * filter — FilterPlan resolver + the [y,zf] loop extracted from
//     filter_reg into compute (filter_argcheck/runFilter);
//   * fir1 / firls — expectedReal/expectedPositive extraction,
//     fir1_argcheck first line;
//   * butter + IIR family — order contracts.
// The REJECTION behavior (which inputs fail, which argument is blamed)
// is validated against the reference engine; expected strings are
// nk-voiced with the received value/shape (user rule 2026-09-17).

#include <keel/memory.h>
#include <keel/math.h>
#include <gtest/gtest.h>
#include <numkit/bundle/standard_engine.hpp>
#include <numkit/dsp.hpp>
#include <numkit/signal.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/cell_ops.hpp>

#include <cmath>

using namespace numkit;

namespace {

class ArgcheckSignalTest : public ::testing::Test
{
public:
    StandardEngine engine;
    Value eval(const std::string &code) { return engine.eval(code); }
    double evalScalar(const std::string &code) { return eval(code).toScalar(); }

    void expectError(const char *code, const char *id)
    {
        expectError(code, id, nullptr);
    }
    void expectError(const char *code, const char *id, const char *msg)
    {
        try {
            eval(code);
        } catch (const Error &e) {
            EXPECT_EQ(e.identifier(), id) << code;
            if (msg)
                EXPECT_STREQ(e.what(), msg) << code;
            return;
        }
        ADD_FAILURE() << code << ": expected numkit::Error " << id;
    }
};

} // namespace

// ── filter: argument-contract diagnostics ────────────────────────────────
TEST_F(ArgcheckSignalTest, FilterArgcheckDiagnostics)
{
    expectError("filter();", "numkit:filter:nargin",
                "filter: not enough input arguments — at least 3 required "
                "(got 0).");
    expectError("filter('x', 1, 1:3);", "numkit:filter:inputType",
                "filter: input 1 (b) must be numeric or logical (got a 1x1 char array).");
    expectError("filter(eye(2), 1, 1:3);", "numkit:filter:notVector",
                "filter: b and a must be non-empty vectors (b is 2x2).");
    expectError("filter(1, [], 1:3);", "numkit:filter:notVector",
                "filter: b and a must be non-empty vectors (a is 0x0).");
    expectError("filter(1, 0, 1:3);", "numkit:filter:zeroLead",
                "filter: first denominator coefficient a(1) must be "
                "non-zero (got 0).");
    expectError("filter(1i, 0i, 1:3);", "numkit:filter:zeroLead",
                "filter: first denominator coefficient a(1) must be "
                "non-zero (got 0).");
    expectError("[y, zf] = filter(1, 1, 1:3, [0 0]);",
                "numkit:filter:invalidInitialConditions",
                "filter: zi must have max(length(a),length(b))-1 = 0 "
                "elements per signal (got 2).");
}

// Logical inputs are legal filter inputs (the old real path required a
// double array).
TEST_F(ArgcheckSignalTest, FilterLogicalInputWorks)
{
    eval("y = filter(1, 1, logical([1 0 1]));");
    EXPECT_EQ(evalScalar("y(1)"), 1.0);
    EXPECT_EQ(evalScalar("y(2)"), 0.0);
    EXPECT_EQ(evalScalar("y(3)"), 1.0);
}

// ── filter: direct C++ (both-paths guarantee) ────────────────────────────
TEST_F(ArgcheckSignalTest, FilterDirectCApiContract)
{
    keel::Allocator *mr = keel::default_allocator();

    Value b = Value::matrix(1, 2, ValueType::DOUBLE, mr);
    b.dataMut<keel::f64>()[0] = 1.0;
    b.dataMut<keel::f64>()[1] = 2.0;
    Value a = Value::matrix(1, 2, ValueType::DOUBLE, mr);
    a.dataMut<keel::f64>()[0] = 1.0;
    a.dataMut<keel::f64>()[1] = 0.5;
    Value x = Value::matrix(1, 4, ValueType::DOUBLE, mr);
    for (int i = 0; i < 4; ++i)
        x.dataMut<keel::f64>()[i] = double(i + 1);
    Value zi = Value::scalar(0.0, mr);

    // Reference-validated values: filter([1 2], [1 0.5], 1:4, 0) gives
    // zf = 4.3125 and y = [1 3.5 5.25 7.375].
    auto [y, zf] = dsp::filter<2>(b, a, x, zi, Value(), mr);
    ASSERT_EQ(zf.numel(), 1u);
    EXPECT_NEAR(zf.data<keel::f64>()[0], 4.3125, 1e-12);
    ASSERT_EQ(y.numel(), 4u);
    EXPECT_NEAR(y.data<keel::f64>()[0], 1.0, 1e-12);
    EXPECT_NEAR(y.data<keel::f64>()[1], 3.5, 1e-12);
    EXPECT_NEAR(y.data<keel::f64>()[2], 5.25, 1e-12);
    EXPECT_NEAR(y.data<keel::f64>()[3], 7.375, 1e-12);

    // a(1) == 0 throws with the nk identifier on the direct path.
    Value a0z = Value::matrix(1, 2, ValueType::DOUBLE, mr);
    a0z.dataMut<keel::f64>()[0] = 0.0;
    a0z.dataMut<keel::f64>()[1] = 1.0;
    try {
        (void)dsp::filter(b, a0z, x, Value(), Value(), mr);
        FAIL() << "expected zeroLead";
    } catch (const Error &e) {
        EXPECT_EQ(e.identifier(), "numkit:filter:zeroLead");
    }
}

// ── fir1: argument-contract diagnostics ──────────────────────────────────
TEST_F(ArgcheckSignalTest, Fir1ArgcheckDiagnostics)
{
    expectError("fir1();", "numkit:fir1:nargin",
                "fir1: not enough input arguments — at least 2 required "
                "(got 0).");
    expectError("fir1(10);", "numkit:fir1:nargin",
                "fir1: not enough input arguments — at least 2 required "
                "(got 1).");
    expectError("fir1([2 3], 0.5);", "numkit:fir1:nNotScalar",
                "fir1: input 1 (n) must be a scalar (argument is 1x2).");
    expectError("fir1(2+3i, 0.5);", "numkit:fir1:nNotReal",
                "fir1: input 1 (n) must be real (argument is complex).");
    expectError("fir1(2.5, 0.5);", "numkit:fir1:orderNotInteger",
                "fir1: filter order n must be a positive integer (got 2.5).");
    expectError("fir1(-5, 0.5);", "numkit:fir1:nNotPositive",
                "fir1: input 1 (n) must be positive (got -5).");
    expectError("fir1(10, 0);", "numkit:fir1:WnNotPositive",
                "fir1: input 2 (Wn) must be positive (got 0).");
    expectError("fir1(10, -0.5);", "numkit:fir1:WnNotPositive",
                "fir1: input 2 (Wn) must be positive (got -0.5).");
    expectError("fir1(10, 1.0);", "numkit:fir1:wnOutOfRange",
                "fir1: cutoff frequency Wn must be inside the open "
                "interval (0, 1) (got 1).");
    expectError("fir1(10, 1.5);", "numkit:fir1:wnOutOfRange",
                "fir1: cutoff frequency Wn must be inside the open "
                "interval (0, 1) (got 1.5).");
    expectError("fir1(10, 0.5, 'bad');", "numkit:fir1:invalidType",
                "fir1: type must be one of: 'low', 'high' (got 'bad').");
}

// fir1 direct C++ call: the negative-order crash hole (size_t wrap on
// N+1) is closed by fir1_argcheck's first line.
TEST_F(ArgcheckSignalTest, Fir1DirectCApiContract)
{
    try {
        auto *mr = keel::default_allocator();
        (void)signal::fir1(Value::scalar(-5.0, mr), Value::scalar(0.5, mr),
                           Value::fromString("low", mr), Value(), Value(), Value(), mr);
        FAIL() << "expected nNotPositive";
    } catch (const Error &e) {
        EXPECT_EQ(e.identifier(), "numkit:fir1:nNotPositive");
        EXPECT_STREQ(e.what(), "fir1: input 1 (n) must be positive (got -5).");
    }
}

// ── butter / IIR family: order contract ──────────────────────────────────
// The family blames a complex order as not-real and a fractional one as
// not-integer (reference-validated classes); every message carries the
// received value.
TEST_F(ArgcheckSignalTest, ButterOrderArgcheckDiagnostics)
{
    expectError("butter();", "numkit:butter:nargin",
                "butter: not enough input arguments — at least 2 required "
                "(got 0).");
    expectError("butter([2 3], 0.5);", "numkit:butter:orderNotScalar",
                "butter: filter order N must be a scalar (argument is 1x2).");
    expectError("butter(2.5, 0.5);", "numkit:butter:orderNotInteger",
                "butter: filter order N must be a positive integer (got 2.5).");
    expectError("butter(2+3i, 0.5);", "numkit:butter:orderNotReal",
                "butter: filter order N must be real (argument is complex).");
    expectError("butter(-5, 0.5);", "numkit:butter:orderNotPositive",
                "butter: filter order N must be a positive integer (got -5).");
    expectError("butter(0, 0.5);", "numkit:butter:orderNotPositive",
                "butter: filter order N must be a positive integer (got 0).");
    // The rest of the IIR family shares the contract with its own fn id.
    expectError("cheby1(2.5, 0.5, 0.5);", "numkit:cheby1:orderNotInteger",
                "cheby1: filter order N must be a positive integer (got 2.5).");
    expectError("cheby2(2.5, 20, 0.5);", "numkit:cheby2:orderNotInteger",
                "cheby2: filter order N must be a positive integer (got 2.5).");
    expectError("ellip(2.5, 1, 40, 0.5);", "numkit:ellip:orderNotInteger",
                "ellip: filter order N must be a positive integer (got 2.5).");
    expectError("besself(2.5, 0.5);", "numkit:besself:orderNotInteger",
                "besself: filter order N must be a positive integer (got 2.5).");
    expectError("butter(-5, 0.5, 's');", "numkit:butter:orderNotPositive",
                "butter: filter order N must be a positive integer (got -5).");
}

// Direct C++ call: butter's compute-side first line guards the order for
// callers that bypass the interpreter.
TEST_F(ArgcheckSignalTest, ButterDirectCApiContract)
{
    try {
        keel::Allocator *mr = keel::default_allocator();
        Value wn = Value::scalar(0.5, mr);
        (void)signal::butter<2>(Value::scalar(-5.0, mr), wn, Value::fromString("low", mr),
                                Value(), Value(), mr);
        FAIL() << "expected orderNotPositive";
    } catch (const Error &e) {
        EXPECT_EQ(e.identifier(), "numkit:butter:orderNotPositive");
        EXPECT_STREQ(e.what(),
                     "butter: filter order N must be a positive integer "
                     "(got -5).");
    }
}

// ── 2026-09-17 signal sweep: count/order/window contracts ────────────
// Reference-probed (R2025b): counts are positive integers except where
// noted; maxlag is sign-free; window LENGTHS and lpc orders ROUND a
// fractional value instead of rejecting (rejection parity requires
// accepting them); uencode/udecode N is an integer in [2, 32].
TEST_F(ArgcheckSignalTest, SignalSweepBranchMatrix)
{
    expectError("fft(1:8, 2.5);", "numkit:fft:nNotInteger");
    expectError("fftshift(1:8, 1.5);", "numkit:fftshift:dimNotInteger");
    expectError("dct(1:8, 2.5);", "numkit:dct:nNotInteger");
    expectError("fwht(1:8, 2.5);", "numkit:fwht:nNotInteger");
    expectError("buffer(1:10, 2.5);", "numkit:buffer:nNotInteger");
    expectError("buffer(1:10, 3, 2.5);", "numkit:buffer:pNotInteger");
    expectError("uencode(1:10, 2.5);", "numkit:uencode:NNotInteger");
    expectError("uencode(1:10, 40);", "numkit:uencode:BadN");
    expectError("xcorr(1:8, 2.5);", "numkit:xcorr:maxlagNotInteger");
    expectError("downsample(1:8, 2.5);", "numkit:downsample:nNotInteger");
    expectError("decimate(1:8, 0);", "numkit:decimate:qNotPositive");
    expectError("freqz([1 0.5], 1, 2.5);", "numkit:freqz:nNotInteger");
    expectError("sgolay(2.5, 5);", "numkit:sgolay:orderNotInteger");
    expectError("sgolay(2, 4.5);", "numkit:sgolay:framelenNotInteger");
    expectError("periodogram(1:8, [], 2.5);", "numkit:periodogram:nfftNotInteger");
    expectError("spectrogram(1:16, 2.5);", "numkit:spectrogram:windowNotInteger");
    expectError("fir2(2.5, [0 1], [1 1]);", "numkit:fir2:NNotInteger");
}

TEST_F(ArgcheckSignalTest, SignalSweepHappyPaths)
{
    EXPECT_DOUBLE_EQ(evalScalar("numel(hamming(2.5))"), 3.0);   // rounds, not truncates
    EXPECT_DOUBLE_EQ(evalScalar("numel(kaiser(4.7))"), 5.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(xcorr(1:8, -3))"), 7.0); // windows to ±|maxlag|
    EXPECT_DOUBLE_EQ(evalScalar("numel(cconv(1:4, 1:4, 6))"), 6.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(decimate(1:16, 2))"), 8.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(interp(1:9, 2))"), 18.0);  // n*r (reference-probed, min length 2*4+1=9)
}

// ── 2026-09-18 structural portion: type contracts for the 33 ──────────
// Reference-probed against R2025b (build/probe_signal_argcheck.m):
// every rejection below matches the reference's rejection CLASS (which
// inputs are rejected and which argument is blamed), with nk-voiced
// identifiers and richer messages.

// conv family: numeric-or-logical coerces to double; char/cell are one
// inputType class; matrices/empties are notVector; a numeric shape
// argument is rejected (unknownShapeParameter class).
TEST_F(ArgcheckSignalTest, ConvFamilyTypeContract)
{
    eval("y = conv([true false true], [1 1]);");           // logical → double
    EXPECT_EQ(evalScalar("y(1)"), 1.0);
    eval("y = conv(int8([1 2 3]), [1 1 1]);");
    EXPECT_EQ(evalScalar("y(3)"), 6.0);                    // 1+2+3
    expectError("conv('ab', [1 1]);", "numkit:conv:inputType");
    expectError("conv({1 2}, [1 1]);", "numkit:conv:inputType");
    eval("ys = conv(single([1 2]), [1 1]);");
    EXPECT_EQ(evalScalar("strcmp(class(ys), 'single')"), 1.0);
    expectError("conv(ones(2), [1 1]);", "numkit:conv:notVector");
    expectError("conv([], [1 1]);", "numkit:conv:notVector");
    expectError("conv([1 2], [1], 'zzz');", "numkit:conv:badShape");
    expectError("conv([1 2], [1], 0);", "numkit:conv:badShape");   // numeric shape rejected
}

// conv2 / filter2 / convn: logical+integer inputs coerce to double
// (reference-verified result class double); single preserves single;
// N-D rejected for filter2.
TEST_F(ArgcheckSignalTest, Conv2FamilyCoercionAndGaps)
{
    eval("y = conv2(true(2), ones(2));");
    EXPECT_EQ(evalScalar("numel(y)"), 9.0);
    EXPECT_EQ(evalScalar("y(1)"), 1.0);
    eval("y = filter2(int8(ones(3)), ones(4));");
    EXPECT_EQ(evalScalar("numel(y)"), 16.0);
    eval("y = convn(logical(ones(2)), ones(2));");
    EXPECT_EQ(evalScalar("numel(y)"), 9.0);
    eval("ys2 = conv2(single(ones(2)), ones(2));");
    EXPECT_EQ(evalScalar("strcmp(class(ys2), 'single')"), 1.0);
    eval("yc2 = conv2(ones(2)+1i, ones(2));");
    EXPECT_NEAR(evalScalar("imag(yc2(2,2))"), 4.0, 1e-12);
    expectError("filter2(ones(3), ones(2,2,2));", "numkit:filter2:nd");
    expectError("conv2(ones(2), ones(2), 0);", "numkit:conv2:firstTwoInputsNotVectors");
    expectError("conv2(ones(2), ones(2), 'zzz');", "numkit:conv2:badShape");
    expectError("filter2(ones(3), ones(4), 'zzz');", "numkit:filter2:badShape");
}

// convmtx: double/single/complex pass with class-preserving results;
// logical is rejected (reference mustBeA list has no logical);
// integer classes are a voiced gap; h must be a vector.
TEST_F(ArgcheckSignalTest, ConvmtxClassPreserving)
{
    eval("h = single([1 1]); y = convmtx(h, 3);");
    EXPECT_EQ(evalScalar("y(1,2)"), 1.0);
    eval("y = convmtx([1 1i], 3);");
    EXPECT_EQ(evalScalar("y(1,1)"), 1.0);                  // h(1) = 1 lands on the diagonal
    EXPECT_EQ(evalScalar("imag(y(1,2))"), 1.0);            // h(2) = 1i shifted right
    eval("yi = convmtx(int8([1 1]), 3);");
    EXPECT_EQ(evalScalar("strcmp(class(yi), 'int8')"), 1.0);
    expectError("convmtx([true true], 3);", "numkit:convmtx:inputType");
    expectError("convmtx(ones(2), 3);", "numkit:convmtx:notVector");
    expectError("convmtx('aa', 3);", "numkit:convmtx:inputType");
}

// xcorr2: numeric-or-logical coerced; complex computes; single preserves single; N-D voiced.
TEST_F(ArgcheckSignalTest, Xcorr2TypeContract)
{
    eval("y = xcorr2(logical(ones(3)));");
    EXPECT_EQ(evalScalar("numel(y)"), 25.0);
    eval("y = xcorr2(int8(ones(3)));");
    EXPECT_EQ(evalScalar("y(13)"), 9.0);                   // center of the 5×5 peak
    eval("ys = xcorr2(single(ones(3)));");
    EXPECT_EQ(evalScalar("strcmp(class(ys), 'single')"), 1.0);
    eval("yc = xcorr2(ones(3)+1i);");
    EXPECT_NEAR(evalScalar("real(yc(3,3))"), 18.0, 1e-12);
    expectError("xcorr2('abc');", "numkit:xcorr2:inputType");
    expectError("xcorr2(ones(2,2,2));", "numkit:xcorr2:nd");
}

// polyscale / polystab: double/single/complex pass; logical/integer rejected
// (reference sigcheckfloattype / eig inputType classes).
TEST_F(ArgcheckSignalTest, PolyUtilsTypeContract)
{
    expectError("polyscale([true true true], 2);", "numkit:polyscale:inputType");
    expectError("polyscale(int8([1 2 3]), 2);", "numkit:polyscale:inputType");
    eval("yps = polyscale(single([1 2 3]), 2);");
    EXPECT_EQ(evalScalar("strcmp(class(yps), 'single')"), 1.0);
    expectError("polystab(logical([1 1 1]));", "numkit:polystab:inputType");
    expectError("polystab(int8([1 2 3]));", "numkit:polystab:inputType");
    eval("ypst = polystab(single([1 2 3]));");
    EXPECT_EQ(evalScalar("strcmp(class(ypst), 'single')"), 1.0);
    expectError("polystab(ones(2));", "numkit:polystab:notVector");
    expectError("polystab(zeros(0, 3));", "numkit:polystab:notVector");
    eval("ys = polystab(complex([1 2], [0 1]));");
    EXPECT_NEAR(evalScalar("real(ys(1))"), 1.0, 1e-12);
    eval("y = polyscale(complex([1 2], [0 1]), 2);");      // complex p passes
}

// unshiftdata: perm validated for THIS entry; nshifts scalar.
TEST_F(ArgcheckSignalTest, UnshiftdataPermContract)
{
    expectError("unshiftdata(ones(2,3,2), [1 1 2], 1);", "numkit:unshiftdata:badPerm");
    expectError("unshiftdata(ones(2,3,2), [1.5 2 3], 1);", "numkit:unshiftdata:badPerm");
    expectError("unshiftdata(ones(2,3,2), [2 3 1], [1 2]);", "numkit:unshiftdata:nshifts");
    eval("y = unshiftdata(ones(2,3,2), [2 3 1], 1);");     // valid perm passes
}

// sosfilt / sosfiltfilt: floating-point x only (reference VectMustBeFloat
// class); single preserves single; SOS shape voiced per entry.
TEST_F(ArgcheckSignalTest, SosfiltTypeContract)
{
    eval("sos = [1 1 1 1 0.5 0.25];");
    expectError("sosfilt(sos, logical(1:8));", "numkit:sosfilt:xType");
    expectError("sosfilt(sos, int8(1:8));", "numkit:sosfilt:xType");
    expectError("sosfilt(sos, 'abcdefgh');", "numkit:sosfilt:xType");
    eval("ysosf = sosfilt(sos, single(1:8));");
    EXPECT_EQ(evalScalar("strcmp(class(ysosf), 'single')"), 1.0);
    eval("ysos = sosfilt(sos, (1:8)+1i);");
    EXPECT_NEAR(evalScalar("real(ysos(2))"), 2.5, 1e-12);
    expectError("sosfilt([1 1 1 1 0.5], 1:8);", "numkit:sosfilt:sosShape");
    expectError("sosfiltfilt(sos, logical(1:8));", "numkit:sosfiltfilt:xType");
    expectError("sosfiltfilt([1 1 1 1 0.5], 1:8);", "numkit:sosfiltfilt:sosShape");
    expectError("sosfiltfilt(sos, int8(1:8));", "numkit:sosfiltfilt:xType");
}

// zp2sos / tf2sos: coefficient type contracts (logical rejected by the
// reference; single preserves single).
TEST_F(ArgcheckSignalTest, Zp2sosTf2sosTypeContract)
{
    expectError("zp2sos(logical([0; 0]), [0.2; 0.3], 1);", "numkit:zp2sos:inputType");
    expectError("zp2sos(int8([1; 2]), [0.2; 0.3], 1);", "numkit:zp2sos:inputType");
    eval("s1 = zp2sos(single([0.5; 0.6]), [0.2; 0.3], 1);");
    EXPECT_EQ(evalScalar("strcmp(class(s1), 'single')"), 1.0);
    expectError("tf2sos(logical([1 1]), [1 -0.5]);", "numkit:tf2sos:type");
    expectError("tf2sos(int8([1 1]), [1 -0.5]);", "numkit:tf2sos:type");
    eval("s2 = tf2sos(single([1 1]), [1 -0.5]);");
    EXPECT_EQ(evalScalar("strcmp(class(s2), 'single')"), 1.0);
    expectError("tf2sos([1 1i], [1 -0.5]);", "numkit:zp2sos:noConj");
}

// sigroi family: N×2 roi contract (reference incorrectNumcols class);
// scalar content contracts; extractsigroi x vector + complex slices.
TEST_F(ArgcheckSignalTest, SigroiContracts)
{
    expectError("sigroi2binmask([1 3 5 7], 10);", "numkit:sigroi2binmask:roiCols");
    expectError("sigroi2binmask(logical([1 0; 1 1]), 10);", "numkit:sigroi2binmask:inputType");
    expectError("sigroi2binmask([1 3; 5 7], 0);", "numkit:sigroi2binmask:lenPositive");
    eval("y = sigroi2binmask(int8([1 3; 5 7]), 10);");      // int8 roi OK (reference)
    expectError("extendsigroi([1 3 5 7], 1, 1);", "numkit:extendsigroi:roiCols");
    expectError("extendsigroi([1 3; 5 7], -1, 1);", "numkit:extendsigroi:nonnegative");
    expectError("mergesigroi([1 3 5 7], 2);", "numkit:mergesigroi:roiCols");
    expectError("mergesigroi([1 3; 5 7], -1);", "numkit:mergesigroi:nonnegative");
    expectError("removesigroi([1 3 5 7], 3);", "numkit:removesigroi:roiCols");
    expectError("shortensigroi([1 5 7 9], 1, 2);", "numkit:shortensigroi:roiCols");
    expectError("extractsigroi(1:10, [1 3 5 7]);", "numkit:extractsigroi:roiCols");
    expectError("extractsigroi(logical(1:10), [1 3; 5 7]);", "numkit:extractsigroi:inputType");
    expectError("extractsigroi(reshape(1:12, 3, 4), [1 3; 5 7]);", "numkit:extractsigroi:notVector");
    eval("cs = extractsigroi(single(1:10), [1 3; 5 7]);");
    EXPECT_EQ(evalScalar("strcmp(class(cs{1}), 'single')"), 1.0);
    // Complex x keeps its imaginary part through both output forms.
    eval("c = extractsigroi((1:10)+1i, [1 3; 5 7]);");
    EXPECT_NEAR(evalScalar("imag(c{1}(1))"), 1.0, 1e-12);
    eval("cc = extractsigroi((1:10)+1i, [1 3; 5 7], true);");
    EXPECT_NEAR(evalScalar("imag(cc(1))"), 1.0, 1e-12);
}

// multirate: typed gathers preserve class and handle matrices
// column-wise (reference-verified); phase contract now lives in the compute.
TEST_F(ArgcheckSignalTest, MultirateTypedGathers)
{
    eval("y = downsample(single(1:8), 2);");
    EXPECT_EQ(evalScalar("y(1)"), 1.0);
    eval("y = upsample(logical([1 0 1]), 2);");
    EXPECT_EQ(evalScalar("y(5)"), 1.0);
    eval("y = downsample((1:8)+1i, 2);");                   // complex preserved
    EXPECT_NEAR(evalScalar("imag(y(1))"), 1.0, 1e-12);
    eval("m = reshape(1:8, 4, 2); y = downsample(m, 2);");
    EXPECT_EQ(evalScalar("size(y, 1) * 10 + size(y, 2)"), 22.0);
    EXPECT_EQ(evalScalar("y(1,2)"), 5.0);                   // column 2 starts at 5
    eval("m = reshape(1:6, 3, 2); y = upsample(m, 2);");
    EXPECT_EQ(evalScalar("size(y, 1)"), 6.0);
    eval("yi = downsample(int8(1:8), 2);");
    EXPECT_EQ(evalScalar("strcmp(class(yi), 'int8')"), 1.0);
    eval("yu = upsample(int8(1:3), 2);");
    EXPECT_EQ(evalScalar("strcmp(class(yu), 'int8')"), 1.0);
    expectError("downsample({1 2}, 2);", "numkit:downsample:inputType");
    expectError("decimate(logical(1:12), 3);", "numkit:decimate:inputType");
    expectError("decimate(int8(1:12), 3);", "numkit:decimate:inputType");
    eval("yd = decimate(single(1:12), 3);");
    EXPECT_EQ(evalScalar("strcmp(class(yd), 'single')"), 1.0);
    expectError("resample(logical(1:10), 3, 2);", "numkit:resample:inputType");
    eval("yr = resample(single(1:10), 3, 2);");
    EXPECT_EQ(evalScalar("strcmp(class(yr), 'single')"), 1.0);
}

// medfilt1: real-float contract; complex rejected (reference
// expectedReal class); k = 0 answers all-NaN (reference-probed).
TEST_F(ArgcheckSignalTest, Medfilt1Contract)
{
    expectError("medfilt1(logical(1:8), 3);", "numkit:medfilt1:inputType");
    expectError("medfilt1(int8(1:8), 3);", "numkit:medfilt1:inputType");
    expectError("medfilt1((1:8)+1i, 3);", "numkit:medfilt1:inputReal");
    eval("ym = medfilt1(single(1:8), 3);");
    EXPECT_EQ(evalScalar("strcmp(class(ym), 'single')"), 1.0);
    eval("y = medfilt1(1:8, 0);");
    EXPECT_TRUE(keel::is_nan(evalScalar("y(4)")));
}

// bandpower: fs requires freqrange (reference FreqRangeMissing class);
// freqrange exactly 2 elements; complex 1-arg power = mean(|x|^2);
// 'psd' forms supported.
TEST_F(ArgcheckSignalTest, BandpowerContract)
{
    eval("x = cos(1:100);");
    expectError("bandpower(x, 10);", "numkit:bandpower:freqRangeRequired");
    expectError("bandpower(x, 10, [1 2 3]);", "numkit:bandpower:freqRange");
    expectError("bandpower(x, 'a');", "numkit:bandpower:freqRangeRequired");
    expectError("bandpower(logical(1:100));", "numkit:bandpower:inputType");
    expectError("bandpower(int8(1:100));", "numkit:bandpower:inputType");
    eval("bp = bandpower(single(1:100));");
    EXPECT_EQ(evalScalar("strcmp(class(bp), 'single')"), 1.0);
    expectError("bandpower(x, 10, [1 5], 'psd');", "numkit:bandpower:freqVecLength");
    // Complex 1-arg: mean(|x|^2) — reference-exact (probed 26.5 for
    // x = (1:8)+1i).
    EXPECT_NEAR(evalScalar("bandpower((1:8)+1i)"), 26.5, 1e-12);
}

// stft: double/single/complex pass; logical/integer rejected
// (reference InvalidInputDataType); 3-D rejected (expected2D); matrix
// input frames each column as a channel.
TEST_F(ArgcheckSignalTest, StftTypeContract)
{
    eval("s = stft(sin(1:128));");                          // double OK
    eval("s = stft((1:128)+1i);");                          // complex OK
    eval("[s, f, t] = stft(single(sin(1:128)));");          // single OK
    EXPECT_EQ(evalScalar("strcmp(class(f), 'single')"), 1.0);
    expectError("stft(logical(1:128));", "numkit:stft:inputType");
    expectError("stft(int8(1:128));", "numkit:stft:inputType");
    expectError("stft(ones(16, 4, 2));", "numkit:stft:expected2D");
    expectError("stft(ones(64, 2));", "numkit:stft:shortSignal");
}

// czt / ifft('symmetric') / goertzel / bitrevorder.
TEST_F(ArgcheckSignalTest, TransformsTypeContract)
{
    expectError("czt(logical(1:8));", "numkit:czt:inputType");
    expectError("czt(int8(1:8));", "numkit:czt:inputType");
    eval("ys = czt(single(1:8));");
    EXPECT_EQ(evalScalar("numel(ys)"), 8.0);
    expectError("czt(1:8, 8, [1 1], 1);", "numkit:czt:wNotScalar");
    eval("y = czt(1:8);");                                  // double passes
    eval("y = czt((1:8)+1i);");                             // complex passes
    expectError("ifft('abcd', 'symmetric');", "numkit:ifft:inputType");
    eval("y = ifft(logical([1 0 1 0]), 'symmetric');");     // logical coerces
    expectError("goertzel(logical(1:8), [2 5]);", "numkit:goertzel:inputType");
    expectError("goertzel(int8(1:8), [2 5]);", "numkit:goertzel:inputType");
    eval("gs = goertzel(single(1:8), [2 5]);");
    EXPECT_EQ(evalScalar("numel(gs)"), 2.0);
    expectError("goertzel({1 2}, [2 5]);", "numkit:goertzel:inputType");
    // Complex goertzel: reference-exact values (probed R2025b).
    eval("g = goertzel((1:8)+1i, [2 5]);");
    EXPECT_NEAR(evalScalar("real(g(1))"), -4.0, 1e-9);
    EXPECT_NEAR(evalScalar("imag(g(1))"), 9.65685424949238, 1e-9);
    expectError("bitrevorder('abcdefgh');", "numkit:bitrevorder:inputType");
    eval("yb = bitrevorder(int8(1:8));");
    EXPECT_EQ(evalScalar("strcmp(class(yb), 'int8')"), 1.0);
    eval("y = bitrevorder(single(1:8));");                  // single preserved
    EXPECT_EQ(evalScalar("y(2)"), 5.0);
    eval("y = bitrevorder(logical([1 0 0 0]));");           // logical preserved
    EXPECT_EQ(evalScalar("y(1)"), 1.0);
}

// modulate / demod: Fc/Fs real-scalar marshalling; x float contract.
TEST_F(ArgcheckSignalTest, ModulateDemodContract)
{
    expectError("modulate(1:10, 'a', 100, 'am');", "numkit:modulate:FcNotReal");
    expectError("modulate(1:10, [1 2], 100, 'am');", "numkit:modulate:FcNotScalar");
    expectError("modulate(1:10, 10i, 100, 'am');", "numkit:modulate:FcNotReal");
    expectError("modulate(logical(1:10), 10, 100, 'am');", "numkit:modulate:inputType");
    expectError("modulate(int8(1:10), 10, 100, 'am');", "numkit:modulate:inputType");
    eval("ymod = modulate(single(0:0.1:0.9), 10, 100, 'am');");
    EXPECT_EQ(evalScalar("strcmp(class(ymod), 'single')"), 1.0);
    expectError("demod(1:10, 'a', 100, 'am');", "numkit:demod:FcNotReal");
    expectError("demod(1:10, 10, 100, 'zz');", "numkit:demod:UnsupportedMethod");
}

// Direct C++ path: the contracts live in the compute, so a caller that
// bypasses the interpreter crosses the same checks (both-paths rule).
TEST_F(ArgcheckSignalTest, DirectCApiContracts)
{
    keel::Allocator *mr = keel::default_allocator();
    try {
        (void)signal::downsample(cells::create(1, 2, mr), Value::scalar(2.0, mr), Value::scalar(0.0, mr), mr);
        FAIL() << "expected downsample inputType";
    } catch (const Error &e) {
        EXPECT_EQ(e.identifier(), "numkit:downsample:inputType");
    }
    try {
        Value x = Value::matrix(1, 4, ValueType::DOUBLE, mr);
        (void)signal::medfilt1(x, Value::scalar(0.0, mr), Value(), Value(), Value::fromString("zeropad", mr), {}, mr);
    } catch (const Error &) {
        FAIL() << "medfilt1 k=0 must not throw";
    }
}

TEST_F(ArgcheckSignalTest, HardenedRegEmptyAndInvalidInputs)
{
    expectError("bandpass(zeros(16, 1), 0.2);", "numkit:bandpass:badCutoff");
    expectError("bandpass(zeros(16, 1), 'ab');", "numkit:bandpass:badCutoff");
    expectError("bandpass(zeros(16, 1), [0.1 NaN]);", "numkit:bandpass:badCutoff");
    expectError("bandstop(zeros(16, 1), []);", "numkit:bandstop:badCutoff");
    expectError("sigrangebinmask(1:8, 'ab');", "numkit:sigrangebinmask:BadBound");
    expectError("pspectrum(1:32, 100, 'FrequencyLimits', {1, 10});", "numkit:pspectrum:invalidFrequencyLimits");
    expectError("pspectrum(1:32, 100, 'FrequencyLimits', [0 Inf]);", "numkit:pspectrum:invalidFrequencyLimits");
    expectError("vco(zeros(8, 1), 'ab', 100);", "numkit:vco:BadRange");
    expectError("vco(zeros(8, 1), [0 NaN], 100);", "numkit:vco:BadRange");
    expectError("ss2sos(0, 1, 1, 'x');", "numkit:ss2sos:invalidD");
    expectError("grpdelay(1, 1, {0.1, 0.2});", "numkit:grpdelay:inputType");
    expectError("conv2({1, 2}, [1 2], eye(3));", "numkit:conv2:inputType");
}
