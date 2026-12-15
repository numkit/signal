// tests/cpp_api_test.cpp — Direct C++20 public API tests for flat <numkit/signal.hpp>.

#include <gtest/gtest.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <numkit/signal.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

using namespace numkit;

TEST(SignalCppApiTest, WindowsAndDpssMultiOut)
{
    auto *mr = keel::default_allocator();
    Value w = signal::hamming(Value::scalar(5.0, mr), Value(), mr);
    ASSERT_EQ(w.numel(), 5u);
    EXPECT_NEAR(w.data<keel::f64>()[0], 0.08, 1e-12);
    EXPECT_NEAR(w.data<keel::f64>()[2], 1.0, 1e-12);

    Value k = signal::kaiser(Value::scalar(5.0, mr), Value::scalar(2.5, mr), mr);
    ASSERT_EQ(k.numel(), 5u);
    EXPECT_NEAR(k.data<keel::f64>()[2], 1.0, 1e-12);

    auto [e, v] = signal::dpss<2>(Value::scalar(16.0, mr), Value::scalar(2.5, mr),
                                  Value::scalar(2.0, mr), Value(), mr);
    EXPECT_EQ(e.dims().rows(), 16u);
    EXPECT_EQ(e.dims().cols(), 2u);
    EXPECT_EQ(v.numel(), 2u);
    EXPECT_GT(v.data<keel::f64>()[0], 0.99);
}

TEST(SignalCppApiTest, FilterDesignAndConversions)
{
    auto *mr = keel::default_allocator();
    auto [b, a] = signal::butter<2>(Value::scalar(4.0, mr), Value::scalar(0.2, mr),
                                    Value(), Value(), Value(), mr);
    ASSERT_EQ(b.numel(), 5u);
    ASSERT_EQ(a.numel(), 5u);
    EXPECT_NEAR(a.data<keel::f64>()[0], 1.0, 1e-12);

    Value f = signal::fir1(Value::scalar(10.0, mr), Value::scalar(0.4, mr),
                           Value(), Value(), Value(), Value(), mr);
    ASSERT_EQ(f.numel(), 11u);
    EXPECT_TRUE(signal::isfir(f, Value(), mr).toBool());

    auto [z, p, k] = signal::butter<3>(Value::scalar(3.0, mr), Value::scalar(0.25, mr),
                                       Value(), Value(), Value(), mr);
    EXPECT_EQ(z.numel(), 3u);
    EXPECT_EQ(p.numel(), 3u);
    EXPECT_GT(k.toScalar(), 0.0);

    auto [sos, g] = signal::zp2sos<2>(z, p, k, Value(), Value(), Value(), mr);
    EXPECT_EQ(sos.dims().cols(), 6u);
    EXPECT_NEAR(g.toScalar(), k.toScalar(), 1e-12);
}

TEST(SignalCppApiTest, TransformsSpectralAndMeasurements)
{
    auto *mr = keel::default_allocator();
    const keel::f64 xArr[] = {1, 2, 3, 4, 4, 3, 2, 1};
    Value x = fromBuffer(Dims{1u, 8u}, keel::ArrayRef<keel::f64>(xArr, 8u), ValueType::DOUBLE, mr);

    Value d = signal::dct(x, {}, mr);
    Value rx = signal::idct(d, {}, mr);
    ASSERT_EQ(rx.numel(), 8u);
    EXPECT_NEAR(rx.data<keel::f64>()[0], 1.0, 1e-10);
    EXPECT_NEAR(rx.data<keel::f64>()[3], 4.0, 1e-10);

    auto [pxx, f] = signal::pwelch<2>(x, {}, mr);
    EXPECT_EQ(pxx.numel(), f.numel());
    EXPECT_GT(pxx.numel(), 1u);

    auto [pks, locs] = signal::findpeaks<2>(x, {}, mr);
    EXPECT_EQ(pks.numel(), 0u);
    EXPECT_EQ(locs.numel(), 0u);

    const keel::f64 x2Arr[] = {0, 3, 1, 5, 0};
    Value x2 = fromBuffer(Dims{1u, 5u}, keel::ArrayRef<keel::f64>(x2Arr, 5u), ValueType::DOUBLE, mr);
    auto [pk2, lc2] = signal::findpeaks<2>(x2, {}, mr);
    ASSERT_EQ(pk2.numel(), 2u);
    EXPECT_NEAR(pk2.data<keel::f64>()[0], 3.0, 1e-12);
    EXPECT_NEAR(lc2.data<keel::f64>()[0], 2.0, 1e-12);

    Value mag = Value::scalar(100.0, mr);
    EXPECT_NEAR(signal::mag2db(mag, mr).toScalar(), 40.0, 1e-12);
    EXPECT_NEAR(signal::db(Value::scalar(10.0, mr), Value::fromString("power", mr), Value(), mr).toScalar(),
                10.0, 1e-12);
}

TEST(SignalCppApiTest, ErrorTagsAndDspObjects)
{
    auto *mr = keel::default_allocator();
    EXPECT_THROW(
        {
            try {
                (void)signal::butter(Value::scalar(-1.0, mr), Value::scalar(0.5, mr),
                                     Value(), Value(), Value(), mr);
            } catch (const Error &e) {
                EXPECT_EQ(e.identifier(), "numkit:butter:orderNotPositive");
                throw;
            }
        },
        Error);

    Value f = signal::iirFilter({}, mr);
    EXPECT_TRUE(f.isObject());
    Value vfd = signal::variableFractionalDelay({}, mr);
    EXPECT_TRUE(vfd.isObject());
}
