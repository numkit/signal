// toolboxes/signal/tests/cusum_public_api_test.cpp
//
// Direct C++ API guard for cusum after the lift from adapter-only to the
// public typed entry point numkit::signal::cusum (multi-output via the
// CusumResult struct; optional tmean/tdev as Value::Empty = auto).

#include <numkit/signal.hpp>
#include <numkit/bundle/standard_engine.hpp>

#include <gtest/gtest.h>

using namespace numkit;

namespace {
Value cv(Engine &e, const char *expr, const char *name)
{
    e.eval(std::string(name) + " = " + expr + ";");
    return *e.getVariable(name);
}
} // namespace

TEST(CusumPublicApi, StepDetection)
{
    StandardEngine e;
    // explicit tmean=0, tdev=1, climit=2, mshift=1 -> z = x, half_shift = 0.5.
    // Upper sum first exceeds 2 at sample 4 (value 5 - 0.5 = 4.5).
    Value x = cv(e, "[0 0 0 5 5 5 5 5]", "x");
    auto [iupper, ilower, uppersum, lowersum] = signal::cusum<4>(
        x, Value::scalar(2.0), Value::scalar(1.0),
        cv(e, "0", "tm"), cv(e, "1", "td"), Value(), e.allocator());
    ASSERT_EQ(iupper.numel(), 1u);
    EXPECT_DOUBLE_EQ(iupper.toScalar(), 4.0);
    EXPECT_EQ(ilower.numel(), 0u); // no downward detection
    ASSERT_EQ(uppersum.numel(), 8u);
    EXPECT_DOUBLE_EQ(uppersum.data<keel::f64>()[0], 0.0);
    EXPECT_DOUBLE_EQ(uppersum.data<keel::f64>()[3], 4.5);
}

TEST(CusumPublicApi, DefaultsConstantSignal)
{
    StandardEngine e;
    // all defaults (climit=5, mshift=1, tmean/tdev auto), mr default.
    // A constant signal has zero deviation -> no detection.
    Value x = cv(e, "ones(1,30)", "x");
    auto [iupper, ilower, uppersum, lowersum] = signal::cusum<4>(x);
    EXPECT_EQ(iupper.numel(), 0u);
    EXPECT_EQ(ilower.numel(), 0u);
    EXPECT_EQ(uppersum.numel(), 30u);
}
