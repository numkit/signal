// src/dsp_system_filters.cpp — dsp.IIRFilter & dsp.FIRInterpolator System Objects.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/sys/plugin.hpp>
#include <stem/signal_stream.h>

namespace numkit::signal {

namespace {

// ── dsp.IIRFilter ─────────────────────────────────────────────────────────────
constexpr const char kIirClassName[] = "dsp.IIRFilter";

struct IirFilterPayload final : public NativePayload {
    keel::String structure;
    keel::Array<keel::f64> num;
    keel::Array<keel::f64> den;
    stem::signal::IirFilterBank bank;

    explicit IirFilterPayload(keel::Allocator *mr = nullptr)
        : structure(keel::String::from("Direct form II"))
        , num(mr), den(mr), bank(mr)
    {
        num.push_back(1.0);
        num.push_back(1.0);
        den.push_back(1.0);
    }

    void resetStates() noexcept { bank.reset(); }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = alloc ? alloc : keel::default_allocator();
        auto p = keel::make_arc_in<IirFilterPayload>(a, a);
        p->structure = structure.clone();
        p->num = num.clone(a);
        p->den = den.clone(a);
        (void)bank.clone_into(p->bank, a);
        return p;
    }
};

void iirApplyOpts(IirFilterPayload &st, keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::ArgParser ap(args, kIirClassName, 1u);
    if (const Value *a0 = ap.consumePositionalNonText(); a0) {
        st.num = a0->toDoubleArray(mr);
        st.resetStates();
        if (const Value *a1 = ap.consumePositionalNonText(); a1)
            st.den = a1->toDoubleArray(mr);
    }
    ap.forEachRawNvPair([&](keel::StringRef k, const Value &v) {
        if (k.equals_ignore_ascii_case("Structure")) {
            st.structure = v.toString();
        } else if (k.equals_ignore_ascii_case("Numerator")) {
            st.num = v.toDoubleArray(mr);
            st.resetStates();
        } else if (k.equals_ignore_ascii_case("Denominator")) {
            st.den = v.toDoubleArray(mr);
            st.resetStates();
        }
    });
}

void iirStepImpl(Value &self, keel::ArrayRef<Value> args,
                 keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 1u, "dsp.IIRFilter.step");
    auto *mr = detail::allocOf(ctx);
    ObjectState *os = self.objectStateMut();
    if (!os || !os->native)
        throw Error("dsp.IIRFilter: invalid object state.", 0, 0, "step", "", "numkit:dsp:InvalidObject");
    auto &p = *static_cast<IirFilterPayload *>(os->native.get());

    const Value &x = args[0];
    if (x.isEmpty()) {
        outs[0] = Value::matrix(x.dims().rows(), x.dims().cols(), x.type(), mr);
        return;
    }
    if (p.num.empty() || p.den.empty() || p.den[0] == 0.0)
        throw Error("dsp.IIRFilter: Numerator and Denominator must be non-empty with Denominator(1) ~= 0.",
                    0, 0, "step", "", "numkit:dsp:InvalidCoefficients");

    const keel::usize nRows = x.dims().rows();
    const keel::usize nCols = x.dims().cols();
    const bool outComplex = x.isComplex() || p.bank.is_complex;
    Value y = Value::matrix(nRows, nCols, outComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (outComplex) {
        keel::Array<keel::c64> tmpCplx(scratch.allocator());
        const auto xc = x.isComplex()
            ? keel::ArrayRef<keel::c64>(x.complexData(), nRows * nCols)
            : (tmpCplx = x.toComplexArray(scratch.allocator()), tmpCplx.as_ref());
        (void)p.bank.step_complex(
            p.num.as_ref(), p.den.as_ref(),
            keel::MatRef<keel::c64>(xc, nRows, nCols),
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(y.complexDataMut(), nRows * nCols), nRows, nCols),
            mr);
    } else {
        (void)p.bank.step_real(
            p.num.as_ref(), p.den.as_ref(),
            keel::MatRef<keel::f64>(x.viewDouble(scratch), nRows, nCols),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(y.doubleDataMut(), nRows * nCols), nRows, nCols),
            mr);
    }
    outs[0] = keel::move(y);
}

// ── dsp.FIRInterpolator ───────────────────────────────────────────────────────
constexpr const char kFirInterpClassName[] = "dsp.FIRInterpolator";

struct FirInterpPayload final : public NativePayload {
    stem::signal::FirInterpolatorBank bank;

    explicit FirInterpPayload(keel::Allocator *mr = nullptr) : bank(mr) {}

    void resetStates() noexcept { bank.reset(); }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = alloc ? alloc : keel::default_allocator();
        auto p = keel::make_arc_in<FirInterpPayload>(a, a);
        (void)bank.clone_into(p->bank, a);
        return p;
    }
};

void firInterpApplyOpts(FirInterpPayload &p, keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::ArgParser ap(args, kFirInterpClassName, 1u);
    if (const Value *a0 = ap.consumePositionalNonText(); a0) {
        p.bank.factor = keel::max(1, keel::as<keel::i32>(keel::round_i64(a0->toScalar())));
        if (const Value *a1 = ap.consumePositionalNonText(); a1)
            p.bank.num = a1->toDoubleArray(mr);
    }
    ap.forEachRawNvPair([&](keel::StringRef k, const Value &v) {
        if (k.equals_ignore_ascii_case("InterpolationFactor")) {
            p.bank.factor = keel::max(1, keel::as<keel::i32>(keel::round_i64(v.toScalar())));
            p.resetStates();
        } else if (k.equals_ignore_ascii_case("Numerator")) {
            p.bank.num = v.toDoubleArray(mr);
            p.resetStates();
        }
    });
}

void firInterpStepImpl(Value &self, keel::ArrayRef<Value> args,
                       keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 1u, "dsp.FIRInterpolator.step");
    auto *mr = detail::allocOf(ctx);
    ObjectState *os = self.objectStateMut();
    if (!os || !os->native)
        throw Error("dsp.FIRInterpolator: invalid object state.", 0, 0, "step", "", "numkit:dsp:InvalidObject");
    auto &p = *static_cast<FirInterpPayload *>(os->native.get());
    p.bank.ensure_default_filter(mr);

    const Value &x = args[0];
    const keel::usize L = keel::as<keel::usize>(keel::max(1, p.bank.factor));
    const keel::usize nRows = x.dims().rows();
    const keel::usize nCols = x.dims().cols();
    const keel::usize outRows = nRows * L;
    const bool outComplex = x.isComplex() || p.bank.is_complex;

    Value y = Value::matrix(outRows, nCols, outComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (outComplex) {
        keel::Array<keel::c64> tmpCplx(scratch.allocator());
        const auto xc = x.isComplex()
            ? keel::ArrayRef<keel::c64>(x.complexData(), nRows * nCols)
            : (tmpCplx = x.toComplexArray(scratch.allocator()), tmpCplx.as_ref());
        (void)p.bank.step_complex(
            keel::MatRef<keel::c64>(xc, nRows, nCols),
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(y.complexDataMut(), outRows * nCols), outRows, nCols),
            mr);
    } else {
        (void)p.bank.step_real(
            keel::MatRef<keel::f64>(x.viewDouble(scratch), nRows, nCols),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(y.doubleDataMut(), outRows * nCols), outRows, nCols),
            mr);
    }
    outs[0] = keel::move(y);
}

} // namespace

namespace detail {

BuiltinClass makeIirFilterClass()
{
    BuiltinClass cls;
    cls.name = keel::String::from(kIirClassName);
    cls.isHandle = true;
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) -> Value {
        return iirFilter(args, detail::allocOf(ctx));
    };
    cls.subsref = &iirStepImpl;
    cls.methods.put(keel::String::from("step"), &iirStepImpl);
    cls.methods.put(keel::String::from("reset"), &detail::resetPayloadMethod<IirFilterPayload>);
    cls.methods.put(keel::String::from("release"), &detail::resetPayloadMethod<IirFilterPayload>);
    cls.methods.put(keel::String::from("clone"), &detail::cloneObjectMethod<kIirClassName>);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = detail::allocOf(ctx);
        const ObjectState *os = self.objectStateConst();
        if (!os || !os->native) return false;
        const auto &p = *static_cast<const IirFilterPayload *>(os->native.get());
        if (name.equals_ignore_ascii_case("Structure")) { out = Value::fromString(p.structure, mr); return true; }
        if (name.equals_ignore_ascii_case("Numerator")) { out = Value::fromRow(p.num.as_ref(), mr); return true; }
        if (name.equals_ignore_ascii_case("Denominator")) { out = Value::fromRow(p.den.as_ref(), mr); return true; }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &ctx) -> bool {
        auto *mr = detail::allocOf(ctx);
        ObjectState *os = self.objectStateMut();
        if (!os || !os->native) return false;
        auto &p = *static_cast<IirFilterPayload *>(os->native.get());
        if (name.equals_ignore_ascii_case("Structure")) { p.structure = val.toString(); return true; }
        if (name.equals_ignore_ascii_case("Numerator")) { p.num = val.toDoubleArray(mr); p.resetStates(); return true; }
        if (name.equals_ignore_ascii_case("Denominator")) { p.den = val.toDoubleArray(mr); p.resetStates(); return true; }
        return false;
    };
    return cls;
}

BuiltinClass makeFirInterpClass()
{
    BuiltinClass cls;
    cls.name = keel::String::from(kFirInterpClassName);
    cls.isHandle = true;
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) -> Value {
        return firInterpolator(args, detail::allocOf(ctx));
    };
    cls.subsref = &firInterpStepImpl;
    cls.methods.put(keel::String::from("step"), &firInterpStepImpl);
    cls.methods.put(keel::String::from("reset"), &detail::resetPayloadMethod<FirInterpPayload>);
    cls.methods.put(keel::String::from("release"), &detail::resetPayloadMethod<FirInterpPayload>);
    cls.methods.put(keel::String::from("clone"), &detail::cloneObjectMethod<kFirInterpClassName>);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = detail::allocOf(ctx);
        const ObjectState *os = self.objectStateConst();
        if (!os || !os->native) return false;
        const auto &p = *static_cast<const FirInterpPayload *>(os->native.get());
        if (name.equals_ignore_ascii_case("InterpolationFactor")) { out = Value::scalar(keel::as<keel::f64>(p.bank.factor), mr); return true; }
        if (name.equals_ignore_ascii_case("Numerator")) { out = Value::fromRow(p.bank.num.as_ref(), mr); return true; }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &ctx) -> bool {
        auto *mr = detail::allocOf(ctx);
        ObjectState *os = self.objectStateMut();
        if (!os || !os->native) return false;
        auto &p = *static_cast<FirInterpPayload *>(os->native.get());
        if (name.equals_ignore_ascii_case("InterpolationFactor")) {
            p.bank.factor = keel::max(1, keel::as<keel::i32>(keel::round_i64(val.toScalar())));
            p.resetStates();
            return true;
        }
        if (name.equals_ignore_ascii_case("Numerator")) { p.bank.num = val.toDoubleArray(mr); p.resetStates(); return true; }
        return false;
    };
    return cls;
}

} // namespace detail

Value iirFilter(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto payload = keel::make_arc_in<IirFilterPayload>(a, a);
    iirApplyOpts(*payload, opts, a);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object(kIirClassName, keel::move(st), true, a);
}

Value firInterpolator(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto payload = keel::make_arc_in<FirInterpPayload>(a, a);
    firInterpApplyOpts(*payload, opts, a);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object(kFirInterpClassName, keel::move(st), true, a);
}

} // namespace numkit::signal
