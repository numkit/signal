// src/dsp_system_delay_plot.cpp — dsp.VariableFractionalDelay & dsp.ArrayPlot System Objects.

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
#include <numkit/value/value_factory.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace detail {
BuiltinClass makeIirFilterClass();
BuiltinClass makeFirInterpClass();
} // namespace detail

namespace {

// ── dsp.VariableFractionalDelay ───────────────────────────────────────────────
constexpr const char kVfdClassName[] = "dsp.VariableFractionalDelay";

struct VarFracDelayPayload final : public NativePayload {
    keel::String interpMethod;
    stem::signal::VarFracDelayBank bank;

    explicit VarFracDelayPayload(keel::Allocator *mr = nullptr)
        : interpMethod(keel::String::from("Linear"))
        , bank(mr)
    {
        bank.max_delay = 65535;
    }

    void resetStates() noexcept { bank.reset(); }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = alloc ? alloc : keel::default_allocator();
        auto p = keel::make_arc_in<VarFracDelayPayload>(a, a);
        p->interpMethod = interpMethod.clone();
        keel::discard(bank.clone_into(p->bank, a));
        return p;
    }
};

void vfdApplyOpts(VarFracDelayPayload &p, keel::ArrayRef<Value> args)
{
    argcheck::ArgParser ap(args, kVfdClassName, 1u);
    ap.forEachRawNvPair([&](keel::StringRef k, const Value &v) {
        if (k.equals_ignore_ascii_case("InterpolationMethod")) {
            p.interpMethod = v.toString();
        } else if (k.equals_ignore_ascii_case("MaximumDelay")) {
            p.bank.max_delay = keel::max(1, keel::as<keel::i32>(keel::round_i64(v.toScalar())));
            p.resetStates();
        } else if (k.equals_ignore_ascii_case("InitialConditions")) {
            p.bank.init_cond = v.toScalar();
            p.resetStates();
        }
    });
}

void vfdStepImpl(Value &self, keel::ArrayRef<Value> args,
                 keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2u, 2u, "dsp.VariableFractionalDelay.step");
    auto *mr = detail::allocOf(ctx);
    ObjectState *os = objects::stateMut(self);
    if (!os || !os->native)
        throw Error("dsp.VariableFractionalDelay: invalid object state.", 0, 0, "step", "", "numkit:dsp:InvalidObject");
    auto &p = *static_cast<VarFracDelayPayload *>(os->native.get());

    const Value &x = args[0];
    const Value &dVal = args[1];
    if (x.isEmpty()) {
        outs[0] = Value::matrix(x.dims().rows(), x.dims().cols(), x.type(), mr);
        return;
    }
    const keel::usize nRows = x.dims().rows();
    const keel::usize nCols = x.dims().cols();
    const bool outComplex = x.isComplex() || p.bank.is_complex;

    Value y = Value::matrix(nRows, nCols, outComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dRef = coerce::viewDouble(dVal, scratch);
    if (outComplex) {
        const auto xc = coerce::viewComplex(x, scratch);
        keel::discard(p.bank.step_complex(
            keel::MatRef<keel::c64>(xc, nRows, nCols), dRef,
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(y.dataMut<keel::c64>(), nRows * nCols), nRows, nCols),
            mr));
    } else {
        keel::discard(p.bank.step_real(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nRows, nCols), dRef,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(y.dataMut<keel::f64>(), nRows * nCols), nRows, nCols),
            mr));
    }
    outs[0] = keel::move(y);
}

BuiltinClass makeVarFracDelayClass()
{
    BuiltinClass cls;
    cls.name = keel::String::from(kVfdClassName);
    cls.isHandle = true;
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) -> Value {
        return variableFractionalDelay(args, detail::allocOf(ctx));
    };
    cls.subsref = &vfdStepImpl;
    cls.methods.put(keel::String::from("step"), &vfdStepImpl);
    cls.methods.put(keel::String::from("reset"), &detail::resetPayloadMethod<VarFracDelayPayload>);
    cls.methods.put(keel::String::from("release"), &detail::resetPayloadMethod<VarFracDelayPayload>);
    cls.methods.put(keel::String::from("clone"), &detail::cloneObjectMethod<kVfdClassName>);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = detail::allocOf(ctx);
        const ObjectState *os = objects::stateConst(self);
        if (!os || !os->native) return false;
        const auto &p = *static_cast<const VarFracDelayPayload *>(os->native.get());
        if (name.equals_ignore_ascii_case("InterpolationMethod")) { out = Value::fromString(p.interpMethod, mr); return true; }
        if (name.equals_ignore_ascii_case("MaximumDelay")) { out = Value::scalar(keel::as<keel::f64>(p.bank.max_delay), mr); return true; }
        if (name.equals_ignore_ascii_case("InitialConditions")) { out = Value::scalar(p.bank.init_cond, mr); return true; }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &) -> bool {
        ObjectState *os = objects::stateMut(self);
        if (!os || !os->native) return false;
        auto &p = *static_cast<VarFracDelayPayload *>(os->native.get());
        if (name.equals_ignore_ascii_case("InterpolationMethod")) { p.interpMethod = val.toString(); return true; }
        if (name.equals_ignore_ascii_case("MaximumDelay")) { p.bank.max_delay = keel::max(1, keel::as<keel::i32>(keel::round_i64(val.toScalar()))); p.resetStates(); return true; }
        if (name.equals_ignore_ascii_case("InitialConditions")) { p.bank.init_cond = val.toScalar(); p.resetStates(); return true; }
        return false;
    };
    return cls;
}

// ── dsp.ArrayPlot ─────────────────────────────────────────────────────────────
constexpr const char kArrayPlotClassName[] = "dsp.ArrayPlot";

struct ArrayPlotPayload final : public NativePayload {
    keel::i32 numInputPorts = 1;
    keel::f64 xOffset = 0.0;
    keel::f64 sampleIncrement = 1.0;
    bool showGrid = false;
    keel::String title;
    keel::String xLabel;
    keel::String yLabel;
    keel::String name;
    keel::Array<keel::f64> yLimits;
    keel::Array<keel::f64> position;

    explicit ArrayPlotPayload(keel::Allocator *mr = nullptr)
        : title(keel::String::from("")), xLabel(keel::String::from(""))
        , yLabel(keel::String::from("")), name(keel::String::from("Array Plot"))
        , yLimits(mr), position(mr)
    {
        yLimits.push_back(-10.0);
        yLimits.push_back(10.0);
        position.push_back(100.0);
        position.push_back(100.0);
        position.push_back(600.0);
        position.push_back(400.0);
    }

    void resetStates() noexcept {}

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = alloc ? alloc : keel::default_allocator();
        auto p = keel::make_arc_in<ArrayPlotPayload>(a, a);
        p->numInputPorts = numInputPorts;
        p->xOffset = xOffset;
        p->sampleIncrement = sampleIncrement;
        p->showGrid = showGrid;
        p->title = title.clone();
        p->xLabel = xLabel.clone();
        p->yLabel = yLabel.clone();
        p->name = name.clone();
        p->yLimits = yLimits.clone(a);
        p->position = position.clone(a);
        return p;
    }
};

void arrayPlotApplyOpts(ArrayPlotPayload &p, keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::ArgParser ap(args, kArrayPlotClassName, 1u);
    ap.forEachRawNvPair([&](keel::StringRef k, const Value &v) {
        if (k.equals_ignore_ascii_case("NumInputPorts")) p.numInputPorts = keel::max(1, keel::as<keel::i32>(keel::round_i64(v.toScalar())));
        else if (k.equals_ignore_ascii_case("XOffset")) p.xOffset = v.toScalar();
        else if (k.equals_ignore_ascii_case("SampleIncrement")) p.sampleIncrement = v.toScalar();
        else if (k.equals_ignore_ascii_case("ShowGrid")) p.showGrid = v.toBool();
        else if (k.equals_ignore_ascii_case("Title")) p.title = v.toString();
        else if (k.equals_ignore_ascii_case("XLabel")) p.xLabel = v.toString();
        else if (k.equals_ignore_ascii_case("YLabel")) p.yLabel = v.toString();
        else if (k.equals_ignore_ascii_case("Name")) p.name = v.toString();
        else if (k.equals_ignore_ascii_case("YLimits")) p.yLimits = coerce::toDoubleArray(v, mr);
        else if (k.equals_ignore_ascii_case("Position")) p.position = coerce::toDoubleArray(v, mr);
    });
}

void arrayPlotStepImpl(Value &, keel::ArrayRef<Value> args,
                       keel::usize, keel::MutArrayRef<Value> outs, CallContext &)
{
    argcheck::checkNargin(args.size(), 1u, 16u, "dsp.ArrayPlot.step");
    if (!outs.empty()) outs[0] = Value();
}

BuiltinClass makeArrayPlotClass()
{
    BuiltinClass cls;
    cls.name = keel::String::from(kArrayPlotClassName);
    cls.isHandle = true;
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) -> Value {
        return arrayPlot(args, detail::allocOf(ctx));
    };
    cls.subsref = &arrayPlotStepImpl;
    cls.methods.put(keel::String::from("step"), &arrayPlotStepImpl);
    cls.methods.put(keel::String::from("reset"), &detail::resetPayloadMethod<ArrayPlotPayload>);
    cls.methods.put(keel::String::from("release"), &detail::resetPayloadMethod<ArrayPlotPayload>);
    cls.methods.put(keel::String::from("clone"), &detail::cloneObjectMethod<kArrayPlotClassName>);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = detail::allocOf(ctx);
        const ObjectState *os = objects::stateConst(self);
        if (!os || !os->native) return false;
        const auto &p = *static_cast<const ArrayPlotPayload *>(os->native.get());
        if (name.equals_ignore_ascii_case("NumInputPorts")) { out = Value::scalar(keel::as<keel::f64>(p.numInputPorts), mr); return true; }
        if (name.equals_ignore_ascii_case("XOffset")) { out = Value::scalar(p.xOffset, mr); return true; }
        if (name.equals_ignore_ascii_case("SampleIncrement")) { out = Value::scalar(p.sampleIncrement, mr); return true; }
        if (name.equals_ignore_ascii_case("ShowGrid")) { out = Value::logicalScalar(p.showGrid, mr); return true; }
        if (name.equals_ignore_ascii_case("Title")) { out = Value::fromString(p.title, mr); return true; }
        if (name.equals_ignore_ascii_case("XLabel")) { out = Value::fromString(p.xLabel, mr); return true; }
        if (name.equals_ignore_ascii_case("YLabel")) { out = Value::fromString(p.yLabel, mr); return true; }
        if (name.equals_ignore_ascii_case("Name")) { out = Value::fromString(p.name, mr); return true; }
        if (name.equals_ignore_ascii_case("YLimits")) { out = fromRow(p.yLimits.as_ref(), mr); return true; }
        if (name.equals_ignore_ascii_case("Position")) { out = fromRow(p.position.as_ref(), mr); return true; }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &ctx) -> bool {
        auto *mr = detail::allocOf(ctx);
        ObjectState *os = objects::stateMut(self);
        if (!os || !os->native) return false;
        auto &p = *static_cast<ArrayPlotPayload *>(os->native.get());
        if (name.equals_ignore_ascii_case("NumInputPorts")) { p.numInputPorts = keel::max(1, keel::as<keel::i32>(keel::round_i64(val.toScalar()))); return true; }
        if (name.equals_ignore_ascii_case("XOffset")) { p.xOffset = val.toScalar(); return true; }
        if (name.equals_ignore_ascii_case("SampleIncrement")) { p.sampleIncrement = val.toScalar(); return true; }
        if (name.equals_ignore_ascii_case("ShowGrid")) { p.showGrid = val.toBool(); return true; }
        if (name.equals_ignore_ascii_case("Title")) { p.title = val.toString(); return true; }
        if (name.equals_ignore_ascii_case("XLabel")) { p.xLabel = val.toString(); return true; }
        if (name.equals_ignore_ascii_case("YLabel")) { p.yLabel = val.toString(); return true; }
        if (name.equals_ignore_ascii_case("Name")) { p.name = val.toString(); return true; }
        if (name.equals_ignore_ascii_case("YLimits")) { p.yLimits = coerce::toDoubleArray(val, mr); return true; }
        if (name.equals_ignore_ascii_case("Position")) { p.position = coerce::toDoubleArray(val, mr); return true; }
        return false;
    };
    return cls;
}

} // namespace

namespace detail {

void registerDspClasses(PluginContext &ctx)
{
    ctx.registerClass(makeIirFilterClass());
    ctx.registerClass(makeFirInterpClass());
    ctx.registerClass(makeVarFracDelayClass());
    ctx.registerClass(makeArrayPlotClass());
}

} // namespace detail

Value variableFractionalDelay(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto payload = keel::make_arc_in<VarFracDelayPayload>(a, a);
    vfdApplyOpts(*payload, opts);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create(kVfdClassName, keel::move(st), true, a);
}

Value arrayPlot(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto payload = keel::make_arc_in<ArrayPlotPayload>(a, a);
    arrayPlotApplyOpts(*payload, opts, a);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create(kArrayPlotClassName, keel::move(st), true, a);
}

} // namespace numkit::signal
