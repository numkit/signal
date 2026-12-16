// src/signal_internal.hpp
//
// Shared internal helpers for flattened numkit_signal implementation files.

#pragma once

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <stem/poly.h>

#include <numkit/value/coercions.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/object.hpp>

namespace numkit::signal::detail {

inline const argcheck::ArgVoice kInputRealVoice = []() noexcept {
    argcheck::ArgVoice v;
    v.notReal = "inputReal";
    return v;
}();

inline Value defaultDen(const Value &aArg, keel::Allocator *mr)
{
    return (aArg.isUnset() || aArg.isEmpty()) ? Value::scalar(1.0, mr) : aArg;
}

inline keel::Allocator *allocOf(CallContext &ctx) noexcept
{
    return ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
}

template <typename PayloadT>
void resetPayloadMethod(Value &self, keel::ArrayRef<Value>, keel::usize,
                        keel::MutArrayRef<Value> outs, CallContext &)
{
    if (ObjectState *os = numkit::objects::stateMut(self); os && os->native)
        static_cast<PayloadT *>(os->native.get())->resetStates();
    if (!outs.empty()) outs[0] = Value();
}

inline void cloneObjectMethod(Value &self, keel::ArrayRef<Value>, keel::usize,
                              keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::Allocator *mr = allocOf(ctx);
    if (const ObjectState *os = numkit::objects::stateConst(self))
        outs[0] = numkit::objects::create(numkit::objects::classNameRef(self), os->deepCopy(mr), true, mr);
}

inline keel::Array<keel::f64> readPolyAsDouble(const Value &p, keel::StringRef fn, keel::Allocator *mr)
{
    argcheck::ArgVoice voice;
    voice.notReal = "complex";
    argcheck::require(p, fn, "p", 1,
                      argcheck::kRealNumeric | argcheck::ClsLog | argcheck::ClsChr,
                      argcheck::Attr::Real, voice);
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty())
        throw Error(keel::format("{}: argument must be a vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    return numkit::coerce::toDoubleArray(p, mr);
}

inline keel::Array<keel::c64> readVecAsComplex(const Value &v, keel::StringRef fn, keel::Allocator *mr)
{
    if (!v.dims().isVector() && !v.isScalar() && !v.isEmpty())
        throw Error(keel::format("{}: argument must be a vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    return numkit::coerce::toComplexArray(v, mr);
}

inline Value realColIfFlat(const keel::c64 *v, keel::usize n, keel::Allocator *mr)
{
    if (!stem::poly::has_significant_imag(keel::ArrayRef<keel::c64>(v, n))) {
        Value out = Value::matrixUninit(n, 1u, ValueType::DOUBLE, mr);
        if (n > 0u) keel::vmath::real(v, out.dataMut<keel::f64>(), n);
        return out;
    }
    return fromCol(keel::ArrayRef<keel::c64>(v, n), mr);
}

inline keel::Tuple<Value, Value, Value>
polyTf2Zp(const Value &b, const Value &a, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto bv = readPolyAsDouble(b, "tf2zp", scratch.allocator());
    auto av = readPolyAsDouble(a, "tf2zp", scratch.allocator());
    auto res = stem::poly::tf2zp(bv.as_ref(), av.as_ref(), scratch.allocator());
    if (!res.is_ok()) {
        if (res.error().code == keel::ErrorCode::InvalidArgument)
            throw Error("tf2zp: leading denominator coefficient must be non-zero",
                        0, 0, "tf2zp", "", "numkit:tf2zp:badDen");
        throw Error("tf2zp: inputs must not contain NaN or Inf",
                    0, 0, "tf2zp", "", "numkit:tf2zp:nonFinite");
    }
    Value zOut = res->z.empty()
        ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
        : realColIfFlat(res->z.data(), res->z.size(), mr);
    return keel::make_tuple(keel::move(zOut),
                            realColIfFlat(res->p.data(), res->p.size(), mr),
                            Value::scalar(res->k, mr));
}

inline keel::Tuple<Value, Value>
polyZp2Tf(const Value &z, const Value &p, keel::f64 k, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto zv = readVecAsComplex(z, "zp2tf", scratch.allocator());
    auto pv = readVecAsComplex(p, "zp2tf", scratch.allocator());
    auto res = stem::poly::zp2tf(zv.as_ref(), pv.as_ref(), k, scratch.allocator());
    return keel::make_tuple(fromRow(res.num.as_ref(), mr),
                            fromRow(res.den.as_ref(), mr));
}

void registerDspClasses(PluginContext &ctx);

} // namespace numkit::signal::detail
