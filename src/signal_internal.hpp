// src/signal_internal.hpp
//
// Shared internal helpers for flattened numkit_signal implementation files.

#pragma once

#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/string.h>

#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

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
    if (ObjectState *os = self.objectStateMut(); os && os->native)
        static_cast<PayloadT *>(os->native.get())->resetStates();
    if (!outs.empty()) outs[0] = Value();
}

template <const char *ClassName>
void cloneObjectMethod(Value &self, keel::ArrayRef<Value>, keel::usize,
                       keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::Allocator *mr = allocOf(ctx);
    if (const ObjectState *os = self.objectStateConst())
        outs[0] = Value::object(ClassName, os->deepCopy(mr), true, mr);
}

void registerDspClasses(PluginContext &ctx);

} // namespace numkit::signal::detail
