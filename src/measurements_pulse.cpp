// src/measurements_pulse.cpp — Pulse & transition waveform metrics.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

keel::f64 fsFromOpts(keel::ArrayRef<Value> opts, keel::f64 dflt)
{
    if (opts.empty() || opts[0].isUnset() || opts[0].isEmpty() || opts[0].isText())
        return dflt;
    return opts[0].toScalar();
}

Value colResult(const keel::Result<keel::Array<keel::f64>> &res, keel::Allocator *mr)
{
    if (!res.is_ok()) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    return Value::fromCol(res->as_ref(), mr);
}

void evalPulseRiseFall(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
                       bool rising, const char *fn, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 5u, fn);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    auto resOpt = stem::signal::risetime_full(xv, fsFromOpts(opts, 1.0), rising, scratch.allocator());
    const stem::signal::RiseFallResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::RiseFallResult(scratch.allocator());
    outs[0] = Value::fromCol(res.dur.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::fromCol(res.lt.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = Value::fromCol(res.ut.as_ref(), mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(res.ll, mr);
    if (outs.size() > 4u) outs[4] = Value::scalar(res.ul, mr);
}

} // namespace

Value statelevels(const Value &x, const Value &nbins, const Value &method, const Value &bounds,
                  keel::Allocator *mr)
{
    keel::unused(nbins);
    keel::unused(method);
    keel::unused(bounds);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const auto lh = stem::signal::statelevels(xv).value_or(stem::signal::StateLevels{});
    Value out = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    out.doubleDataMut()[0] = lh.low;
    out.doubleDataMut()[1] = lh.high;
    return out;
}

Value midcross(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    return colResult(stem::signal::midcross(xv, fsFromOpts(opts, 0.0), scratch.allocator()), mr);
}

void risetime(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalPulseRiseFall(x, opts, outs, true, "risetime", mr);
}

void falltime(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalPulseRiseFall(x, opts, outs, false, "falltime", mr);
}

Value slewrate(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    return colResult(stem::signal::slewrate(xv, fsFromOpts(opts, 1.0), scratch.allocator()), mr);
}

Value overshoot(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    return colResult(stem::signal::overshoot(xv, scratch.allocator()), mr);
}

Value undershoot(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    return colResult(stem::signal::undershoot(xv, scratch.allocator()), mr);
}

Value settlingtime(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::f64 fs = fsFromOpts(opts, 1.0);
    const keel::f64 tol = (opts.size() >= 2u && !opts[1].isUnset() && !opts[1].isEmpty()
                           && !opts[1].isText())
        ? opts[1].toScalar()
        : 0.02;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    return colResult(stem::signal::settlingtime(xv, fs, tol, scratch.allocator()), mr);
}

Value pulsewidth(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    return colResult(stem::signal::pulsewidth(xv, fsFromOpts(opts, 1.0), scratch.allocator()), mr);
}

Value pulseperiod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    return colResult(stem::signal::pulseperiod(xv, fsFromOpts(opts, 1.0), scratch.allocator()), mr);
}

Value pulsesep(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    return colResult(stem::signal::pulsesep(xv, fsFromOpts(opts, 1.0), scratch.allocator()), mr);
}

Value dutycycle(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    return colResult(stem::signal::dutycycle(xv, scratch.allocator()), mr);
}

} // namespace numkit::signal
