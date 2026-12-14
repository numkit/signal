// src/parametric_ar.cpp — Levinson, AR Yule-Walker/Burg, LPC & autocorrelation/reflection conversions.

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

template <typename Fn>
void runArLevinsonMethod(const Value &x, const Value &pVal, keel::MutArrayRef<Value> outs,
                         const char *fn, Fn &&kernel, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, fn);
    const keel::i32 p = argcheck::expectedInteger(argcheck::expectedReal(pVal, 2, "p", fn), 2, "p", fn);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    auto resOpt = kernel(xv, p, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    outs[0] = Value::fromRow(res.a.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.e, mr);
    if (outs.size() > 2u) outs[2] = Value::fromCol(res.k.as_ref(), mr);
}

} // namespace

void levinson(const Value &r, const Value &nVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "levinson");
    const keel::i32 n = (!nVal.isUnset() && !nVal.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(nVal, 2, "n", "levinson"), 2, "n", "levinson")
        : -1;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = r.viewDouble(scratch);
    auto resOpt = stem::signal::levinson(rv, n, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    outs[0] = Value::fromRow(res.a.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.e, mr);
    if (outs.size() > 2u) outs[2] = Value::fromCol(res.k.as_ref(), mr);
}

void rlevinson(const Value &a, const Value &efinalVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "rlevinson");
    const keel::f64 efinal = argcheck::expectedReal(efinalVal, 2, "efinal", "rlevinson");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = a.viewDouble(scratch);
    auto resOpt = stem::signal::rlevinson(av, efinal, scratch.allocator());
    const stem::signal::RlevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::RlevinsonResult(scratch.allocator());
    outs[0] = Value::fromRow(res.r.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::fromCol(res.k.as_ref(), mr);
}

void aryule(const Value &x, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runArLevinsonMethod(x, p, outs, "aryule",
                        [](keel::ArrayRef<keel::f64> xv, keel::i32 ord, keel::Allocator *a) {
                            return stem::signal::aryule(xv, ord, a);
                        }, mr);
}

void arburg(const Value &x, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runArLevinsonMethod(x, p, outs, "arburg",
                        [](keel::ArrayRef<keel::f64> xv, keel::i32 ord, keel::Allocator *a) {
                            return stem::signal::arburg(xv, ord, a);
                        }, mr);
}

void lpc(const Value &x, const Value &pVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "lpc");
    const keel::i32 p = (!pVal.isUnset() && !pVal.isEmpty())
        ? keel::as<keel::i32>(argcheck::roundLength(pVal, 2, "p", "lpc"))
        : keel::as<keel::i32>(x.numel() > 0u ? (x.numel() - 1u) : 0u);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    auto resOpt = stem::signal::aryule(xv, p, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    outs[0] = Value::fromRow(res.a.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.e, mr);
}

void ac2poly(const Value &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "ac2poly");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = r.viewDouble(scratch);
    const keel::i32 p = keel::max(keel::as<keel::i32>(rv.size()) - 1, keel::i32{0});
    auto resOpt = stem::signal::levinson(rv, p, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    outs[0] = Value::fromRow(res.a.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.e, mr);
}

Value poly2ac(const Value &a, const Value &efinalVal, keel::Allocator *mr)
{
    const keel::f64 e = (!efinalVal.isUnset() && !efinalVal.isEmpty())
        ? argcheck::expectedReal(efinalVal, 2, "efinal", "poly2ac") : 1.0;
    Value rOut[2];
    rlevinson(a, Value::scalar(e, mr), keel::MutArrayRef<Value>(rOut, 2u), mr);
    return keel::move(rOut[0]);
}

void ac2rc(const Value &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "ac2rc");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = r.viewDouble(scratch);
    const keel::i32 p = keel::max(keel::as<keel::i32>(rv.size()) - 1, keel::i32{0});
    auto resOpt = stem::signal::levinson(rv, p, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    outs[0] = Value::fromCol(res.k.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(rv.empty() ? 0.0 : rv[0], mr);
}

Value schurrc(const Value &r, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = r.viewDouble(scratch);
    const keel::usize kLen = (rv.size() > 1u) ? (rv.size() - 1u) : 0u;
    Value out = Value::matrix(kLen, 1u, ValueType::DOUBLE, mr);
    if (kLen > 0u) {
        keel::discard(stem::signal::schurrc(
            rv, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), kLen), scratch.allocator()));
    }
    return out;
}

Value rc2ac(const Value &k, const Value &r0Val, keel::Allocator *mr)
{
    const keel::f64 r0 = (!r0Val.isUnset() && !r0Val.isEmpty())
        ? argcheck::expectedReal(r0Val, 2, "r0", "rc2ac") : 1.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto kv = k.viewDouble(scratch);
    const keel::usize rLen = kv.size() + 1u;
    Value out = Value::matrix(1u, rLen, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::rc2ac(
        kv, r0, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), rLen), scratch.allocator()));
    return out;
}

void poly2rc(const Value &a, const Value &efinalVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "poly2rc");
    const keel::f64 efinal = (!efinalVal.isUnset() && !efinalVal.isEmpty())
        ? argcheck::expectedReal(efinalVal, 2, "efinal", "poly2rc") : 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = a.viewDouble(scratch);
    const keel::usize kLen = (av.size() > 1u) ? (av.size() - 1u) : 0u;
    Value kOut = Value::matrix(kLen, 1u, ValueType::DOUBLE, mr);
    const auto r0Res = stem::signal::poly2rc(
        av, efinal, keel::MutArrayRef<keel::f64>(kOut.doubleDataMut(), kLen), scratch.allocator());
    outs[0] = keel::move(kOut);
    if (outs.size() > 1u) outs[1] = Value::scalar(r0Res.value_or(efinal), mr);
}

void rc2poly(const Value &k, const Value &r0Val, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "rc2poly");
    const keel::f64 r0 = (!r0Val.isUnset() && !r0Val.isEmpty())
        ? argcheck::expectedReal(r0Val, 2, "r0", "rc2poly") : 1.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto kv = k.viewDouble(scratch);
    const keel::usize aLen = kv.size() + 1u;
    Value aOut = Value::matrix(1u, aLen, ValueType::DOUBLE, mr);
    const auto efRes = stem::signal::rc2poly(
        kv, r0, keel::MutArrayRef<keel::f64>(aOut.doubleDataMut(), aLen), scratch.allocator());
    outs[0] = keel::move(aOut);
    if (outs.size() > 1u) outs[1] = Value::scalar(efRes.value_or(0.0), mr);
}

} // namespace numkit::signal
