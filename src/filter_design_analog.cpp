// src/filter_design_analog.cpp — Analog prototypes, frequency transforms, bilinear, impinvar, freqs.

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

Value packComplexCol(keel::ArrayRef<keel::c64> v, keel::Allocator *mr)
{
    if (v.empty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    return Value::fromBuffer(Dims{v.size(), 1u}, v, ValueType::COMPLEX, mr);
}

void emitZpkResult(const keel::Result<stem::signal::ZpkResult> &res,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!res.is_ok()) {
        if (!outs.empty()) outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 2u) outs[2] = Value::scalar(1.0, mr);
        return;
    }
    if (!outs.empty()) outs[0] = packComplexCol(res->z.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = packComplexCol(res->p.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(res->k, mr);
}

Value stripLeadingExactZeros(const Value &b, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bv = b.viewDouble(scratch);
    const keel::usize n = bv.size();
    if (n <= 1u) return b;
    const auto *it = keel::find_if(bv.data(), bv.data() + n - 1u, [](keel::f64 x) { return x != 0.0; });
    const keel::usize lead = keel::as<keel::usize>(it - bv.data());
    if (lead == 0u) return b;
    return Value::fromRow(bv.slice(lead, n - lead), mr);
}

template <class ZpkFn>
void dispatchLp2x1(const Value &a, const Value &b, const Value &c, const Value &d,
                   keel::MutArrayRef<Value> outs, ZpkFn &&fn, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (d.isUnset() || d.isEmpty()) {
        const keel::f64 wo = c.toScalar();
        auto [z0, p0, k0] = tf2zpk<3>(a, b, scratch.allocator());
        const auto res = fn(z0.viewComplex(scratch), p0.viewComplex(scratch),
                            k0.toScalar(), wo, scratch.allocator());
        Value zt = res.is_ok() ? packComplexCol(res->z.as_ref(), scratch.allocator()) : Value::matrix(0u, 0u, ValueType::DOUBLE, scratch.allocator());
        Value pt = res.is_ok() ? packComplexCol(res->p.as_ref(), scratch.allocator()) : Value::matrix(0u, 0u, ValueType::DOUBLE, scratch.allocator());
        const keel::f64 kt = res.is_ok() ? res->k : 1.0;
        auto [bt, at] = detail::polyZp2Tf(zt, pt, kt, mr);
        bt = stripLeadingExactZeros(bt, mr);
        if (!outs.empty()) outs[0] = keel::move(bt);
        if (outs.size() > 1u) outs[1] = keel::move(at);
        return;
    }
    const keel::f64 wo = d.toScalar();
    emitZpkResult(fn(a.viewComplex(scratch), b.viewComplex(scratch), c.toScalar(), wo, scratch.allocator()), outs, mr);
}

template <class ZpkFn>
void dispatchLp2x2(const char *fnName, const Value &a, const Value &b, const Value &c, const Value &d,
                   const Value &e, keel::MutArrayRef<Value> outs, ZpkFn &&fn, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (e.isUnset() || e.isEmpty()) {
        if (d.isUnset() || d.isEmpty())
            throw Error(keel::format("{}: requires (z, p, k, Wo, Bw) or (b, a, Wo, Bw)", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:nargin", fnName));
        const keel::f64 wo = c.toScalar(), bw = d.toScalar();
        auto [z0, p0, k0] = tf2zpk<3>(a, b, scratch.allocator());
        const auto res = fn(z0.viewComplex(scratch), p0.viewComplex(scratch),
                            k0.toScalar(), wo, bw, scratch.allocator());
        Value zt = res.is_ok() ? packComplexCol(res->z.as_ref(), scratch.allocator()) : Value::matrix(0u, 0u, ValueType::DOUBLE, scratch.allocator());
        Value pt = res.is_ok() ? packComplexCol(res->p.as_ref(), scratch.allocator()) : Value::matrix(0u, 0u, ValueType::DOUBLE, scratch.allocator());
        const keel::f64 kt = res.is_ok() ? res->k : 1.0;
        auto [bt, at] = detail::polyZp2Tf(zt, pt, kt, mr);
        bt = stripLeadingExactZeros(bt, mr);
        if (!outs.empty()) outs[0] = keel::move(bt);
        if (outs.size() > 1u) outs[1] = keel::move(at);
        return;
    }
    const keel::f64 wo = d.toScalar(), bw = e.toScalar();
    emitZpkResult(fn(a.viewComplex(scratch), b.viewComplex(scratch), c.toScalar(), wo, bw, scratch.allocator()), outs, mr);
}

} // namespace

void buttap(const Value &nArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedInteger(argcheck::expectedReal(nArg, 1, "N", "buttap"), 1, "N", "buttap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::buttap(n, scratch.allocator()), outs, mr);
}

void cheb1ap(const Value &nArg, const Value &rpArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedInteger(argcheck::expectedReal(nArg, 1, "N", "cheb1ap"), 1, "N", "cheb1ap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::cheb1ap(n, rpArg.toScalar(), scratch.allocator()), outs, mr);
}

void cheb2ap(const Value &nArg, const Value &rsArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedInteger(argcheck::expectedReal(nArg, 1, "N", "cheb2ap"), 1, "N", "cheb2ap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::cheb2ap(n, rsArg.toScalar(), scratch.allocator()), outs, mr);
}

void ellipap(const Value &nArg, const Value &rpArg, const Value &rsArg,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedInteger(argcheck::expectedReal(nArg, 1, "N", "ellipap"), 1, "N", "ellipap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::ellipap(n, rpArg.toScalar(), rsArg.toScalar(), scratch.allocator()), outs, mr);
}

void besselap(const Value &nArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedInteger(argcheck::expectedReal(nArg, 1, "N", "besselap"), 1, "N", "besselap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::besselap(n, scratch.allocator()), outs, mr);
}

void lp2lp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(e);
    dispatchLp2x1(a, b, c, d, outs,
                  [](auto zv, auto pv, keel::f64 k, keel::f64 wo, keel::Allocator *al) {
                      return stem::signal::lp2lp(zv, pv, k, wo, al);
                  }, mr);
}

void lp2hp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(e);
    dispatchLp2x1(a, b, c, d, outs,
                  [](auto zv, auto pv, keel::f64 k, keel::f64 wo, keel::Allocator *al) {
                      return stem::signal::lp2hp(zv, pv, k, wo, al);
                  }, mr);
}

void lp2bp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e, const Value &f,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(f);
    dispatchLp2x2("lp2bp", a, b, c, d, e, outs,
                  [](auto zv, auto pv, keel::f64 k, keel::f64 wo, keel::f64 bw, keel::Allocator *al) {
                      return stem::signal::lp2bp(zv, pv, k, wo, bw, al);
                  }, mr);
}

void lp2bs(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e, const Value &f,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(f);
    dispatchLp2x2("lp2bs", a, b, c, d, e, outs,
                  [](auto zv, auto pv, keel::f64 k, keel::f64 wo, keel::f64 bw, keel::Allocator *al) {
                      return stem::signal::lp2bs(zv, pv, k, wo, bw, al);
                  }, mr);
}

void bilinear(const Value &b, const Value &a, const Value &fsArg, const Value &fpArg,
              const Value &p5, const Value &p6, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(p5);
    keel::unused(p6);
    const keel::f64 fs = fsArg.toScalar();
    const keel::f64 fp = (!fpArg.isUnset() && !fpArg.isEmpty()) ? fpArg.toScalar() : 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::bilinear(b.viewDouble(scratch), a.viewDouble(scratch), fs, fp, scratch.allocator());
    if (!outs.empty()) outs[0] = res.is_ok() ? Value::fromRow(res->b.as_ref(), mr) : Value::fromRow<keel::f64>({}, mr);
    if (outs.size() > 1u) outs[1] = res.is_ok() ? Value::fromRow(res->a.as_ref(), mr) : Value::fromRow<keel::f64>({}, mr);
}

void impinvar(const Value &b, const Value &a, const Value &fsArg, const Value &tolArg,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(tolArg);
    if (a.numel() < 2u) throw Error("impinvar: a must have degree >= 1");
    if (b.numel() >= a.numel()) throw Error("impinvar: numerator degree must be less than denominator");
    const keel::f64 fs = (!fsArg.isUnset() && !fsArg.isEmpty()) ? fsArg.toScalar() : 1.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::impinvar(b.viewDouble(scratch), a.viewDouble(scratch), fs, scratch.allocator());
    if (!res.is_ok()) throw Error("impinvar: roots() returned unexpected count");
    if (!outs.empty()) outs[0] = Value::fromRow(res->b.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::fromRow(res->a.as_ref(), mr);
}

void freqs(const Value &b, const Value &a, const Value &wArg,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value wVal = Value();
    if (wArg.isUnset()) {
        const auto g = stem::signal::freqs_auto_grid(b.viewDouble(scratch), a.viewDouble(scratch), 200, scratch.allocator());
        wVal = g.is_ok() ? Value::fromBuffer(Dims{g->size(), 1u}, g->as_ref(), ValueType::DOUBLE, mr)
                         : Value::matrix(200u, 1u, ValueType::DOUBLE, mr);
    } else if (wArg.isScalar()) {
        const keel::i32 npts = keel::max(2, argcheck::expectedPositiveInteger(
            argcheck::expectedReal(wArg, 3, "n", "freqs"), 3, "n", "freqs"));
        const auto g = stem::signal::freqs_auto_grid(b.viewDouble(scratch), a.viewDouble(scratch), npts, scratch.allocator());
        wVal = g.is_ok() ? Value::fromBuffer(Dims{g->size(), 1u}, g->as_ref(), ValueType::DOUBLE, mr)
                         : Value::matrix(keel::as<keel::usize>(npts), 1u, ValueType::DOUBLE, mr);
    } else {
        wVal = wArg;
    }

    const auto wv = wVal.viewDouble(scratch);
    const keel::usize r = (wVal.dims().rows() == 1u && wVal.dims().cols() == wv.size()) ? 1u : wv.size();
    const keel::usize c = (r == 1u) ? wv.size() : 1u;
    Value h = Value::complexMatrix(r, c, mr);
    keel::discard(stem::signal::freqs(b.viewDouble(scratch), a.viewDouble(scratch), wv, {h.complexDataMut(), wv.size()}));
    if (!outs.empty()) outs[0] = keel::move(h);
    if (outs.size() > 1u) outs[1] = keel::move(wVal);
}

} // namespace numkit::signal
