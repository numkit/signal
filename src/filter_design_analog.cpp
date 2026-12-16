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
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

Value packComplexCol(keel::ArrayRef<keel::c64> v, keel::Allocator *mr)
{
    if (v.empty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    return detail::realColIfFlat(v.data(), v.size(), mr);
}

void emitZpkResult(const keel::Result<stem::signal::ZpkResult> &res, keel::StringRef fn,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!res.is_ok()) {
        throw Error(keel::format("{}: invalid filter specification", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidSpec", fn));
    }
    if (!outs.empty()) outs[0] = packComplexCol(res->z.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = packComplexCol(res->p.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(res->k, mr);
}

void emitSsResult(const keel::Result<stem::signal::StateSpaceResult> &res, keel::StringRef fn,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!res.is_ok()) {
        throw Error(keel::format("{}: invalid state-space arguments", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidSs", fn));
    }
    const keel::usize n = res->order;
    if (!outs.empty()) outs[0] = fromBuffer(Dims{n, n}, res->a.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 1u) outs[1] = fromBuffer(Dims{n, 1u}, res->b.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 2u) outs[2] = fromBuffer(Dims{1u, n}, res->c.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(res->d, mr);
}

Value stripLeadingExactZeros(const Value &b, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bv = coerce::viewDouble(b, scratch);
    const keel::usize n = bv.size();
    if (n <= 1u) return b;
    const auto *it = keel::find_if(bv.data(), bv.data() + n - 1u, [](keel::f64 x) { return x != 0.0; });
    const keel::usize lead = keel::as<keel::usize>(it - bv.data());
    if (lead == 0u) return b;
    return fromRow(bv.slice(lead, n - lead), mr);
}

template <class ZpkFn, class SsFn>
void dispatchLp2x1(keel::StringRef fnName, const Value &a, const Value &b, const Value &c, const Value &d,
                   const Value &e, keel::MutArrayRef<Value> outs, ZpkFn &&fn, SsFn &&ssFn, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (outs.size() >= 4u) {
        if (d.isUnset() || e.isUnset())
            throw Error(keel::format("{}: SS form requires (A, B, C, D, Wo)", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:nargin", fnName));
        const keel::usize n = a.dims().rows();
        const auto res = ssFn(coerce::viewMatDouble(a, scratch), coerce::viewDouble(b, scratch),
                              coerce::viewDouble(c, scratch), d.toScalar(), e.toScalar(), scratch.allocator());
        keel::unused(n);
        emitSsResult(res, fnName, outs, mr);
        return;
    }
    if (d.isUnset() || d.isEmpty()) {
        const keel::f64 wo = c.toScalar();
        auto [z0, p0, k0] = detail::polyTf2Zp(a, b, scratch.allocator());
        const auto res = fn(coerce::viewComplex(z0, scratch), coerce::viewComplex(p0, scratch),
                            k0.toScalar(), wo, scratch.allocator());
        if (!res.is_ok())
            throw Error(keel::format("{}: invalid cutoff frequency Wo", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:invalidSpec", fnName));
        Value zt = packComplexCol(res->z.as_ref(), scratch.allocator());
        Value pt = packComplexCol(res->p.as_ref(), scratch.allocator());
        auto [bt, at] = detail::polyZp2Tf(zt, pt, res->k, mr);
        bt = stripLeadingExactZeros(bt, mr);
        if (!outs.empty()) outs[0] = keel::move(bt);
        if (outs.size() > 1u) outs[1] = keel::move(at);
        return;
    }
    const keel::f64 wo = d.toScalar();
    emitZpkResult(fn(coerce::viewComplex(a, scratch), coerce::viewComplex(b, scratch), c.toScalar(), wo, scratch.allocator()), fnName, outs, mr);
}

template <class ZpkFn, class SsFn>
void dispatchLp2x2(keel::StringRef fnName, const Value &a, const Value &b, const Value &c, const Value &d,
                   const Value &e, const Value &f, keel::MutArrayRef<Value> outs,
                   ZpkFn &&fn, SsFn &&ssFn, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (outs.size() >= 4u) {
        if (e.isUnset() || f.isUnset())
            throw Error(keel::format("{}: SS form requires (A, B, C, D, Wo, Bw)", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:nargin", fnName));
        const auto res = ssFn(coerce::viewMatDouble(a, scratch), coerce::viewDouble(b, scratch),
                              coerce::viewDouble(c, scratch), d.toScalar(), e.toScalar(), f.toScalar(), scratch.allocator());
        emitSsResult(res, fnName, outs, mr);
        return;
    }
    if (e.isUnset() || e.isEmpty()) {
        if (d.isUnset() || d.isEmpty())
            throw Error(keel::format("{}: requires (z, p, k, Wo, Bw) or (b, a, Wo, Bw)", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:nargin", fnName));
        const keel::f64 wo = c.toScalar(), bw = d.toScalar();
        auto [z0, p0, k0] = detail::polyTf2Zp(a, b, scratch.allocator());
        const auto res = fn(coerce::viewComplex(z0, scratch), coerce::viewComplex(p0, scratch),
                            k0.toScalar(), wo, bw, scratch.allocator());
        if (!res.is_ok())
            throw Error(keel::format("{}: invalid Wo/Bw specification", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:invalidSpec", fnName));
        Value zt = packComplexCol(res->z.as_ref(), scratch.allocator());
        Value pt = packComplexCol(res->p.as_ref(), scratch.allocator());
        auto [bt, at] = detail::polyZp2Tf(zt, pt, res->k, mr);
        bt = stripLeadingExactZeros(bt, mr);
        if (!outs.empty()) outs[0] = keel::move(bt);
        if (outs.size() > 1u) outs[1] = keel::move(at);
        return;
    }
    const keel::f64 wo = d.toScalar(), bw = e.toScalar();
    emitZpkResult(fn(coerce::viewComplex(a, scratch), coerce::viewComplex(b, scratch), c.toScalar(), wo, bw, scratch.allocator()), fnName, outs, mr);
}

} // namespace

void buttap(const Value &nArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(argcheck::expectedReal(nArg, 1, "N", "buttap"), 1, "N", "buttap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::buttap(n, scratch.allocator()), "buttap", outs, mr);
}

void cheb1ap(const Value &nArg, const Value &rpArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(argcheck::expectedReal(nArg, 1, "N", "cheb1ap"), 1, "N", "cheb1ap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::cheb1ap(n, rpArg.toScalar(), scratch.allocator()), "cheb1ap", outs, mr);
}

void cheb2ap(const Value &nArg, const Value &rsArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(argcheck::expectedReal(nArg, 1, "N", "cheb2ap"), 1, "N", "cheb2ap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::cheb2ap(n, rsArg.toScalar(), scratch.allocator()), "cheb2ap", outs, mr);
}

void ellipap(const Value &nArg, const Value &rpArg, const Value &rsArg,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(argcheck::expectedReal(nArg, 1, "N", "ellipap"), 1, "N", "ellipap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::ellipap(n, rpArg.toScalar(), rsArg.toScalar(), scratch.allocator()), "ellipap", outs, mr);
}

void besselap(const Value &nArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(argcheck::expectedReal(nArg, 1, "N", "besselap"), 1, "N", "besselap");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    emitZpkResult(stem::signal::besselap(n, scratch.allocator()), "besselap", outs, mr);
}

void lp2lp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    dispatchLp2x1("lp2lp", a, b, c, d, e, outs,
                  [](auto zv, auto pv, keel::f64 k, keel::f64 wo, keel::Allocator *al) {
                      return stem::signal::lp2lp(zv, pv, k, wo, al);
                  },
                  [](auto am, auto bv, auto cv, keel::f64 dv, keel::f64 wo, keel::Allocator *al) {
                      return stem::signal::lp2lp_ss(am, bv, cv, dv, wo, al);
                  }, mr);
}

void lp2hp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    dispatchLp2x1("lp2hp", a, b, c, d, e, outs,
                  [](auto zv, auto pv, keel::f64 k, keel::f64 wo, keel::Allocator *al) {
                      return stem::signal::lp2hp(zv, pv, k, wo, al);
                  },
                  [](auto am, auto bv, auto cv, keel::f64 dv, keel::f64 wo, keel::Allocator *al) {
                      return stem::signal::lp2hp_ss(am, bv, cv, dv, wo, al);
                  }, mr);
}

void lp2bp(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e, const Value &f,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    dispatchLp2x2("lp2bp", a, b, c, d, e, f, outs,
                  [](auto zv, auto pv, keel::f64 k, keel::f64 wo, keel::f64 bw, keel::Allocator *al) {
                      return stem::signal::lp2bp(zv, pv, k, wo, bw, al);
                  },
                  [](auto am, auto bv, auto cv, keel::f64 dv, keel::f64 wo, keel::f64 bw, keel::Allocator *al) {
                      return stem::signal::lp2bp_ss(am, bv, cv, dv, wo, bw, al);
                  }, mr);
}

void lp2bs(const Value &a, const Value &b, const Value &c, const Value &d, const Value &e, const Value &f,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    dispatchLp2x2("lp2bs", a, b, c, d, e, f, outs,
                  [](auto zv, auto pv, keel::f64 k, keel::f64 wo, keel::f64 bw, keel::Allocator *al) {
                      return stem::signal::lp2bs(zv, pv, k, wo, bw, al);
                  },
                  [](auto am, auto bv, auto cv, keel::f64 dv, keel::f64 wo, keel::f64 bw, keel::Allocator *al) {
                      return stem::signal::lp2bs_ss(am, bv, cv, dv, wo, bw, al);
                  }, mr);
}

void bilinear(const Value &b, const Value &a, const Value &fsArg, const Value &fpArg,
              const Value &p5, const Value &p6, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (outs.size() >= 4u) {
        if (p5.isUnset())
            throw Error("bilinear: SS form requires (A, B, C, D, Fs[, Fp])",
                        0, 0, "bilinear", "", "numkit:bilinear:nargin");
        const keel::f64 fs = p5.toScalar();
        const keel::f64 fp = (!p6.isUnset() && !p6.isEmpty()) ? p6.toScalar() : 0.0;
        const auto res = stem::signal::bilinear_ss(
            coerce::viewMatDouble(b, scratch), coerce::viewDouble(a, scratch),
            coerce::viewDouble(fsArg, scratch), fpArg.toScalar(), fs, fp, scratch.allocator());
        emitSsResult(res, "bilinear", outs, mr);
        return;
    }
    if (outs.size() == 3u) {
        if (fpArg.isUnset())
            throw Error("bilinear: ZPK form requires (z, p, k, Fs[, Fp])",
                        0, 0, "bilinear", "", "numkit:bilinear:nargin");
        const keel::f64 k = fsArg.toScalar();
        const keel::f64 fs = fpArg.toScalar();
        const keel::f64 fp = (!p5.isUnset() && !p5.isEmpty()) ? p5.toScalar() : 0.0;
        const auto res = stem::signal::bilinear_zpk(
            coerce::viewComplex(b, scratch), coerce::viewComplex(a, scratch), k, fs, fp, scratch.allocator());
        emitZpkResult(res, "bilinear", outs, mr);
        return;
    }
    const keel::f64 fs = fsArg.toScalar();
    const keel::f64 fp = (!fpArg.isUnset() && !fpArg.isEmpty()) ? fpArg.toScalar() : 0.0;
    const auto res = stem::signal::bilinear(coerce::viewDouble(b, scratch), coerce::viewDouble(a, scratch), fs, fp, scratch.allocator());
    if (!res.is_ok())
        throw Error("bilinear: invalid sample or prewarp frequency",
                    0, 0, "bilinear", "", "numkit:bilinear:invalidSpec");
    if (!outs.empty()) outs[0] = fromRow(res->b.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromRow(res->a.as_ref(), mr);
}

void impinvar(const Value &b, const Value &a, const Value &fsArg, const Value &tolArg,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (a.numel() < 2u) throw Error("impinvar: a must have degree >= 1", 0, 0, "impinvar", "", "numkit:impinvar:badDen");
    const keel::f64 fs = (!fsArg.isUnset() && !fsArg.isEmpty()) ? fsArg.toScalar() : 1.0;
    const keel::f64 tol = (!tolArg.isUnset() && !tolArg.isEmpty()) ? tolArg.toScalar() : 1e-3;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::impinvar(coerce::viewDouble(b, scratch), coerce::viewDouble(a, scratch), fs, tol, scratch.allocator());
    if (!res.is_ok()) throw Error("impinvar: invalid filter order or parameters", 0, 0, "impinvar", "", "numkit:impinvar:badSpec");
    if (!outs.empty()) outs[0] = fromRow(res->b.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromRow(res->a.as_ref(), mr);
}

void freqs(const Value &b, const Value &a, const Value &wArg,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool isCplx = b.isComplex() || a.isComplex();
    Value wVal = Value();
    if (wArg.isUnset() || wArg.isEmpty() || wArg.isScalar()) {
        const keel::i32 npts = (wArg.isUnset() || wArg.isEmpty())
            ? 200
            : keel::max(2, argcheck::expectedPositiveInteger(
                  argcheck::expectedReal(wArg, 3, "n", "freqs"), 3, "n", "freqs"));
        const auto g = isCplx
            ? stem::signal::freqs_auto_grid(coerce::viewComplex(b, scratch), coerce::viewComplex(a, scratch), npts,
                                            scratch.allocator())
            : stem::signal::freqs_auto_grid(coerce::viewDouble(b, scratch), coerce::viewDouble(a, scratch), npts,
                                            scratch.allocator());
        wVal = g.is_ok() ? fromBuffer(Dims{g->size(), 1u}, g->as_ref(), ValueType::DOUBLE, mr)
                         : Value::matrix(keel::as<keel::usize>(npts), 1u, ValueType::DOUBLE, mr);
    } else {
        wVal = wArg;
    }

    const auto wv = coerce::viewDouble(wVal, scratch);
    const keel::usize r = (wVal.dims().rows() == 1u && wVal.dims().cols() == wv.size()) ? 1u : wv.size();
    const keel::usize c = (r == 1u) ? wv.size() : 1u;
    Value h = createComplexMatrix(r, c, mr);
    if (isCplx) {
        keel::discard(stem::signal::freqs(
            coerce::viewComplex(b, scratch), coerce::viewComplex(a, scratch), wv, {h.dataMut<keel::c64>(), wv.size()}));
    } else {
        keel::discard(stem::signal::freqs(
            coerce::viewDouble(b, scratch), coerce::viewDouble(a, scratch), wv, {h.dataMut<keel::c64>(), wv.size()}));
    }
    if (!outs.empty()) outs[0] = keel::move(h);
    if (outs.size() > 1u) outs[1] = keel::move(wVal);
}

} // namespace numkit::signal
