// src/filter_responses.cpp — freqz, phasez, grpdelay, impz, impzlength, stepz, phasedelay, zerophase.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

bool isStrFlag(const Value &v, keel::StringRef target)
{
    return !v.isUnset() && !v.isEmpty() && v.isText() && v.toString().equals_ignore_ascii_case(target);
}

struct ParsedFilterArgs {
    bool isCplxTf = false;
    bool isCtfOrSos = false;
    bool whole = false;
    keel::usize npts = 512u;
    keel::f64 tol = 5e-5;
    keel::f64 fs = 0.0;
    const Value *wVec = nullptr;
    Value aStorage;
    keel::MatRef<keel::f64> bRows;
    keel::MatRef<keel::f64> aRows;
    keel::ArrayRef<keel::c64> bc;
    keel::ArrayRef<keel::c64> ac;
};

ParsedFilterArgs parseFilterArgs(const Value &b, const Value &aArg, keel::ArrayRef<const Value *> rest,
                                 keel::usize defNpts, bool parseTolInsteadOfN, keel::StringRef fn,
                                 keel::ArenaTemp &scratch, keel::Allocator *mr)
{
    ParsedFilterArgs p;
    p.npts = defNpts;
    bool ctfFlag = false;
    if (isStrFlag(aArg, "ctf")) ctfFlag = true;
    if (isStrFlag(aArg, "whole")) p.whole = true;
    keel::for_each(rest, [&](const Value *vp) {
        if (!vp) return;
        if (isStrFlag(*vp, "ctf")) ctfFlag = true;
        if (isStrFlag(*vp, "whole")) p.whole = true;
    });

    const bool isSos = !ctfFlag && b.dims().ndim() == 2u && b.dims().cols() == 6u && b.dims().rows() > 1u;
    keel::Array<const Value *> trail(scratch.allocator());
    if (isSos) {
        p.isCtfOrSos = true;
        const auto bv = coerce::viewDouble(b, scratch);
        const keel::usize L = b.dims().rows();
        p.bRows = keel::MatRef<keel::f64>(bv.slice(0u, 3u * L), L, 3u);
        p.aRows = keel::MatRef<keel::f64>(bv.slice(3u * L, 3u * L), L, 3u);
        trail.push_back(&aArg);
    } else if (ctfFlag) {
        p.isCtfOrSos = true;
        const auto bv = coerce::viewDouble(b, scratch);
        const auto av = aArg.isUnset() || aArg.isEmpty() ? coerce::viewDouble(detail::defaultDen(Value(), mr), scratch)
                                                         : coerce::viewDouble(aArg, scratch);
        const keel::usize kb = b.dims().rows(), nb = b.dims().cols();
        const keel::usize ka = (aArg.isUnset() || aArg.isEmpty()) ? 1u : aArg.dims().rows();
        const keel::usize na = (aArg.isUnset() || aArg.isEmpty()) ? 1u : aArg.dims().cols();
        p.bRows = keel::MatRef<keel::f64>(bv, kb, nb);
        p.aRows = keel::MatRef<keel::f64>(av, ka, na);
    } else {
        p.aStorage = detail::defaultDen(aArg, mr);
        if (b.isComplex() || p.aStorage.isComplex()) {
            p.isCplxTf = true;
            p.bc = coerce::viewComplex(b, scratch);
            p.ac = coerce::viewComplex(p.aStorage, scratch);
        } else {
            const auto bv = coerce::viewDouble(b, scratch);
            const auto av = coerce::viewDouble(p.aStorage, scratch);
            p.bRows = keel::MatRef<keel::f64>(bv, 1u, bv.size());
            p.aRows = keel::MatRef<keel::f64>(av, 1u, av.size());
        }
    }
    keel::for_each(rest, [&](const Value *vp) {
        if (vp) trail.push_back(vp);
    });

    keel::i32 numericSeen = 0;
    keel::for_each(trail.as_ref(), [&](const Value *vp) {
        const Value &v = *vp;
        if (v.isUnset() || v.isEmpty() || v.isText()) return;
        if (numericSeen == 0 && !parseTolInsteadOfN && v.numel() > 1u) {
            p.wVec = vp;
            ++numericSeen;
            return;
        }
        if (numericSeen == 0) {
            if (parseTolInsteadOfN) {
                p.tol = argcheck::expectedReal(v, 3, "tol", fn);
            } else {
                p.npts = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
                    argcheck::expectedReal(v, 3, "n", fn), 3, "n", fn));
            }
        } else if (numericSeen == 1) {
            p.fs = argcheck::expectedReal(v, 4, "fs", fn);
        }
        ++numericSeen;
    });
    return p;
}

void buildRespGrid(const ParsedFilterArgs &p, bool forceColW, keel::Array<keel::f64> &wRad,
                   Dims &outDims, Value &wOut, keel::ArenaTemp &scratch, keel::Allocator *mr)
{
    if (p.wVec) {
        const keel::usize n = p.wVec->numel();
        const keel::usize r = p.wVec->dims().rows(), c = p.wVec->dims().cols();
        outDims = forceColW ? Dims{n, 1u} : Dims{r, c};
        const auto fv = coerce::viewDouble(*p.wVec, scratch);
        wOut = Value::matrix(outDims.rows(), outDims.cols(), ValueType::DOUBLE, mr);
        if (n > 0u) keel::copy_n(fv.data(), n, wOut.dataMut<keel::f64>());
        wRad.resize(n);
        stem::signal::hz_to_rad(fv, p.fs, wRad.as_mut_ref());
        return;
    }
    outDims = Dims{p.npts, 1u};
    wOut = Value::matrix(p.npts, 1u, ValueType::DOUBLE, mr);
    wRad.resize(p.npts);
    stem::signal::make_freq_grid(p.npts, p.whole, p.fs, wRad.as_mut_ref(),
                                 keel::MutArrayRef<keel::f64>(wOut.dataMut<keel::f64>(), p.npts));
}

Value evalFreqzH(const ParsedFilterArgs &p, keel::ArrayRef<keel::f64> wRad, const Dims &outDims,
                 keel::Allocator *mr)
{
    const keel::usize n = wRad.size();
    Value H = createComplexMatrix(outDims.rows(), outDims.cols(), mr);
    if (n == 0u) return H;
    keel::MutArrayRef<keel::c64> hRef(H.dataMut<keel::c64>(), n);
    if (p.isCplxTf) keel::discard(stem::signal::freqz(p.bc, p.ac, wRad, hRef));
    else            keel::discard(stem::signal::freqz_ctf(p.bRows, p.aRows, wRad, hRef));
    return H;
}

} // namespace

void freqz(const Value &b, const Value &aArg, const Value &wOrN, const Value &fsArg,
           const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value *rest[3] = {&wOrN, &fsArg, &opt};
    const auto p = parseFilterArgs(b, aArg, rest, 512u, false, "freqz", scratch, mr);
    keel::Array<keel::f64> wRad(scratch.allocator());
    Dims outDims;
    Value W;
    buildRespGrid(p, false, wRad, outDims, W, scratch, mr);
    Value H = evalFreqzH(p, wRad.as_ref(), outDims, mr);
    if (!outs.empty()) outs[0] = keel::move(H);
    if (outs.size() > 1u) outs[1] = keel::move(W);
}

void phasez(const Value &b, const Value &aArg, const Value &wOrN, const Value &fsArg,
            const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value *rest[4] = {&wOrN, &fsArg, &opt1, &opt2};
    const auto p = parseFilterArgs(b, aArg, rest, 512u, false, "phasez", scratch, mr);
    keel::Array<keel::f64> wRad(scratch.allocator());
    Dims outDims;
    Value W;
    buildRespGrid(p, false, wRad, outDims, W, scratch, mr);
    Value H = evalFreqzH(p, wRad.as_ref(), outDims, mr);
    Value phi = Value::matrix(outDims.rows(), outDims.cols(), ValueType::DOUBLE, mr);
    stem::signal::phasez_from_h(keel::ArrayRef<keel::c64>(H.data<keel::c64>(), H.numel()),
                                keel::MutArrayRef<keel::f64>(phi.dataMut<keel::f64>(), phi.numel()));
    if (!outs.empty()) outs[0] = keel::move(phi);
    if (outs.size() > 1u) outs[1] = keel::move(W);
}

void grpdelay(const Value &b, const Value &aArg, const Value &wOrN, const Value &fsArg,
              const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value *rest[4] = {&wOrN, &fsArg, &opt1, &opt2};
    const auto p = parseFilterArgs(b, aArg, rest, 512u, false, "grpdelay", scratch, mr);
    if ((!b.isNumeric() && !b.isLogical()) || b.isComplex() ||
        (!aArg.isUnset() && !p.isCtfOrSos && ((!aArg.isNumeric() && !aArg.isLogical()) || aArg.isComplex())))
        throw Error("grpdelay: filter coefficients must be real numeric",
                    0, 0, "grpdelay", "", "numkit:grpdelay:inputType");
    if (p.wVec && ((!p.wVec->isNumeric() && !p.wVec->isLogical()) || p.wVec->isComplex()))
        throw Error("grpdelay: frequency vector must be real numeric",
                    0, 0, "grpdelay", "", "numkit:grpdelay:inputType");
    keel::Array<keel::f64> wRad(scratch.allocator());
    Dims outDims;
    Value W;
    buildRespGrid(p, true, wRad, outDims, W, scratch, mr);
    Value gd = Value::matrix(outDims.rows(), outDims.cols(), ValueType::DOUBLE, mr);
    if (!wRad.empty()) {
        keel::discard(stem::signal::grpdelay_ctf(
            p.bRows, p.aRows, wRad.as_ref(),
            keel::MutArrayRef<keel::f64>(gd.dataMut<keel::f64>(), gd.numel()), scratch.allocator()));
    }
    if (!outs.empty()) outs[0] = keel::move(gd);
    if (outs.size() > 1u) outs[1] = keel::move(W);
}

Value impzlength(const Value &b, const Value &aArg, const Value &tol, const Value &opt,
                 keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value *rest[2] = {&tol, &opt};
    const auto p = parseFilterArgs(b, aArg, rest, 0u, true, "impzlength", scratch, mr);
    const auto res = stem::signal::impzlength_ctf(p.bRows, p.aRows, p.tol, scratch.allocator());
    if (!res.is_ok())
        throw Error("impzlength: invalid filter or tolerance", 0, 0, "impzlength", "", "numkit:impzlength:badInput");
    return Value::scalar(keel::as<keel::f64>(*res), mr);
}

void impz(const Value &b, const Value &aArg, const Value &nArg, const Value &fsArg,
          const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value *rest[3] = {&nArg, &fsArg, &opt};
    const auto p = parseFilterArgs(b, aArg, rest, 0u, false, "impz", scratch, mr);
    keel::usize n = p.npts;
    if (n == 0u) {
        n = stem::signal::impzlength_ctf(p.bRows, p.aRows, 5e-5, scratch.allocator()).value_or(1u);
    }
    Value h = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value t = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::impz_ctf(
        p.bRows, p.aRows, n, p.fs, {h.dataMut<keel::f64>(), n}, {t.dataMut<keel::f64>(), n}, scratch.allocator()));
    if (!outs.empty()) outs[0] = keel::move(h);
    if (outs.size() > 1u) outs[1] = keel::move(t);
}

void stepz(const Value &b, const Value &aArg, const Value &nArg, const Value &fsArg,
           const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value *rest[3] = {&nArg, &fsArg, &opt};
    const auto p = parseFilterArgs(b, aArg, rest, 0u, false, "stepz", scratch, mr);
    keel::usize n = p.npts;
    if (n == 0u) {
        n = stem::signal::impzlength_ctf(p.bRows, p.aRows, 5e-5, scratch.allocator()).value_or(1u);
    }
    Value s = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value t = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::stepz_ctf(
        p.bRows, p.aRows, n, p.fs, {s.dataMut<keel::f64>(), n}, {t.dataMut<keel::f64>(), n}, scratch.allocator()));
    if (!outs.empty()) outs[0] = keel::move(s);
    if (outs.size() > 1u) outs[1] = keel::move(t);
}

void phasedelay(const Value &b, const Value &aArg, const Value &wOrN, const Value &fsArg,
                const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value *rest[3] = {&wOrN, &fsArg, &opt};
    const auto p = parseFilterArgs(b, aArg, rest, 512u, false, "phasedelay", scratch, mr);
    keel::Array<keel::f64> wRad(scratch.allocator());
    Dims outDims;
    Value W;
    buildRespGrid(p, false, wRad, outDims, W, scratch, mr);
    Value H = evalFreqzH(p, wRad.as_ref(), outDims, mr);
    keel::Array<keel::f64> phi(wRad.size(), 0.0, scratch.allocator());
    stem::signal::phasez_from_h(keel::ArrayRef<keel::c64>(H.data<keel::c64>(), H.numel()), phi.as_mut_ref());
    Value pd = Value::matrix(outDims.rows(), outDims.cols(), ValueType::DOUBLE, mr);
    stem::signal::phasedelay_from_phi(phi.as_ref(), keel::ArrayRef<keel::f64>(W.data<keel::f64>(), W.numel()),
                                      keel::MutArrayRef<keel::f64>(pd.dataMut<keel::f64>(), pd.numel()));
    if (!outs.empty()) outs[0] = keel::move(pd);
    if (outs.size() > 1u) outs[1] = keel::move(W);
}

void zerophase(const Value &b, const Value &aArg, const Value &wOrN, const Value &fsArg,
               const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "zerophase");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value *rest[4] = {&wOrN, &fsArg, &opt1, &opt2};
    const auto p = parseFilterArgs(b, aArg, rest, 512u, false, "zerophase", scratch, mr);
    keel::Array<keel::f64> wRad(scratch.allocator());
    Dims outDims;
    Value W;
    buildRespGrid(p, false, wRad, outDims, W, scratch, mr);
    Value hr = Value::matrix(outDims.rows(), outDims.cols(), ValueType::DOUBLE, mr);
    Value phi = (outs.size() > 2u) ? Value::matrix(outDims.rows(), outDims.cols(), ValueType::DOUBLE, mr) : Value();
    keel::MutArrayRef<keel::f64> phiRef = (outs.size() > 2u)
        ? keel::MutArrayRef<keel::f64>(phi.dataMut<keel::f64>(), phi.numel())
        : keel::MutArrayRef<keel::f64>{};
    keel::discard(stem::signal::zerophase_ctf(
        p.bRows, p.aRows, wRad.as_ref(),
        keel::MutArrayRef<keel::f64>(hr.dataMut<keel::f64>(), hr.numel()), phiRef, scratch.allocator()));
    if (!outs.empty()) outs[0] = keel::move(hr);
    if (outs.size() > 1u) outs[1] = keel::move(W);
    if (outs.size() > 2u) outs[2] = keel::move(phi);
}

} // namespace numkit::signal
