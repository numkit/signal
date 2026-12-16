// src/parametric_ar.cpp — Levinson, AR Yule-Walker/Burg, LPC & autocorrelation/reflection conversions.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>
#include <stem/specfun.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

keel::i32 validateArOrder(const Value &x, const Value &pVal, keel::StringRef fn)
{
    const bool isMat = (x.dims().rows() > 1u && x.dims().cols() > 1u);
    const keel::usize sigLen = isMat ? x.dims().rows() : x.numel();
    const keel::i32 p = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(pVal, 2, "p", fn), 2, "p", fn);
    if (keel::as<keel::usize>(p) >= sigLen)
        throw Error(keel::format("{}: order p must be strictly less than signal length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:orderTooLarge", fn));
    return p;
}

template <typename ResT>
void emitLevinsonOuts(const ResT &res, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    outs[0] = fromRow(res.a.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.e, mr);
    if (outs.size() > 2u) outs[2] = fromCol(res.k.as_ref(), mr);
}

template <typename T, typename ResT>
void emitRlevinsonOuts(const ResT &res, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    outs[0] = fromCol(res.r.as_ref(), mr);
    if (outs.size() > 1u) {
        const keel::usize dim = res.r.size();
        if constexpr (keel::IsSame<T, keel::c64>) {
            Value uMat = createComplexMatrix(dim, dim, mr);
            keel::copy_n(res.u.data(), dim * dim, uMat.dataMut<keel::c64>());
            outs[1] = keel::move(uMat);
        } else {
            Value uMat = Value::matrix(dim, dim, ValueType::DOUBLE, mr);
            keel::copy_n(res.u.data(), dim * dim, uMat.dataMut<keel::f64>());
            outs[1] = keel::move(uMat);
        }
    }
    if (outs.size() > 2u) outs[2] = fromCol(res.k.as_ref(), mr);
    if (outs.size() > 3u) outs[3] = fromRow(res.e.as_ref(), mr);
}

} // namespace

void levinson(const Value &r, const Value &nVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "levinson");
    const keel::i32 n = (!nVal.isUnset() && !nVal.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(nVal, 2, "n", "levinson"), 2, "n", "levinson")
        : -1;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (r.isComplex()) {
        const auto rv = coerce::viewComplex(r, scratch);
        auto resOpt = stem::signal::levinson(rv, n, scratch.allocator());
        const stem::signal::LevinsonComplexResult res =
            resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonComplexResult(scratch.allocator());
        emitLevinsonOuts(res, outs, mr);
        return;
    }
    const auto rv = coerce::viewDouble(r, scratch);
    auto resOpt = stem::signal::levinson(rv, n, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    emitLevinsonOuts(res, outs, mr);
}

void rlevinson(const Value &a, const Value &efinalVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4u, "rlevinson");
    const keel::f64 efinal = argcheck::expectedReal(efinalVal, 2, "efinal", "rlevinson");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) {
        auto resOpt = stem::signal::rlevinson(coerce::viewComplex(a, scratch), efinal, scratch.allocator());
        if (!resOpt.is_ok())
            throw Error("rlevinson: invalid AR polynomial", 0, 0, "rlevinson", "", "numkit:rlevinson:invalidInput");
        emitRlevinsonOuts<keel::c64>(*resOpt, outs, mr);
        return;
    }
    auto resOpt = stem::signal::rlevinson(coerce::viewDouble(a, scratch), efinal, scratch.allocator());
    if (!resOpt.is_ok())
        throw Error("rlevinson: invalid AR polynomial", 0, 0, "rlevinson", "", "numkit:rlevinson:invalidInput");
    emitRlevinsonOuts<keel::f64>(*resOpt, outs, mr);
}

void aryule(const Value &x, const Value &pVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "aryule");
    const keel::i32 p = validateArOrder(x, pVal, "aryule");
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (rows > 1u && cols > 1u) {
        const keel::usize up = keel::as<keel::usize>(p);
        Value aOut = Value::matrix(cols, up + 1u, ValueType::DOUBLE, mr);
        Value eOut = (outs.size() > 1u) ? Value::matrix(1u, cols, ValueType::DOUBLE, mr) : Value();
        Value kOut = (outs.size() > 2u) ? Value::matrix(up, cols, ValueType::DOUBLE, mr) : Value();
        keel::discard(stem::signal::aryule_cols(
            keel::MatRef<keel::f64>(xv, rows, cols), p,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(aOut.dataMut<keel::f64>(), cols * (up + 1u)), cols, up + 1u),
            (outs.size() > 1u) ? keel::MutArrayRef<keel::f64>(eOut.dataMut<keel::f64>(), cols) : keel::MutArrayRef<keel::f64>{},
            (outs.size() > 2u) ? keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(kOut.dataMut<keel::f64>(), up * cols), up, cols)
                               : keel::MutMatRef<keel::f64>{},
            scratch.allocator()));
        outs[0] = keel::move(aOut);
        if (outs.size() > 1u) outs[1] = keel::move(eOut);
        if (outs.size() > 2u) outs[2] = keel::move(kOut);
        return;
    }
    auto resOpt = stem::signal::aryule(xv, p, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    emitLevinsonOuts(res, outs, mr);
}

void arburg(const Value &x, const Value &pVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "arburg");
    const keel::i32 p = validateArOrder(x, pVal, "arburg");
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    const bool isMat = (rows > 1u && cols > 1u);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (isMat) {
        const keel::usize up = keel::as<keel::usize>(p);
        if (x.isComplex()) {
            Value aOut = createComplexMatrix(cols, up + 1u, mr);
            Value eOut = (outs.size() > 1u) ? Value::matrix(1u, cols, ValueType::DOUBLE, mr) : Value();
            Value kOut = (outs.size() > 2u) ? createComplexMatrix(up, cols, mr) : Value();
            keel::discard(stem::signal::arburg_cols(
                keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), rows, cols), p,
                keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(aOut.dataMut<keel::c64>(), cols * (up + 1u)), cols, up + 1u),
                (outs.size() > 1u) ? keel::MutArrayRef<keel::f64>(eOut.dataMut<keel::f64>(), cols) : keel::MutArrayRef<keel::f64>{},
                (outs.size() > 2u) ? keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(kOut.dataMut<keel::c64>(), up * cols), up, cols)
                                   : keel::MutMatRef<keel::c64>{},
                scratch.allocator()));
            outs[0] = keel::move(aOut);
            if (outs.size() > 1u) outs[1] = keel::move(eOut);
            if (outs.size() > 2u) outs[2] = keel::move(kOut);
            return;
        }
        Value aOut = Value::matrix(cols, up + 1u, ValueType::DOUBLE, mr);
        Value eOut = (outs.size() > 1u) ? Value::matrix(1u, cols, ValueType::DOUBLE, mr) : Value();
        Value kOut = (outs.size() > 2u) ? Value::matrix(up, cols, ValueType::DOUBLE, mr) : Value();
        keel::discard(stem::signal::arburg_cols(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), rows, cols), p,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(aOut.dataMut<keel::f64>(), cols * (up + 1u)), cols, up + 1u),
            (outs.size() > 1u) ? keel::MutArrayRef<keel::f64>(eOut.dataMut<keel::f64>(), cols) : keel::MutArrayRef<keel::f64>{},
            (outs.size() > 2u) ? keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(kOut.dataMut<keel::f64>(), up * cols), up, cols)
                               : keel::MutMatRef<keel::f64>{},
            scratch.allocator()));
        outs[0] = keel::move(aOut);
        if (outs.size() > 1u) outs[1] = keel::move(eOut);
        if (outs.size() > 2u) outs[2] = keel::move(kOut);
        return;
    }
    if (x.isComplex()) {
        auto resOpt = stem::signal::arburg(coerce::viewComplex(x, scratch), p, scratch.allocator());
        const stem::signal::LevinsonComplexResult res =
            resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonComplexResult(scratch.allocator());
        emitLevinsonOuts(res, outs, mr);
        return;
    }
    auto resOpt = stem::signal::arburg(coerce::viewDouble(x, scratch), p, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    emitLevinsonOuts(res, outs, mr);
}

void lpc(const Value &x, const Value &pVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "lpc");
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    const bool isMat = (rows > 1u && cols > 1u);
    const keel::usize sigLen = isMat ? rows : x.numel();
    const keel::i32 p = (!pVal.isUnset() && !pVal.isEmpty())
        ? keel::as<keel::i32>(argcheck::roundLength(pVal, 2, "p", "lpc"))
        : keel::as<keel::i32>(sigLen > 0u ? (sigLen - 1u) : 0u);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (isMat) {
        const keel::usize up = keel::as<keel::usize>(p);
        Value aOut = Value::matrix(cols, up + 1u, ValueType::DOUBLE, mr);
        Value gOut = (outs.size() > 1u) ? Value::matrix(cols, 1u, ValueType::DOUBLE, mr) : Value();
        keel::discard(stem::signal::aryule_cols(
            keel::MatRef<keel::f64>(xv, rows, cols), p,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(aOut.dataMut<keel::f64>(), cols * (up + 1u)), cols, up + 1u),
            (outs.size() > 1u) ? keel::MutArrayRef<keel::f64>(gOut.dataMut<keel::f64>(), cols) : keel::MutArrayRef<keel::f64>{},
            {}, scratch.allocator()));
        outs[0] = keel::move(aOut);
        if (outs.size() > 1u) outs[1] = keel::move(gOut);
        return;
    }
    auto resOpt = stem::signal::aryule(xv, p, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    outs[0] = fromRow(res.a.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.e, mr);
}

void ac2poly(const Value &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "ac2poly");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = coerce::viewDouble(r, scratch);
    const keel::i32 p = keel::max(keel::as<keel::i32>(rv.size()) - 1, keel::i32{0});
    auto resOpt = stem::signal::levinson(rv, p, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    outs[0] = fromRow(res.a.as_ref(), mr);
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
    const keel::usize rows = r.dims().rows();
    const keel::usize cols = r.dims().cols();
    const keel::i32 p = keel::max(keel::as<keel::i32>(r.numel()) - 1, keel::i32{0});
    if (r.isComplex()) {
        const auto rv = coerce::viewComplex(r, scratch);
        auto resOpt = stem::signal::levinson(rv, p, scratch.allocator());
        const stem::signal::LevinsonComplexResult res =
            resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonComplexResult(scratch.allocator());
        outs[0] = fromCol(res.k.as_ref(), mr);
        if (outs.size() > 1u) {
            Value r0 = createComplexMatrix(cols, 1u, mr);
            stem::signal::copy_row0(keel::MatRef<keel::c64>(rv, rows, cols),
                                    keel::MutArrayRef<keel::c64>(r0.dataMut<keel::c64>(), cols));
            outs[1] = keel::move(r0);
        }
        return;
    }
    const auto rv = coerce::viewDouble(r, scratch);
    auto resOpt = stem::signal::levinson(rv, p, scratch.allocator());
    const stem::signal::LevinsonResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::LevinsonResult(scratch.allocator());
    outs[0] = fromCol(res.k.as_ref(), mr);
    if (outs.size() > 1u) {
        Value r0 = Value::matrix(cols, 1u, ValueType::DOUBLE, mr);
        stem::signal::copy_row0(keel::MatRef<keel::f64>(rv, rows, cols),
                                keel::MutArrayRef<keel::f64>(r0.dataMut<keel::f64>(), cols));
        outs[1] = keel::move(r0);
    }
}

void schurrc(const Value &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "schurrc");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = coerce::viewDouble(r, scratch);
    const keel::usize rows = r.dims().rows();
    const keel::usize cols = r.dims().cols();
    if (rows > 1u && cols > 1u) {
        const keel::usize kLen = (rows > 1u) ? (rows - 1u) : 0u;
        Value kOut = Value::matrix(kLen, cols, ValueType::DOUBLE, mr);
        Value eOut = (outs.size() > 1u) ? Value::matrix(cols, 1u, ValueType::DOUBLE, mr) : Value();
        keel::discard(stem::signal::schurrc_cols(
            keel::MatRef<keel::f64>(rv, rows, cols),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(kOut.dataMut<keel::f64>(), kLen * cols), kLen, cols),
            (outs.size() > 1u) ? keel::MutArrayRef<keel::f64>(eOut.dataMut<keel::f64>(), cols)
                               : keel::MutArrayRef<keel::f64>{},
            scratch.allocator()));
        outs[0] = keel::move(kOut);
        if (outs.size() > 1u) outs[1] = keel::move(eOut);
        return;
    }
    const keel::usize kLen = (rv.size() > 1u) ? (rv.size() - 1u) : 0u;
    Value kOut = Value::matrix(kLen, 1u, ValueType::DOUBLE, mr);
    keel::f64 eVal = rv.empty() ? 0.0 : rv[0];
    if (kLen > 0u) {
        keel::discard(stem::signal::schurrc(
            rv, keel::MutArrayRef<keel::f64>(kOut.dataMut<keel::f64>(), kLen), &eVal, scratch.allocator()));
    }
    outs[0] = keel::move(kOut);
    if (outs.size() > 1u) outs[1] = Value::scalar(eVal, mr);
}

Value rc2ac(const Value &k, const Value &r0Val, keel::Allocator *mr)
{
    if (r0Val.isUnset() || r0Val.isEmpty())
        throw Error("rc2ac: zero-lag autocorrelation r0 is required",
                    0, 0, "rc2ac", "", "numkit:rc2ac:notEnoughInputs");
    const keel::f64 r0 = argcheck::expectedReal(r0Val, 2, "r0", "rc2ac");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto kv = coerce::viewDouble(k, scratch);
    const keel::usize rLen = kv.size() + 1u;
    Value out = Value::matrix(rLen, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::rc2ac(
        kv, r0, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), rLen), scratch.allocator()));
    return out;
}

void poly2rc(const Value &a, const Value &efinalVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "poly2rc");
    const keel::f64 efinal = (!efinalVal.isUnset() && !efinalVal.isEmpty())
        ? argcheck::expectedReal(efinalVal, 2, "efinal", "poly2rc") : 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) {
        const auto av = coerce::viewComplex(a, scratch);
        const keel::usize kLen = (av.size() > 1u) ? (av.size() - 1u) : 0u;
        Value kOut = createComplexMatrix(kLen, 1u, mr);
        const auto r0Res = stem::signal::poly2rc(
            av, efinal, keel::MutArrayRef<keel::c64>(kOut.dataMut<keel::c64>(), kLen), scratch.allocator());
        if (!r0Res.is_ok())
            throw Error("poly2rc: leading polynomial coefficient must be nonzero and finite",
                        0, 0, "poly2rc", "", "numkit:poly2rc:zeroLeading");
        outs[0] = keel::move(kOut);
        if (outs.size() > 1u) outs[1] = Value::scalar(*r0Res, mr);
        return;
    }
    const auto av = coerce::viewDouble(a, scratch);
    const keel::usize kLen = (av.size() > 1u) ? (av.size() - 1u) : 0u;
    Value kOut = Value::matrix(kLen, 1u, ValueType::DOUBLE, mr);
    const auto r0Res = stem::signal::poly2rc(
        av, efinal, keel::MutArrayRef<keel::f64>(kOut.dataMut<keel::f64>(), kLen), scratch.allocator());
    if (!r0Res.is_ok())
        throw Error("poly2rc: leading polynomial coefficient must be nonzero and finite",
                    0, 0, "poly2rc", "", "numkit:poly2rc:zeroLeading");
    outs[0] = keel::move(kOut);
    if (outs.size() > 1u) outs[1] = Value::scalar(*r0Res, mr);
}

void rc2poly(const Value &k, const Value &r0Val, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "rc2poly");
    const keel::f64 r0 = (!r0Val.isUnset() && !r0Val.isEmpty())
        ? argcheck::expectedReal(r0Val, 2, "r0", "rc2poly") : 1.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto kv = coerce::viewDouble(k, scratch);
    const keel::usize aLen = kv.size() + 1u;
    Value aOut = Value::matrix(1u, aLen, ValueType::DOUBLE, mr);
    const auto efRes = stem::signal::rc2poly(
        kv, r0, keel::MutArrayRef<keel::f64>(aOut.dataMut<keel::f64>(), aLen), scratch.allocator());
    outs[0] = keel::move(aOut);
    if (outs.size() > 1u) outs[1] = Value::scalar(efRes.value_or(0.0), mr);
}

namespace {

template <typename FnReal, typename FnCplx>
void runArPsdImpl(const Value &x, const Value &orderVal, keel::ArrayRef<Value> opts,
                  keel::MutArrayRef<Value> outs, keel::StringRef fn, FnReal &&fnReal,
                  FnCplx &&fnCplx, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 8u, fn);
    argcheck::checkNargout(outs.size(), 3u, fn);
    argcheck::requireFloat(x, fn, "x", 1);
    const keel::i32 p = argcheck::expectedPositiveInteger(argcheck::expectedReal(orderVal, 2, "p", fn), 2, "p", fn);
    if (keel::as<keel::usize>(p) >= x.numel())
        throw Error(keel::format("{}: order p must be < length(x)", fn), 0, 0, fn, "", "numkit:ar:order");

    argcheck::ArgParser ap(opts, fn, 3u);
    const Value *nfftArg = ap.consumePositionalNonText();
    const Value *fsArg = ap.consumePositionalNonText();
    const keel::usize nfft = (nfftArg && !nfftArg->isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(*nfftArg, 3, "nfft", fn), 3, "nfft", fn))
        : 256u;
    const keel::f64 fs = (fsArg && !fsArg->isEmpty()) ? argcheck::expectedReal(*fsArg, 4, "fs", fn) : keel::kTau;
    argcheck::expectedPositive(fs, 4, "fs", fn);

    keel::f64 conf = 0.95;
    bool fOne = false, fTwo = false, fCen = false;
    ap.parse(
        argcheck::optReal(conf, "ConfidenceLevel", 0.0, 1.0, false, false),
        argcheck::optFlag(fOne, "onesided"),
        argcheck::optFlag(fTwo, "twosided"),
        argcheck::optFlag(fCen, "centered"));
    if (x.isComplex() && fOne)
        throw Error(keel::format("{}: 'onesided' is invalid for complex inputs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:complexOneSided", fn));
    const stem::signal::StftRange rng = fCen
        ? stem::signal::StftRange::Centered
        : ((fTwo || x.isComplex()) ? stem::signal::StftRange::TwoSided : stem::signal::StftRange::OneSided);
    const keel::usize nOut = (rng == stem::signal::StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value Pxx = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    Value F = Value::matrix(nOut, 1u, ValueType::DOUBLE, mr);
    const keel::MutArrayRef<keel::f64> po(Pxx.dataMut<keel::f64>(), nOut);
    const keel::MutArrayRef<keel::f64> fo(F.dataMut<keel::f64>(), nOut);
    const keel::Error err = x.isComplex()
        ? fnCplx(coerce::viewComplex(x, scratch), keel::as<keel::usize>(p), nfft, fs, rng, po, fo, scratch.allocator())
        : fnReal(coerce::viewDouble(x, scratch), keel::as<keel::usize>(p), nfft, fs, rng, po, fo, scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("{}: AR spectrum computation failed", fn), 0, 0, fn, "", keel::format("numkit:{}:failed", fn));

    if (outs.size() > 2u) {
        const keel::f64 halfW = 2.0 * stem::specfun::erfinv(conf)
            * keel::sqrt(keel::as<keel::f64>(p) / keel::as<keel::f64>(x.numel()));
        Value pxxc = Value::matrix(nOut, 2u, ValueType::DOUBLE, mr);
        stem::signal::psd_conf_interval_uniform(
            keel::ArrayRef<keel::f64>(Pxx.data<keel::f64>(), nOut), 1.0 - halfW, 1.0 + halfW,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(pxxc.dataMut<keel::f64>(), nOut * 2u), nOut, 2u));
        outs[2] = keel::move(pxxc);
    }
    outs[0] = keel::move(Pxx);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

} // namespace

void pyulear(const Value &x, const Value &order, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runArPsdImpl(x, order, opts, outs, "pyulear",
                 [](auto xv, keel::usize p, keel::usize nf, keel::f64 fs, stem::signal::StftRange r,
                    keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                     return stem::signal::pyulear_ext(xv, p, nf, fs, r, po, fo, a);
                 },
                 [](auto xv, keel::usize p, keel::usize nf, keel::f64 fs, stem::signal::StftRange r,
                    keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                     return stem::signal::pyulear_ext(xv, p, nf, fs, r, po, fo, a);
                 }, mr);
}

void pburg(const Value &x, const Value &order, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runArPsdImpl(x, order, opts, outs, "pburg",
                 [](auto xv, keel::usize p, keel::usize nf, keel::f64 fs, stem::signal::StftRange r,
                    keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                     return stem::signal::pburg_ext(xv, p, nf, fs, r, po, fo, a);
                 },
                 [](auto xv, keel::usize p, keel::usize nf, keel::f64 fs, stem::signal::StftRange r,
                    keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                     return stem::signal::pburg_ext(xv, p, nf, fs, r, po, fo, a);
                 }, mr);
}

} // namespace numkit::signal
