// src/parametric_modeling.cpp — Parameter conversions, covariance AR, Prony, stmcb, corrmtx, LSF, invfreq*.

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
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

template <typename Fn>
Value mapParamVector(const Value &in, keel::StringRef fn, Fn &&kernel, keel::Allocator *mr)
{
    if (in.isComplex())
        throw Error(keel::format("{}: input must be real", fn),
                    0, 0, fn, "", keel::format("numkit:{}:complexUnsupported", fn));
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto v = coerce::viewDouble(in, scratch);
    Value out = Value::forDims(in.dims(), ValueType::DOUBLE, mr);
    if (!v.empty()) {
        const keel::Error err = kernel(v, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), v.size()));
        if (!err.is_ok())
            throw Error(keel::format("{}: reflection coefficients must satisfy |k| < 1", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidRange", fn));
    }
    return out;
}

template <typename RealFn, typename CplxFn>
void runArCovMethod(const Value &x, const Value &pVal, keel::MutArrayRef<Value> outs,
                    keel::StringRef fn, RealFn &&realKernel, CplxFn &&cplxKernel, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, fn);
    const keel::i32 p = argcheck::expectedPositiveInteger(argcheck::expectedReal(pVal, 2, "p", fn), 2, "p", fn);
    if (keel::as<keel::usize>(p) >= x.numel())
        throw Error(keel::format("{}: order p must be strictly less than signal length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:orderTooLarge", fn));
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        auto resOpt = cplxKernel(coerce::viewComplex(x, scratch), p, scratch.allocator());
        const stem::signal::ArComplexResult res =
            resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::ArComplexResult(scratch.allocator());
        outs[0] = fromRow(res.a.as_ref(), mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(res.e, mr);
        return;
    }
    const auto xv = coerce::viewDouble(x, scratch);
    auto resOpt = realKernel(xv, p, scratch.allocator());
    const stem::signal::ArResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::ArResult(scratch.allocator());
    outs[0] = fromRow(res.a.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.e, mr);
}

template <typename RealFn, typename ComplexFn>
void runInvFreq(const Value &H, const Value &w, const Value &nbVal, const Value &naVal,
                keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::StringRef fn,
                RealFn &&realKernel, ComplexFn &&cplxKernel, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, fn);

    bool complexMode = false;
    const Value *effNbVal = &nbVal;
    const Value *effNaVal = &naVal;
    keel::ArrayRef<Value> rest = opts;
    keel::i32 nbArgIdx = 3, naArgIdx = 4;

    if (nbVal.isText()) {
        keel::String s = nbVal.toString();
        s.to_ascii_lower_in_place();
        if (s != "complex")
            throw Error(keel::format("{}: unrecognized option '{}'", fn, s),
                        0, 0, fn, "", keel::format("numkit:{}:invalidOption", fn));
        complexMode = true;
        effNbVal = &naVal;
        if (opts.empty())
            throw Error(keel::format("{}: not enough input arguments", fn),
                        0, 0, fn, "", keel::format("numkit:{}:notEnoughInputs", fn));
        effNaVal = &opts[0];
        rest = opts.slice(1u);
        nbArgIdx = 4;
        naArgIdx = 5;
    }

    const keel::i32 nb = argcheck::expectedInteger(argcheck::expectedReal(*effNbVal, nbArgIdx, "nb", fn), nbArgIdx, "nb", fn);
    const keel::i32 na = argcheck::expectedInteger(argcheck::expectedReal(*effNaVal, naArgIdx, "na", fn), naArgIdx, "na", fn);
    if (H.numel() != w.numel())
        throw Error(keel::format("{}: H and w must be the same length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:lengthMismatch", fn));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> wtRef{};
    keel::i32 iter = 0;
    keel::f64 tol = 0.01;
    keel::i32 numSlot = 0;
    keel::for_each(rest, [&](const Value &v) {
        if (v.isUnset()) return;
        if (v.isText()) {
            keel::String s = v.toString();
            s.to_ascii_lower_in_place();
            if (s != "complex")
                throw Error(keel::format("{}: unrecognized option '{}'", fn, s),
                            0, 0, fn, "", keel::format("numkit:{}:invalidOption", fn));
            complexMode = true;
            return;
        }
        const keel::i32 slot = numSlot++;
        if (v.isEmpty()) return;
        if (slot == 0) {
            wtRef = coerce::viewDouble(v, scratch);
        } else if (slot == 1) {
            iter = argcheck::expectedPositiveInteger(argcheck::expectedReal(v, 6, "iter", fn), 6, "iter", fn);
        } else if (slot == 2) {
            tol = argcheck::expectedReal(v, 7, "tol", fn);
        }
    });

    const keel::i32 K = keel::as<keel::i32>(H.numel());
    const keel::i32 minPts = complexMode ? (nb + 1 + na) : ((nb + 1 + na + 1) / 2);
    if (K < minPts)
        throw Error(keel::format("{}: not enough frequency points to fit (nb, na)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:underdetermined", fn));

    const auto Hv = coerce::toComplexArray(H, scratch.allocator());
    const auto wv = coerce::viewDouble(w, scratch);
    if (complexMode) {
        auto tfOpt = cplxKernel(Hv.as_ref(), wv, nb, na, wtRef, iter, tol, scratch.allocator());
        if (!tfOpt.is_ok())
            throw Error(keel::format("{}: invalid fit arguments", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidArgs", fn));
        outs[0] = fromRow(tfOpt->b.as_ref(), mr);
        if (outs.size() > 1u) outs[1] = fromRow(tfOpt->a.as_ref(), mr);
        return;
    }

    auto tfOpt = realKernel(Hv.as_ref(), wv, nb, na, wtRef, iter, tol, scratch.allocator());
    const stem::signal::TfResult tf =
        tfOpt.is_ok() ? keel::move(*tfOpt) : stem::signal::TfResult(scratch.allocator());
    outs[0] = fromRow(tf.b.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromRow(tf.a.as_ref(), mr);
}

void runStmcbCore(const Value &y, const Value &x, keel::i32 nb, keel::i32 na,
                  keel::i32 niter, const Value &ai, keel::MutArrayRef<Value> outs,
                  keel::Allocator *mr)
{
    if (nb < 0)
        throw Error("stmcb: numerator order nb must be non-negative", 0, 0, "stmcb", "", "numkit:stmcb:InvalidNb");
    if (na < 0)
        throw Error("stmcb: denominator order na must be non-negative", 0, 0, "stmcb", "", "numkit:stmcb:InvalidNa");
    const bool hasX = !x.isUnset() && !x.isEmpty();
    if (hasX && x.numel() != y.numel())
        throw Error("stmcb: input and output signal vectors must have the same length",
                    0, 0, "stmcb", "", "numkit:stmcb:InvalidDimensions");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool hasAi = !ai.isUnset() && !ai.isEmpty();
    keel::Array<keel::f64> aiv(scratch.allocator());
    if (hasAi) {
        aiv = coerce::toDoubleArray(ai, scratch.allocator());
        const keel::usize nAi = aiv.size();
        if (nAi != keel::as<keel::usize>(na + 1) && nAi != keel::as<keel::usize>(na))
            throw Error("stmcb: initial denominator estimate ai must have length na+1 (or na)",
                        0, 0, "stmcb", "", "numkit:stmcb:InvalidAiLength");
        if (nAi == keel::as<keel::usize>(na + 1) && aiv[0] == 0.0)
            throw Error("stmcb: leading coefficient of ai must be nonzero",
                        0, 0, "stmcb", "", "numkit:stmcb:ZeroLeadingCoefficient");
    }

    const auto yv = coerce::viewDouble(y, scratch);
    keel::Array<keel::f64> xReal(scratch.allocator());
    if (hasX) xReal = coerce::toDoubleArray(x, scratch.allocator());
    auto tfOpt = stem::signal::stmcb(
        yv, hasX ? xReal.as_ref() : keel::ArrayRef<keel::f64>{}, nb, na, niter, aiv.as_ref(),
        scratch.allocator());
    const stem::signal::TfResult tf =
        tfOpt.is_ok() ? keel::move(*tfOpt) : stem::signal::TfResult(scratch.allocator());
    outs[0] = fromRow(tf.b.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromRow(tf.a.as_ref(), mr);
}

} // namespace

Value is2rc(const Value &invSin, keel::Allocator *mr)
{
    return mapParamVector(invSin, "is2rc", stem::signal::is2rc, mr);
}

Value rc2is(const Value &k, keel::Allocator *mr)
{
    return mapParamVector(k, "rc2is", stem::signal::rc2is, mr);
}

Value lar2rc(const Value &g, keel::Allocator *mr)
{
    return mapParamVector(g, "lar2rc", stem::signal::lar2rc, mr);
}

Value rc2lar(const Value &k, keel::Allocator *mr)
{
    return mapParamVector(k, "rc2lar", stem::signal::rc2lar, mr);
}

void arcov(const Value &x, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runArCovMethod(x, p, outs, "arcov",
                   [](keel::ArrayRef<keel::f64> xv, keel::i32 ord, keel::Allocator *a) {
                       return stem::signal::arcov(xv, ord, a);
                   },
                   [](keel::ArrayRef<keel::c64> xv, keel::i32 ord, keel::Allocator *a) {
                       return stem::signal::arcov(xv, ord, a);
                   }, mr);
}

void armcov(const Value &x, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runArCovMethod(x, p, outs, "armcov",
                   [](keel::ArrayRef<keel::f64> xv, keel::i32 ord, keel::Allocator *a) {
                       return stem::signal::armcov(xv, ord, a);
                   },
                   [](keel::ArrayRef<keel::c64> xv, keel::i32 ord, keel::Allocator *a) {
                       return stem::signal::armcov(xv, ord, a);
                   }, mr);
}

void prony(const Value &h, const Value &nbVal, const Value &naVal,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "prony");
    if (naVal.isUnset())
        throw Error("prony: not enough input arguments", 0, 0, "prony", "", "numkit:prony:notEnoughInputs");
    const keel::i32 nb = argcheck::expectedInteger(argcheck::expectedReal(nbVal, 2, "nb", "prony"), 2, "nb", "prony");
    const keel::i32 na = naVal.isEmpty()
        ? 0
        : argcheck::expectedInteger(argcheck::expectedReal(naVal, 3, "na", "prony"), 3, "na", "prony");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto hv = coerce::viewDouble(h, scratch);
    auto tfOpt = stem::signal::prony(hv, nb, na, scratch.allocator());
    const stem::signal::TfResult tf =
        tfOpt.is_ok() ? keel::move(*tfOpt) : stem::signal::TfResult(scratch.allocator());
    outs[0] = fromRow(tf.b.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromRow(tf.a.as_ref(), mr);
}

void stmcb(const Value &x, const Value &qOrU, const Value &p, const Value &arg4,
           const Value &arg5, const Value &arg6, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "stmcb");
    const bool twoSignal = !arg4.isUnset() && ((!qOrU.isScalar() && !qOrU.isEmpty()) || !arg6.isUnset());
    if (twoSignal) {
        const keel::i32 nb = argcheck::expectedInteger(argcheck::expectedReal(p, 3, "nb", "stmcb"), 3, "nb", "stmcb");
        const keel::i32 na = argcheck::expectedInteger(argcheck::expectedReal(arg4, 4, "na", "stmcb"), 4, "na", "stmcb");
        const keel::i32 niter = (!arg5.isUnset() && !arg5.isEmpty())
            ? argcheck::expectedPositiveInteger(argcheck::expectedReal(arg5, 5, "niter", "stmcb"), 5, "niter", "stmcb")
            : 5;
        runStmcbCore(x, qOrU, nb, na, niter, arg6, outs, mr);
        return;
    }
    const keel::i32 nb = argcheck::expectedInteger(argcheck::expectedReal(qOrU, 2, "nb", "stmcb"), 2, "nb", "stmcb");
    const keel::i32 na = argcheck::expectedInteger(argcheck::expectedReal(p, 3, "na", "stmcb"), 3, "na", "stmcb");
    const keel::i32 niter = (!arg4.isUnset() && !arg4.isEmpty())
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(arg4, 4, "niter", "stmcb"), 4, "niter", "stmcb")
        : 5;
    runStmcbCore(x, Value(), nb, na, niter, arg5, outs, mr);
}

void corrmtx(const Value &x, const Value &mVal, const Value &method,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "corrmtx");
    const keel::f64 mReal = argcheck::expectedReal(mVal, 2, "m", "corrmtx");
    argcheck::expectedNonNegative(mReal, 2, "m", "corrmtx");
    const keel::i32 m = argcheck::expectedInteger(mReal, 2, "m", "corrmtx");

    stem::signal::CorrmtxMethod meth = stem::signal::CorrmtxMethod::Autocorrelation;
    if (!method.isUnset() && !method.isEmpty()) {
        if (!method.isText() || method.asStringRef().empty())
            throw Error("corrmtx: method must be a valid option string",
                        0, 0, "corrmtx", "", "numkit:corrmtx:invalidMethod");
        static const keel::StringRef kMethods[5] = {
            "autocorrelation", "prewindowed", "postwindowed", "covariance", "modified"
        };
        const keel::i32 idx = argcheck::matchStringChoice(method, keel::ArrayRef<keel::StringRef>(kMethods, 5u));
        if (idx < 0)
            throw Error(keel::format("corrmtx: unknown method '{}'", method.asStringRef()),
                        0, 0, "corrmtx", "", "numkit:corrmtx:invalidMethod");
        meth = static_cast<stem::signal::CorrmtxMethod>(idx);
    }

    const keel::usize rows = stem::signal::corrmtx_rows(x.numel(), m, meth);
    const keel::usize cols = keel::as<keel::usize>(m + 1);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        Value X = createComplexMatrix(rows, cols, mr);
        Value R = (outs.size() > 1u) ? createComplexMatrix(cols, cols, mr) : Value();
        const keel::Error err = stem::signal::corrmtx(
            coerce::viewComplex(x, scratch), m, meth,
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(X.dataMut<keel::c64>(), rows * cols), rows, cols),
            (outs.size() > 1u)
                ? keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(R.dataMut<keel::c64>(), cols * cols), cols, cols)
                : keel::MutMatRef<keel::c64>{});
        if (!err.is_ok())
            throw Error("corrmtx: model order m must be less than signal length",
                        0, 0, "corrmtx", "", "numkit:corrmtx:badOrder");
        outs[0] = keel::move(X);
        if (outs.size() > 1u) outs[1] = keel::move(R);
        return;
    }

    Value X = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    Value R = (outs.size() > 1u) ? Value::matrix(cols, cols, ValueType::DOUBLE, mr) : Value();
    const keel::Error err = stem::signal::corrmtx(
        coerce::viewDouble(x, scratch), m, meth,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(X.dataMut<keel::f64>(), rows * cols), rows, cols),
        (outs.size() > 1u)
            ? keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(R.dataMut<keel::f64>(), cols * cols), cols, cols)
            : keel::MutMatRef<keel::f64>{});
    if (!err.is_ok())
        throw Error("corrmtx: model order m must be less than signal length",
                    0, 0, "corrmtx", "", "numkit:corrmtx:badOrder");
    outs[0] = keel::move(X);
    if (outs.size() > 1u) outs[1] = keel::move(R);
}

Value poly2lsf(const Value &a, keel::Allocator *mr)
{
    if (a.isComplex())
        throw Error("poly2lsf: input polynomial must be real",
                    0, 0, "poly2lsf", "", "numkit:poly2lsf:complexUnsupported");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = coerce::viewDouble(a, scratch);
    const keel::usize lsfLen = (av.size() > 1u) ? (av.size() - 1u) : 0u;
    Value out = Value::matrix(lsfLen, 1u, ValueType::DOUBLE, mr);
    const keel::Error err = stem::signal::poly2lsf(
        av, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), lsfLen), scratch.allocator());
    if (!err.is_ok())
        throw Error("poly2lsf: input polynomial must be minimum-phase with roots inside unit circle",
                    0, 0, "poly2lsf", "", "numkit:poly2lsf:unstablePoly");
    return out;
}

Value lsf2poly(const Value &lsf, keel::Allocator *mr)
{
    if (lsf.isComplex())
        throw Error("lsf2poly: input line spectral frequencies must be real",
                    0, 0, "lsf2poly", "", "numkit:lsf2poly:complexUnsupported");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto lv = coerce::viewDouble(lsf, scratch);
    const keel::usize aLen = lv.size() + 1u;
    Value out = Value::matrix(1u, aLen, ValueType::DOUBLE, mr);
    const keel::Error err = stem::signal::lsf2poly(
        lv, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), aLen), scratch.allocator());
    if (!err.is_ok())
        throw Error("lsf2poly: line spectral frequencies must be finite and within [0, pi]",
                    0, 0, "lsf2poly", "", "numkit:lsf2poly:outOfRange");
    return out;
}

void invfreqs(const Value &h, const Value &w, const Value &nb, const Value &na,
              keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    using RealFn = keel::Result<stem::signal::TfResult>(*)(keel::ArrayRef<keel::c64>, keel::ArrayRef<keel::f64>, keel::i32, keel::i32, keel::ArrayRef<keel::f64>, keel::i32, keel::f64, keel::Allocator *);
    runInvFreq(h, w, nb, na, opts, outs, "invfreqs",
               static_cast<RealFn>(stem::signal::invfreqs), stem::signal::invfreqs_complex, mr);
}

void invfreqz(const Value &h, const Value &w, const Value &nb, const Value &na,
              keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    using RealFn = keel::Result<stem::signal::TfResult>(*)(keel::ArrayRef<keel::c64>, keel::ArrayRef<keel::f64>, keel::i32, keel::i32, keel::ArrayRef<keel::f64>, keel::i32, keel::f64, keel::Allocator *);
    runInvFreq(h, w, nb, na, opts, outs, "invfreqz",
               static_cast<RealFn>(stem::signal::invfreqz), stem::signal::invfreqz_complex, mr);
}

namespace {

template <typename FnVec, typename FnCorrReal, typename FnCorrCplx>
void runSubspaceImpl(const Value &x, const Value &pVal, keel::ArrayRef<Value> opts,
                     keel::MutArrayRef<Value> outs, keel::StringRef fn, FnVec &&fnVec,
                     FnCorrReal &&fnCorrR, FnCorrCplx &&fnCorrC, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, fn);
    argcheck::requireFloat(x, fn, "x", 1);
    const keel::i32 p = argcheck::expectedPositiveInteger(argcheck::expectedReal(pVal, 2, "p", fn), 2, "p", fn);

    argcheck::ArgParser ap(opts, fn, 3u);
    const Value *nfftArg = ap.consumePositionalNonText();
    const Value *fsArg = ap.consumePositionalNonText();
    const keel::i32 nfft = (nfftArg && !nfftArg->isEmpty())
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(*nfftArg, 3, "nfft", fn), 3, "nfft", fn)
        : 256;
    const keel::f64 fs = (fsArg && !fsArg->isEmpty()) ? argcheck::expectedReal(*fsArg, 4, "fs", fn) : keel::kTau;
    argcheck::expectedPositive(fs, 4, "fs", fn);

    bool fCorr = false, fWhole = false, fTwo = false, fHalf = false, fOne = false, fCen = false;
    ap.parse(
        argcheck::optFlag(fCorr, "corr"), argcheck::optFlag(fWhole, "whole"),
        argcheck::optFlag(fTwo, "twosided"), argcheck::optFlag(fHalf, "half"),
        argcheck::optFlag(fOne, "onesided"), argcheck::optFlag(fCen, "centered"));
    if (x.isComplex() && (fOne || fHalf))
        throw Error(keel::format("{}: one-sided range is invalid for complex inputs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:complexOneSided", fn));
    const stem::signal::StftRange rng = fCen
        ? stem::signal::StftRange::Centered
        : ((fWhole || fTwo || x.isComplex()) && !(fHalf || fOne)
               ? stem::signal::StftRange::TwoSided
               : stem::signal::StftRange::OneSided);
    const keel::usize nf = (rng == stem::signal::StftRange::OneSided)
        ? keel::as<keel::usize>(nfft / 2 + 1) : keel::as<keel::usize>(nfft);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value P = Value::matrix(nf, 1u, ValueType::DOUBLE, mr);
    Value F = Value::matrix(nf, 1u, ValueType::DOUBLE, mr);
    const keel::MutArrayRef<keel::f64> po(P.dataMut<keel::f64>(), nf);
    const keel::MutArrayRef<keel::f64> fo(F.dataMut<keel::f64>(), nf);

    keel::Error err = keel::Error::ok();
    if (fCorr) {
        const keel::usize r = x.dims().rows(), c = x.dims().cols();
        if (r == 0u || r != c || r <= keel::as<keel::usize>(p))
            throw Error(keel::format("{}: correlation matrix must be square with size > p", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badCorr", fn));
        err = x.isComplex()
            ? fnCorrC(keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), r, c), p, nfft, fs, rng, po, fo, scratch.allocator())
            : fnCorrR(keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), r, c), p, nfft, fs, rng, po, fo, scratch.allocator());
    } else {
        err = fnVec(coerce::viewDouble(x, scratch), p, nfft, fs, rng, po, fo, scratch.allocator());
    }
    if (!err.is_ok())
        throw Error(keel::format("{}: pseudospectrum failed", fn), 0, 0, fn, "", keel::format("numkit:{}:failed", fn));

    outs[0] = keel::move(P);
    if (outs.size() > 1u) outs[1] = keel::move(F);
}

} // namespace

void pmusic(const Value &x, const Value &p, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runSubspaceImpl(x, p, opts, outs, "pmusic",
                    [](auto xv, keel::i32 ord, keel::i32 nf, keel::f64 fs, stem::signal::StftRange r,
                       keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                        return stem::signal::pmusic_ext(xv, ord, nf, fs, r, po, fo, a);
                    },
                    [](auto rm, keel::i32 ord, keel::i32 nf, keel::f64 fs, stem::signal::StftRange r,
                       keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                        return stem::signal::pmusic_corr(rm, ord, nf, fs, r, po, fo, a);
                    },
                    [](auto rm, keel::i32 ord, keel::i32 nf, keel::f64 fs, stem::signal::StftRange r,
                       keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                        return stem::signal::pmusic_corr(rm, ord, nf, fs, r, po, fo, a);
                    }, mr);
}

void peig(const Value &x, const Value &p, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 9u, "peig");
    runSubspaceImpl(x, p, opts, outs, "peig",
                    [](auto xv, keel::i32 ord, keel::i32 nf, keel::f64 fs, stem::signal::StftRange r,
                       keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                        return stem::signal::peig_ext(xv, ord, nf, fs, r, po, fo, a);
                    },
                    [](auto rm, keel::i32 ord, keel::i32 nf, keel::f64 fs, stem::signal::StftRange r,
                       keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                        return stem::signal::peig_corr(rm, ord, nf, fs, r, po, fo, a);
                    },
                    [](auto rm, keel::i32 ord, keel::i32 nf, keel::f64 fs, stem::signal::StftRange r,
                       keel::MutArrayRef<keel::f64> po, keel::MutArrayRef<keel::f64> fo, keel::Allocator *a) {
                        return stem::signal::peig_corr(rm, ord, nf, fs, r, po, fo, a);
                    }, mr);
}

} // namespace numkit::signal
