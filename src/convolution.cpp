// src/convolution.cpp — Circular convolution, convmtx, 2-D correlation, delay & alignment.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>
#include <numkit/value/transform.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

Value alignPadSignal(const Value &src, keel::usize leadPad, keel::usize finalLen,
                     keel::Allocator *mr)
{
    const bool isRow = (src.dims().rows() == 1u);
    Value out = isRow ? Value::matrix(1u, finalLen, ValueType::DOUBLE, mr)
                      : Value::matrix(finalLen, 1u, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    keel::fill(dst, dst + finalLen, 0.0);
    if (leadPad < finalLen && !src.isEmpty()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto sv = coerce::viewDouble(src, scratch);
        const keel::usize copyN = keel::min(sv.size(), finalLen - leadPad);
        keel::copy_n(sv.data(), copyN, dst + leadPad);
    }
    return out;
}

} // namespace

Value cconv(const Value &a, const Value &b, const Value &n, keel::Allocator *mr)
{
    const keel::usize nx = a.numel();
    const keel::usize ny = b.numel();
    keel::usize nEff = (!n.isUnset() && !n.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
              argcheck::expectedReal(n, 3, "n", "cconv"), 3, "n", "cconv"))
        : ((nx == 0u || ny == 0u) ? 0u : (nx + ny - 1u));

    const bool aCol = (a.dims().rows() > 1u && a.dims().cols() == 1u);
    const bool bCol = (b.dims().rows() > 1u && b.dims().cols() == 1u);
    const bool outCol = (nx > ny) ? aCol : ((ny > nx) ? bCol : (aCol || bCol));
    const Dims outDims = outCol ? Dims{nEff, 1u} : Dims{1u, nEff};
    const bool wantSingle = (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE
                             || a.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::COMPLEX_SINGLE);
    const bool isCplx = a.isComplex() || b.isComplex();
    if (nEff == 0u) {
        Value empty = Value::forDims(outDims, isCplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(empty), wantSingle, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (isCplx) {
        Value out = Value::forDimsUninit(outDims, ValueType::COMPLEX, mr);
        keel::discard(stem::signal::cconv(
            coerce::viewComplex(a, scratch), coerce::viewComplex(b, scratch), nEff,
            keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), nEff),
            scratch.allocator()));
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
    }

    Value out = Value::forDimsUninit(outDims, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::cconv(
        coerce::viewDouble(a, scratch), coerce::viewDouble(b, scratch), nEff,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nEff),
        scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
}

Value convmtx(const Value &h, const Value &nArg, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nArg, 2, "n", "convmtx"), 2, "n", "convmtx"));
    argcheck::requireNumeric(h, "convmtx", "h", 1);
    if (h.numel() == 0u)
        throw Error("convmtx: h must be non-empty", 0, 0, "convmtx", "", "numkit:convmtx:emptyH");
    argcheck::requireVector(h, "convmtx", "h", 1);

    const keel::usize nh = h.numel();
    const bool hIsCol = (h.dims().rows() > 1u && h.dims().cols() == 1u);
    const keel::usize outRows = hIsCol ? (n + nh - 1u) : n;
    const keel::usize outCols = hIsCol ? n : (n + nh - 1u);

    return transformByElemWidthToDims(
        h, Dims(outRows, outCols), mr,
        [&]<class Elem>(keel::ArrayRef<Elem> in, keel::MutArrayRef<Elem> out) {
            keel::discard(stem::signal::convmtx(in, n, hIsCol, keel::MutMatRef<Elem>(out, outRows, outCols)));
        });
}

Value xcorr2(const Value &a, const Value &bArg, keel::Allocator *mr)
{
    const Value &b = bArg.isUnset() ? a : bArg;
    argcheck::requireNumericOrLogical(a, "xcorr2", "A", 1);
    argcheck::requireNumericOrLogical(b, "xcorr2", "B", 2);
    if (a.dims().ndim() > 2u || b.dims().ndim() > 2u)
        throw Error("xcorr2: N-D arrays are not supported", 0, 0, "xcorr2", "", "numkit:xcorr2:nd");

    const bool anySingle = (a.type() == ValueType::SINGLE) || (b.type() == ValueType::SINGLE);
    const bool anyCplx = a.isComplex() || b.isComplex();
    const keel::usize rA = a.dims().rows(), cA = a.dims().cols();
    const keel::usize rB = b.dims().rows(), cB = b.dims().cols();
    if (rA == 0u || cA == 0u || rB == 0u || cB == 0u)
        return Value::matrix(0u, 0u, anyCplx ? ValueType::COMPLEX : (anySingle ? ValueType::SINGLE : ValueType::DOUBLE), mr);

    const keel::usize rOut = rA + rB - 1u;
    const keel::usize cOut = cA + cB - 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (anyCplx) {
        auto outC = Value::matrix(rOut, cOut, ValueType::COMPLEX, mr);
        keel::discard(stem::signal::xcorr2(
            keel::MatRef<keel::c64>(coerce::viewComplex(a, scratch), rA, cA),
            keel::MatRef<keel::c64>(coerce::viewComplex(b, scratch), rB, cB),
            keel::MutMatRef<keel::c64>({outC.dataMut<keel::c64>(), rOut * cOut}, rOut, cOut)));
        return outC;
    }

    auto out = Value::matrix(rOut, cOut, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::xcorr2(
        keel::MatRef<keel::f64>(coerce::viewDouble(a, scratch), rA, cA),
        keel::MatRef<keel::f64>(coerce::viewDouble(b, scratch), rB, cB),
        keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), rOut * cOut}, rOut, cOut),
        scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
}

Value finddelay(const Value &x, const Value &y, const Value &maxlagArg, keel::Allocator *mr)
{
    if (x.dims().ndim() > 2u || y.dims().ndim() > 2u)
        throw Error("finddelay: inputs must be at most 2-D", 0, 0, "finddelay", "", "numkit:finddelay:expected2D");
    const bool hasMaxlag = !maxlagArg.isUnset() && !maxlagArg.isEmpty();
    keel::i64 maxLag = 0;
    if (hasMaxlag) {
        const keel::f64 mv = argcheck::expectedReal(maxlagArg, 3, "maxlag", "finddelay");
        argcheck::expectedNonNegative(mv, 3, "maxlag", "finddelay");
        maxLag = argcheck::expectedInteger(mv, 3, "maxlag", "finddelay");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.dims().isVector() && y.dims().isVector()) {
        if (hasMaxlag && maxLag == 0) return Value::scalar(0.0, mr);
        const auto res = stem::signal::finddelay(coerce::viewDouble(x, scratch), coerce::viewDouble(y, scratch),
                                                 maxLag, scratch.allocator());
        return Value::scalar(keel::as<keel::f64>(res.value_or(0)), mr);
    }
    const keel::usize rx = x.dims().isVector() ? x.numel() : x.dims().rows();
    const keel::usize cx = x.dims().isVector() ? 1u : x.dims().cols();
    const keel::usize ry = y.dims().isVector() ? y.numel() : y.dims().rows();
    const keel::usize cy = y.dims().isVector() ? 1u : y.dims().cols();
    if (cx != cy && cx != 1u && cy != 1u)
        throw Error("finddelay: matrix inputs must have the same number of columns",
                    0, 0, "finddelay", "", "numkit:finddelay:colMismatch");
    const keel::usize nCols = keel::max(cx, cy);
    Value out = Value::matrix(1u, nCols, ValueType::DOUBLE, mr);
    const keel::Error err = stem::signal::finddelay_cols(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), rx, cx),
        keel::MatRef<keel::f64>(coerce::viewDouble(y, scratch), ry, cy),
        maxLag, hasMaxlag, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nCols), scratch.allocator());
    if (!err.is_ok())
        throw Error("finddelay: column delay estimation failed", 0, 0, "finddelay", "", "numkit:finddelay:failed");
    return out;
}

void alignsignals(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "alignsignals");
    argcheck::ArgParser ap(opts, "alignsignals", 3u);
    bool hasMaxlag = false;
    keel::i64 maxLag = 0;
    if (const Value *a = ap.consumePositionalNonText(); a && !a->isEmpty()) {
        const keel::f64 mv = argcheck::expectedReal(*a, 3, "maxlag", "alignsignals");
        argcheck::expectedNonNegative(mv, 3, "maxlag", "alignsignals");
        maxLag = argcheck::expectedInteger(mv, 3, "maxlag", "alignsignals");
        hasMaxlag = true;
    }
    bool truncFlag = false, truncNv = false;
    ap.parse(argcheck::optFlag(truncFlag, "truncate"), argcheck::optBool(truncNv, "Truncate"));
    const bool truncate = truncFlag || truncNv;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::i64 d = (hasMaxlag && maxLag == 0)
        ? 0
        : stem::signal::finddelay(coerce::viewDouble(x, scratch), coerce::viewDouble(y, scratch),
                                  maxLag, scratch.allocator()).value_or(0);
    const keel::usize padX = (d > 0) ? keel::as<keel::usize>(d) : 0u;
    const keel::usize padY = (d < 0) ? keel::as<keel::usize>(-d) : 0u;
    const keel::usize lenX = (d > 0 && !truncate) ? (x.numel() + padX) : x.numel();
    const keel::usize lenY = (d < 0 && !truncate) ? (y.numel() + padY) : y.numel();
    if (!outs.empty()) outs[0] = alignPadSignal(x, padX, lenX, mr);
    if (outs.size() > 1u) outs[1] = alignPadSignal(y, padY, lenY, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(keel::as<keel::f64>(d), mr);
}

} // namespace numkit::signal
