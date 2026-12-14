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

namespace numkit::signal {

namespace {

Value alignPadSignal(const Value &src, keel::usize leadPad, keel::usize finalLen,
                     keel::Allocator *mr)
{
    const bool isRow = (src.dims().rows() == 1u);
    Value out = isRow ? Value::matrix(1u, finalLen, ValueType::DOUBLE, mr)
                      : Value::matrix(finalLen, 1u, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    keel::fill(dst, dst + finalLen, 0.0);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto sv = src.viewDouble(scratch);
    keel::copy_n(sv.data(), sv.size(), dst + leadPad);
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
        return numkit::narrowDoubleToSingleIf(keel::move(empty), wantSingle, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (isCplx) {
        Value out = Value::forDimsUninit(outDims, ValueType::COMPLEX, mr);
        keel::discard(stem::signal::cconv(
            a.viewComplex(scratch), b.viewComplex(scratch), nEff,
            keel::MutArrayRef<keel::c64>(out.complexDataMut(), nEff),
            scratch.allocator()));
        return numkit::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
    }

    Value out = Value::forDimsUninit(outDims, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::cconv(
        a.viewDouble(scratch), b.viewDouble(scratch), nEff,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nEff),
        scratch.allocator()));
    return numkit::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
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

    return Value::transformByElemWidthToDims(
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
            keel::MatRef<keel::c64>(a.viewComplex(scratch), rA, cA),
            keel::MatRef<keel::c64>(b.viewComplex(scratch), rB, cB),
            keel::MutMatRef<keel::c64>({outC.complexDataMut(), rOut * cOut}, rOut, cOut)));
        return outC;
    }

    auto out = Value::matrix(rOut, cOut, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::xcorr2(
        keel::MatRef<keel::f64>(a.viewDouble(scratch), rA, cA),
        keel::MatRef<keel::f64>(b.viewDouble(scratch), rB, cB),
        keel::MutMatRef<keel::f64>({out.doubleDataMut(), rOut * cOut}, rOut, cOut),
        scratch.allocator()));
    return numkit::narrowDoubleToSingleIf(keel::move(out), anySingle, mr);
}

Value finddelay(const Value &x, const Value &y, const Value &maxlagArg, keel::Allocator *mr)
{
    const keel::i64 maxLag = (!maxlagArg.isUnset() && !maxlagArg.isEmpty())
        ? argcheck::expectedInteger(
              argcheck::expectedReal(maxlagArg, 3, "maxlag", "finddelay"), 3, "maxlag", "finddelay")
        : 0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::finddelay(x.viewDouble(scratch), y.viewDouble(scratch),
                                             maxLag, scratch.allocator());
    return Value::scalar(keel::as<keel::f64>(res.value_or(0)), mr);
}

void alignsignals(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i64 maxLag = (!opts.empty() && !opts[0].isEmpty() && !opts[0].isText())
        ? argcheck::expectedInteger(
              argcheck::expectedReal(opts[0], 3, "maxlag", "alignsignals"), 3, "maxlag", "alignsignals")
        : 0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::i64 d = stem::signal::finddelay(x.viewDouble(scratch), y.viewDouble(scratch),
                                                maxLag, scratch.allocator()).value_or(0);
    const keel::usize padX = (d > 0) ? keel::as<keel::usize>(d) : 0u;
    const keel::usize padY = (d < 0) ? keel::as<keel::usize>(-d) : 0u;
    const keel::usize finalLen = keel::max(x.numel() + padX, y.numel() + padY);
    if (!outs.empty()) outs[0] = alignPadSignal(x, padX, finalLen, mr);
    if (outs.size() > 1u) outs[1] = alignPadSignal(y, padY, finalLen, mr);
}

} // namespace numkit::signal
