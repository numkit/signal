// src/multirate.cpp — downsample, upsample, decimate, resample, upfirdn, interp, intfilt, fftfilt.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

struct GatherShape {
    keel::usize rows;
    keel::usize cols;
    bool isRow;
};

GatherShape computeGatherShape(const Value &x)
{
    if (x.dims().rows() == 1u && x.dims().ndim() == 2) return {x.numel(), 1u, true};
    if (x.dims().isVector()) return {x.numel(), 1u, false};
    const keel::usize r = x.dims().rows();
    return {r, (r > 0u) ? (x.numel() / r) : x.dims().cols(), false};
}

Dims multirateOutDims(const Value &x, const GatherShape &gs, keel::usize outRows)
{
    if (gs.isRow) return Dims(1u, outRows * gs.cols);
    if (x.dims().ndim() <= 2) return Dims(outRows, gs.cols);
    return x.dims().withDim(0, outRows);
}

Value sameOrient(const Value &like, keel::usize n, ValueType vt, keel::Allocator *mr)
{
    return (like.dims().rows() == 1u) ? Value::matrix(1u, n, vt, mr) : Value::matrix(n, 1u, vt, mr);
}

} // namespace

Value downsample(const Value &x, const Value &nArg, const Value &phaseArg, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(x, "downsample");
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nArg, 2, "n", "downsample"), 2, "n", "downsample"));
    const keel::usize phase = (!phaseArg.isUnset() && !phaseArg.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedInteger(
              argcheck::expectedReal(phaseArg, 3, "phase", "downsample"), 3, "phase", "downsample"))
        : 0u;
    if (phase >= n)
        throw Error(keel::format("downsample: phase must be an integer in [0, n-1] (got {} with n = {})", phase, n),
                    0, 0, "downsample", "", "numkit:downsample:badPhase");

    const GatherShape gs = computeGatherShape(x);
    const keel::usize outRows = (gs.rows > phase) ? ((gs.rows - phase + n - 1u) / n) : 0u;
    const Dims outDims = multirateOutDims(x, gs, outRows);
    return transformByElemWidthToDims(
        x, outDims, mr,
        [&]<class Elem>(keel::ArrayRef<Elem> in, keel::MutArrayRef<Elem> out) {
            keel::discard(stem::signal::downsample_cols(
                keel::MatRef<Elem>(in, gs.rows, gs.cols), n, phase,
                keel::MutMatRef<Elem>(out, outRows, gs.cols)));
        });
}

Value upsample(const Value &x, const Value &nArg, const Value &phaseArg, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(x, "upsample");
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nArg, 2, "n", "upsample"), 2, "n", "upsample"));
    const keel::usize phase = (!phaseArg.isUnset() && !phaseArg.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedInteger(
              argcheck::expectedReal(phaseArg, 3, "phase", "upsample"), 3, "phase", "upsample"))
        : 0u;
    if (phase >= n)
        throw Error(keel::format("upsample: phase must be an integer in [0, n-1] (got {} with n = {})", phase, n),
                    0, 0, "upsample", "", "numkit:upsample:badPhase");

    const GatherShape gs = computeGatherShape(x);
    const keel::usize outRows = gs.rows * n;
    const Dims outDims = multirateOutDims(x, gs, outRows);
    return transformByElemWidthToDims(
        x, outDims, mr,
        [&]<class Elem>(keel::ArrayRef<Elem> in, keel::MutArrayRef<Elem> out) {
            keel::discard(stem::signal::upsample_cols(
                keel::MatRef<Elem>(in, gs.rows, gs.cols), n, phase,
                keel::MutMatRef<Elem>(out, outRows, gs.cols)));
        });
}

Value decimate(const Value &x, const Value &rArg, const Value &nArg, const Value &ftype, keel::Allocator *mr)
{
    argcheck::requireFloat(x, "decimate");
    const keel::usize r = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(rArg, 2, "q", "decimate"), 2, "q", "decimate"));

    bool isFir = false;
    keel::i32 order = 8;
    if (!nArg.isUnset() && !nArg.isEmpty()) {
        if (nArg.isText()) {
            isFir = (argcheck::expectedChoice(nArg, {"fir", "iir"}, 3, "option", "decimate") == 0u);
            if (!ftype.isUnset() && !ftype.isEmpty())
                throw Error("decimate: unexpected 4th argument after method flag",
                            0, 0, "decimate", "", "numkit:decimate:TooManyInputs");
            order = isFir ? 30 : 8;
        } else {
            order = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(nArg, 3, "n", "decimate"), 3, "n", "decimate");
            if (!ftype.isUnset() && !ftype.isEmpty()) {
                isFir = (argcheck::expectedChoice(ftype, {"fir", "iir"}, 4, "option", "decimate") == 0u);
            }
        }
    } else if (!ftype.isUnset() && !ftype.isEmpty()) {
        isFir = (argcheck::expectedChoice(ftype, {"fir", "iir"}, 4, "option", "decimate") == 0u);
        order = isFir ? 30 : 8;
    }

    if (x.isComplex()) {
        const keel::usize nx = x.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value xr = createLike(x, ValueType::DOUBLE, scratch.allocator());
        Value xi = createLike(x, ValueType::DOUBLE, scratch.allocator());
        stem::signal::deinterleave_complex(coerce::viewComplex(x, scratch), {xr.dataMut<keel::f64>(), nx}, {xi.dataMut<keel::f64>(), nx});
        Value yr = decimate(xr, rArg, nArg, ftype, scratch.allocator());
        Value yi = decimate(xi, rArg, nArg, ftype, scratch.allocator());
        Value out = createLike(yr, ValueType::COMPLEX, mr);
        stem::signal::interleave_complex({yr.data<keel::f64>(), yr.numel()}, {yi.data<keel::f64>(), yi.numel()},
                                         {out.dataMut<keel::c64>(), out.numel()});
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), x.type() == ValueType::COMPLEX_SINGLE, mr);
    }

    const bool xSingle = (x.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto outRes = isFir
        ? stem::signal::decimate_fir(coerce::viewDouble(x, scratch), r, order, scratch.allocator())
        : stem::signal::decimate_iir(coerce::viewDouble(x, scratch), r, order, scratch.allocator());
    if (!outRes.is_ok())
        throw Error("decimate: computation failed", 0, 0, "decimate", "", "numkit:decimate:failed");
    const keel::usize outLen = outRes->size();
    Value out = sameOrient(x, outLen, ValueType::DOUBLE, mr);
    if (outLen > 0u) keel::copy_n(outRes->data(), outLen, out.dataMut<keel::f64>());
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), xSingle, mr);
}

void resample(const Value &x, const Value &pOrTx, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "resample");
    argcheck::requireFloat(x, "resample");

    const bool txMode = (pOrTx.numel() > 1u);
    argcheck::ArgParser ap(opts, "resample", 3u);
    const Value *a1 = ap.consumePositionalNonText();
    const Value *a2 = ap.consumePositionalNonText();
    const Value *a3 = ap.consumePositionalNonText();
    if (!ap.atEnd() && !ap.peek().isText() && !ap.peek().isStruct())
        throw Error("resample: too many input arguments", 0, 0, "resample", "", "numkit:resample:TooManyInputs");

    bool fLin = false, fPchip = false, fSpline = false;
    keel::Optional<keel::i32> dimOpt;
    ap.parse(
        argcheck::optFlag(fLin, "linear"),
        argcheck::optFlag(fPchip, "pchip"),
        argcheck::optFlag(fSpline, "spline"),
        argcheck::optInt(dimOpt, "Dimension", 1.0));
    keel::unused(fLin);

    const keel::i32 opDim = dimOpt.value_or(x.dims().firstNonSingletonDim());
    const numkit::BnoExtent bno = numkit::bnoExtentForDim(x.dims(), opDim);
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);

    if (txMode) {
        if (!pOrTx.isNumeric() || pOrTx.isComplex() || pOrTx.numel() != bno.N || bno.N < 2u)
            throw Error("resample: nonuniform time vector tx must be real with length equal to size(x, dim) >= 2",
                        0, 0, "resample", "", "numkit:resample:badTx");
        const keel::f64 fs = (a1 && !a1->isEmpty())
            ? argcheck::expectedReal(*a1, 3, "fs", "resample") : 0.0;
        if (a1 && !a1->isEmpty()) argcheck::expectedPositive(fs, 3, "fs", "resample");
        const keel::usize p = (a2 && !a2->isEmpty())
            ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(*a2, 4, "p", "resample"), 4, "p", "resample")) : 0u;
        const keel::usize q = (a3 && !a3->isEmpty())
            ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(*a3, 5, "q", "resample"), 5, "q", "resample")) : 0u;
        const auto method = fPchip ? stem::signal::ResampleInterpMethod::Pchip
                                   : (fSpline ? stem::signal::ResampleInterpMethod::Spline
                                              : stem::signal::ResampleInterpMethod::Linear);

        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (x.isComplex()) {
            const keel::usize nx = x.numel();
            Value xr = createLike(x, ValueType::DOUBLE, scratch.allocator());
            Value xi = createLike(x, ValueType::DOUBLE, scratch.allocator());
            stem::signal::deinterleave_complex(coerce::viewComplex(x, scratch), {xr.dataMut<keel::f64>(), nx}, {xi.dataMut<keel::f64>(), nx});
            Value ro[3], io[3];
            resample(xr, pOrTx, opts, keel::MutArrayRef<Value>(ro, outs.size()), scratch.allocator());
            resample(xi, pOrTx, opts, keel::MutArrayRef<Value>(io, outs.size()), scratch.allocator());
            Value yOut = createLike(ro[0], ValueType::COMPLEX, mr);
            stem::signal::interleave_complex({ro[0].data<keel::f64>(), ro[0].numel()},
                                             {io[0].data<keel::f64>(), io[0].numel()},
                                             {yOut.dataMut<keel::c64>(), yOut.numel()});
            outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(yOut), isSingle, mr);
            if (outs.size() > 1u) outs[1] = keel::move(ro[1]);
            if (outs.size() > 2u) outs[2] = keel::move(ro[2]);
            return;
        }
        keel::Array<keel::f64> outFlat(scratch.allocator()), tyArr(scratch.allocator()), bArr(scratch.allocator());
        keel::usize nOutDim = 0u;
        const keel::Error err = stem::signal::resample_nonuniform_bno(
            coerce::viewDouble(x, scratch), bno.B, bno.N, bno.O, coerce::viewDouble(pOrTx, scratch), fs, p, q,
            method, outFlat, tyArr, bArr, &nOutDim, scratch.allocator());
        if (!err.is_ok())
            throw Error("resample: nonuniform resampling failed", 0, 0, "resample", "", "numkit:resample:failed");
        const Dims outDims = (x.dims().rows() == 1u && opDim == 2 && x.dims().ndim() <= 2)
            ? Dims(1u, nOutDim)
            : x.dims().withDim(opDim - 1, nOutDim);
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(
            fromBuffer(outDims, outFlat.as_ref(), ValueType::DOUBLE, mr), isSingle, mr);
        if (outs.size() > 1u) outs[1] = sameOrient(pOrTx, tyArr.size(), ValueType::DOUBLE, mr);
        if (outs.size() > 1u && !tyArr.empty()) keel::copy_n(tyArr.data(), tyArr.size(), outs[1].dataMut<keel::f64>());
        if (outs.size() > 2u) outs[2] = fromBuffer(Dims{1u, bArr.size()}, bArr.as_ref(), ValueType::DOUBLE, mr);
        return;
    }

    if (!a1 || a1->isEmpty())
        throw Error("resample: p and q are required", 0, 0, "resample", "", "numkit:resample:notEnoughInputs");
    const keel::usize p = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(pOrTx, 2, "p", "resample"), 2, "p", "resample"));
    const keel::usize q = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(*a1, 3, "q", "resample"), 3, "q", "resample"));
    if (p == 0u || q == 0u)
        throw Error("resample: P and Q must be positive integers", 0, 0, "resample", "", "numkit:resample:pq");
    const keel::i32 nOrder = (a2 && a2->isNumeric() && a2->numel() == 1u)
        ? argcheck::expectedInteger(argcheck::expectedReal(*a2, 4, "n", "resample"), 4, "n", "resample") : 10;
    const keel::f64 beta = (a3 && a3->isNumeric() && a3->numel() == 1u)
        ? argcheck::expectedReal(*a3, 5, "beta", "resample") : 5.0;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        const keel::usize nx = x.numel();
        Value xr = createLike(x, ValueType::DOUBLE, scratch.allocator());
        Value xi = createLike(x, ValueType::DOUBLE, scratch.allocator());
        stem::signal::deinterleave_complex(coerce::viewComplex(x, scratch), {xr.dataMut<keel::f64>(), nx}, {xi.dataMut<keel::f64>(), nx});
        Value ro[2], io[2];
        const keel::usize nReq = keel::min<keel::usize>(outs.size(), 2u);
        resample(xr, pOrTx, opts, keel::MutArrayRef<Value>(ro, nReq), scratch.allocator());
        resample(xi, pOrTx, opts, keel::MutArrayRef<Value>(io, 1u), scratch.allocator());
        Value yOut = createLike(ro[0], ValueType::COMPLEX, mr);
        stem::signal::interleave_complex({ro[0].data<keel::f64>(), ro[0].numel()},
                                         {io[0].data<keel::f64>(), io[0].numel()},
                                         {yOut.dataMut<keel::c64>(), yOut.numel()});
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(yOut), isSingle, mr);
        if (outs.size() > 1u) outs[1] = keel::move(ro[1]);
        return;
    }

    const auto xRes = stem::signal::resample_with_filter(
        keel::ArrayRef<keel::f64>{coerce::viewDouble(x, scratch).data(), bno.N}, p, q, nOrder, beta, scratch.allocator());
    const keel::usize nOutDim = xRes.is_ok() ? xRes->y.size() : 0u;
    const Dims outDims = x.dims().withDim(opDim - 1, nOutDim);
    Value yOut = Value::forDims(outDims, ValueType::DOUBLE, mr);
    keel::Array<keel::f64> bArr(scratch.allocator());
    if (nOutDim > 0u) {
        const keel::Error err = stem::signal::resample_bno(
            coerce::viewDouble(x, scratch), bno.B, bno.N, bno.O, p, q, nOrder, beta,
            {yOut.dataMut<keel::f64>(), yOut.numel()}, (outs.size() > 1u) ? &bArr : nullptr, scratch.allocator());
        if (!err.is_ok())
            throw Error("resample: rational resampling failed", 0, 0, "resample", "", "numkit:resample:failed");
    }
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(yOut), isSingle, mr);
    if (outs.size() > 1u) outs[1] = fromBuffer(Dims{1u, bArr.size()}, bArr.as_ref(), ValueType::DOUBLE, mr);
}

void resample(const Value &x, const Value &pArg, const Value &qArg, const Value &nArg,
              const Value &betaArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value buf[4] = {qArg, nArg, betaArg, Value()};
    keel::usize cnt = (!betaArg.isUnset()) ? 3u : (!nArg.isUnset() ? 2u : 1u);
    resample(x, pArg, keel::ArrayRef<Value>(buf, cnt), outs, mr);
}

Value upfirdn(const Value &x, const Value &h, const Value &pArg, const Value &qArg, keel::Allocator *mr)
{
    const keel::usize p = (!pArg.isUnset() && !pArg.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(pArg, 3, "p", "upfirdn"), 3, "p", "upfirdn"))
        : 1u;
    const keel::usize q = (!qArg.isUnset() && !qArg.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(qArg, 4, "q", "upfirdn"), 4, "q", "upfirdn"))
        : 1u;
    if (p < 1u || q < 1u) throw Error("upfirdn: p and q must be >= 1", 0, 0, "upfirdn", "", "numkit:upfirdn:badPQ");

    const bool xVec = x.dims().isVector();
    const bool hVec = h.dims().isVector();
    const keel::usize lx = xVec ? x.numel() : x.dims().rows();
    const keel::usize cx = xVec ? 1u : x.dims().cols();
    const keel::usize lh = hVec ? h.numel() : h.dims().rows();
    const keel::usize ch = hVec ? 1u : h.dims().cols();
    if (cx != 1u && ch != 1u && cx != ch)
        throw Error("upfirdn: incompatible matrix column counts", 0, 0, "upfirdn", "", "numkit:upfirdn:colMismatch");

    const bool isCplx = x.isComplex() || h.isComplex();
    if (lx == 0u || lh == 0u || cx == 0u || ch == 0u) {
        return (xVec && hVec) ? sameOrient(x, 0u, isCplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr)
                              : Value::matrix(0u, keel::max(cx, ch), isCplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    }
    const keel::usize outLen = stem::signal::upfirdn_length(lx, lh, p, q);
    const keel::usize outCols = keel::max(cx, ch);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto makeOut = [&](ValueType vt) {
        return (xVec && hVec) ? sameOrient(x, outLen, vt, mr) : Value::matrix(outLen, outCols, vt, mr);
    };
    if (isCplx) {
        Value out = makeOut(ValueType::COMPLEX);
        keel::MutMatRef<keel::c64> od({out.dataMut<keel::c64>(), outLen * outCols}, outLen, outCols);
        if (h.isComplex()) {
            keel::discard(stem::signal::upfirdn_cols(
                keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), lx, cx),
                keel::MatRef<keel::c64>(coerce::viewComplex(h, scratch), lh, ch),
                p, q, od, scratch.allocator()));
        } else {
            keel::discard(stem::signal::upfirdn_cols(
                keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), lx, cx),
                keel::MatRef<keel::f64>(coerce::viewDouble(h, scratch), lh, ch),
                p, q, od, scratch.allocator()));
        }
        return out;
    }
    Value out = makeOut(ValueType::DOUBLE);
    keel::discard(stem::signal::upfirdn_cols(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), lx, cx),
        keel::MatRef<keel::f64>(coerce::viewDouble(h, scratch), lh, ch),
        p, q, keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), outLen * outCols}, outLen, outCols),
        scratch.allocator()));
    return out;
}

Value intfilt(const Value &rArg, const Value &lArg, const Value &alphaArg, keel::Allocator *mr)
{
    const keel::usize r = keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(rArg, 1, "r", "intfilt"), 1, "r", "intfilt"));
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(lArg, 2, "n", "intfilt"), 2, "n", "intfilt"));
    if (r < 1u) throw Error("intfilt: r must be >= 1", 0, 0, "intfilt", "", "numkit:intfilt:badR");
    if (n < 1u) throw Error("intfilt: n must be >= 1", 0, 0, "intfilt", "", "numkit:intfilt:badN");

    if (alphaArg.isText()) {
        keel::String m = alphaArg.toString();
        m.to_ascii_lower_in_place();
        if (m != "lagrange" && m != "l")
            throw Error("intfilt: unknown method option", 0, 0, "intfilt", "", "numkit:intfilt:badMethod");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto h = stem::signal::intfilt_lagrange(r, n, scratch.allocator());
        if (!h.is_ok()) throw Error("intfilt: failed Lagrange filter computation", 0, 0, "intfilt", "", "numkit:intfilt:badSpec");
        return fromRow(h->as_ref(), mr);
    }

    const keel::f64 alpha = alphaArg.toScalar();
    if (!(alpha > 0.0) || !(alpha <= 1.0)) throw Error("intfilt: alpha must be in (0, 1]", 0, 0, "intfilt", "", "numkit:intfilt:badAlpha");

    if (2u * n * r < 1u) return Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
    const keel::i32 order = keel::as<keel::i32>(2u * n * r) - 2;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> f2(scratch.allocator()), m(scratch.allocator());
    keel::discard(stem::signal::intfilt_band_spec(r, n, alpha, f2, m, scratch.allocator()));
    return firls(Value::scalar(order, mr),
                 fromBuffer(Dims{1u, f2.size()}, f2.as_ref(), ValueType::DOUBLE, mr),
                 fromBuffer(Dims{1u, m.size()}, m.as_ref(), ValueType::DOUBLE, mr),
                 Value(), Value(), mr);
}

void interp(const Value &x, const Value &rArg, const Value &lArg, const Value &alphaArg,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "interp");
    argcheck::requireFloat(x, "interp");
    const keel::usize r = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(rArg, 2, "r", "interp"), 2, "r", "interp"));
    const keel::i32 l = (!lArg.isUnset() && !lArg.isEmpty())
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(lArg, 3, "l", "interp"), 3, "l", "interp")
        : 4;
    const keel::f64 alpha = (!alphaArg.isUnset() && !alphaArg.isEmpty())
        ? argcheck::expectedReal(alphaArg, 4, "alpha", "interp") : 0.5;
    if (!(alpha > 0.0) || !(alpha <= 1.0))
        throw Error("interp: alpha must be in (0, 1]", 0, 0, "interp", "", "numkit:interp:badAlpha");
    if (x.numel() < 2u * keel::as<keel::usize>(l) + 1u)
        throw Error(keel::format("interp: input 1 (x) length ({}) must be at least 2*l+1 ({})",
                                 x.numel(), 2u * keel::as<keel::usize>(l) + 1u),
                    0, 0, "interp", "", "numkit:interp:inputTooShort");

    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        const keel::usize nx = x.numel();
        Value xr = createLike(x, ValueType::DOUBLE, scratch.allocator());
        Value xi = createLike(x, ValueType::DOUBLE, scratch.allocator());
        stem::signal::deinterleave_complex(coerce::viewComplex(x, scratch), {xr.dataMut<keel::f64>(), nx}, {xi.dataMut<keel::f64>(), nx});
        Value ro[2], io[2];
        interp(xr, rArg, lArg, alphaArg, keel::MutArrayRef<Value>(ro, 2u), scratch.allocator());
        interp(xi, rArg, lArg, alphaArg, keel::MutArrayRef<Value>(io, 1u), scratch.allocator());
        Value yOut = createLike(ro[0], ValueType::COMPLEX, mr);
        stem::signal::interleave_complex({ro[0].data<keel::f64>(), ro[0].numel()},
                                         {io[0].data<keel::f64>(), io[0].numel()},
                                         {yOut.dataMut<keel::c64>(), yOut.numel()});
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(yOut), isSingle, mr);
        if (outs.size() > 1u) outs[1] = keel::move(ro[1]);
        return;
    }

    const auto res = stem::signal::interp_with_filter(coerce::viewDouble(x, scratch), r, l, alpha, scratch.allocator());
    if (!res.is_ok())
        throw Error("interp: interpolation failed", 0, 0, "interp", "", "numkit:interp:failed");
    Value yOut = sameOrient(x, res->y.size(), ValueType::DOUBLE, mr);
    if (!res->y.empty()) keel::copy_n(res->y.data(), res->y.size(), yOut.dataMut<keel::f64>());
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(yOut), isSingle, mr);
    if (outs.size() > 1u) outs[1] = fromCol(res->b.as_ref(), mr);
}

Value fftfilt(const Value &b, const Value &x, const Value &nfftArg, keel::Allocator *mr)
{
    const keel::usize nfft = (!nfftArg.isUnset() && !nfftArg.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(nfftArg, 3, "nfft", "fftfilt"), 3, "nfft", "fftfilt"))
        : 0u;
    const bool bVec = b.dims().isVector();
    const bool xVec = x.dims().isVector();
    const keel::usize nb = bVec ? b.numel() : b.dims().rows();
    const keel::usize cb = bVec ? 1u : b.dims().cols();
    const keel::usize nx = xVec ? x.numel() : x.dims().rows();
    const keel::usize cx = xVec ? 1u : x.dims().cols();
    if (cb != 1u && cx != 1u && cb != cx)
        throw Error("fftfilt: filter and signal column counts must match", 0, 0, "fftfilt", "", "numkit:fftfilt:colMismatch");

    const bool isCplx = b.isComplex() || x.isComplex();
    if (nb == 0u || nx == 0u || cb == 0u || cx == 0u) {
        return (bVec && xVec) ? sameOrient(x, 0u, isCplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr)
                              : Value::matrix(0u, keel::max(cb, cx), isCplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    }

    const keel::usize outCols = keel::max(cb, cx);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto makeOut = [&](ValueType vt) {
        return (bVec && xVec) ? sameOrient(x, nx, vt, mr) : Value::matrix(nx, outCols, vt, mr);
    };
    if (isCplx) {
        Value out = makeOut(ValueType::COMPLEX);
        keel::discard(stem::signal::fftfilt_cols(
            keel::MatRef<keel::c64>(coerce::viewComplex(b, scratch), nb, cb),
            keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), nx, cx),
            nfft, keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), nx * outCols}, nx, outCols),
            scratch.allocator()));
        return out;
    }

    Value out = makeOut(ValueType::DOUBLE);
    keel::discard(stem::signal::fftfilt_cols(
        keel::MatRef<keel::f64>(coerce::viewDouble(b, scratch), nb, cb),
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nx, cx),
        nfft, keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), nx * outCols}, nx, outCols),
        scratch.allocator()));
    return out;
}

} // namespace numkit::signal
