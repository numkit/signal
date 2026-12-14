// src/multirate.cpp — downsample, upsample, decimate, resample, upfirdn, interp, intfilt, fftfilt.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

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
    return Value::transformByElemWidthToDims(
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
    return Value::transformByElemWidthToDims(
        x, outDims, mr,
        [&]<class Elem>(keel::ArrayRef<Elem> in, keel::MutArrayRef<Elem> out) {
            keel::discard(stem::signal::upsample_cols(
                keel::MatRef<Elem>(in, gs.rows, gs.cols), n, phase,
                keel::MutMatRef<Elem>(out, outRows, gs.cols)));
        });
}

Value decimate(const Value &x, const Value &rArg, const Value &nArg, const Value &ftype, keel::Allocator *mr)
{
    keel::unused(nArg);
    keel::unused(ftype);
    argcheck::requireFloat(x, "decimate");
    const keel::usize r = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(rArg, 2, "q", "decimate"), 2, "q", "decimate"));

    if (x.isComplex()) {
        const keel::usize nx = x.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value xr = createLike(x, ValueType::DOUBLE, scratch.allocator());
        Value xi = createLike(x, ValueType::DOUBLE, scratch.allocator());
        stem::signal::deinterleave_complex(x.viewComplex(scratch), {xr.doubleDataMut(), nx}, {xi.doubleDataMut(), nx});
        Value yr = decimate(xr, rArg, nArg, ftype, scratch.allocator());
        Value yi = decimate(xi, rArg, nArg, ftype, scratch.allocator());
        Value out = createLike(yr, ValueType::COMPLEX, mr);
        stem::signal::interleave_complex({yr.doubleData(), yr.numel()}, {yi.doubleData(), yi.numel()},
                                         {out.complexDataMut(), out.numel()});
        return numkit::narrowDoubleToSingleIf(keel::move(out), x.type() == ValueType::COMPLEX_SINGLE, mr);
    }

    const bool xSingle = (x.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto outRes = stem::signal::decimate(x.viewDouble(scratch), r, scratch.allocator());
    const keel::usize outLen = outRes.is_ok() ? outRes->size() : 0u;
    Value out = sameOrient(x, outLen, ValueType::DOUBLE, mr);
    if (outLen > 0u) keel::copy_n(outRes->data(), outLen, out.doubleDataMut());
    return numkit::narrowDoubleToSingleIf(keel::move(out), xSingle, mr);
}

void resample(const Value &x, const Value &pArg, const Value &qArg, const Value &nArg,
              const Value &betaArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(x, "resample");
    const keel::usize p = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(pArg, 2, "p", "resample"), 2, "p", "resample"));
    const keel::usize q = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(qArg, 3, "q", "resample"), 3, "q", "resample"));
    if (p == 0u || q == 0u)
        throw Error("resample: P and Q must be positive integers", 0, 0, "resample", "", "numkit:resample:pq");

    const keel::i32 nOrder = (!nArg.isUnset() && nArg.isNumeric() && nArg.numel() == 1u)
        ? argcheck::expectedInteger(argcheck::expectedReal(nArg, 4, "n", "resample"), 4, "n", "resample")
        : 10;
    const keel::f64 beta = (!betaArg.isUnset() && betaArg.isNumeric() && betaArg.numel() == 1u)
        ? argcheck::expectedReal(betaArg, 5, "beta", "resample")
        : 5.0;

    if (x.isComplex()) {
        const keel::usize nx = x.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value xr = createLike(x, ValueType::DOUBLE, scratch.allocator());
        Value xi = createLike(x, ValueType::DOUBLE, scratch.allocator());
        stem::signal::deinterleave_complex(x.viewComplex(scratch), {xr.doubleDataMut(), nx}, {xi.doubleDataMut(), nx});
        auto [yr, bVal] = resample<2>(xr, pArg, qArg, Value::scalar(nOrder, scratch.allocator()),
                                      Value::scalar(beta, scratch.allocator()), scratch.allocator());
        Value yi = resample(xi, pArg, qArg, Value::scalar(nOrder, scratch.allocator()),
                            Value::scalar(beta, scratch.allocator()), scratch.allocator());
        Value yOut = createLike(yr, ValueType::COMPLEX, mr);
        stem::signal::interleave_complex({yr.doubleData(), yr.numel()}, {yi.doubleData(), yi.numel()},
                                         {yOut.complexDataMut(), yOut.numel()});
        if (!outs.empty()) outs[0] = numkit::narrowDoubleToSingleIf(keel::move(yOut), x.type() == ValueType::COMPLEX_SINGLE, mr);
        if (outs.size() > 1u) outs[1] = keel::move(bVal);
        return;
    }

    const bool xSingle = (x.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto resOpt = stem::signal::resample_with_filter(x.viewDouble(scratch), p, q, nOrder, beta, scratch.allocator());
    const stem::signal::ResampleResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::ResampleResult(scratch.allocator());

    Value yOut = numkit::narrowDoubleToSingleIf(Value::fromBuffer(
        Dims{x.dims().rows() == 1u ? 1u : res.y.size(), x.dims().rows() == 1u ? res.y.size() : 1u},
        res.y.as_ref(), ValueType::DOUBLE, mr), xSingle, mr);
    if (!outs.empty()) outs[0] = keel::move(yOut);
    if (outs.size() > 1u) outs[1] = Value::fromBuffer(Dims{1u, res.b.size()}, res.b.as_ref(), ValueType::DOUBLE, mr);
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
        keel::MutMatRef<keel::c64> od({out.complexDataMut(), outLen * outCols}, outLen, outCols);
        if (h.isComplex()) {
            keel::discard(stem::signal::upfirdn_cols(
                keel::MatRef<keel::c64>(x.viewComplex(scratch), lx, cx),
                keel::MatRef<keel::c64>(h.viewComplex(scratch), lh, ch),
                p, q, od, scratch.allocator()));
        } else {
            keel::discard(stem::signal::upfirdn_cols(
                keel::MatRef<keel::c64>(x.viewComplex(scratch), lx, cx),
                keel::MatRef<keel::f64>(h.viewDouble(scratch), lh, ch),
                p, q, od, scratch.allocator()));
        }
        return out;
    }
    Value out = makeOut(ValueType::DOUBLE);
    keel::discard(stem::signal::upfirdn_cols(
        keel::MatRef<keel::f64>(x.viewDouble(scratch), lx, cx),
        keel::MatRef<keel::f64>(h.viewDouble(scratch), lh, ch),
        p, q, keel::MutMatRef<keel::f64>({out.doubleDataMut(), outLen * outCols}, outLen, outCols),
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
        return Value::fromRow(h->as_ref(), mr);
    }

    const keel::f64 alpha = alphaArg.toScalar();
    if (!(alpha > 0.0) || !(alpha <= 1.0)) throw Error("intfilt: alpha must be in (0, 1]", 0, 0, "intfilt", "", "numkit:intfilt:badAlpha");

    if (2u * n * r < 1u) return Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
    const keel::i32 order = keel::as<keel::i32>(2u * n * r) - 2;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> f2(scratch.allocator()), m(scratch.allocator());
    keel::discard(stem::signal::intfilt_band_spec(r, n, alpha, f2, m, scratch.allocator()));
    return firls(Value::scalar(order, mr),
                 Value::fromBuffer(Dims{1u, f2.size()}, f2.as_ref(), ValueType::DOUBLE, mr),
                 Value::fromBuffer(Dims{1u, m.size()}, m.as_ref(), ValueType::DOUBLE, mr),
                 Value(), Value(), mr);
}

Value interp(const Value &x, const Value &rArg, const Value &lArg, const Value &alphaArg, keel::Allocator *mr)
{
    const keel::usize r = keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(rArg, 2, "r", "interp"), 2, "r", "interp"));
    const keel::usize n = (!lArg.isUnset() && !lArg.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(argcheck::expectedReal(lArg, 3, "n", "interp"), 3, "n", "interp"))
        : 4u;
    const keel::f64 alpha = (!alphaArg.isUnset() && !alphaArg.isEmpty()) ? alphaArg.toScalar() : 0.5;
    if (x.numel() < 2u * n + 1u)
        throw Error(keel::format("interp: input 1 (x) length ({}) must be at least 2*n+1 ({})", x.numel(), 2u * n + 1u),
                    0, 0, "interp", "", "numkit:interp:inputTooShort");
    if (r == 1u) {
        Value out = sameOrient(x, x.numel(), ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::copy_n(x.viewDouble(scratch).data(), x.numel(), out.doubleDataMut());
        return out;
    }

    Value h = intfilt(rArg, Value::scalar(keel::as<keel::f64>(n), mr), Value::scalar(alpha, mr), mr);
    Value y = upfirdn(x, h, rArg, Value::scalar(1.0, mr), mr);
    const keel::usize target = x.numel() * r;
    const keel::usize leadDelay = n * r;
    Value trimmed = sameOrient(x, target, ValueType::DOUBLE, mr);
    keel::f64 *dst = trimmed.doubleDataMut();
    keel::fill(dst, dst + target, 0.0);
    if (leadDelay < y.numel()) {
        const keel::usize copyCnt = keel::min(target, y.numel() - leadDelay);
        keel::copy_n(y.doubleData() + leadDelay, copyCnt, dst);
    }
    return trimmed;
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
            keel::MatRef<keel::c64>(b.viewComplex(scratch), nb, cb),
            keel::MatRef<keel::c64>(x.viewComplex(scratch), nx, cx),
            nfft, keel::MutMatRef<keel::c64>({out.complexDataMut(), nx * outCols}, nx, outCols),
            scratch.allocator()));
        return out;
    }

    Value out = makeOut(ValueType::DOUBLE);
    keel::discard(stem::signal::fftfilt_cols(
        keel::MatRef<keel::f64>(b.viewDouble(scratch), nb, cb),
        keel::MatRef<keel::f64>(x.viewDouble(scratch), nx, cx),
        nfft, keel::MutMatRef<keel::f64>({out.doubleDataMut(), nx * outCols}, nx, outCols),
        scratch.allocator()));
    return out;
}

} // namespace numkit::signal
