// src/transforms_hilbert_goertzel.cpp — Hilbert transform, envelope, Goertzel DFT, unwrap.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <numkit/value/coercions.hpp>
#include <numkit/value/reductions.hpp>
#include <stem/signal.h>

namespace numkit::signal {

Value hilbert(const Value &xr, const Value &nArg, keel::Allocator *mr)
{
    bool hasN = false;
    keel::usize nOpt = 0u;
    if (!nArg.isUnset() && !nArg.isEmpty()) {
        const keel::f64 nVal = argcheck::expectedReal(nArg, 2, "n", "hilbert");
        argcheck::expectedNonNegative(nVal, 2, "n", "hilbert");
        nOpt = keel::as<keel::usize>(argcheck::expectedInteger(nVal, 2, "n", "hilbert"));
        hasN = true;
    }

    const auto &inDims = xr.dims();
    const keel::i32 dim = inDims.firstNonSingletonDim() - 1;
    const keel::usize L = (dim < inDims.ndims()) ? inDims.dim(dim) : 0u;
    const keel::usize N = hasN ? nOpt : L;
    const Dims outDims = (dim < inDims.ndims()) ? inDims.withDim(dim, N) : inDims;

    const bool wantSingle = (xr.type() == ValueType::SINGLE || xr.type() == ValueType::COMPLEX_SINGLE);
    if (outDims.numel() == 0u || L == 0u)
        return numkit::coerce::narrowDoubleToSingleIf(Value::forDims(outDims, ValueType::DOUBLE, mr), wantSingle, mr);

    Value out = Value::forDims(outDims, ValueType::COMPLEX, mr);
    const keel::usize nSlices = outDims.numel() / N;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> realAll(xr.numel(), 0.0, scratch.allocator());
    if (xr.isComplex()) {
        keel::vmath::real(coerce::viewComplex(xr, scratch).data(), realAll.data(), xr.numel());
    } else {
        coerce::copyAsDouble(xr, realAll.as_mut_ref());
    }
    keel::discard(stem::signal::hilbert_slices(realAll.as_ref(), L, N, nSlices,
                                       {out.dataMut<keel::c64>(), out.numel()}, scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

void envelope(const Value &x, const Value &flArg, const Value &methodArg,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 mode = 0; // 0=default analytic, 1=analytic(n), 2=rms(n), 3=peak(n)
    keel::usize n = 0u;
    if (!flArg.isUnset() && !flArg.isEmpty())
        n = keel::as<keel::usize>(flArg.toScalar());
    if (!methodArg.isUnset() && !methodArg.isEmpty() && methodArg.isText()) {
        keel::String m = methodArg.toString();
        m.to_ascii_lower_in_place();
        if      (m == "analytic")             mode = 1;
        else if (m == "rms")                  mode = 2;
        else if (m == "peak" || m == "peaks") mode = 3;
        else
            throw Error(keel::format("envelope: unknown method '{}' (expected 'analytic', 'rms', or 'peak')", m),
                        0, 0, "envelope", "", "numkit:envelope:badmethod");
    } else if (!flArg.isUnset() && !flArg.isEmpty()) {
        mode = 1;
    }
    if ((mode == 1 || mode == 2 || mode == 3) && n == 0u)
        throw Error("envelope: n must be a positive integer for 'analytic'/'rms'/'peak' modes",
                    0, 0, "envelope", "", "numkit:envelope:badn");

    const keel::usize N = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value yupper = createLike(x, ValueType::DOUBLE, mr);
    if (outs.size() <= 1u) {
        if (N > 0u) {
            const auto v = coerce::viewDouble(x, scratch);
            keel::MutArrayRef<keel::f64> uRef(yupper.dataMut<keel::f64>(), N);
            keel::MutArrayRef<keel::f64> lEmpty;
            if (mode == 3)      keel::discard(stem::signal::envelope_peak(v, n, uRef, lEmpty, scratch.allocator()));
            else if (mode == 2) keel::discard(stem::signal::envelope_rms(v, n, uRef, lEmpty));
            else if (mode == 1) keel::discard(stem::signal::envelope_fir(v, n, uRef, lEmpty, scratch.allocator()));
            else                keel::discard(stem::signal::envelope_analytic(v, uRef, lEmpty, scratch.allocator()));
        }
        if (!outs.empty()) outs[0] = keel::move(yupper);
        return;
    }

    Value ylower = createLike(x, ValueType::DOUBLE, mr);
    if (N > 0u) {
        const auto v = coerce::viewDouble(x, scratch);
        keel::MutArrayRef<keel::f64> uRef(yupper.dataMut<keel::f64>(), N);
        keel::MutArrayRef<keel::f64> lRef(ylower.dataMut<keel::f64>(), N);
        if (mode == 3)      keel::discard(stem::signal::envelope_peak(v, n, uRef, lRef, scratch.allocator()));
        else if (mode == 2) keel::discard(stem::signal::envelope_rms(v, n, uRef, lRef));
        else if (mode == 1) keel::discard(stem::signal::envelope_fir(v, n, uRef, lRef, scratch.allocator()));
        else                keel::discard(stem::signal::envelope_analytic(v, uRef, lRef, scratch.allocator()));
    }
    outs[0] = keel::move(yupper);
    outs[1] = keel::move(ylower);
}

Value goertzel(const Value &x, const Value &indArg, const Value &dimArg, keel::Allocator *mr)
{
    argcheck::requireFloat(x, "goertzel");
    const keel::i32 dimVal = (dimArg.isUnset() || dimArg.isEmpty())
        ? x.dims().firstNonSingletonDim()
        : argcheck::dimArg(dimArg, "goertzel");
    const auto ext = numkit::bnoExtentForDim(x.dims(), dimVal);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    Value ind = Value();
    if (indArg.isUnset() || indArg.isEmpty()) {
        ind = Value::matrix(1u, ext.N, ValueType::DOUBLE, scratch.allocator());
        stem::signal::iota_1based({ind.dataMut<keel::f64>(), ext.N});
    } else {
        argcheck::requireNumericOrLogical(indArg, "goertzel", "ind", 2);
        ind = indArg;
    }

    const keel::usize m = ind.numel();
    const Dims outDims = x.dims().withDim(dimVal - 1, m);
    Value r = Value::forDims(outDims, ValueType::COMPLEX, mr);
    if (ext.N == 0u || m == 0u || outDims.numel() == 0u) return r;

    auto id = coerce::viewDouble(ind, scratch);
    keel::MutArrayRef<keel::c64> od(r.dataMut<keel::c64>(), r.numel());
    if (x.isComplex()) {
        keel::discard(stem::signal::goertzel_bno(
            coerce::viewComplex(x, scratch), ext.B, ext.N, ext.O, id, od, scratch.allocator()));
    } else {
        keel::discard(stem::signal::goertzel_bno(
            coerce::viewDouble(x, scratch), ext.B, ext.N, ext.O, id, od, scratch.allocator()));
    }
    return r;
}

Value unwrap(const Value &p, const Value &tol, const Value &dim, keel::Allocator *mr)
{
    argcheck::require(p, "unwrap", "P", 1, argcheck::kRealFloat | argcheck::ClsLog | argcheck::ClsChr, argcheck::Attr::Real);
    const bool isSingle = (p.type() == ValueType::SINGLE);
    if (p.isEmpty())
        return isSingle ? createLike(p, ValueType::SINGLE, mr) : numkit::coerce::toDoubleValue(p, mr);

    const keel::f64 tolVal = (tol.isUnset() || tol.isEmpty())
        ? keel::kPi
        : argcheck::expectedReal(tol, 2u, "tol", "unwrap");
    const keel::i32 dimVal = (dim.isUnset() || dim.isEmpty())
        ? p.dims().firstNonSingletonDim()
        : argcheck::dimArg(dim, "unwrap");

    Value out = numkit::coerce::toDoubleValue(p, mr);
    if (keel::as<keel::usize>(dimVal) > keel::as<keel::usize>(out.dims().ndim()))
        return isSingle ? numkit::coerce::narrowDoubleToSingle(out, mr) : out;
    const auto ext = bnoExtentForDim(out.dims(), dimVal);
    if (ext.N <= 1u || ext.B == 0u || ext.O == 0u)
        return isSingle ? numkit::coerce::narrowDoubleToSingle(out, mr) : out;
    keel::vmath::unwrap_bno_f64(out.dataMut<keel::f64>(), ext.B, ext.N, ext.O, keel::abs(tolVal));
    return isSingle ? numkit::coerce::narrowDoubleToSingle(out, mr) : out;
}

} // namespace numkit::signal
