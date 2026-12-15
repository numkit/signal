// src/smoothing.cpp — medfilt1, fillgaps, sgolay, sgolayfilt.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/coercions.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

struct Medfilt1Parsed {
    keel::usize k = 3u;
    bool zeropad = true;
    bool omitnan = false;
    keel::i32 dimVal = 0;
    keel::i32 numSlot = 0;
};

void parseMedfilt1Slot(const Value &v, Medfilt1Parsed &st)
{
    if (v.isUnset()) return;
    if (v.isText()) {
        keel::String s = v.toString();
        s.to_ascii_lower_in_place();
        if (s == "truncate")        { st.zeropad = false; return; }
        if (s == "zeropad")         { st.zeropad = true;  return; }
        if (s == "omitnan")         { st.omitnan = true;  return; }
        if (s == "includenan")      { st.omitnan = false; return; }
        throw Error(keel::format("medfilt1: unrecognized option '{}'", s),
                    0, 0, "medfilt1", "", "numkit:medfilt1:badOption");
    }
    const keel::i32 slot = st.numSlot++;
    if (v.isEmpty()) return;
    if (slot == 0) {
        const keel::i64 kv = argcheck::expectedInteger(
            argcheck::expectedReal(v, 2, "k", "medfilt1"), 2, "k", "medfilt1");
        if (kv < 0)
            throw Error("medfilt1: window length must be nonnegative", 0, 0, "medfilt1", "", "numkit:medfilt1:badK");
        st.k = keel::as<keel::usize>(kv);
    } else if (slot == 1) {
        const keel::f64 bs = argcheck::expectedReal(v, 3, "blksz", "medfilt1");
        if (!keel::is_inf(bs) || bs <= 0.0) {
            keel::discard(argcheck::expectedPositiveInteger(bs, 3, "blksz", "medfilt1"));
        }
    } else if (slot == 2) {
        st.dimVal = argcheck::dimArg(v, "medfilt1");
    }
}

void validateSgolayParams(keel::i32 order, keel::i32 framelen)
{
    if (framelen <= 0)
        throw Error("sgolay: framelen must be positive", 0, 0, "sgolay", "", "numkit:sgolay:badArg");
    if ((framelen & 1) == 0)
        throw Error("sgolay: framelen must be odd", 0, 0, "sgolay", "", "numkit:sgolay:evenFramelen");
    if (order < 0)
        throw Error("sgolay: order must be non-negative", 0, 0, "sgolay", "", "numkit:sgolay:badArg");
    if (order >= framelen)
        throw Error("sgolay: order must be less than framelen", 0, 0, "sgolay", "", "numkit:sgolay:orderTooHigh");
}

} // namespace

Value medfilt1(const Value &x, const Value &nArg, const Value &blksz, const Value &dim,
               const Value &padopt, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + (!nArg.isUnset()) + (!blksz.isUnset()) + (!dim.isUnset())
                          + (!padopt.isUnset()) + opts.size(), 1u, 6u, "medfilt1");
    argcheck::requireRealFloat(x, "medfilt1", "x", 1, argcheck::Attr::None, detail::kInputRealVoice);

    Medfilt1Parsed st;
    if (!nArg.isUnset() && nArg.isText()) st.numSlot = 1;
    parseMedfilt1Slot(nArg, st);
    if (st.numSlot == 0) st.numSlot = 1;
    parseMedfilt1Slot(blksz, st);
    parseMedfilt1Slot(dim, st);
    parseMedfilt1Slot(padopt, st);
    keel::for_each(opts, [&](const Value &v) { parseMedfilt1Slot(v, st); });

    const bool xSingle = (x.type() == ValueType::SINGLE);
    Value r = createLike(x, ValueType::DOUBLE, mr);
    if (x.numel() == 0u) return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), xSingle, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = coerce::viewDouble(x, scratch);
    const keel::i32 opDim = (st.dimVal > 0) ? st.dimVal : x.dims().firstNonSingletonDim();
    const numkit::BnoExtent bno = numkit::bnoExtentForDim(x.dims(), opDim);
    keel::discard(stem::signal::medfilt1_bno(
        xv, bno.B, bno.N, bno.O, st.k, st.zeropad, st.omitnan,
        {r.dataMut<keel::f64>(), r.numel()}, scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), xSingle, mr);
}

Value fillgaps(const Value &x, const Value &maxlenArg, const Value &orderArg, keel::Allocator *mr)
{
    keel::usize maxlen = 0u;
    if (!maxlenArg.isUnset() && !maxlenArg.isEmpty()) {
        const keel::f64 ml = argcheck::expectedReal(maxlenArg, 2, "MAXLEN", "fillgaps");
        maxlen = (keel::is_inf(ml) && ml > 0.0)
            ? 0u
            : keel::as<keel::usize>(argcheck::expectedPositiveInteger(ml, 2, "MAXLEN", "fillgaps"));
    }

    keel::usize order = 0u;
    if (!orderArg.isUnset() && !orderArg.isEmpty()) {
        if (orderArg.isText()) {
            keel::String raw = orderArg.toString();
            keel::String s = raw.clone();
            s.to_ascii_lower_in_place();
            if (s != "aic")
                throw Error(keel::format("fillgaps: ORDER string must be 'aic' (got '{}')", raw),
                            0, 0, "fillgaps", "", "numkit:fillgaps:invalidOrder");
        } else {
            const keel::f64 ord = argcheck::expectedReal(orderArg, 3, "ORDER", "fillgaps");
            order = (keel::is_inf(ord) && ord > 0.0)
                ? 0u
                : keel::as<keel::usize>(argcheck::expectedPositiveInteger(ord, 3, "ORDER", "fillgaps"));
        }
    }

    argcheck::requireFloat(x, "fillgaps");
    if (x.isEmpty())
        throw Error("fillgaps: input X must be non-empty", 0, 0, "fillgaps", "", "numkit:fillgaps:emptyInput");
    if (x.dims().ndims() > 2)
        throw Error("fillgaps: input X must be a vector or 2-D matrix",
                    0, 0, "fillgaps", "", "numkit:fillgaps:expected2D");
    if (maxlen > 0u && order > 0u && order >= maxlen)
        throw Error(keel::format("fillgaps: ORDER must be strictly less than MAXLEN (got order={}, maxlen={})",
                                 order, maxlen),
                    0, 0, "fillgaps", "", "numkit:fillgaps:orderTooLarge");

    const keel::usize total = x.numel();
    const keel::usize R = x.dims().rows();
    const keel::usize ncols = (R <= 1u || x.dims().isVector()) ? 1u : (total / R);
    const keel::usize nrows = (ncols == 1u) ? total : R;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (x.isComplex()) {
        Value r = createLike(x, ValueType::COMPLEX, mr);
        keel::discard(stem::signal::fillgaps_cols(
            keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), nrows, ncols), maxlen, order,
            keel::MutMatRef<keel::c64>({r.dataMut<keel::c64>(), total}, nrows, ncols),
            scratch.allocator()));
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::COMPLEX_SINGLE, mr);
    }

    const bool xSingle = (x.type() == ValueType::SINGLE);
    Value r = createLike(x, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::fillgaps_cols(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nrows, ncols), maxlen, order,
        keel::MutMatRef<keel::f64>({r.dataMut<keel::f64>(), total}, nrows, ncols),
        scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), xSingle, mr);
}

void sgolay(const Value &orderArg, const Value &framelenArg, const Value &weightsArg,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 order = argcheck::expectedInteger(
        argcheck::expectedReal(orderArg, 1, "order", "sgolay"), 1, "order", "sgolay");
    const keel::i32 framelen = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(framelenArg, 2, "framelen", "sgolay"), 2, "framelen", "sgolay");
    validateSgolayParams(order, framelen);

    const keel::usize n = keel::as<keel::usize>(framelen);
    const keel::usize p = keel::as<keel::usize>(order + 1);
    const bool hasW = (!weightsArg.isUnset() && !weightsArg.isEmpty());
    if (hasW && weightsArg.numel() != n)
        throw Error("sgolay: weights length must equal framelen", 0, 0, "sgolay", "", "numkit:sgolay:badWeights");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> wv = hasW ? coerce::viewDouble(weightsArg, scratch) : keel::ArrayRef<keel::f64>{};
    Value B = Value::matrix(n, n, ValueType::DOUBLE, mr);
    if (outs.size() <= 1u) {
        const keel::Error st = stem::signal::sgolay(
            order, framelen, wv, keel::MutMatRef<keel::f64>({B.dataMut<keel::f64>(), n * n}, n, n),
            {}, scratch.allocator());
        if (st.code == keel::ErrorCode::Singular || st.code == keel::ErrorCode::InvalidArgument)
            throw Error("sgolay: invalid weights or singular normal equations",
                        0, 0, "sgolay", "", "numkit:sgolay:singular");
        if (!outs.empty()) outs[0] = keel::move(B);
        return;
    }

    Value G = Value::matrix(n, p, ValueType::DOUBLE, mr);
    const keel::Error st = stem::signal::sgolay(
        order, framelen, wv, keel::MutMatRef<keel::f64>({B.dataMut<keel::f64>(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({G.dataMut<keel::f64>(), n * p}, n, p), scratch.allocator());
    if (st.code == keel::ErrorCode::Singular || st.code == keel::ErrorCode::InvalidArgument)
        throw Error("sgolay: invalid weights or singular normal equations",
                    0, 0, "sgolay", "", "numkit:sgolay:singular");
    outs[0] = keel::move(B);
    outs[1] = keel::move(G);
}

Value sgolayfilt(const Value &x, const Value &orderArg, const Value &framelenArg,
                 const Value &weightsArg, const Value &dimArg, keel::Allocator *mr)
{
    const keel::i32 order = argcheck::expectedInteger(
        argcheck::expectedReal(orderArg, 2, "order", "sgolayfilt"), 2, "order", "sgolayfilt");
    const keel::i32 framelen = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(framelenArg, 3, "framelen", "sgolayfilt"), 3, "framelen", "sgolayfilt");
    const keel::i32 dim = (!dimArg.isUnset() && !dimArg.isEmpty())
        ? argcheck::dimArg(dimArg, "sgolayfilt") : 0;

    if (x.isComplex())
        throw Error("sgolayfilt: complex inputs are not supported",
                    0, 0, "sgolayfilt", "", "numkit:sgolayfilt:complex");
    const auto &d = x.dims();
    if (d.ndim() > 2u)
        throw Error("sgolayfilt: N-D (>2) inputs are not supported",
                    0, 0, "sgolayfilt", "", "numkit:sgolayfilt:ndims");

    const keel::usize R = d.rows(), C = d.cols();
    const keel::i32 useDim = (dim > 0) ? dim : ((R > 1u) ? 1 : 2);
    if (useDim != 1 && useDim != 2)
        throw Error("sgolayfilt: dim must be 1 or 2", 0, 0, "sgolayfilt", "", "numkit:sgolayfilt:badDim");
    if (keel::as<keel::i32>(useDim == 1 ? R : C) < framelen)
        throw Error("sgolayfilt: signal length along dim must be >= framelen",
                    0, 0, "sgolayfilt", "", "numkit:sgolayfilt:tooShort");
    validateSgolayParams(order, framelen);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> wRef;
    if (!weightsArg.isUnset() && !weightsArg.isEmpty()) {
        if (weightsArg.isComplex())
            throw Error("sgolayfilt: weights must be real and positive",
                        0, 0, "sgolayfilt", "", "numkit:sgolayfilt:weights");
        if (keel::as<keel::i32>(weightsArg.numel()) != framelen)
            throw Error("sgolayfilt: weights must have length framelen",
                        0, 0, "sgolayfilt", "", "numkit:sgolayfilt:weightsLen");
        wRef = coerce::viewDouble(weightsArg, scratch);
        if (!stem::signal::all_positive_finite(wRef))
            throw Error("sgolayfilt: weights must be real and positive",
                        0, 0, "sgolayfilt", "", "numkit:sgolayfilt:weights");
    }

    Value out = createLike(x, ValueType::DOUBLE, mr);
    if (x.numel() == 0u) return out;
    const auto xv = coerce::viewDouble(x, scratch);
    const keel::Error st = stem::signal::sgolayfilt_batch(
        keel::MatRef<keel::f64>(xv, R, C), order, framelen, wRef, useDim,
        keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), out.numel()}, R, C),
        scratch.allocator());
    if (st.code == keel::ErrorCode::Singular)
        throw Error("sgolay: singular normal equations (framelen too small for order)",
                    0, 0, "sgolay", "", "numkit:sgolay:singular");
    return out;
}

} // namespace numkit::signal
