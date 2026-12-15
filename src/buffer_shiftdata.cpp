// src/buffer_shiftdata.cpp — buffer, shiftdata, unshiftdata.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

bool isNoDelayOpt(const Value &v)
{
    if (!v.isText()) return false;
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    return s == "nodelay";
}

void validateBufferArgs(keel::i32 n, keel::i32 p, const Value &opt)
{
    if (n <= 0) return;
    if (p < 0) {
        if (!opt.isUnset() && !opt.isEmpty()) {
            const keel::f64 v = opt.toScalar();
            if (v < 0.0 || v > -p)
                throw Error("buffer: OPT (offset) for underlap must be in [0, -P]",
                            0, 0, "buffer", "", "numkit:buffer:BadOpt");
        }
        return;
    }
    if (n - p <= 0)
        throw Error("buffer: P must be < N (overlap < frame length)",
                    0, 0, "buffer", "", "numkit:buffer:BadOverlap");
    if (p > 0 && !opt.isUnset() && !opt.isEmpty() && !isNoDelayOpt(opt)) {
        if (opt.numel() != keel::as<keel::usize>(p))
            throw Error("buffer: initial-condition OPT must have length P",
                        0, 0, "buffer", "", "numkit:buffer:BadInitLen");
    }
}

stem::signal::BufferFramesResult execBuffer(const Value &x, keel::i32 n, keel::i32 p,
                                            const Value &opt, bool forceCompleteOnly,
                                            keel::ArenaTemp &scratch)
{
    const auto xv = coerce::viewDouble(x, scratch);
    const bool hasOpt = (!opt.isUnset() && !opt.isEmpty());
    const bool noDelay = (p > 0 && hasOpt && isNoDelayOpt(opt));
    const keel::usize underlapOffset = (p < 0 && hasOpt) ? keel::as<keel::usize>(opt.toScalar()) : 0u;
    const keel::ArrayRef<keel::f64> initCond =
        (p > 0 && hasOpt && !noDelay) ? coerce::viewDouble(opt, scratch) : keel::ArrayRef<keel::f64>{};
    auto res = stem::signal::buffer_frames(
        xv, n, p, noDelay, underlapOffset, initCond, forceCompleteOnly, scratch.allocator());
    return res.is_ok() ? keel::move(*res)
                       : stem::signal::BufferFramesResult(scratch.allocator());
}

} // namespace

void buffer(const Value &x, const Value &nArg, const Value &pArg, const Value &optArg,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nArg, 2, "n", "buffer"), 2, "n", "buffer");
    const keel::i32 p = (!pArg.isUnset() && !pArg.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(pArg, 3, "p", "buffer"), 3, "p", "buffer")
        : 0;
    const Value &opt = optArg.isUnset() ? Value::Empty : optArg;
    validateBufferArgs(n, p, opt);

    if (n <= 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    const bool wantTwo = (outs.size() > 1u);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const auto r = execBuffer(x, n, p, opt, wantTwo, scratch);
    Value Y = fromBuffer(Dims{r.frame_len, r.num_frames}, r.frames.as_ref(), ValueType::DOUBLE, mr);
    if (!outs.empty()) outs[0] = keel::move(Y);
    if (wantTwo) {
        const keel::usize len = (r.partial_end > r.partial_start) ? (r.partial_end - r.partial_start) : 0u;
        const bool isRow = (x.dims().rows() == 1u && x.dims().cols() > 1u);
        const keel::usize rows = isRow ? 1u : len;
        const keel::usize cols = isRow ? len : (len == 0u ? 0u : 1u);
        outs[1] = (len == 0u)
            ? Value::matrix(rows, cols, ValueType::DOUBLE, mr)
            : fromBuffer(Dims{rows, cols}, xv.slice(r.partial_start, len), ValueType::DOUBLE, mr);
    }
}

void shiftdata(const Value &x, const Value &dimArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 dim = (!dimArg.isUnset() && !dimArg.isEmpty())
        ? argcheck::dimArg(dimArg, "shiftdata")
        : 0;

    if (dim == 0) {
        auto res = shiftdimAuto(x, mr);
        if (!outs.empty()) outs[0] = keel::move(res.v);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 2u) outs[2] = Value::scalar(keel::as<keel::f64>(res.dropped), mr);
        return;
    }
    if (dim < 1)
        throw Error("shiftdata: DIM must be >= 1", 0, 0, "shiftdata", "", "numkit:shiftdata:BadDim");

    const keel::usize nd = keel::as<keel::usize>(x.dims().ndim());
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> perm(scratch.allocator());
    keel::discard(stem::signal::shiftdata_perm(keel::as<keel::usize>(dim), nd, perm, scratch.allocator()));

    Value shifted = permute(x, perm.as_ref(), mr);
    if (!outs.empty()) outs[0] = keel::move(shifted);
    if (outs.size() > 1u) outs[1] = fromVectorDouble(perm.as_ref(), true, mr);
    if (outs.size() > 2u) outs[2] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
}

Value unshiftdata(const Value &x, const Value &perm, const Value &nshifts, keel::Allocator *mr)
{
    if (!nshifts.isEmpty()
        && (nshifts.numel() != 1u || nshifts.isText()
            || nshifts.isCell() || nshifts.isStruct())) {
        throw Error("unshiftdata: nshifts must be a real scalar",
                    0, 0, "unshiftdata", "", "numkit:unshiftdata:nshifts");
    }

    if (perm.isEmpty()) {
        const keel::f64 ns = nshifts.isEmpty() ? 0.0
            : (nshifts.isComplex() ? nshifts.toComplexScalar().real() : nshifts.toScalar());
        return shiftdim(x, -keel::as<keel::i32>(ns), mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> permVec(scratch.allocator());
    const auto err = stem::signal::validate_perm_vector(coerce::viewDouble(perm, scratch), permVec, scratch.allocator());
    if (err.is_err()) {
        throw Error(keel::format("unshiftdata: perm must be a permutation of 1..{}", perm.numel()),
                    0, 0, "unshiftdata", "", "numkit:unshiftdata:badPerm");
    }
    return ipermute(x, permVec.as_ref(), mr);
}

} // namespace numkit::signal
