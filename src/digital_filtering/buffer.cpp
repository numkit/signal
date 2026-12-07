// toolboxes/signal/src/digital_filtering/buffer.cpp
//
// Frame partitioning utility (`buffer`) delegating numerical framing to stem::signal::buffer_frames.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/algo.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <stem/signal.h>
#include <numkit/signal/digital_filtering/buffer.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::signal {

namespace {

keel::i32 rowOrCol(const Value &x)
{
    return (x.dims().rows() == 1 && x.dims().cols() > 1) ? 1 : 2;
}

bool isStringLikeNoDelay(const Value &v)
{
    if (v.type() != ValueType::CHAR && v.type() != ValueType::STRING) return false;
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    return s == "nodelay";
}

void buffer_argcheck(keel::i32 n, keel::i32 p, const Value &opt)
{
    if (n <= 0) return;
    if (p < 0) {
        if (!opt.isEmpty()) {
            const keel::f64 v = opt.toScalar();
            if (v < 0.0 || v > -p)
                throw Error("buffer: OPT (offset) for underlap must be in [0, -P]",
                            0, 0, "buffer", "", "numkit:buffer:BadOpt");
        }
        return;
    }
    const keel::i32 hop = n - p;
    if (hop <= 0)
        throw Error("buffer: P must be < N (overlap < frame length)",
                    0, 0, "buffer", "", "numkit:buffer:BadOverlap");
    if (p > 0 && !opt.isEmpty() && !isStringLikeNoDelay(opt)) {
        if (opt.numel() != keel::as<keel::usize>(p))
            throw Error("buffer: initial-condition OPT must have length P",
                        0, 0, "buffer", "", "numkit:buffer:BadInitLen");
    }
}

stem::signal::BufferFramesResult runBuffer(const Value &x, keel::i32 n, keel::i32 p,
                                           const Value &opt, bool forceCompleteOnly,
                                           keel::ArenaTemp &scratch)
{
    const auto xv = x.viewDouble(scratch);
    const bool noDelay = (p > 0 && !opt.isEmpty() && isStringLikeNoDelay(opt));
    const keel::usize underlapOffset =
        (p < 0 && !opt.isEmpty()) ? keel::as<keel::usize>(opt.toScalar()) : 0u;
    const keel::ArrayRef<keel::f64> initCond =
        (p > 0 && !opt.isEmpty() && !noDelay) ? opt.viewDouble(scratch)
                                              : keel::ArrayRef<keel::f64>{};
    auto res = stem::signal::buffer_frames(
        xv, n, p, noDelay, underlapOffset, initCond, forceCompleteOnly, scratch.allocator());
    return res.is_ok() ? keel::move(*res)
                       : stem::signal::BufferFramesResult(scratch.allocator());
}

} // namespace

Value buffer(const Value &x, keel::i32 n, keel::i32 p, const Value &opt, keel::Allocator *mr)
{
    buffer_argcheck(n, p, opt);
    if (n <= 0) return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto r = runBuffer(x, n, p, opt, /*forceCompleteOnly=*/false, scratch);
    return Value::fromBuffer(Dims{r.frame_len, r.num_frames}, r.frames.as_ref(), ValueType::DOUBLE, mr);
}

keel::Tuple<Value, Value>
buffer2(const Value &x, keel::i32 n, keel::i32 p, const Value &opt, keel::Allocator *mr)
{
    buffer_argcheck(n, p, opt);
    if (n <= 0) {
        return {Value::matrix(0, 0, ValueType::DOUBLE, mr),
                Value::matrix(0, 0, ValueType::DOUBLE, mr)};
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const auto r = runBuffer(x, n, p, opt, /*forceCompleteOnly=*/true, scratch);
    Value Y = Value::fromBuffer(Dims{r.frame_len, r.num_frames}, r.frames.as_ref(), ValueType::DOUBLE, mr);

    const keel::usize len = (r.partial_end > r.partial_start) ? (r.partial_end - r.partial_start) : 0u;
    const keel::i32 xOrient = rowOrCol(x);
    const keel::usize rows = (xOrient == 1) ? 1u : len;
    const keel::usize cols = (xOrient == 1) ? len : (len == 0u ? 0u : 1u);
    Value Z = (len == 0u)
                  ? Value::matrix(rows, cols, ValueType::DOUBLE, mr)
                  : Value::fromBuffer(Dims{rows, cols}, xv.slice(r.partial_start, len),
                                      ValueType::DOUBLE, mr);
    return {keel::move(Y), keel::move(Z)};
}

} // namespace numkit::signal
