// toolboxes/signal/src/transforms/hilbert.cpp
//
// Analytic signal (hilbert) and envelopes delegating FFT/FIR/RMS/peak kernels to stem::signal.

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <stem/signal.h>
#include <numkit/signal/transforms/hilbert.hpp>

#include <numkit/ops/helpers.hpp>
#include <numkit/value/value.hpp>

namespace numkit::signal {

namespace {

Value hilbert_impl(const Value &x, bool hasN, keel::usize nArg, keel::Allocator *mr) {
    const auto &inDims = x.dims();
    const keel::i32 nd = inDims.ndims();
    keel::i32 dim = 0;
    for (keel::i32 d = 0; d < nd; ++d) {
        if (inDims.dim(d) != 1) {
            dim = d;
            break;
        }
    }
    const keel::usize L = (dim < nd) ? inDims.dim(dim) : 0;
    const keel::usize N = hasN ? nArg : L;

    keel::usize outDims[Dims::kMaxRank];
    for (keel::i32 d = 0; d < nd; ++d) outDims[d] = inDims.dim(d);
    if (dim < nd) outDims[dim] = N;

    keel::usize outNumel = (nd > 0) ? 1 : 0;
    for (keel::i32 d = 0; d < nd; ++d) outNumel *= outDims[d];
    if (outNumel == 0 || L == 0) {
        return Value::matrixND(outDims, nd, ValueType::DOUBLE, mr);
    }

    Value out = Value::matrixND(outDims, nd, ValueType::COMPLEX, mr);
    keel::c64 *outPtr = out.complexDataMut();
    const keel::usize nSlices = outNumel / N;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> realAll(x.numel(), 0.0, scratch.allocator());
    if (x.isComplex()) {
        keel::vmath::real(x.complexData(), realAll.data(), x.numel());
    } else {
        x.copyAsDouble(realAll.as_mut_ref());
    }

    keel::Array<keel::f64> sliceIn(N, 0.0, scratch.allocator());
    const keel::usize copyLen = keel::min(L, N);

    for (keel::usize s = 0; s < nSlices; ++s) {
        keel::copy_n(realAll.data() + s * L, copyLen, sliceIn.data());
        if (copyLen < N) {
            keel::fill(sliceIn.begin() + copyLen, sliceIn.end(), 0.0);
        }
        (void)stem::signal::hilbert(
            sliceIn.as_ref(),
            keel::MutArrayRef<keel::c64>(outPtr + s * N, N),
            scratch.allocator());
    }
    return out;
}

} // namespace

Value hilbert(const Value &x, keel::Allocator *mr) {
    return hilbert_impl(x, false, 0, mr);
}

Value hilbert(const Value &x, keel::usize n, keel::Allocator *mr) {
    return hilbert_impl(x, true, n, mr);
}

Value envelope(const Value &x, keel::Allocator *mr) {
    const keel::usize N = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto r = createLike(x, ValueType::DOUBLE, mr);
    if (N == 0) return r;
    const auto v = x.viewDouble(scratch);
    (void)stem::signal::envelope_analytic(v,
                                          keel::MutArrayRef<keel::f64>(r.doubleDataMut(), N),
                                          {}, scratch.allocator());
    return r;
}

keel::Pair<Value, Value>
envelope_full(const Value &x, keel::i32 mode, keel::usize n, keel::Allocator *mr) {
    const keel::usize N = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value yupper = createLike(x, ValueType::DOUBLE, mr);
    Value ylower = createLike(x, ValueType::DOUBLE, mr);
    if (N == 0) return {keel::move(yupper), keel::move(ylower)};

    const auto v = x.viewDouble(scratch);
    keel::MutArrayRef<keel::f64> uRef(yupper.doubleDataMut(), N);
    keel::MutArrayRef<keel::f64> lRef(ylower.doubleDataMut(), N);
    if (mode == 3) {
        (void)stem::signal::envelope_peak(v, n, uRef, lRef, scratch.allocator());
    } else if (mode == 0) {
        (void)stem::signal::envelope_analytic(v, uRef, lRef, scratch.allocator());
    } else if (mode == 1) {
        (void)stem::signal::envelope_fir(v, n, uRef, lRef, scratch.allocator());
    } else {
        (void)stem::signal::envelope_rms(v, n, uRef, lRef);
    }
    return {keel::move(yupper), keel::move(ylower)};
}

keel::Pair<Value, Value> envelope_pair(const Value &x, keel::Allocator *mr) {
    return envelope_full(x, 0, 0, mr);
}

} // namespace numkit::signal
