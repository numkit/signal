// src/transforms_extras.cpp — DFT matrix, bitrevorder, DST/IDST, and cepstrum transforms.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/value/coercions.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value_factory.hpp>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

Value cepRealLike(const Value &x, keel::usize n, keel::Allocator *mr)
{
    const bool isRow = (x.dims().rows() == 1u && x.dims().cols() > 1u);
    return isRow ? Value::matrix(1u, n, ValueType::DOUBLE, mr)
                 : Value::matrix(n, 1u, ValueType::DOUBLE, mr);
}

} // namespace

Value dftmtx(const Value &nArg, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nArg, 1, "n", "dftmtx"), 1, "n", "dftmtx"));
    if (n == 0u)
        throw Error("dftmtx: N must be positive", 0, 0, "dftmtx", "", "numkit:dftmtx:badN");
    auto out = createComplexMatrix(n, n, mr);
    keel::discard(stem::signal::dftmtx(
        keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), n * n}, n, n)));
    return numkit::coerce::narrowComplex(out, mr);
}

void bitrevorder(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(x, "bitrevorder");
    const keel::i32 dim0 = x.dims().firstNonSingletonDim() - 1;
    const keel::usize nSlice = (dim0 < x.dims().ndim()) ? x.dims().dim(dim0) : 0u;
    if (nSlice == 0u || !keel::is_power_of_two(nSlice))
        throw Error("bitrevorder: input length must be a power of two",
                    0, 0, "bitrevorder", "", "numkit:bitrevorder:badLength");

    Value y = transformByElemWidthToDims(
        x, x.dims(), mr, [nSlice]<class Elem>(keel::ArrayRef<Elem> in, keel::MutArrayRef<Elem> out) {
            keel::discard(stem::signal::bitrevorder_slices(in, nSlice, out));
        });

    if (!outs.empty()) outs[0] = keel::move(y);
    if (outs.size() > 1u) {
        const bool isRow = (x.dims().ndim() <= 2 && x.dims().rows() == 1u && x.dims().cols() > 1u);
        Value idx = isRow ? Value::matrix(1u, nSlice, ValueType::DOUBLE, mr)
                          : Value::matrix(nSlice, 1u, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::bitrev_indices_1based({idx.dataMut<keel::f64>(), nSlice}));
        outs[1] = keel::move(idx);
    }
}

namespace {

template <typename KernelFn>
Value runDstCommon(const Value &x, const Value &nArg, keel::StringRef fn, KernelFn &&kernel,
                   keel::Allocator *mr)
{
    const bool hasN = !nArg.isUnset() && !nArg.isEmpty();
    const keel::usize defN = (x.dims().rows() == 1u) ? x.dims().cols() : x.dims().rows();
    keel::usize nOut = defN;
    if (hasN) {
        const keel::f64 nv = argcheck::expectedReal(nArg, 2, "n", fn);
        argcheck::expectedNonNegative(nv, 2, "n", fn);
        nOut = keel::as<keel::usize>(argcheck::expectedInteger(nv, 2, "n", fn));
    }
    return numkit::transformVecOrCols(
        x, nOut, mr, [&](keel::usize, keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out,
                         keel::Allocator *) {
            keel::discard(kernel(in, nOut, out));
        });
}

} // namespace

Value dst(const Value &x, const Value &nArg, keel::Allocator *mr)
{
    return runDstCommon(
        x, nArg, "dst",
        [](keel::ArrayRef<keel::f64> in, keel::usize nOut, keel::MutArrayRef<keel::f64> out) {
            return stem::signal::dst(in, nOut, out);
        },
        mr);
}

Value idst(const Value &y, const Value &nArg, keel::Allocator *mr)
{
    return runDstCommon(
        y, nArg, "idst",
        [](keel::ArrayRef<keel::f64> in, keel::usize nOut, keel::MutArrayRef<keel::f64> out) {
            return stem::signal::idst(in, nOut, out);
        },
        mr);
}

void rceps(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    Value y = cepRealLike(x, n, mr);
    if (outs.size() > 1u) {
        Value ym = cepRealLike(x, n, mr);
        if (n > 0u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::discard(stem::signal::rceps_minphase(
                coerce::viewDouble(x, scratch), {y.dataMut<keel::f64>(), n},
                {ym.dataMut<keel::f64>(), n}, scratch.allocator()));
        }
        outs[0] = keel::move(y);
        outs[1] = keel::move(ym);
        return;
    }
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::signal::rceps(coerce::viewDouble(x, scratch), {y.dataMut<keel::f64>(), n},
                                  scratch.allocator()));
    }
    if (!outs.empty()) outs[0] = keel::move(y);
}

void cceps(const Value &x, const Value &ndArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool hasN = !ndArg.isUnset() && !ndArg.isEmpty();
    const keel::usize nOut = hasN
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
              argcheck::expectedReal(ndArg, 2, "n", "cceps"), 2, "n", "cceps"))
        : x.numel();
    keel::f64 nd = 0.0;
    Value out = cepRealLike(x, nOut, mr);
    if (nOut > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto res = stem::signal::cceps(
            coerce::viewDouble(x, scratch), nOut, {out.dataMut<keel::f64>(), nOut}, scratch.allocator());
        if (res.is_ok()) nd = *res;
    }
    if (!outs.empty()) outs[0] = keel::move(out);
    if (outs.size() > 1u) outs[1] = Value::scalar(nd, mr);
}

Value icceps(const Value &xhat, const Value &nd, keel::Allocator *mr)
{
    keel::unused(nd);
    const keel::usize n = xhat.numel();
    auto out = cepRealLike(xhat, n, mr);
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::signal::icceps(coerce::viewDouble(xhat, scratch), {out.dataMut<keel::f64>(), n},
                               scratch.allocator()));
    return out;
}

} // namespace numkit::signal
