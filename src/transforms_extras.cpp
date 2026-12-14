// src/transforms_extras.cpp — DFT matrix, bitrevorder, DST/IDST, and cepstrum transforms.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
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
    auto out = Value::complexMatrix(n, n, mr);
    keel::discard(stem::signal::dftmtx(
        keel::MutMatRef<keel::c64>({out.complexDataMut(), n * n}, n, n)));
    return out;
}

void bitrevorder(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(x, "bitrevorder");
    const keel::usize n = x.numel();
    if (n == 0u || !keel::is_power_of_two(n))
        throw Error("bitrevorder: input length must be a power of two",
                    0, 0, "bitrevorder", "", "numkit:bitrevorder:badLength");

    const bool isRow = (x.dims().rows() == 1u);
    const Dims outDims(isRow ? 1u : n, isRow ? n : 1u);
    Value y = Value::transformByElemWidthToDims(
        x, outDims, mr, []<class Elem>(keel::ArrayRef<Elem> in, keel::MutArrayRef<Elem> out) {
            keel::discard(stem::signal::bitrevorder_elems(in, out));
        });

    if (!outs.empty()) outs[0] = keel::move(y);
    if (outs.size() > 1u) {
        Value idx = isRow ? Value::matrix(1u, n, ValueType::DOUBLE, mr)
                          : Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::bitrev_indices_1based({idx.doubleDataMut(), n}));
        outs[1] = keel::move(idx);
    }
}

Value dst(const Value &x, const Value &nArg, keel::Allocator *mr)
{
    keel::unused(nArg);
    const keel::usize n = x.numel();
    auto out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::signal::dst(x.viewDouble(scratch), {out.doubleDataMut(), n}));
    return out;
}

Value idst(const Value &y, const Value &nArg, keel::Allocator *mr)
{
    keel::unused(nArg);
    const keel::usize n = y.numel();
    auto out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::signal::idst(y.viewDouble(scratch), {out.doubleDataMut(), n}));
    return out;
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
                x.viewDouble(scratch), {y.doubleDataMut(), n},
                {ym.doubleDataMut(), n}, scratch.allocator()));
        }
        outs[0] = keel::move(y);
        outs[1] = keel::move(ym);
        return;
    }
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::signal::rceps(x.viewDouble(scratch), {y.doubleDataMut(), n},
                                  scratch.allocator()));
    }
    if (!outs.empty()) outs[0] = keel::move(y);
}

void cceps(const Value &x, const Value &ndArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(ndArg);
    const keel::usize n = x.numel();
    keel::f64 nd = 0.0;
    Value out = cepRealLike(x, n, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto res = stem::signal::cceps(
            x.viewDouble(scratch), {out.doubleDataMut(), n}, scratch.allocator());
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
    keel::discard(stem::signal::icceps(xhat.viewDouble(scratch), {out.doubleDataMut(), n},
                               scratch.allocator()));
    return out;
}

} // namespace numkit::signal
