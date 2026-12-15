// src/transforms_dct_fwht.cpp — DCT/IDCT and FWHT/IFWHT transforms.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

stem::signal::DctType resolveDctType(keel::f64 t, keel::StringRef fn)
{
    if (t == 1.0) return stem::signal::DctType::Type1;
    if (t == 2.0) return stem::signal::DctType::Type2;
    if (t == 3.0) return stem::signal::DctType::Type3;
    if (t == 4.0) return stem::signal::DctType::Type4;
    throw Error(keel::format("{}: 'Type' must be 1, 2, 3, or 4", fn),
                0, 0, fn, "", keel::format("numkit:{}:type", fn));
}

Value runDctCommon(const Value &x, keel::ArrayRef<Value> opts, bool inverse,
                   keel::StringRef fn, keel::Allocator *mr)
{
    argcheck::ArgParser ap(opts, fn, 2u);
    keel::i32 n = 0;
    keel::i32 dim = 0;
    if (const Value *a0 = ap.consumePositionalNonText(); a0) {
        if (!a0->isEmpty()) {
            n = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(*a0, 2, "n", fn), 2, "n", fn);
        }
        if (const Value *a1 = ap.consumePositionalNonText(); a1) {
            if (!a1->isEmpty()) dim = argcheck::dimArg(*a1, fn);
        }
    }
    if (ap.consumePositionalNonText() != nullptr)
        throw Error(keel::format("{}: too many positional arguments", fn),
                    0, 0, fn, "", keel::format("numkit:{}:nargin", fn));

    keel::f64 typeVal = 2.0;
    ap.forEachRawNvPair([&](keel::StringRef k, const Value &v) {
        if (k.equals_ignore_ascii_case("Type")) {
            typeVal = argcheck::expectedReal(v, 0, "Type", fn);
        }
    });
    const auto dtype = resolveDctType(typeVal, fn);

    const bool wantSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    if (x.numel() == 0u) return numkit::coerce::narrowDoubleToSingleIf(createLike(x, ValueType::DOUBLE, mr), wantSingle, mr);
    if (n == 0 && dim == 0 && dtype == stem::signal::DctType::Type2 && !(x.dims().rows() > 1u && x.dims().cols() > 1u)) {
        Value out = createLike(x, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto xv = coerce::viewDouble(x, scratch);
        keel::MutArrayRef<keel::f64> dst(out.dataMut<keel::f64>(), out.numel());
        if (inverse) keel::discard(stem::signal::idct(xv, dst, scratch.allocator()));
        else         keel::discard(stem::signal::dct(xv, dst, scratch.allocator()));
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    const keel::i32 effDim = (dim != 0) ? dim : ((x.dims().rows() > 1u) ? 1 : 2);
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    const keel::usize nNative = (effDim == 1) ? R : C;
    const keel::usize nOut = (n > 0) ? keel::as<keel::usize>(n) : nNative;
    Value out = (effDim == 1) ? Value::matrix(nOut, C, ValueType::DOUBLE, mr)
                              : Value::matrix(R, nOut, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::discard(stem::signal::dct_batch(
        keel::MatRef<keel::f64>(xv, R, C), nOut, effDim, dtype, inverse,
        keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), out.numel()}, out.dims().rows(), out.dims().cols()),
        scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

stem::signal::FwhtOrdering parseFwhtOrdering(const Value &v, keel::StringRef fn)
{
    if (v.isUnset() || v.isEmpty()) return stem::signal::FwhtOrdering::Sequency;
    const keel::usize idx = argcheck::expectedChoice(v, {"sequency", "hadamard", "dyadic"}, 3, "ordering", fn);
    if (idx == 0u) return stem::signal::FwhtOrdering::Sequency;
    if (idx == 1u) return stem::signal::FwhtOrdering::Hadamard;
    return stem::signal::FwhtOrdering::Dyadic;
}

Value runFwhtCommon(const Value &x, const Value &nArg, const Value &orderingArg,
                    bool forward, keel::StringRef fn, keel::Allocator *mr)
{
    const auto ord = parseFwhtOrdering(orderingArg, fn);
    const auto &d = x.dims();
    if (d.ndim() > 2u)
        throw Error("fwht: input must be a vector or matrix", 0, 0, fn, "", "numkit:fwht:notMatrix");
    if (x.numel() == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);

    const keel::usize nOpt = (!nArg.isUnset() && !nArg.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
              argcheck::expectedReal(nArg, 2, "n", fn), 2, "n", fn))
        : 0u;
    const keel::usize L = (d.rows() == 1u) ? d.cols() : d.rows();
    const keel::usize N = (nOpt == 0u) ? keel::as<keel::usize>(keel::bit_ceil(L)) : nOpt;
    if (nOpt != 0u && !keel::is_power_of_two(nOpt))
        throw Error("fwht: transform length must be a power of 2", 0, 0, fn, "", "numkit:fwht:badLength");

    return transformVecOrCols(
        x, N, mr,
        [&](keel::usize /*c*/, keel::ArrayRef<keel::f64> srcCol,
            keel::MutArrayRef<keel::f64> dstCol, keel::Allocator *sa) {
            if (forward) keel::discard(stem::signal::fwht(srcCol, ord, dstCol, sa));
            else         keel::discard(stem::signal::ifwht(srcCol, ord, dstCol, sa));
        });
}

} // namespace

Value dct(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runDctCommon(x, opts, false, "dct", mr);
}

Value idct(const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runDctCommon(y, opts, true, "idct", mr);
}

Value fwht(const Value &x, const Value &n, const Value &ordering, keel::Allocator *mr)
{
    return runFwhtCommon(x, n, ordering, true, "fwht", mr);
}

Value ifwht(const Value &y, const Value &n, const Value &ordering, keel::Allocator *mr)
{
    return runFwhtCommon(y, n, ordering, false, "ifwht", mr);
}

} // namespace numkit::signal
