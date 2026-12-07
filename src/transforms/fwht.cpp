// toolboxes/signal/src/transforms/fwht.cpp
//
// Fast Walsh-Hadamard transform + inverse delegating to stem::signal::fwht / ifwht.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>
#include <numkit/ops/slice_iter.hpp>
#include <numkit/signal/transforms/fwht.hpp>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::signal {

namespace {

keel::usize resolveLen(keel::usize L, keel::usize n) {
    if (n == 0) return keel::as<keel::usize>(keel::bit_ceil(L));
    if (!keel::is_power_of_two(n))
        throw Error("fwht: transform length must be a power of 2",
                     0, 0, "fwht", "", "numkit:fwht:badLength");
    return n;
}

stem::signal::FwhtOrdering parseOrdering(keel::StringRef ordering) {
    if (ordering == "sequency") return stem::signal::FwhtOrdering::Sequency;
    if (ordering == "hadamard") return stem::signal::FwhtOrdering::Hadamard;
    if (ordering == "dyadic")   return stem::signal::FwhtOrdering::Dyadic;
    throw Error("fwht: ordering must be 'sequency', 'hadamard', or 'dyadic'",
                0, 0, "fwht", "", "numkit:fwht:badOrdering");
}

Value runWalshHadamard(const Value &x, keel::usize n,
                       keel::StringRef ordering, bool forward,
                       keel::Allocator *mr) {
    const stem::signal::FwhtOrdering ord = parseOrdering(ordering);
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("fwht: input must be a vector or matrix",
                    0, 0, "fwht", "", "numkit:fwht:notMatrix");
    if (x.numel() == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    const keel::usize L = (d.rows() == 1) ? d.cols() : d.rows();
    const keel::usize N = resolveLen(L, n);

    return ops::transformVecOrCols(
        x, N, mr,
        [&](keel::usize /*c*/, keel::ArrayRef<keel::f64> srcCol,
            keel::MutArrayRef<keel::f64> dstCol, keel::Allocator *sa) {
            if (forward)
                (void)stem::signal::fwht(srcCol, ord, dstCol, sa);
            else
                (void)stem::signal::ifwht(srcCol, ord, dstCol, sa);
        });
}

} // namespace

Value fwht(const Value &x, keel::usize n, keel::StringRef ordering, keel::Allocator *mr) {
    return runWalshHadamard(x, n, ordering, /*forward=*/true, mr);
}

Value ifwht(const Value &y, keel::usize n, keel::StringRef ordering, keel::Allocator *mr) {
    return runWalshHadamard(y, n, ordering, /*forward=*/false, mr);
}

} // namespace numkit::signal
