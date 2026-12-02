// toolboxes/signal/src/measurements/vibration.cpp
//
// envspectrum / tachorpm / rainflow / tsa (delegates numeric kernels to stem::signal).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>
#include <keel/tuple.h>
#include <numkit/signal/measurements/vibration.hpp>

#include <numkit/value/value.hpp>

namespace numkit::signal {

namespace {

keel::Array<keel::f64> readVec(const Value &x, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    keel::Array<keel::f64> v(n, mr);
    for (keel::usize i = 0; i < n; ++i) v[i] = x.elemAsDouble(i);
    return v;
}

Value vecCol(keel::Allocator *mr, keel::ArrayRef<keel::f64> v)
{
    auto out = Value::matrix(v.size(), 1, ValueType::DOUBLE, mr);
    if (!v.empty()) keel::copy_n(v.data(), v.size(), out.doubleDataMut());
    return out;
}

} // anonymous

keel::Tuple<Value, Value>
envspectrum(const Value &x, keel::f64 fs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readVec(x, scratch.allocator());
    const auto res = stem::signal::envspectrum(xv.as_ref(), fs, scratch.allocator());
    if (!res.is_ok()) return keel::make_tuple(vecCol(mr, {}), vecCol(mr, {}));
    return keel::make_tuple(vecCol(mr, res->es.as_ref()), vecCol(mr, res->f.as_ref()));
}

keel::Tuple<Value, Value>
tachorpm(const Value &x, keel::f64 fs, const Value &threshold, keel::i32 ppr, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readVec(x, scratch.allocator());
    const keel::Optional<keel::f64> thr =
        threshold.isEmpty() ? keel::kNullOpt : keel::Optional<keel::f64>(threshold.toScalar());
    const auto res = stem::signal::tachorpm(xv.as_ref(), fs, thr, ppr, scratch.allocator());
    if (!res.is_ok()) return keel::make_tuple(vecCol(mr, {}), vecCol(mr, {}));
    return keel::make_tuple(vecCol(mr, res->rpm.as_ref()), vecCol(mr, res->time.as_ref()));
}

Value rainflow(const Value &x, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readVec(x, scratch.allocator());
    const auto res = stem::signal::rainflow(xv.as_ref(), scratch.allocator());
    const keel::usize rows = res.is_ok() ? res->size() : 0;
    auto out = Value::matrix(rows, 5, ValueType::DOUBLE, mr);
    if (rows == 0) return out;
    const auto &cycles = *res;
    keel::f64 *d = out.doubleDataMut();
    for (keel::usize i = 0; i < rows; ++i) {
        d[i + 0 * rows] = cycles[i].count;
        d[i + 1 * rows] = cycles[i].range;
        d[i + 2 * rows] = cycles[i].mean;
        d[i + 3 * rows] = cycles[i].start_idx;
        d[i + 4 * rows] = cycles[i].end_idx;
    }
    return out;
}

keel::Tuple<Value, Value>
tsa(const Value &x, keel::f64 fs, const Value &rpm, keel::f64 fs_rpm, keel::i32 n_per_rev,
    keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xv = readVec(x, scratch.allocator());
    auto rv = readVec(rpm, scratch.allocator());
    const auto res = stem::signal::tsa(xv.as_ref(), fs, rv.as_ref(), fs_rpm, n_per_rev,
                                       scratch.allocator());
    if (!res.is_ok()) return keel::make_tuple(vecCol(mr, {}), vecCol(mr, {}));
    return keel::make_tuple(vecCol(mr, res->avg.as_ref()), vecCol(mr, res->theta.as_ref()));
}

} // namespace numkit::signal
