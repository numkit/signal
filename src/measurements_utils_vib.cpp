// src/measurements_utils_vib.cpp — Sequence period, ZCR, CUSUM, signal stats & vibration analysis.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>
#include <numkit/value/reductions.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

keel::i32 parseSignalDim(const Value &dimVal, const Value &x, const char *fn)
{
    const keel::i32 dim = (!dimVal.isUnset() && !dimVal.isEmpty()) ? argcheck::dimArg(dimVal, fn) : 0;
    return numkit::resolveDim(x, dim, fn);
}

} // namespace

void seqperiod(const Value &x, const Value &tolVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "seqperiod");
    const keel::f64 tol = (!tolVal.isUnset() && !tolVal.isEmpty()) ? tolVal.toScalar() : 1e-10;
    const keel::usize N = x.numel();
    if (N == 0u) {
        outs[0] = Value::scalar(0.0, mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(0.0, mr);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize period = stem::signal::seqperiod(x.viewDouble(scratch), tol);
    outs[0] = Value::scalar(keel::as<keel::f64>(period), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(keel::as<keel::f64>(N) / keel::as<keel::f64>(period), mr);
}

void zerocrossrate(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "zerocrossrate");
    const keel::f64 level = (!opts.empty() && !opts[0].isUnset() && !opts[0].isEmpty()
                             && !opts[0].isText())
        ? opts[0].toScalar() : 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 rate = 0.0, count = 0.0;
    stem::signal::zerocrossrate(x.viewDouble(scratch), level, &rate, &count);
    outs[0] = Value::scalar(rate, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(count, mr);
}

void cusum(const Value &x, const Value &climitVal, const Value &mshiftVal,
           const Value &tmeanVal, const Value &tdevVal, const Value &opt6,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)opt6;
    argcheck::checkNargout(outs.size(), 4u, "cusum");
    const keel::f64 climit = (!climitVal.isUnset() && !climitVal.isEmpty()) ? climitVal.toScalar() : 5.0;
    const keel::f64 mshift = (!mshiftVal.isUnset() && !mshiftVal.isEmpty()) ? mshiftVal.toScalar() : 1.0;
    const keel::Optional<keel::f64> tmean = (!tmeanVal.isUnset() && !tmeanVal.isEmpty())
        ? keel::Optional<keel::f64>(tmeanVal.toScalar()) : keel::kNullOpt;
    const keel::Optional<keel::f64> tdev = (!tdevVal.isUnset() && !tdevVal.isEmpty())
        ? keel::Optional<keel::f64>(tdevVal.toScalar()) : keel::kNullOpt;

    const keel::usize N = x.numel();
    Value up = Value::matrix(N, N == 0u ? 0u : 1u, ValueType::DOUBLE, mr);
    Value dn = Value::matrix(N, N == 0u ? 0u : 1u, ValueType::DOUBLE, mr);
    keel::i64 iupFirst = -1, iloFirst = -1;
    if (N > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        stem::signal::cusum(
            x.viewDouble(scratch), climit, mshift, tmean, tdev,
            keel::MutArrayRef<keel::f64>(up.doubleDataMut(), N),
            keel::MutArrayRef<keel::f64>(dn.doubleDataMut(), N),
            &iupFirst, &iloFirst);
    }
    outs[0] = (iupFirst > 0) ? Value::scalar(keel::as<keel::f64>(iupFirst), mr)
                             : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if (outs.size() > 1u)
        outs[1] = (iloFirst > 0) ? Value::scalar(keel::as<keel::f64>(iloFirst), mr)
                                 : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if (outs.size() > 2u) outs[2] = keel::move(up);
    if (outs.size() > 3u) outs[3] = keel::move(dn);
}

Value rms(const Value &x, const Value &dim, const Value &nanflag, keel::Allocator *mr)
{
    (void)nanflag;
    return numkit::applyAlongDim(x, parseSignalDim(dim, x, "rms"),
        [](keel::usize, const keel::f64 *slice, keel::usize n) {
            return stem::signal::slice_rms(keel::ArrayRef<keel::f64>(slice, n));
        }, mr);
}

Value rssq(const Value &x, const Value &dim, keel::Allocator *mr)
{
    return numkit::applyAlongDim(x, parseSignalDim(dim, x, "rssq"),
        [](keel::usize, const keel::f64 *slice, keel::usize n) {
            return stem::signal::slice_rssq(keel::ArrayRef<keel::f64>(slice, n));
        }, mr);
}

Value peak2peak(const Value &x, const Value &dim, keel::Allocator *mr)
{
    return numkit::applyAlongDim(x, parseSignalDim(dim, x, "peak2peak"),
        [](keel::usize, const keel::f64 *slice, keel::usize n) {
            return stem::signal::slice_peak2peak(keel::ArrayRef<keel::f64>(slice, n));
        }, mr);
}

Value peak2rms(const Value &x, const Value &dim, keel::Allocator *mr)
{
    return numkit::applyAlongDim(x, parseSignalDim(dim, x, "peak2rms"),
        [](keel::usize, const keel::f64 *slice, keel::usize n) {
            return stem::signal::slice_peak2rms(keel::ArrayRef<keel::f64>(slice, n));
        }, mr);
}

void envspectrum(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 8u, "envspectrum");
    argcheck::checkNargout(outs.size(), 2u, "envspectrum");
    const keel::f64 fs = (!opts.empty() && !opts[0].isUnset() && !opts[0].isEmpty()
                          && !opts[0].isText())
        ? opts[0].toScalar() : 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::envspectrum(x.viewDouble(scratch), fs, scratch.allocator());
    if (!res.is_ok()) {
        outs[0] = Value::fromCol<keel::f64>({}, mr);
        if (outs.size() > 1u) outs[1] = Value::fromCol<keel::f64>({}, mr);
        return;
    }
    outs[0] = Value::fromCol(res->es.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::fromCol(res->f.as_ref(), mr);
}

void tachorpm(const Value &x, const Value &fsVal, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 4u, "tachorpm");
    argcheck::checkNargout(outs.size(), 2u, "tachorpm");
    const keel::f64 fs = argcheck::expectedReal(fsVal, 2, "fs", "tachorpm");
    const keel::Optional<keel::f64> thr = (!opts.empty() && !opts[0].isUnset() && !opts[0].isEmpty())
        ? keel::Optional<keel::f64>(opts[0].toScalar()) : keel::kNullOpt;
    const keel::i32 ppr = (opts.size() >= 2u && !opts[1].isUnset() && !opts[1].isEmpty())
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(opts[1], 4, "ppr", "tachorpm"), 4, "ppr", "tachorpm")
        : 1;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::tachorpm(x.viewDouble(scratch), fs, thr, ppr, scratch.allocator());
    if (!res.is_ok()) {
        outs[0] = Value::fromCol<keel::f64>({}, mr);
        if (outs.size() > 1u) outs[1] = Value::fromCol<keel::f64>({}, mr);
        return;
    }
    outs[0] = Value::fromCol(res->rpm.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::fromCol(res->time.as_ref(), mr);
}

Value rainflow(const Value &c, const Value &fs, const Value &opt, keel::Allocator *mr)
{
    (void)fs;
    (void)opt;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::rainflow(c.viewDouble(scratch), scratch.allocator());
    const keel::usize rows = res.is_ok() ? res->size() : 0u;
    Value out = Value::matrix(rows, 5u, ValueType::DOUBLE, mr);
    if (rows > 0u) {
        stem::signal::rainflow_to_matrix(
            res->as_ref(),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), rows * 5u), rows, 5u));
    }
    return out;
}

void tsa(const Value &x, const Value &fsVal, const Value &tpulse, keel::ArrayRef<Value> opts,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 5u, "tsa");
    argcheck::checkNargout(outs.size(), 2u, "tsa");
    const keel::f64 fs = argcheck::expectedReal(fsVal, 2, "fs", "tsa");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const auto tv = tpulse.viewDouble(scratch);

    if (opts.empty()) {
        keel::Array<keel::f64> avgOut(scratch.allocator()), timeOut(scratch.allocator());
        const auto err = stem::signal::tsa_pulse_times(xv, fs, tv, avgOut, timeOut, scratch.allocator());
        if (err.is_err()) {
            outs[0] = Value::fromCol<keel::f64>({}, mr);
            if (outs.size() > 1u) outs[1] = Value::fromCol<keel::f64>({}, mr);
            return;
        }
        outs[0] = Value::fromCol(avgOut.as_ref(), mr);
        if (outs.size() > 1u) outs[1] = Value::fromCol(timeOut.as_ref(), mr);
        return;
    }

    const keel::f64 fsRpm = argcheck::expectedReal(opts[0], 4, "fs_rpm", "tsa");
    const keel::i32 npr = (opts.size() >= 2u && !opts[1].isUnset() && !opts[1].isEmpty())
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(opts[1], 5, "npr", "tsa"), 5, "npr", "tsa")
        : 1024;
    const auto res = stem::signal::tsa(xv, fs, tv, fsRpm, npr, scratch.allocator());
    if (!res.is_ok()) {
        outs[0] = Value::fromCol<keel::f64>({}, mr);
        if (outs.size() > 1u) outs[1] = Value::fromCol<keel::f64>({}, mr);
        return;
    }
    outs[0] = Value::fromCol(res->avg.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::fromCol(res->theta.as_ref(), mr);
}

} // namespace numkit::signal
