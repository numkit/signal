// src/measurements_peaks_db.cpp — Peak detection & decibel conversions (findpeaks, db, db2mag, mag2db, db2pow, pow2db).

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

template <typename FnReal, typename FnCplx>
Value mapDbTransform(const Value &x, FnReal &&fnReal, FnCplx &&fnCplx, keel::Allocator *mr)
{
    Value out = ops::createLike(x, ValueType::DOUBLE, mr);
    const keel::usize n = x.numel();
    if (n == 0u) return out;
    keel::MutArrayRef<keel::f64> dst(out.doubleDataMut(), n);
    if (x.isComplex()) {
        fnCplx(keel::ArrayRef<keel::c64>(x.complexData(), n), dst);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        fnReal(x.viewDouble(scratch), dst);
    }
    return out;
}

} // namespace

void findpeaks(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
               keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4u, "findpeaks");
    argcheck::requireRealFloat(y, "findpeaks", "y", 1, argcheck::Attr::None, detail::kInputRealVoice);

    argcheck::ArgParser ap(opts, "findpeaks", 2u);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> locStore(scratch.allocator());
    keel::ArrayRef<keel::f64> locRef;
    bool hasCustomLoc = false;

    const keel::usize n = y.numel();
    if (const Value *second = ap.consumePositionalNonText(); second) {
        if (second->numel() == 1u) {
            const keel::f64 fs = argcheck::expectedReal(*second, 2, "Fs", "findpeaks");
            if (!(fs > 0.0))
                throw Error("findpeaks: sample rate Fs must be positive",
                            0, 0, "findpeaks", "", "numkit:findpeaks:badFs");
            locStore.resize(n);
            stem::signal::lin_grid(0.0, 1.0 / fs, locStore.as_mut_ref());
            locRef = locStore.as_ref();
        } else {
            if (second->numel() != n)
                throw Error("findpeaks: X must have the same length as Y",
                            0, 0, "findpeaks", "", "numkit:findpeaks:badX");
            locRef = second->viewDouble(scratch);
        }
        hasCustomLoc = true;
    }

    stem::signal::PeakOptions kopt;
    static constexpr argcheck::EnumChoice<stem::signal::PeakSort> kSortChoices[] = {
        {"none", stem::signal::PeakSort::None},
        {"ascend", stem::signal::PeakSort::Ascend},
        {"descend", stem::signal::PeakSort::Descend},
    };
    static constexpr argcheck::EnumChoice<stem::signal::PeakWidthRef> kWidthRefChoices[] = {
        {"halfprom", stem::signal::PeakWidthRef::HalfProm},
        {"halfheight", stem::signal::PeakWidthRef::HalfHeight},
    };
    static constexpr argcheck::EnumChoice<keel::i32> kAnnotateChoices[] = {
        {"peaks", 0},
        {"extents", 1},
    };
    keel::i32 annotateDummy = 0;

    ap.unknownTag("unsupportedOpt").parse(
        argcheck::optReal(kopt.min_height, "MinPeakHeight"),
        argcheck::optReal(kopt.threshold, "Threshold"),
        argcheck::optReal(kopt.min_dist, "MinPeakDistance").track(kopt.use_min_dist),
        argcheck::optReal(kopt.min_prom, "MinPeakProminence").track(kopt.use_min_prom),
        argcheck::optInt(kopt.max_peaks, "NPeaks", 1.0),
        argcheck::optEnum(kopt.sort_mode, "SortStr", kSortChoices),
        argcheck::optEnum(kopt.width_ref, "WidthReference", kWidthRefChoices),
        argcheck::optReal(kopt.min_width, "MinPeakWidth").track(kopt.use_width_filter),
        argcheck::optReal(kopt.max_width, "MaxPeakWidth").track(kopt.use_width_filter),
        argcheck::optEnum(annotateDummy, "Annotate", kAnnotateChoices));
    (void)annotateDummy;

    const auto xRef = y.viewDouble(scratch);
    auto resOpt = stem::signal::findpeaks(xRef, locRef, kopt, scratch.allocator());
    const stem::signal::PeakResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::PeakResult(scratch.allocator());

    const keel::usize keepN = res.values.size();
    const bool col = (y.dims().ndim() == 2u && y.dims().dim(0u) > 1u && y.dims().dim(1u) == 1u);
    auto allocVec = [&](keel::usize len) {
        return col ? Value::matrix(len, 1u, ValueType::DOUBLE, mr)
                   : Value::matrix(1u, len, ValueType::DOUBLE, mr);
    };

    Value vals = allocVec(keepN);
    Value locs = allocVec(keepN);
    Value wids = allocVec(keepN);
    Value proms = allocVec(keepN);
    if (keepN > 0u) {
        keel::copy_n(res.values.data(), keepN, vals.doubleDataMut());
        keel::MutArrayRef<keel::f64> locsMut(locs.doubleDataMut(), keepN);
        if (!hasCustomLoc) {
            stem::signal::add_scalar(res.locations.as_ref(), 1.0, locsMut);
        } else {
            keel::copy_n(res.locations.data(), keepN, locs.doubleDataMut());
        }
        keel::copy_n(res.widths.data(), keepN, wids.doubleDataMut());
        keel::copy_n(res.prominences.data(), keepN, proms.doubleDataMut());
    }

    outs[0] = keel::move(vals);
    if (outs.size() > 1u) outs[1] = keel::move(locs);
    if (outs.size() > 2u) outs[2] = keel::move(wids);
    if (outs.size() > 3u) outs[3] = keel::move(proms);
}

Value db(const Value &x, const Value &signaltype, const Value &rVal, keel::Allocator *mr)
{
    keel::String mode = keel::String::from("voltage");
    if (!signaltype.isUnset() && !signaltype.isEmpty()) {
        if (!signaltype.isText())
            throw Error("db: signalType must be 'voltage' or 'power'", 0, 0, "db", "", "numkit:db:badType");
        mode = signaltype.toString();
        mode.to_ascii_lower_in_place();
    }
    const bool isVoltage = (mode == "voltage" || mode.empty());
    if (!isVoltage && mode != "power")
        throw Error("db: signalType must be 'voltage' or 'power'", 0, 0, "db", "", "numkit:db:badType");

    keel::f64 r = 1.0;
    if (!rVal.isUnset() && !rVal.isEmpty()) {
        r = argcheck::expectedReal(rVal, 3, "R", "db");
        if (!keel::is_finite(r) || r <= 0.0)
            throw Error("db: load resistance R must be positive", 0, 0, "db", "", "numkit:db:badResistance");
    }

    Value out = isVoltage
        ? mapDbTransform(
              x,
              [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) {
                  stem::signal::db_voltage(in, dst);
              },
              [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) {
                  stem::signal::db_voltage(in, dst);
              },
              mr)
        : mapDbTransform(
              x,
              [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) {
                  stem::signal::db_power(in, dst);
              },
              [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) {
                  stem::signal::db_power(in, dst);
              },
              mr);

    if (isVoltage && r != 1.0 && out.numel() > 0u) {
        const keel::usize n = out.numel();
        const keel::f64 offset = -10.0 * keel::log10(r);
        stem::signal::add_scalar(keel::ArrayRef<keel::f64>(out.doubleData(), n), offset,
                                 keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    }
    return out;
}

Value db2mag(const Value &ydb, keel::Allocator *mr)
{
    return mapDbTransform(
        ydb,
        [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::db2mag(in, dst); },
        [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::db2mag(in, dst); },
        mr);
}

Value mag2db(const Value &y, keel::Allocator *mr)
{
    return mapDbTransform(
        y,
        [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::mag2db(in, dst); },
        [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::mag2db(in, dst); },
        mr);
}

Value db2pow(const Value &ydb, keel::Allocator *mr)
{
    return mapDbTransform(
        ydb,
        [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::db2pow(in, dst); },
        [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::db2pow(in, dst); },
        mr);
}

Value pow2db(const Value &y, keel::Allocator *mr)
{
    return mapDbTransform(
        y,
        [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::pow2db(in, dst); },
        [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::pow2db(in, dst); },
        mr);
}

} // namespace numkit::signal
