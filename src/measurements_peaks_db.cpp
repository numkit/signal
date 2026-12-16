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
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

template <typename FnReal, typename FnCplx>
Value mapDbTransform(const Value &x, FnReal &&fnReal, FnCplx &&fnCplx, keel::Allocator *mr,
                     keel::f64 addOffset = 0.0)
{
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    Value out = createLike(x, ValueType::DOUBLE, mr);
    const keel::usize n = x.numel();
    if (n > 0u) {
        keel::MutArrayRef<keel::f64> dst(out.dataMut<keel::f64>(), n);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (x.isComplex()) {
            fnCplx(coerce::viewComplex(x, scratch), dst);
        } else {
            fnReal(coerce::viewDouble(x, scratch), dst);
        }
        if (addOffset != 0.0) {
            stem::signal::add_scalar(keel::ArrayRef<keel::f64>(out.data<keel::f64>(), n), addOffset, dst);
        }
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), isSingle, mr);
}

void requireNonNegRealForPower(const Value &x, keel::StringRef fn, keel::StringRef errId, keel::Allocator *mr)
{
    if (!x.isNumeric() || x.isComplex())
        throw Error(keel::format("{}: input must be real non-negative numeric", fn),
                    0, 0, fn, "", errId);
    if (x.isEmpty()) return;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (stem::signal::has_negative(coerce::viewDouble(x, scratch)))
        throw Error(keel::format("{}: power input must be non-negative", fn),
                    0, 0, fn, "", errId);
}

} // namespace

void findpeaks(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
               keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4u, "findpeaks");
    argcheck::requireRealFloat(y, "findpeaks", "y", 1, argcheck::Attr::None, detail::kInputRealVoice);
    if (!y.isEmpty() && !y.dims().isVector())
        throw Error("findpeaks: input Y must be a vector", 0, 0, "findpeaks", "", "numkit:findpeaks:nonVector");

    argcheck::ArgParser ap(opts, "findpeaks", 2u);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> locStore(scratch.allocator());
    keel::ArrayRef<keel::f64> locRef;
    bool hasCustomLoc = false;
    const bool yIsCol = (y.dims().ndim() == 2u && y.dims().dim(0u) > 1u && y.dims().dim(1u) == 1u);
    const bool yIsSingle = (y.type() == ValueType::SINGLE);
    bool locIsCol = yIsCol;
    bool locIsSingle = false;

    const keel::usize n = y.numel();
    if (const Value *second = ap.consumePositionalNonText(); second) {
        locIsSingle = (second->type() == ValueType::SINGLE);
        if (second->numel() == 1u) {
            const keel::f64 fs = argcheck::expectedReal(*second, 2, "Fs", "findpeaks");
            if (!(fs > 0.0))
                throw Error("findpeaks: sample rate Fs must be positive",
                            0, 0, "findpeaks", "", "numkit:findpeaks:badFs");
            locStore.resize(n);
            stem::signal::lin_grid(0.0, 1.0 / fs, locStore.as_mut_ref());
            locRef = locStore.as_ref();
        } else {
            if (!second->dims().isVector() || second->numel() != n)
                throw Error("findpeaks: X must be a vector with the same length as Y",
                            0, 0, "findpeaks", "", "numkit:findpeaks:badX");
            locIsCol = (second->dims().ndim() == 2u && second->dims().dim(0u) > 1u && second->dims().dim(1u) == 1u);
            locRef = coerce::viewDouble(*second, scratch);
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
    keel::unused(annotateDummy);

    const auto xRef = coerce::viewDouble(y, scratch);
    auto resOpt = stem::signal::findpeaks(xRef, locRef, kopt, scratch.allocator());
    const stem::signal::PeakResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::signal::PeakResult(scratch.allocator());

    const keel::usize keepN = res.values.size();
    auto allocVec = [&](bool asCol, keel::usize len) {
        return asCol ? Value::matrix(len, 1u, ValueType::DOUBLE, mr)
                     : Value::matrix(1u, len, ValueType::DOUBLE, mr);
    };

    Value vals = allocVec(yIsCol, keepN);
    Value locs = allocVec(locIsCol, keepN);
    Value wids = allocVec(locIsCol, keepN);
    Value proms = allocVec(yIsCol, keepN);
    if (keepN > 0u) {
        keel::copy_n(res.values.data(), keepN, vals.dataMut<keel::f64>());
        keel::MutArrayRef<keel::f64> locsMut(locs.dataMut<keel::f64>(), keepN);
        if (!hasCustomLoc) {
            stem::signal::add_scalar(res.locations.as_ref(), 1.0, locsMut);
        } else {
            keel::copy_n(res.locations.data(), keepN, locs.dataMut<keel::f64>());
        }
        keel::copy_n(res.widths.data(), keepN, wids.dataMut<keel::f64>());
        keel::copy_n(res.prominences.data(), keepN, proms.dataMut<keel::f64>());
    }

    outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(vals), yIsSingle, mr);
    if (outs.size() > 1u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(keel::move(locs), locIsSingle, mr);
    if (outs.size() > 2u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(keel::move(wids), locIsSingle, mr);
    if (outs.size() > 3u) outs[3] = numkit::coerce::narrowDoubleToSingleIf(keel::move(proms), yIsSingle, mr);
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

    if (!isVoltage) requireNonNegRealForPower(x, "db", "numkit:db:negativePower", mr);
    const keel::f64 offset = (isVoltage && r != 1.0) ? (-10.0 * keel::log10(r)) : 0.0;
    return isVoltage
        ? mapDbTransform(
              x,
              [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) {
                  stem::signal::db_voltage(in, dst);
              },
              [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) {
                  stem::signal::db_voltage(in, dst);
              },
              mr, offset)
        : mapDbTransform(
              x,
              [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) {
                  stem::signal::db_power(in, dst);
              },
              [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) {
                  stem::signal::db_power(in, dst);
              },
              mr);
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
    requireNonNegRealForPower(y, "pow2db", "numkit:pow2db:negativeInput", mr);
    return mapDbTransform(
        y,
        [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::pow2db(in, dst); },
        [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::pow2db(in, dst); },
        mr);
}

} // namespace numkit::signal
