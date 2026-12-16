// src/measurements_pulse.cpp — Pulse & transition waveform metrics (IEEE-181).

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

constexpr argcheck::EnumChoice<stem::signal::PulseRegion> kPulseRegion[] = {
    {"postshoot", stem::signal::PulseRegion::Postshoot},
    {"preshoot",  stem::signal::PulseRegion::Preshoot},
};

constexpr argcheck::EnumChoice<stem::signal::PulsePolarity> kPulsePolarity[] = {
    {"positive", stem::signal::PulsePolarity::Positive},
    {"negative", stem::signal::PulsePolarity::Negative},
};

Value colFromArr(keel::ArrayRef<keel::f64> a, keel::Allocator *mr)
{
    if (a.empty()) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    return fromCol(a, mr);
}

void parseFsOrT(const Value *v, keel::usize nx, keel::ArrayRef<keel::f64> &tOut, keel::f64 &fsOut,
                keel::StringRef fn, keel::ArenaTemp &scratch)
{
    if (!v || v->isUnset() || v->isEmpty()) {
        tOut = {};
        fsOut = 0.0;
        return;
    }
    if (!v->isNumeric() || v->isComplex())
        throw Error(keel::format("{}: sample rate Fs or time vector t must be real numeric", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badTime", fn));
    if (v->numel() == 1u) {
        fsOut = v->toScalar();
        if (!keel::is_finite(fsOut) || !(fsOut > 0.0))
            throw Error(keel::format("{}: sample rate Fs must be positive finite", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badFs", fn));
        tOut = {};
        return;
    }
    if (v->numel() != nx || !v->dims().isVector())
        throw Error(keel::format("{}: time vector t must match length of signal x", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badTime", fn));
    tOut = coerce::viewDouble(*v, scratch);
    fsOut = 0.0;
}

void applyStateLevelsOpt(const Value &val, stem::signal::PulseOptions &popts, keel::StringRef fn,
                         keel::ArenaTemp &scratch)
{
    if (val.isUnset() || val.isEmpty()) return;
    argcheck::requireRealFloat(val, fn, "StateLevels", 0);
    if (val.numel() != 2u || !val.dims().isVector())
        throw Error(keel::format("{}: StateLevels must be a 2-element real vector [low high]", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badStateLevels", fn));
    const auto v = coerce::viewDouble(val, scratch);
    if (!keel::is_finite(v[0]) || !keel::is_finite(v[1]) || !(v[0] < v[1]))
        throw Error(keel::format("{}: StateLevels must satisfy low < high", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badStateLevels", fn));
    popts.has_state_levels = true;
    popts.low = v[0];
    popts.high = v[1];
}

void applyPctRefOpt(const Value &val, stem::signal::PulseOptions &popts, keel::StringRef fn,
                    keel::ArenaTemp &scratch)
{
    if (val.isUnset() || val.isEmpty()) return;
    argcheck::requireRealFloat(val, fn, "PercentReferenceLevels", 0);
    if (val.numel() != 2u || !val.dims().isVector())
        throw Error(keel::format("{}: PercentReferenceLevels must be a 2-element vector [low high]", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badPctRef", fn));
    const auto v = coerce::viewDouble(val, scratch);
    if (!keel::is_finite(v[0]) || !keel::is_finite(v[1]) || !(v[0] > 0.0) || !(v[0] < v[1]) || !(v[1] < 100.0))
        throw Error(keel::format("{}: PercentReferenceLevels must satisfy 0 < low < high < 100", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badPctRef", fn));
    popts.pct_low = v[0];
    popts.pct_high = v[1];
}

void evalPulseRiseFallOrSlew(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
                             bool isSlew, bool rising, keel::StringRef fn, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 5u, fn);
    argcheck::requireRealFloat(x, fn, "x", 1);

    argcheck::ArgParser ap(opts, fn, 1u);
    const Value *pos0 = ap.consumePositionalNonText();
    if (!ap.atEnd() && !ap.peek().isText() && !ap.peek().isStruct())
        throw Error(keel::format("{}: too many input arguments", fn),
                    0, 0, fn, "", keel::format("numkit:{}:TooManyInputs", fn));

    stem::signal::PulseOptions popts;
    Value stVal, pctVal;
    ap.parse(
        argcheck::optValue(stVal, "StateLevels"),
        argcheck::optReal(popts.tolerance, "Tolerance", 0.0, 50.0, false, false),
        argcheck::optValue(pctVal, "PercentReferenceLevels"));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::ArrayRef<keel::f64> tv;
    keel::f64 fs = 0.0;
    parseFsOrT(pos0, xv.size(), tv, fs, fn, scratch);
    applyStateLevelsOpt(stVal, popts, fn, scratch);
    applyPctRefOpt(pctVal, popts, fn, scratch);

    const auto res = isSlew
        ? stem::signal::slewrate_ext(xv, tv, fs, popts, scratch.allocator())
        : stem::signal::risetime_ext(xv, tv, fs, rising, popts, scratch.allocator());
    if (!res.is_ok())
        throw Error(keel::format("{}: invalid parameters or signal", fn),
                    0, 0, fn, "", keel::format("numkit:{}:failed", fn));
    outs[0] = colFromArr(res->dur.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = colFromArr(res->lt.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = colFromArr(res->ut.as_ref(), mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(res->ll, mr);
    if (outs.size() > 4u) outs[4] = Value::scalar(res->ul, mr);
}

void evalShoot(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
               bool isOver, keel::StringRef fn, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, fn);
    argcheck::requireRealFloat(x, fn, "x", 1);

    argcheck::ArgParser ap(opts, fn, 1u);
    const Value *pos0 = ap.consumePositionalNonText();
    if (!ap.atEnd() && !ap.peek().isText() && !ap.peek().isStruct())
        throw Error(keel::format("{}: too many input arguments", fn),
                    0, 0, fn, "", keel::format("numkit:{}:TooManyInputs", fn));

    stem::signal::PulseOptions popts;
    Value stVal, pctVal;
    ap.parse(
        argcheck::optValue(stVal, "StateLevels"),
        argcheck::optReal(popts.tolerance, "Tolerance", 0.0, 50.0, false, false),
        argcheck::optValue(pctVal, "PercentReferenceLevels"),
        argcheck::optEnum(popts.region, "Region", kPulseRegion),
        argcheck::optReal(popts.seek_factor, "SeekFactor", 0.0, 1e9, false, true));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::ArrayRef<keel::f64> tv;
    keel::f64 fs = 0.0;
    parseFsOrT(pos0, xv.size(), tv, fs, fn, scratch);
    applyStateLevelsOpt(stVal, popts, fn, scratch);
    applyPctRefOpt(pctVal, popts, fn, scratch);

    const auto res = isOver
        ? stem::signal::overshoot_ext(xv, tv, fs, popts, scratch.allocator())
        : stem::signal::undershoot_ext(xv, tv, fs, popts, scratch.allocator());
    if (!res.is_ok())
        throw Error(keel::format("{}: invalid parameters or signal", fn),
                    0, 0, fn, "", keel::format("numkit:{}:failed", fn));
    outs[0] = colFromArr(res->pct.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = colFromArr(res->lev.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = colFromArr(res->inst.as_ref(), mr);
}

void evalPulseTiming(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
                     stem::signal::PulseTimingKind kind, keel::usize maxOuts, keel::StringRef fn,
                     keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), maxOuts, fn);
    argcheck::requireRealFloat(x, fn, "x", 1);

    argcheck::ArgParser ap(opts, fn, 1u);
    const Value *pos0 = ap.consumePositionalNonText();
    if (!ap.atEnd() && !ap.peek().isText() && !ap.peek().isStruct())
        throw Error(keel::format("{}: too many input arguments", fn),
                    0, 0, fn, "", keel::format("numkit:{}:TooManyInputs", fn));

    stem::signal::PulseOptions popts;
    Value stVal;
    ap.parse(
        argcheck::optValue(stVal, "StateLevels"),
        argcheck::optReal(popts.tolerance, "Tolerance", 0.0, 50.0, false, false),
        argcheck::optReal(popts.mid_pct, "MidPercentReferenceLevel", 0.0, 100.0, false, false),
        argcheck::optEnum(popts.polarity, "Polarity", kPulsePolarity));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::ArrayRef<keel::f64> tv;
    keel::f64 fs = 0.0;
    parseFsOrT(pos0, xv.size(), tv, fs, fn, scratch);
    applyStateLevelsOpt(stVal, popts, fn, scratch);

    const auto res = stem::signal::pulse_timing_ext(xv, tv, fs, kind, popts, scratch.allocator());
    if (!res.is_ok())
        throw Error(keel::format("{}: invalid parameters or signal", fn),
                    0, 0, fn, "", keel::format("numkit:{}:failed", fn));
    outs[0] = colFromArr(res->val.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = colFromArr(res->initcross.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = colFromArr(res->finalcross.as_ref(), mr);
    if (maxOuts == 4u) {
        if (outs.size() > 3u) outs[3] = Value::scalar(res->midlev, mr);
    } else {
        if (outs.size() > 3u) outs[3] = colFromArr(res->nextcross.as_ref(), mr);
        if (outs.size() > 4u) outs[4] = Value::scalar(res->midlev, mr);
    }
}

} // namespace

void statelevels(const Value &x, const Value &nbinsArg, const Value &methodArg, const Value &boundsArg,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "statelevels");
    argcheck::requireRealFloat(x, "statelevels", "x", 1);

    const keel::i32 nbins = (!nbinsArg.isUnset() && !nbinsArg.isEmpty())
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(nbinsArg, 2, "nbins", "statelevels"), 2, "nbins", "statelevels")
        : 100;

    stem::signal::StateLevelMethod method = stem::signal::StateLevelMethod::Mode;
    if (!methodArg.isUnset() && !methodArg.isEmpty()) {
        if (!methodArg.isText())
            throw Error("statelevels: METHOD must be 'mode' or 'mean'", 0, 0, "statelevels", "", "numkit:statelevels:badMethod");
        const auto mStr = methodArg.toString();
        if (mStr.equals_ignore_ascii_case("mode")) method = stem::signal::StateLevelMethod::Mode;
        else if (mStr.equals_ignore_ascii_case("mean")) method = stem::signal::StateLevelMethod::Mean;
        else throw Error("statelevels: unknown method; expected 'mode' or 'mean'", 0, 0, "statelevels", "", "numkit:statelevels:badMethod");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    bool hasBounds = false;
    keel::f64 bLo = 0.0, bHi = 0.0;
    if (!boundsArg.isUnset() && !boundsArg.isEmpty()) {
        argcheck::requireRealFloat(boundsArg, "statelevels", "bounds", 4);
        if (boundsArg.numel() != 2u || !boundsArg.dims().isVector())
            throw Error("statelevels: BOUNDS must be a 2-element real vector", 0, 0, "statelevels", "", "numkit:statelevels:badBounds");
        const auto bv = coerce::viewDouble(boundsArg, scratch);
        bLo = bv[0];
        bHi = bv[1];
        hasBounds = true;
    }

    const auto xv = coerce::viewDouble(x, scratch);
    const auto res = stem::signal::statelevels_ext(xv, nbins, method, hasBounds, bLo, bHi, scratch.allocator());
    if (!res.is_ok())
        throw Error("statelevels: invalid input arguments", 0, 0, "statelevels", "", "numkit:statelevels:failed");

    Value lvOut = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    lvOut.dataMut<keel::f64>()[0] = res->levels.low;
    lvOut.dataMut<keel::f64>()[1] = res->levels.high;
    outs[0] = keel::move(lvOut);
    if (outs.size() > 1u) outs[1] = colFromArr(res->hist.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = colFromArr(res->binlevels.as_ref(), mr);
}

void midcross(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "midcross");
    argcheck::requireRealFloat(x, "midcross", "x", 1);

    argcheck::ArgParser ap(opts, "midcross", 1u);
    const Value *pos0 = ap.consumePositionalNonText();
    if (!ap.atEnd() && !ap.peek().isText() && !ap.peek().isStruct())
        throw Error("midcross: too many input arguments", 0, 0, "midcross", "", "numkit:midcross:TooManyInputs");

    stem::signal::PulseOptions popts;
    Value stVal;
    ap.parse(
        argcheck::optValue(stVal, "StateLevels"),
        argcheck::optReal(popts.tolerance, "Tolerance", 0.0, 50.0, false, false),
        argcheck::optReal(popts.mid_pct, "MidPercentReferenceLevel", 0.0, 100.0, false, false));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::ArrayRef<keel::f64> tv;
    keel::f64 fs = 0.0;
    parseFsOrT(pos0, xv.size(), tv, fs, "midcross", scratch);
    applyStateLevelsOpt(stVal, popts, "midcross", scratch);

    const auto res = stem::signal::midcross_ext(xv, tv, fs, popts, scratch.allocator());
    if (!res.is_ok())
        throw Error("midcross: invalid parameters or signal", 0, 0, "midcross", "", "numkit:midcross:failed");
    outs[0] = colFromArr(res->crossings.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res->midlev, mr);
}

void risetime(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalPulseRiseFallOrSlew(x, opts, outs, false, true, "risetime", mr);
}

void falltime(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalPulseRiseFallOrSlew(x, opts, outs, false, false, "falltime", mr);
}

void slewrate(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalPulseRiseFallOrSlew(x, opts, outs, true, true, "slewrate", mr);
}

void overshoot(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalShoot(x, opts, outs, true, "overshoot", mr);
}

void undershoot(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalShoot(x, opts, outs, false, "undershoot", mr);
}

void settlingtime(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "settlingtime");
    argcheck::requireRealFloat(x, "settlingtime", "x", 1);

    argcheck::ArgParser ap(opts, "settlingtime", 1u);
    const Value *pos0 = ap.consumePositionalNonText();
    const Value *pos1 = ap.consumePositionalNonText();
    if (!pos0 || (!ap.atEnd() && !ap.peek().isText() && !ap.peek().isStruct()))
        throw Error("settlingtime: expected settlingtime(x, [Fs|t,] d, ...)", 0, 0, "settlingtime", "", "numkit:settlingtime:arity");

    const Value *timeVal = pos1 ? pos0 : nullptr;
    const Value *dVal = pos1 ? pos1 : pos0;
    const keel::f64 d = argcheck::expectedReal(*dVal, pos1 ? 3 : 2, "d", "settlingtime");
    argcheck::expectedPositive(d, pos1 ? 3 : 2, "d", "settlingtime");

    stem::signal::PulseOptions popts;
    Value stVal;
    ap.parse(
        argcheck::optValue(stVal, "StateLevels"),
        argcheck::optReal(popts.tolerance, "Tolerance", 0.0, 50.0, false, false),
        argcheck::optReal(popts.mid_pct, "MidPercentReferenceLevel", 0.0, 100.0, false, false));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::ArrayRef<keel::f64> tv;
    keel::f64 fs = 0.0;
    parseFsOrT(timeVal, xv.size(), tv, fs, "settlingtime", scratch);
    applyStateLevelsOpt(stVal, popts, "settlingtime", scratch);

    const auto res = stem::signal::settlingtime_ext(xv, tv, fs, d, popts, scratch.allocator());
    if (!res.is_ok())
        throw Error("settlingtime: invalid parameters or signal", 0, 0, "settlingtime", "", "numkit:settlingtime:failed");
    outs[0] = colFromArr(res->s.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = colFromArr(res->slev.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = colFromArr(res->sinst.as_ref(), mr);
}

void pulsewidth(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalPulseTiming(x, opts, outs, stem::signal::PulseTimingKind::Width, 4u, "pulsewidth", mr);
}

void pulseperiod(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalPulseTiming(x, opts, outs, stem::signal::PulseTimingKind::Period, 5u, "pulseperiod", mr);
}

void pulsesep(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalPulseTiming(x, opts, outs, stem::signal::PulseTimingKind::Sep, 5u, "pulsesep", mr);
}

void dutycycle(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    evalPulseTiming(x, opts, outs, stem::signal::PulseTimingKind::DutyCycle, 5u, "dutycycle", mr);
}

} // namespace numkit::signal
