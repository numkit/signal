// src/waveform_generation.cpp — Waveform & pulse generators (chirp, vco, modulate, demod, pulstran, etc.).

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/sys/plugin.hpp>
#include <stem/signal.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

keel::f64 carrierArg(const Value &v, keel::i32 argNum, keel::StringRef name, keel::StringRef fn)
{
    if (v.isText() || v.isCell() || v.isStruct())
        throw Error(keel::format("{}: input {} ({}) must be a real scalar (argument is not numeric)", fn, argNum, name),
                    0, 0, fn, "", keel::format("numkit:{}:{}NotReal", fn, name));
    return argcheck::expectedReal(v, argNum, name, fn);
}

Value vcoImpl(const Value &x, keel::f64 fc, keel::f64 range1, keel::f64 fs, keel::Allocator *mr)
{
    if (fs <= 0.0) throw Error("vco: fs must be positive", 0, 0, "vco", "", "numkit:vco:BadFs");
    const keel::usize n = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (!stem::signal::all_in_closed_range(xv, -1.0, 1.0))
        throw Error("vco: x values must be in [-1, 1]", 0, 0, "vco", "", "numkit:vco:InvalidRange");

    Value out = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    if (n == 0u) return out;
    const bool rowVec = (x.dims().rows() == 1u && x.dims().cols() > 1u);
    const keel::usize r = rowVec ? x.dims().cols() : x.dims().rows();
    const keel::usize c = rowVec ? 1u : x.dims().cols();
    keel::discard(stem::signal::vco(keel::MatRef<keel::f64>(xv, r, c), fc, range1, fs,
                            keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), r * c}, r, c)));
    return out;
}

stem::signal::ModulationMethod parseModMethod(const Value &v, bool allowSsb, keel::StringRef fn)
{
    if (!v.isText())
        throw Error(keel::format("{}: method must be a string", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadMethodType", fn));
    keel::String m = v.toString();
    m.to_ascii_lower_in_place();
    if (m == "am" || m == "amdsb-sc") return stem::signal::ModulationMethod::Am;
    if (m == "amdsb-tc")              return stem::signal::ModulationMethod::AmdsbTc;
    if (m == "fm")                    return stem::signal::ModulationMethod::Fm;
    if (m == "pm")                    return stem::signal::ModulationMethod::Pm;
    if (m == "qam")                   return stem::signal::ModulationMethod::Qam;
    if (allowSsb && m == "amssb")     return stem::signal::ModulationMethod::Amssb;
    throw Error(allowSsb ? "modulate: method must be 'am'/'amdsb-sc'/'amdsb-tc'/'amssb'/'fm'/'pm'/'qam'"
                         : "demod: only am/amdsb-sc/amdsb-tc/fm/pm/qam supported",
                0, 0, fn, "", keel::format("numkit:{}:UnsupportedMethod", fn));
}

struct PulstranCtx {
    PluginContext *ctx;
    const Value *handle;
    Dims tDims;
    keel::ArrayRef<Value> opts;
    keel::Allocator *mr;
};

keel::Error pulstranHandleCb(keel::ArrayRef<keel::f64> shifted, keel::MutArrayRef<keel::f64> pulse, void *opaque)
{
    auto *pc = static_cast<PulstranCtx *>(opaque);
    Value shiftedVal = fromBuffer(pc->tDims, shifted, ValueType::DOUBLE, pc->mr);
    keel::Array<Value> callArgs(1u + pc->opts.size(), Value(), pc->mr);
    callArgs[0] = keel::move(shiftedVal);
    if (!pc->opts.empty()) keel::copy_n(pc->opts.data(), pc->opts.size(), callArgs.data() + 1u);
    Value r = pc->ctx->callFunctionHandle(*pc->handle, callArgs.as_ref());
    if (r.numel() != pulse.size())
        throw Error("pulstran: handle must return a vector of the same length as t",
                    0, 0, "pulstran", "", "numkit:pulstran:badHandleOutput");
    coerce::copyAsDouble(r, pulse);
    return keel::Error::ok();
}

void splitPulstranD(const Value &d, keel::Array<keel::f64> &dArr,
                    keel::ArrayRef<keel::f64> &delays, keel::ArrayRef<keel::f64> &gains,
                    keel::Allocator *alloc)
{
    if (d.isEmpty()) {
        delays = {};
        gains = {};
        return;
    }
    dArr = coerce::toDoubleArray(d, alloc);
    if (d.dims().rows() == 1u || d.dims().cols() == 1u) {
        delays = dArr.as_ref();
        gains = {};
        return;
    }
    if (d.dims().ndim() == 2 && d.dims().cols() == 2u) {
        const keel::usize m = d.dims().rows();
        delays = dArr.as_ref().slice(0u, m);
        gains = dArr.as_ref().slice(m, m);
        return;
    }
    throw Error("pulstran: d must be a vector or M-by-2 matrix [delays, gains]",
                0, 0, "pulstran", "", "numkit:pulstran:badD");
}

Value buildModTimeAxis(keel::usize len, bool isRow, keel::f64 fs, keel::Allocator *mr)
{
    Value tv = isRow ? Value::matrix(1u, len, ValueType::DOUBLE, mr)
                     : Value::matrix(len, 1u, ValueType::DOUBLE, mr);
    if (len > 0u) stem::signal::lin_grid(0.0, 1.0 / fs, {tv.dataMut<keel::f64>(), len});
    return tv;
}

} // namespace

Value chirp(const Value &t, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 8u, "chirp");
    const keel::f64 f0 = (!opts.empty() && !opts[0].isEmpty()) ? opts[0].toScalar() : 0.0;
    const keel::f64 t1 = (opts.size() >= 2u && !opts[1].isEmpty()) ? opts[1].toScalar() : 1.0;
    const keel::f64 f1 = (opts.size() >= 3u && !opts[2].isEmpty()) ? opts[2].toScalar() : 100.0;
    if (t1 <= 0.0) throw Error("chirp: t1 must be positive", 0, 0, "chirp", "", "numkit:chirp:badT1");

    keel::String method = keel::String::from("linear");
    if (opts.size() >= 4u && !opts[3].isEmpty()) {
        if (!opts[3].isText())
            throw Error("chirp: method must be a string", 0, 0, "chirp", "", "numkit:chirp:badMethodType");
        method = opts[3].toString();
    }
    const keel::f64 phi = (opts.size() >= 5u && !opts[4].isEmpty()) ? opts[4].toScalar() : 0.0;
    keel::String shape;
    if (opts.size() >= 6u && !opts[5].isEmpty()) {
        if (!opts[5].isText())
            throw Error("chirp: shape must be a string", 0, 0, "chirp", "", "numkit:chirp:badShapeType");
        shape = opts[5].toString();
    }

    method.to_ascii_lower_in_place();
    stem::signal::ChirpMethod mode;
    if      (method.empty() || keel::StringRef("linear").starts_with(method) || method == "li") mode = stem::signal::ChirpMethod::Linear;
    else if (keel::StringRef("quadratic").starts_with(method) || method == "q")               mode = stem::signal::ChirpMethod::Quadratic;
    else if (keel::StringRef("logarithmic").starts_with(method) || method == "lo")            mode = stem::signal::ChirpMethod::Logarithmic;
    else throw Error("chirp: method must be 'linear', 'quadratic', or 'logarithmic'",
                     0, 0, "chirp", "", "numkit:chirp:badMethod");

    if (mode == stem::signal::ChirpMethod::Logarithmic) {
        if (f0 <= 0.0 || f1 <= 0.0 || f0 == f1)
            throw Error("chirp: 'logarithmic' requires positive distinct f0 and f1",
                        0, 0, "chirp", "", "numkit:chirp:badFreq");
    }

    stem::signal::ChirpQuadShape qshape = stem::signal::ChirpQuadShape::Default;
    if (mode == stem::signal::ChirpMethod::Quadratic) {
        shape.to_ascii_lower_in_place();
        if (!shape.empty()) {
            if      (keel::StringRef("convex").starts_with(shape))  qshape = stem::signal::ChirpQuadShape::Convex;
            else if (keel::StringRef("concave").starts_with(shape)) qshape = stem::signal::ChirpQuadShape::Concave;
            else throw Error("chirp: shape must be 'convex' or 'concave'", 0, 0, "chirp", "", "numkit:chirp:badShape");
        }
    }

    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(t, scratch);
    keel::discard(stem::signal::chirp(tv, f0, t1, f1, mode, phi, qshape, {out.dataMut<keel::f64>(), tv.size()}));
    return out;
}

Value vco(const Value &x, const Value &fcOrRange, const Value &fsArg, keel::Allocator *mr)
{
    const keel::f64 fs = (!fsArg.isUnset() && !fsArg.isEmpty()) ? fsArg.toScalar() : 1.0;
    if (fcOrRange.isUnset() || fcOrRange.isEmpty())
        return vcoImpl(x, fs / 4.0, 0.25 * keel::kTau, fs, mr);
    if (!fcOrRange.isNumeric() || fcOrRange.isComplex())
        throw Error("vco: range must be a real numeric scalar Fc or 2-element vector [Fmin Fmax]",
                    0, 0, "vco", "", "numkit:vco:BadRange");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = coerce::viewDouble(fcOrRange, scratch);
    if (rv.size() == 1u) {
        if (!keel::is_finite(rv[0])) throw Error("vco: range must be finite", 0, 0, "vco", "", "numkit:vco:BadRange");
        return vcoImpl(x, rv[0], (rv[0] / fs) * keel::kTau, fs, mr);
    }
    if (rv.size() == 2u) {
        if (!keel::is_finite(rv[0]) || !keel::is_finite(rv[1]))
            throw Error("vco: range must be finite", 0, 0, "vco", "", "numkit:vco:BadRange");
        const keel::f64 fc = 0.5 * (rv[0] + rv[1]);
        return vcoImpl(x, fc, ((rv[1] - fc) / fs) * keel::kTau, fs, mr);
    }
    throw Error("vco: range must be scalar Fc or [Fmin Fmax]", 0, 0, "vco", "", "numkit:vco:BadRange");
}

void modulate(const Value &x, const Value &fcArg, const Value &fsArg,
              const Value &methodArg, const Value &opt,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "modulate");
    const keel::f64 fc = carrierArg(fcArg, 2, "Fc", "modulate");
    const keel::f64 fs = carrierArg(fsArg, 3, "Fs", "modulate");
    const auto km = (methodArg.isUnset() || methodArg.isEmpty())
        ? stem::signal::ModulationMethod::Am
        : parseModMethod(methodArg, true, "modulate");
    if (!isFloatType(x.type()))
        argcheck::requireFloat(x, "modulate");
    const bool xSingle = (x.type() == ValueType::SINGLE);
    if (fs <= 0.0) throw Error("modulate: Fs must be positive", 0, 0, "modulate", "", "numkit:modulate:BadFs");
    if (km == stem::signal::ModulationMethod::Qam && (opt.isUnset() || opt.isEmpty()))
        throw Error("modulate: 'qam' requires quadrature signal x2 as 5th argument",
                    0, 0, "modulate", "", "numkit:modulate:QamMissingOpt");
    if (x.numel() == 0u) {
        outs[0] = Value::matrix(0u, 0u, xSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    const bool isRow = (x.dims().rows() == 1u && x.dims().cols() > 1u);
    const keel::usize len = isRow ? x.dims().cols() : x.dims().rows();
    const keel::usize cols = isRow ? 1u : x.dims().cols();
    Value out = isRow ? Value::matrix(1u, len, ValueType::DOUBLE, mr) : Value::matrix(len, cols, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (km == stem::signal::ModulationMethod::Qam) {
        argcheck::requireRealFloat(opt, "modulate", "x2", 5);
        if (opt.dims() != x.dims())
            throw Error("modulate: 'qam' quadrature signal must have same dimensions as x",
                        0, 0, "modulate", "", "numkit:modulate:QamSizeMismatch");
        keel::discard(stem::signal::modulate_qam(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), len, cols),
            keel::MatRef<keel::f64>(coerce::viewDouble(opt, scratch), len, cols),
            fc, fs, keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), len * cols}, len, cols)));
    } else {
        const keel::Optional<keel::f64> optScalar =
            (opt.isUnset() || opt.isEmpty()) ? keel::kNullOpt : keel::Optional<keel::f64>(opt.toScalar());
        keel::discard(stem::signal::modulate(keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), len, cols),
                                     fc, fs, km, optScalar,
                                     keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), len * cols}, len, cols),
                                     scratch.allocator()));
    }
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(out), xSingle, mr);
    if (outs.size() > 1u) outs[1] = buildModTimeAxis(len, isRow, fs, mr);
}

void demod(const Value &y, const Value &fcArg, const Value &fsArg,
           const Value &methodArg, const Value &opt,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "demod");
    const keel::f64 fc = carrierArg(fcArg, 2, "Fc", "demod");
    const keel::f64 fs = carrierArg(fsArg, 3, "Fs", "demod");
    const auto km = (methodArg.isUnset() || methodArg.isEmpty())
        ? stem::signal::ModulationMethod::Am
        : parseModMethod(methodArg, false, "demod");
    if (km != stem::signal::ModulationMethod::Qam && outs.size() > 1u)
        throw Error("demod: two outputs are only supported for 'qam'",
                    0, 0, "demod", "", "numkit:demod:tooManyOutputs");
    if (!isFloatType(y.type()))
        argcheck::requireFloat(y, "demod");
    const bool ySingle = (y.type() == ValueType::SINGLE);
    if (fs <= 0.0) throw Error("demod: Fs must be positive", 0, 0, "demod", "", "numkit:demod:BadFs");
    if (y.numel() == 0u) {
        outs[0] = Value::matrix(0u, 0u, ySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 0u, ySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        return;
    }

    const bool isRow = (y.dims().rows() == 1u && y.dims().cols() > 1u);
    const keel::usize len = isRow ? y.dims().cols() : y.dims().rows();
    const keel::usize cols = isRow ? 1u : y.dims().cols();
    Value out1 = isRow ? Value::matrix(1u, len, ValueType::DOUBLE, mr) : Value::matrix(len, cols, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (km == stem::signal::ModulationMethod::Qam) {
        Value out2 = (outs.size() > 1u)
            ? (isRow ? Value::matrix(1u, len, ValueType::DOUBLE, mr) : Value::matrix(len, cols, ValueType::DOUBLE, mr))
            : Value();
        keel::MutMatRef<keel::f64> o2Ref = (outs.size() > 1u)
            ? keel::MutMatRef<keel::f64>({out2.dataMut<keel::f64>(), len * cols}, len, cols)
            : keel::MutMatRef<keel::f64>{};
        keel::discard(stem::signal::demod_qam(
            keel::MatRef<keel::f64>(coerce::viewDouble(y, scratch), len, cols), fc, fs,
            keel::MutMatRef<keel::f64>({out1.dataMut<keel::f64>(), len * cols}, len, cols),
            o2Ref, scratch.allocator()));
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(out1), ySingle, mr);
        if (outs.size() > 1u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(keel::move(out2), ySingle, mr);
        return;
    }
    const keel::Optional<keel::f64> optScalar =
        (opt.isUnset() || opt.isEmpty()) ? keel::kNullOpt : keel::Optional<keel::f64>(opt.toScalar());
    keel::discard(stem::signal::demod(keel::MatRef<keel::f64>(coerce::viewDouble(y, scratch), len, cols),
                              fc, fs, km, optScalar,
                              keel::MutMatRef<keel::f64>({out1.dataMut<keel::f64>(), len * cols}, len, cols),
                              scratch.allocator()));
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(out1), ySingle, mr);
}

Value rectpuls(const Value &t, const Value &wArg, keel::Allocator *mr)
{
    const keel::f64 w = (!wArg.isUnset() && !wArg.isEmpty()) ? wArg.toScalar() : 1.0;
    if (w <= 0.0) throw Error("rectpuls: width w must be positive", 0, 0, "rectpuls", "", "numkit:rectpuls:badWidth");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(t, scratch);
    keel::discard(stem::signal::rectpuls(tv, w, {out.dataMut<keel::f64>(), tv.size()}));
    return out;
}

Value tripuls(const Value &t, const Value &wArg, const Value &sArg, keel::Allocator *mr)
{
    const keel::f64 w = (!wArg.isUnset() && !wArg.isEmpty()) ? argcheck::expectedReal(wArg, 2, "w", "tripuls") : 1.0;
    const keel::f64 s = (!sArg.isUnset() && !sArg.isEmpty()) ? argcheck::expectedReal(sArg, 3, "s", "tripuls") : 0.0;
    if (!keel::is_finite(w) || !(w > 0.0))
        throw Error("tripuls: width w must be positive", 0, 0, "tripuls", "", "numkit:tripuls:badWidth");
    if (!keel::is_finite(s) || !(s >= -1.0 && s <= 1.0))
        throw Error("tripuls: skew s must be in [-1, 1]", 0, 0, "tripuls", "", "numkit:tripuls:badSkew");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(t, scratch);
    keel::discard(stem::signal::tripuls(tv, w, s, {out.dataMut<keel::f64>(), tv.size()}));
    return out;
}

void gauspuls(const Value &t, const Value &fcArg, const Value &bwArg,
              const Value &bwrArg, const Value &tpeArg,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3u, "gauspuls");
    const keel::f64 fc = (!fcArg.isUnset() && !fcArg.isEmpty()) ? argcheck::expectedReal(fcArg, 2, "fc", "gauspuls") : 1000.0;
    const keel::f64 bw = (!bwArg.isUnset() && !bwArg.isEmpty()) ? argcheck::expectedReal(bwArg, 3, "bw", "gauspuls") : 0.5;
    const keel::f64 bwr = (!bwrArg.isUnset() && !bwrArg.isEmpty()) ? argcheck::expectedReal(bwrArg, 4, "bwr", "gauspuls") : -6.0;
    const keel::f64 tpe = (!tpeArg.isUnset() && !tpeArg.isEmpty()) ? argcheck::expectedReal(tpeArg, 5, "tpe", "gauspuls") : -60.0;
    if (!keel::is_finite(fc) || fc <= 0.0 || !keel::is_finite(bw) || bw <= 0.0 ||
        !keel::is_finite(bwr) || !(bwr < 0.0) || !keel::is_finite(tpe) || !(tpe < 0.0))
        throw Error("gauspuls: invalid fc/bw/bwr/tpe parameters", 0, 0, "gauspuls", "", "numkit:gauspuls:badArg");

    if (t.isText()) {
        if (argcheck::expectedChoice(t, {"cutoff"}, 1, "option", "gauspuls") == 0u) {
            argcheck::checkNargout(outs.size(), 1u, "gauspuls");
            outs[0] = Value::scalar(*stem::signal::gauspuls_cutoff(fc, bw, bwr, tpe), mr);
            return;
        }
    }

    Value yi = createLike(t, ValueType::DOUBLE, mr);
    Value yq = (outs.size() > 1u) ? createLike(t, ValueType::DOUBLE, mr) : Value();
    Value ye = (outs.size() > 2u) ? createLike(t, ValueType::DOUBLE, mr) : Value();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(t, scratch);
    const keel::usize n = tv.size();
    keel::discard(stem::signal::gauspuls(
        tv, fc, bw, bwr, {yi.dataMut<keel::f64>(), n},
        (outs.size() > 1u) ? keel::MutArrayRef<keel::f64>{yq.dataMut<keel::f64>(), n} : keel::MutArrayRef<keel::f64>{},
        (outs.size() > 2u) ? keel::MutArrayRef<keel::f64>{ye.dataMut<keel::f64>(), n} : keel::MutArrayRef<keel::f64>{}));
    outs[0] = keel::move(yi);
    if (outs.size() > 1u) outs[1] = keel::move(yq);
    if (outs.size() > 2u) outs[2] = keel::move(ye);
}

Value pulstran(const Value &t, const Value &d, const Value &func,
               keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    argcheck::requireNumericOrLogical(t, "pulstran", "t", 1);
    argcheck::requireNumericOrLogical(d, "pulstran", "d", 2);
    if (t.isComplex() || d.isComplex())
        throw Error("pulstran: time/delay vectors must be real numeric", 0, 0, "pulstran", "", "numkit:pulstran:tType");
    keel::Array<keel::f64> dArr(scratch.allocator());
    keel::ArrayRef<keel::f64> delays, gains;
    splitPulstranD(d, dArr, delays, gains, scratch.allocator());

    if (func.isFuncHandle()) {
        PluginContext::requireContext(ctx, "pulstran", mr);
        const auto tv = coerce::viewDouble(t, scratch);
        Value out = createLike(t, ValueType::DOUBLE, mr);
        PulstranCtx pc{ctx, &func, t.dims(), opts, mr};
        const keel::Error err = stem::signal::pulstran_eval_ext(
            tv, delays, gains, &pulstranHandleCb, &pc,
            {out.dataMut<keel::f64>(), tv.size()}, scratch.allocator());
        if (!err.is_ok())
            throw Error("pulstran: callback evaluation failed", 0, 0, "pulstran", "", "numkit:pulstran:failed");
        return out;
    }

    if (!func.isText())
        throw Error("pulstran: 3rd argument must be a string name or a function handle",
                    0, 0, "pulstran", "", "numkit:pulstran:fnType");
    keel::String lower = func.toString();
    lower.to_ascii_lower_in_place();
    stem::signal::PulstranKind kind;
    keel::f64 dfltP1 = 1.0, dfltP2 = 0.0, dfltP3 = -6.0;
    if (lower == "rectpuls") { kind = stem::signal::PulstranKind::Rectpuls; }
    else if (lower == "tripuls") { kind = stem::signal::PulstranKind::Tripuls; }
    else if (lower == "gauspuls") { kind = stem::signal::PulstranKind::Gauspuls; dfltP1 = 1000.0; dfltP2 = 0.5; }
    else throw Error(keel::format("pulstran: unsupported pulse function '{}'", func.toString()),
                     0, 0, "pulstran", "", "numkit:pulstran:fnUnsupported");

    const keel::f64 p1 = (!opts.empty() && !opts[0].isEmpty()) ? opts[0].toScalar() : dfltP1;
    const keel::f64 p2 = (opts.size() >= 2u && !opts[1].isEmpty()) ? opts[1].toScalar() : dfltP2;
    const keel::f64 p3 = (opts.size() >= 3u && !opts[2].isEmpty()) ? opts[2].toScalar() : dfltP3;
    Value out = createLike(t, ValueType::DOUBLE, mr);
    const auto tv = coerce::viewDouble(t, scratch);
    const keel::Error err = stem::signal::pulstran_builtin_ext(
        tv, delays, gains, kind, p1, p2, p3, {out.dataMut<keel::f64>(), tv.size()});
    if (!err.is_ok())
        throw Error("pulstran: invalid pulse parameters", 0, 0, "pulstran", "", "numkit:pulstran:badArg");
    return out;
}

Value square(const Value &t, const Value &dutyArg, keel::Allocator *mr)
{
    const keel::f64 duty = (!dutyArg.isUnset() && !dutyArg.isEmpty()) ? dutyArg.toScalar() : 50.0;
    if (duty < 0.0 || duty > 100.0) throw Error("square: duty cycle must be in [0, 100]", 0, 0, "square", "", "numkit:square:badDuty");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(t, scratch);
    keel::discard(stem::signal::square(tv, duty, {out.dataMut<keel::f64>(), tv.size()}));
    return out;
}

Value sawtooth(const Value &t, const Value &xmaxArg, keel::Allocator *mr)
{
    const keel::f64 xmax = (!xmaxArg.isUnset() && !xmaxArg.isEmpty()) ? xmaxArg.toScalar() : 1.0;
    if (xmax < 0.0 || xmax > 1.0) throw Error("sawtooth: width must be in [0, 1]", 0, 0, "sawtooth", "", "numkit:sawtooth:badWidth");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(t, scratch);
    keel::discard(stem::signal::sawtooth(tv, xmax, {out.dataMut<keel::f64>(), tv.size()}));
    return out;
}

Value sinc(const Value &x, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.type() == ValueType::SINGLE) {
        Value out = createLike(x, ValueType::SINGLE, mr);
        const auto xv = coerce::viewSingle(x, scratch);
        keel::discard(stem::signal::sinc(xv, {out.dataMut<keel::f32>(), xv.size()}));
        return out;
    }
    if (x.type() == ValueType::COMPLEX) {
        Value out = createLike(x, ValueType::COMPLEX, mr);
        const auto xv = coerce::viewComplex(x, scratch);
        keel::discard(stem::signal::sinc(xv, {out.dataMut<keel::c64>(), xv.size()}));
        return out;
    }
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        Value out = createLike(x, ValueType::COMPLEX_SINGLE, mr);
        const auto xv = coerce::viewComplexSingle(x, scratch);
        keel::discard(stem::signal::sinc(xv, {out.dataMut<keel::c32>(), xv.size()}));
        return out;
    }
    Value out = createLike(x, ValueType::DOUBLE, mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::discard(stem::signal::sinc(xv, {out.dataMut<keel::f64>(), xv.size()}));
    return out;
}

Value gmonopuls(const Value &t, const Value &fcArg, keel::Allocator *mr)
{
    const keel::f64 fc = (!fcArg.isUnset() && !fcArg.isEmpty()) ? argcheck::expectedReal(fcArg, 2, "fc", "gmonopuls") : 1000.0;
    if (!keel::is_finite(fc) || fc <= 0.0)
        throw Error("gmonopuls: fc must be positive", 0, 0, "gmonopuls", "", "numkit:gmonopuls:badFc");
    if (t.isText()) {
        if (argcheck::expectedChoice(t, {"cutoff"}, 1, "option", "gmonopuls") == 0u)
            return Value::scalar(*stem::signal::gmonopuls_cutoff(fc), mr);
    }
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(t, scratch);
    keel::discard(stem::signal::gmonopuls(tv, fc, {out.dataMut<keel::f64>(), tv.size()}));
    return out;
}

Value diric(const Value &x, const Value &nArg, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedInteger(argcheck::expectedReal(nArg, 2, "n", "diric"), 2, "n", "diric");
    if (n < 1) throw Error("diric: n must be a positive integer", 0, 0, "diric", "", "numkit:diric:badN");
    Value out = createLike(x, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::discard(stem::signal::diric(xv, n, {out.dataMut<keel::f64>(), xv.size()}));
    return out;
}

} // namespace numkit::signal
