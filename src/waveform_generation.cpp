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

namespace numkit::signal {

namespace {

keel::f64 carrierArg(const Value &v, keel::i32 argNum, const char *name, const char *fn)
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
    const auto xv = x.viewDouble(scratch);
    if (!stem::signal::all_in_closed_range(xv, -1.0, 1.0))
        throw Error("vco: x values must be in [-1, 1]", 0, 0, "vco", "", "numkit:vco:InvalidRange");

    Value out = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    if (n == 0u) return out;
    const bool rowVec = (x.dims().rows() == 1u && x.dims().cols() > 1u);
    const keel::usize r = rowVec ? x.dims().cols() : x.dims().rows();
    const keel::usize c = rowVec ? 1u : x.dims().cols();
    keel::discard(stem::signal::vco(keel::MatRef<keel::f64>(xv, r, c), fc, range1, fs,
                            keel::MutMatRef<keel::f64>({out.doubleDataMut(), r * c}, r, c)));
    return out;
}

stem::signal::ModulationMethod parseModMethod(const Value &v, bool allowSsb, const char *fn)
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
    if (allowSsb && m == "amssb")     return stem::signal::ModulationMethod::Amssb;
    throw Error(allowSsb ? "modulate: method must be 'am'/'amdsb-sc'/'amdsb-tc'/'amssb'/'fm'/'pm'"
                         : "demod: only am/amdsb-sc/amdsb-tc/fm/pm supported (amssb/pwm/ptm/ppm/qam deferred)",
                0, 0, fn, "", keel::format("numkit:{}:UnsupportedMethod", fn));
}

struct PulstranCtx {
    PluginContext *ctx;
    const Value *handle;
    keel::Allocator *mr;
};

keel::Error pulstranHandleCb(keel::ArrayRef<keel::f64> shifted, keel::MutArrayRef<keel::f64> pulse, void *opaque)
{
    auto *pc = static_cast<PulstranCtx *>(opaque);
    Value shiftedVal = Value::fromBuffer(Dims{1u, shifted.size()}, shifted, ValueType::DOUBLE, pc->mr);
    Value r = pc->ctx->callFunctionHandle(*pc->handle, keel::ArrayRef<Value>(&shiftedVal, 1u));
    if (r.numel() != pulse.size())
        throw Error("pulstran: handle must return a vector of the same length as t",
                    0, 0, "pulstran", "", "numkit:pulstran:badHandleOutput");
    r.copyAsDouble(pulse);
    return keel::Error::ok();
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
    const auto tv = t.viewDouble(scratch);
    keel::discard(stem::signal::chirp(tv, f0, t1, f1, mode, phi, qshape, {out.doubleDataMut(), tv.size()}));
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
    const auto rv = fcOrRange.viewDouble(scratch);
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

Value modulate(const Value &x, const Value &fcArg, const Value &fsArg,
               const Value &methodArg, const Value &opt, keel::Allocator *mr)
{
    const keel::f64 fc = carrierArg(fcArg, 2, "Fc", "modulate");
    const keel::f64 fs = carrierArg(fsArg, 3, "Fs", "modulate");
    const auto km = parseModMethod(methodArg, true, "modulate");
    if (!isFloatType(x.type()))
        argcheck::requireFloat(x, "modulate");
    const bool xSingle = (x.type() == ValueType::SINGLE);
    if (fs <= 0.0) throw Error("modulate: Fs must be positive", 0, 0, "modulate", "", "numkit:modulate:BadFs");
    if (x.numel() == 0u) return Value::matrix(0u, 0u, xSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    const bool isRow = (x.dims().rows() == 1u && x.dims().cols() > 1u);
    const keel::usize len = isRow ? x.dims().cols() : x.dims().rows();
    const keel::usize cols = isRow ? 1u : x.dims().cols();
    Value out = isRow ? Value::matrix(1u, len, ValueType::DOUBLE, mr) : Value::matrix(len, cols, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Optional<keel::f64> optScalar =
        (opt.isUnset() || opt.isEmpty()) ? keel::kNullOpt : keel::Optional<keel::f64>(opt.toScalar());
    keel::discard(stem::signal::modulate(keel::MatRef<keel::f64>(x.viewDouble(scratch), len, cols),
                                 fc, fs, km, optScalar,
                                 keel::MutMatRef<keel::f64>({out.doubleDataMut(), len * cols}, len, cols),
                                 scratch.allocator()));
    return numkit::narrowDoubleToSingleIf(keel::move(out), xSingle, mr);
}

Value demod(const Value &y, const Value &fcArg, const Value &fsArg,
            const Value &methodArg, const Value &opt, keel::Allocator *mr)
{
    const keel::f64 fc = carrierArg(fcArg, 2, "Fc", "demod");
    const keel::f64 fs = carrierArg(fsArg, 3, "Fs", "demod");
    const auto km = parseModMethod(methodArg, false, "demod");
    if (!isFloatType(y.type()))
        argcheck::requireFloat(y, "demod");
    const bool ySingle = (y.type() == ValueType::SINGLE);
    if (fs <= 0.0) throw Error("demod: Fs must be positive", 0, 0, "demod", "", "numkit:demod:BadFs");
    if (y.numel() == 0u) return Value::matrix(0u, 0u, ySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    const bool isRow = (y.dims().rows() == 1u && y.dims().cols() > 1u);
    const keel::usize len = isRow ? y.dims().cols() : y.dims().rows();
    const keel::usize cols = isRow ? 1u : y.dims().cols();
    Value out = isRow ? Value::matrix(1u, len, ValueType::DOUBLE, mr) : Value::matrix(len, cols, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Optional<keel::f64> optScalar =
        (opt.isUnset() || opt.isEmpty()) ? keel::kNullOpt : keel::Optional<keel::f64>(opt.toScalar());
    keel::discard(stem::signal::demod(keel::MatRef<keel::f64>(y.viewDouble(scratch), len, cols),
                              fc, fs, km, optScalar,
                              keel::MutMatRef<keel::f64>({out.doubleDataMut(), len * cols}, len, cols),
                              scratch.allocator()));
    return numkit::narrowDoubleToSingleIf(keel::move(out), ySingle, mr);
}

Value rectpuls(const Value &t, const Value &wArg, keel::Allocator *mr)
{
    const keel::f64 w = (!wArg.isUnset() && !wArg.isEmpty()) ? wArg.toScalar() : 1.0;
    if (w <= 0.0) throw Error("rectpuls: width w must be positive", 0, 0, "rectpuls", "", "numkit:rectpuls:badWidth");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = t.viewDouble(scratch);
    keel::discard(stem::signal::rectpuls(tv, w, {out.doubleDataMut(), tv.size()}));
    return out;
}

Value tripuls(const Value &t, const Value &wArg, const Value &sArg, keel::Allocator *mr)
{
    keel::unused(sArg);
    const keel::f64 w = (!wArg.isUnset() && !wArg.isEmpty()) ? wArg.toScalar() : 1.0;
    if (w <= 0.0) throw Error("tripuls: width w must be positive", 0, 0, "tripuls", "", "numkit:tripuls:badWidth");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = t.viewDouble(scratch);
    keel::discard(stem::signal::tripuls(tv, w, {out.doubleDataMut(), tv.size()}));
    return out;
}

Value gauspuls(const Value &t, const Value &fcArg, const Value &bwArg,
               const Value &bwr, const Value &tpe, keel::Allocator *mr)
{
    keel::unused(bwr);
    keel::unused(tpe);
    const keel::f64 fc = (!fcArg.isUnset() && !fcArg.isEmpty()) ? fcArg.toScalar() : 1000.0;
    const keel::f64 bw = (!bwArg.isUnset() && !bwArg.isEmpty()) ? bwArg.toScalar() : 0.5;
    if (fc <= 0.0 || bw <= 0.0)
        throw Error("gauspuls: fc and bw must be positive", 0, 0, "gauspuls", "", "numkit:gauspuls:badArg");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = t.viewDouble(scratch);
    keel::discard(stem::signal::gauspuls(tv, fc, bw, {out.doubleDataMut(), tv.size()}));
    return out;
}

Value pulstran(const Value &t, const Value &d, const Value &func,
               keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (func.isFuncHandle()) {
        PluginContext::requireContext(ctx, "pulstran", mr);
        argcheck::requireNumericOrLogical(t, "pulstran", "t", 1);
        argcheck::requireNumericOrLogical(d, "pulstran", "d", 2);
        if (t.isComplex() || d.isComplex())
            throw Error("pulstran: time/delay vectors must be real numeric", 0, 0, "pulstran", "", "numkit:pulstran:tType");
        const auto tv = t.viewDouble(scratch), dv = d.viewDouble(scratch);
        const bool isRow = (t.dims().rows() == 1u && t.dims().cols() >= 1u);
        Value out = isRow ? Value::matrix(1u, tv.size(), ValueType::DOUBLE, mr)
                          : Value::matrix(tv.size(), 1u, ValueType::DOUBLE, mr);
        PulstranCtx pc{ctx, &func, mr};
        keel::discard(stem::signal::pulstran_eval(tv, dv, &pulstranHandleCb, &pc,
                                          {out.doubleDataMut(), tv.size()}, scratch.allocator()));
        return out;
    }

    if (!func.isText())
        throw Error("pulstran: 3rd argument must be a string name or a function handle",
                    0, 0, "pulstran", "", "numkit:pulstran:fnType");
    keel::String lower = func.toString();
    lower.to_ascii_lower_in_place();
    stem::signal::PulstranKind kind;
    if      (lower == "rectpuls") kind = stem::signal::PulstranKind::Rectpuls;
    else if (lower == "tripuls")  kind = stem::signal::PulstranKind::Tripuls;
    else if (lower == "gauspuls") kind = stem::signal::PulstranKind::Gauspuls;
    else
        throw Error(keel::format("pulstran: unsupported pulse function '{}'", func.toString()),
                    0, 0, "pulstran", "", "numkit:pulstran:fnUnsupported");

    const keel::f64 fcOrW = (!opts.empty() && !opts[0].isEmpty()) ? opts[0].toScalar() : 1.0;
    const keel::f64 bw = (opts.size() >= 2u && !opts[1].isEmpty()) ? opts[1].toScalar() : 0.5;
    Value out = createLike(t, ValueType::DOUBLE, mr);
    const auto tv = t.viewDouble(scratch);
    keel::discard(stem::signal::pulstran_builtin(tv, d.viewDouble(scratch), kind, fcOrW, bw,
                                         {out.doubleDataMut(), tv.size()}));
    return out;
}

Value square(const Value &t, const Value &dutyArg, keel::Allocator *mr)
{
    const keel::f64 duty = (!dutyArg.isUnset() && !dutyArg.isEmpty()) ? dutyArg.toScalar() : 50.0;
    if (duty < 0.0 || duty > 100.0) throw Error("square: duty cycle must be in [0, 100]", 0, 0, "square", "", "numkit:square:badDuty");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = t.viewDouble(scratch);
    keel::discard(stem::signal::square(tv, duty, {out.doubleDataMut(), tv.size()}));
    return out;
}

Value sawtooth(const Value &t, const Value &xmaxArg, keel::Allocator *mr)
{
    const keel::f64 xmax = (!xmaxArg.isUnset() && !xmaxArg.isEmpty()) ? xmaxArg.toScalar() : 1.0;
    if (xmax < 0.0 || xmax > 1.0) throw Error("sawtooth: width must be in [0, 1]", 0, 0, "sawtooth", "", "numkit:sawtooth:badWidth");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = t.viewDouble(scratch);
    keel::discard(stem::signal::sawtooth(tv, xmax, {out.doubleDataMut(), tv.size()}));
    return out;
}

Value sinc(const Value &x, keel::Allocator *mr)
{
    Value out = createLike(x, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    keel::discard(stem::signal::sinc(xv, {out.doubleDataMut(), xv.size()}));
    return out;
}

Value gmonopuls(const Value &t, const Value &fcArg, keel::Allocator *mr)
{
    const keel::f64 fc = (!fcArg.isUnset() && !fcArg.isEmpty()) ? fcArg.toScalar() : 1000.0;
    if (fc <= 0.0) throw Error("gmonopuls: fc must be positive", 0, 0, "gmonopuls", "", "numkit:gmonopuls:badFc");
    Value out = createLike(t, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = t.viewDouble(scratch);
    keel::discard(stem::signal::gmonopuls(tv, fc, {out.doubleDataMut(), tv.size()}));
    return out;
}

Value diric(const Value &x, const Value &nArg, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedInteger(argcheck::expectedReal(nArg, 2, "n", "diric"), 2, "n", "diric");
    if (n < 1) throw Error("diric: n must be a positive integer", 0, 0, "diric", "", "numkit:diric:badN");
    Value out = createLike(x, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    keel::discard(stem::signal::diric(xv, n, {out.doubleDataMut(), xv.size()}));
    return out;
}

} // namespace numkit::signal
