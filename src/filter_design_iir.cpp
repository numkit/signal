// src/filter_design_iir.cpp — butter, cheby1, cheby2, ellip, besself and order estimators.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

keel::i32 extractIirOrder(const Value &v, keel::StringRef fn)
{
    if (!v.isScalar()) {
        const Dims &d = v.dims();
        throw Error(keel::format("{}: filter order N must be a scalar (argument is {}x{}).", fn, d.dim(0), d.dim(1)),
                    0, 0, fn, "", keel::format("numkit:{}:orderNotScalar", fn));
    }
    if (v.isComplex())
        throw Error(keel::format("{}: filter order N must be real (argument is complex).", fn),
                    0, 0, fn, "", keel::format("numkit:{}:orderNotReal", fn));
    const keel::f64 n = v.toScalar();
    if (n != keel::floor(n)) {
        const auto numStr = argcheck::detail::num(n);
        throw Error(keel::format("{}: filter order N must be a positive integer (got {}).", fn, numStr),
                    0, 0, fn, "", keel::format("numkit:{}:orderNotInteger", fn));
    }
    const keel::i32 order = keel::as<keel::i32>(n);
    if (order <= 0)
        throw Error(keel::format("{}: filter order N must be a positive integer (got {}).", fn, order),
                    0, 0, fn, "", keel::format("numkit:{}:orderNotPositive", fn));
    return order;
}

struct IirFlags {
    stem::signal::FilterType ftype = stem::signal::FilterType::Lowpass;
    bool analog = false;
};

void consumeFlag(const Value &v, IirFlags &flags, bool &ftypeSet, keel::StringRef fn)
{
    if (v.isUnset() || v.isEmpty()) return;
    if (!v.isText())
        throw Error(keel::format("{}: invalid option argument", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidFlag", fn));
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s == "s") { flags.analog = true; return; }
    if (s == "low")      { flags.ftype = stem::signal::FilterType::Lowpass;  ftypeSet = true; return; }
    if (s == "high")     { flags.ftype = stem::signal::FilterType::Highpass; ftypeSet = true; return; }
    if (s == "bandpass") { flags.ftype = stem::signal::FilterType::Bandpass; ftypeSet = true; return; }
    if (s == "stop")     { flags.ftype = stem::signal::FilterType::Bandstop; ftypeSet = true; return; }
    throw Error(keel::format("{}: unrecognized option '{}'", fn, s),
                0, 0, fn, "", keel::format("numkit:{}:invalidFlag", fn));
}

IirFlags resolveIirFlags(const Value &wn, const Value &f1, const Value &f2, const Value &f3, keel::StringRef fn)
{
    IirFlags flags;
    bool ftypeSet = false;
    consumeFlag(f1, flags, ftypeSet, fn);
    consumeFlag(f2, flags, ftypeSet, fn);
    consumeFlag(f3, flags, ftypeSet, fn);
    if (!ftypeSet)
        flags.ftype = (wn.numel() == 2u) ? stem::signal::FilterType::Bandpass : stem::signal::FilterType::Lowpass;
    return flags;
}

bool resolveAnalogOrdFlag(const Value &opt)
{
    if (opt.isUnset() || opt.isEmpty() || !opt.isText()) return false;
    keel::String s = opt.toString();
    return s.size() == 1u && (s[0] == 's' || s[0] == 'S');
}

void validateWnSize(stem::signal::FilterType ftype, keel::ArrayRef<keel::f64> wn)
{
    const bool isBand = (ftype == stem::signal::FilterType::Bandpass || ftype == stem::signal::FilterType::Bandstop);
    if (isBand && wn.size() != 2u) throw Error("bandpass/bandstop requires 2-element Wn");
    if (!isBand && wn.size() != 1u) throw Error("lowpass/highpass requires scalar Wn");
}

template <class TfFn, class ZpkFn, class SsFn>
void emitIirDesign(keel::StringRef fn, TfFn &&tfFn, ZpkFn &&zpkFn, SsFn &&ssFn,
                     keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.size() >= 4u) {
        const auto ssRes = ssFn();
        if (!ssRes.is_ok())
            throw Error(keel::format("{}: invalid filter specification", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidSpec", fn));
        const keel::usize n = ssRes->order;
        outs[0] = fromBuffer(Dims{n, n}, ssRes->a.as_ref(), ValueType::DOUBLE, mr);
        outs[1] = fromBuffer(Dims{n, 1u}, ssRes->b.as_ref(), ValueType::DOUBLE, mr);
        outs[2] = fromBuffer(Dims{1u, n}, ssRes->c.as_ref(), ValueType::DOUBLE, mr);
        outs[3] = Value::scalar(ssRes->d, mr);
        return;
    }
    if (outs.size() == 3u) {
        const auto zpkRes = zpkFn();
        if (!zpkRes.is_ok())
            throw Error(keel::format("{}: invalid filter specification", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidSpec", fn));
        outs[0] = zpkRes->z.empty()
            ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
            : detail::realColIfFlat(zpkRes->z.data(), zpkRes->z.size(), mr);
        outs[1] = zpkRes->p.empty()
            ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
            : detail::realColIfFlat(zpkRes->p.data(), zpkRes->p.size(), mr);
        outs[2] = Value::scalar(zpkRes->k, mr);
        return;
    }
    const auto tfRes = tfFn();
    if (!tfRes.is_ok())
        throw Error(keel::format("{}: invalid filter specification", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidSpec", fn));
    if (!outs.empty()) outs[0] = fromRow(tfRes->b.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromRow(tfRes->a.as_ref(), mr);
}

bool isCellOption(const Value &v)
{
    if (v.isUnset() || v.isEmpty() || !v.isText()) return false;
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    return s == "cell";
}

void emitOrderResult(const keel::Result<stem::signal::OrderResult> &res, keel::StringRef fn,
                     keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!res.is_ok())
        throw Error(keel::format("{}: invalid filter specification", fn));
    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(res->order), mr);
    if (outs.size() > 1u) {
        outs[1] = (res->wn_count == 1u)
            ? Value::scalar(res->wn[0], mr)
            : fromRow(keel::ArrayRef<keel::f64>(res->wn.data(), res->wn_count), mr);
    }
}

void validateOrdSpecs(keel::ArrayRef<keel::f64> wp, keel::ArrayRef<keel::f64> ws,
                      keel::f64 rp, keel::f64 rs, keel::StringRef fn)
{
    if (!((wp.size() == 1u && ws.size() == 1u) || (wp.size() == 2u && ws.size() == 2u)))
        throw Error("ord: Wp and Ws must both be scalar or both 2-vectors");
    if (wp.size() == 1u && wp[0] == ws[0])
        throw Error("ord: Wp and Ws must differ");
    if (rp <= 0.0 || rs <= 0.0)
        throw Error(keel::format("{}: Rp, Rs must be positive", fn));
}

} // namespace

void butter(const Value &nArg, const Value &wnArg, const Value &ftypeArg,
            const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = extractIirOrder(nArg, "butter");
    const IirFlags flags = resolveIirFlags(wnArg, ftypeArg, opt1, opt2, "butter");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = coerce::viewDouble(wnArg, scratch);
    validateWnSize(flags.ftype, wn);
    emitIirDesign("butter",
                  [&] { return stem::signal::butter(n, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  [&] { return stem::signal::butter_zpk(n, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  [&] { return stem::signal::butter_ss(n, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  outs, mr);
}

void cheby1(const Value &nArg, const Value &rpArg, const Value &wnArg, const Value &ftypeArg,
            const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = extractIirOrder(nArg, "cheby1");
    const keel::f64 rp = rpArg.toScalar();
    const IirFlags flags = resolveIirFlags(wnArg, ftypeArg, opt1, opt2, "cheby1");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = coerce::viewDouble(wnArg, scratch);
    validateWnSize(flags.ftype, wn);
    emitIirDesign("cheby1",
                  [&] { return stem::signal::cheby1(n, rp, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  [&] { return stem::signal::cheby1_zpk(n, rp, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  [&] { return stem::signal::cheby1_ss(n, rp, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  outs, mr);
}

void cheby2(const Value &nArg, const Value &rsArg, const Value &wnArg, const Value &ftypeArg,
            const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = extractIirOrder(nArg, "cheby2");
    const keel::f64 rs = rsArg.toScalar();
    const IirFlags flags = resolveIirFlags(wnArg, ftypeArg, opt1, opt2, "cheby2");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = coerce::viewDouble(wnArg, scratch);
    validateWnSize(flags.ftype, wn);
    emitIirDesign("cheby2",
                  [&] { return stem::signal::cheby2(n, rs, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  [&] { return stem::signal::cheby2_zpk(n, rs, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  [&] { return stem::signal::cheby2_ss(n, rs, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  outs, mr);
}

void ellip(const Value &nArg, const Value &rpArg, const Value &rsArg, const Value &wnArg,
           const Value &ftypeArg, const Value &opt1, const Value &opt2,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = extractIirOrder(nArg, "ellip");
    const keel::f64 rp = rpArg.toScalar();
    const keel::f64 rs = rsArg.toScalar();
    const IirFlags flags = resolveIirFlags(wnArg, ftypeArg, opt1, opt2, "ellip");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = coerce::viewDouble(wnArg, scratch);
    validateWnSize(flags.ftype, wn);
    emitIirDesign("ellip",
                  [&] { return stem::signal::ellip(n, rp, rs, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  [&] { return stem::signal::ellip_zpk(n, rp, rs, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  [&] { return stem::signal::ellip_ss(n, rp, rs, wn, flags.ftype, flags.analog, scratch.allocator()); },
                  outs, mr);
}

void besself(const Value &nArg, const Value &woArg, const Value &ftypeArg,
             const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = extractIirOrder(nArg, "besself");
    const IirFlags flags = resolveIirFlags(woArg, ftypeArg, opt1, opt2, "besself");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = coerce::viewDouble(woArg, scratch);
    validateWnSize(flags.ftype, wn);
    emitIirDesign("besself",
                  [&] { return stem::signal::besself(n, wn, flags.ftype, true, scratch.allocator()); },
                  [&] { return stem::signal::besself_zpk(n, wn, flags.ftype, true, stem::signal::BesselNorm::Phase, scratch.allocator()); },
                  [&] { return stem::signal::besself_ss(n, wn, flags.ftype, true, stem::signal::BesselNorm::Phase, scratch.allocator()); },
                  outs, mr);
}

void buttord(const Value &wpArg, const Value &wsArg, const Value &rpArg, const Value &rsArg,
             const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 rp = rpArg.toScalar(), rs = rsArg.toScalar();
    const bool analog = resolveAnalogOrdFlag(opt);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wp = coerce::viewDouble(wpArg, scratch), ws = coerce::viewDouble(wsArg, scratch);
    validateOrdSpecs(wp, ws, rp, rs, "buttord");
    emitOrderResult(stem::signal::buttord(wp, ws, rp, rs, analog), "buttord", outs, mr);
}

void cheb1ord(const Value &wpArg, const Value &wsArg, const Value &rpArg, const Value &rsArg,
              const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 rp = rpArg.toScalar(), rs = rsArg.toScalar();
    const bool analog = resolveAnalogOrdFlag(opt);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wp = coerce::viewDouble(wpArg, scratch), ws = coerce::viewDouble(wsArg, scratch);
    validateOrdSpecs(wp, ws, rp, rs, "cheb1ord");
    emitOrderResult(stem::signal::cheb1ord(wp, ws, rp, rs, analog), "cheb1ord", outs, mr);
}

void cheb2ord(const Value &wpArg, const Value &wsArg, const Value &rpArg, const Value &rsArg,
              const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 rp = rpArg.toScalar(), rs = rsArg.toScalar();
    const bool analog = resolveAnalogOrdFlag(opt);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wp = coerce::viewDouble(wpArg, scratch), ws = coerce::viewDouble(wsArg, scratch);
    validateOrdSpecs(wp, ws, rp, rs, "cheb2ord");
    emitOrderResult(stem::signal::cheb2ord(wp, ws, rp, rs, analog), "cheb2ord", outs, mr);
}

void ellipord(const Value &wpArg, const Value &wsArg, const Value &rpArg, const Value &rsArg,
              const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 rp = rpArg.toScalar(), rs = rsArg.toScalar();
    const bool analog = resolveAnalogOrdFlag(opt);
    if (rp <= 0.0 || rs <= 0.0)
        throw Error("ellipord: Rp, Rs must be positive", 0, 0, "ellipord", "", "numkit:ellipord:BadRpRs");
    if (wpArg.numel() != wsArg.numel())
        throw Error("ellipord: Wp and Ws must have same length", 0, 0, "ellipord", "", "numkit:ellipord:DimMismatch");
    if (wpArg.numel() != 1u && wpArg.numel() != 2u)
        throw Error("ellipord: Wp must be scalar or 2-vector", 0, 0, "ellipord", "", "numkit:ellipord:BadWp");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wp = coerce::viewDouble(wpArg, scratch), ws = coerce::viewDouble(wsArg, scratch);
    const auto res = stem::signal::ellipord(wp, ws, rp, rs, analog);
    if (!res.is_ok())
        throw Error("ellipord: invalid filter spec", 0, 0, "ellipord", "", "numkit:ellipord:BadSpec");
    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(res->order), mr);
    if (outs.size() > 1u) outs[1] = fromRow(keel::ArrayRef<keel::f64>(res->wn.data(), res->wn_count), mr);
}

void kaiserord(const Value &fArg, const Value &aArg, const Value &devArg, const Value &fsArg,
               const Value &cellFlag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool cellInFs = isCellOption(fsArg);
    const bool cellMode = cellInFs || isCellOption(cellFlag);
    const keel::f64 fs = (!cellInFs && !fsArg.isUnset() && !fsArg.isEmpty() && !fsArg.isText())
                             ? fsArg.toScalar()
                             : 2.0;
    const keel::usize mf = fArg.numel(), nbands = aArg.numel(), ndevs = devArg.numel();
    if (nbands != ndevs)
        throw Error("kaiserord: A and DEV must have same length", 0, 0, "kaiserord", "", "numkit:kaiserord:InvalidDimensionsADEV");
    if (mf != 2u * (nbands - 1u))
        throw Error("kaiserord: numel(F) must equal 2*(numel(A)-1)", 0, 0, "kaiserord", "", "numkit:kaiserord:InvalidDimensionsLengthF");
    if (fs <= 0.0)
        throw Error("kaiserord: Fs must be positive", 0, 0, "kaiserord", "", "numkit:kaiserord:BadFs");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fv = coerce::viewDouble(fArg, scratch);
    if (!stem::signal::check_freq_edges_nyquist(fv, fs, true))
        throw Error("kaiserord: F edges must be < Fs/2", 0, 0, "kaiserord", "", "numkit:kaiserord:InvalidRange");

    auto res = stem::signal::kaiserord(fv, coerce::viewDouble(aArg, scratch), coerce::viewDouble(devArg, scratch), fs, scratch.allocator());
    const stem::signal::KaiserOrdResult r = res.is_ok() ? keel::move(*res) : stem::signal::KaiserOrdResult(scratch.allocator());
    keel::StringRef ft = "low";
    if (r.ftype == stem::signal::KaiserBandType::High) ft = "high";
    else if (r.ftype == stem::signal::KaiserBandType::Stop) ft = "stop";
    else if (r.ftype == stem::signal::KaiserBandType::Dc0) ft = "DC-0";
    else if (r.ftype == stem::signal::KaiserBandType::Dc1) ft = "DC-1";

    if (cellMode) {
        Value c = cells::create(1u, 5u, mr);
        cells::atMut(c, 0u) = Value::scalar(keel::as<keel::f64>(r.order), mr);
        cells::atMut(c, 1u) = fromRow(r.wn.as_ref(), mr);
        cells::atMut(c, 2u) = Value::fromString(ft, mr);
        cells::atMut(c, 3u) = kaiser(Value::scalar(keel::as<keel::f64>(r.order + 1), mr),
                              Value::scalar(r.beta, mr), mr);
        cells::atMut(c, 4u) = Value::fromString("noscale", mr);
        if (!outs.empty()) outs[0] = keel::move(c);
        return;
    }

    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(r.order), mr);
    if (outs.size() > 1u) outs[1] = fromRow(r.wn.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(r.beta, mr);
    if (outs.size() > 3u) outs[3] = Value::fromString(ft, mr);
}

void firpmord(const Value &fArg, const Value &aArg, const Value &devArg, const Value &fsArg,
              const Value &cellFlag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool cellInFs = isCellOption(fsArg);
    const bool cellMode = cellInFs || isCellOption(cellFlag);
    const keel::f64 fs = (!cellInFs && !fsArg.isUnset() && !fsArg.isEmpty() && !fsArg.isText())
                             ? fsArg.toScalar()
                             : 2.0;
    const keel::usize mf = fArg.numel(), nbands = aArg.numel(), ndevs = devArg.numel();
    if (nbands != ndevs)
        throw Error("firpmord: A and DEV must have same length", 0, 0, "firpmord", "", "numkit:firpmord:MismatchedVectorLength");
    if (mf != 2u * (nbands - 1u))
        throw Error("firpmord: numel(F) must equal 2*(numel(A)-1)", 0, 0, "firpmord", "", "numkit:firpmord:InvalidLength");
    if (fs <= 0.0)
        throw Error("firpmord: Fs must be positive", 0, 0, "firpmord", "", "numkit:firpmord:BadFs");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fv = coerce::viewDouble(fArg, scratch);
    if (!stem::signal::check_freq_edges_nyquist(fv, fs, false))
        throw Error("firpmord: F edges must be <= Fs/2", 0, 0, "firpmord", "", "numkit:firpmord:InvalidRange");

    auto res = stem::signal::firpmord(fv, coerce::viewDouble(aArg, scratch), coerce::viewDouble(devArg, scratch), fs, scratch.allocator());
    const stem::signal::FirpmOrdResult r = res.is_ok() ? keel::move(*res) : stem::signal::FirpmOrdResult(scratch.allocator());

    if (cellMode) {
        Value c = cells::create(1u, 4u, mr);
        cells::atMut(c, 0u) = Value::scalar(keel::as<keel::f64>(r.order), mr);
        cells::atMut(c, 1u) = fromCol(r.f.as_ref(), mr);
        cells::atMut(c, 2u) = fromCol(r.a.as_ref(), mr);
        cells::atMut(c, 3u) = fromCol(r.w.as_ref(), mr);
        if (!outs.empty()) outs[0] = keel::move(c);
        return;
    }

    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(r.order), mr);
    if (outs.size() > 1u) outs[1] = fromCol(r.f.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = fromCol(r.a.as_ref(), mr);
    if (outs.size() > 3u) outs[3] = fromCol(r.w.as_ref(), mr);
}

} // namespace numkit::signal
