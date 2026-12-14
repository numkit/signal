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

namespace numkit::signal {

namespace {

keel::i32 extractIirOrder(const Value &v, const char *fn)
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

void consumeFlag(const Value &v, IirFlags &flags, bool &ftypeSet)
{
    if (v.isUnset() || v.isEmpty() || !v.isText()) return;
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s == "s") { flags.analog = true; return; }
    if (s == "low")      { flags.ftype = stem::signal::FilterType::Lowpass;  ftypeSet = true; }
    else if (s == "high")     { flags.ftype = stem::signal::FilterType::Highpass; ftypeSet = true; }
    else if (s == "bandpass") { flags.ftype = stem::signal::FilterType::Bandpass; ftypeSet = true; }
    else if (s == "stop")     { flags.ftype = stem::signal::FilterType::Bandstop; ftypeSet = true; }
}

IirFlags resolveIirFlags(const Value &wn, const Value &f1, const Value &f2, const Value &f3)
{
    IirFlags flags;
    bool ftypeSet = false;
    consumeFlag(f1, flags, ftypeSet);
    consumeFlag(f2, flags, ftypeSet);
    consumeFlag(f3, flags, ftypeSet);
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

void emitTfOrZpk(const keel::Result<stem::signal::TfResult> &tfRes,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value b = tfRes.is_ok() ? Value::fromRow(tfRes->b.as_ref(), mr) : Value::fromRow<keel::f64>({}, mr);
    Value a = tfRes.is_ok() ? Value::fromRow(tfRes->a.as_ref(), mr) : Value::fromRow<keel::f64>({}, mr);
    if (outs.size() >= 3u) {
        auto [z, p, k] = tf2zpk<3>(b, a, mr);
        outs[0] = keel::move(z);
        outs[1] = keel::move(p);
        outs[2] = keel::move(k);
        return;
    }
    if (!outs.empty()) outs[0] = keel::move(b);
    if (outs.size() > 1u) outs[1] = keel::move(a);
}

void emitOrderResult(const keel::Result<stem::signal::OrderResult> &res, const char *fn,
                     keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!res.is_ok())
        throw Error(keel::format("{}: invalid filter specification", fn));
    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(res->order), mr);
    if (outs.size() > 1u) {
        outs[1] = (res->wn_count == 1u)
            ? Value::scalar(res->wn[0], mr)
            : Value::fromRow(keel::ArrayRef<keel::f64>(res->wn.data(), res->wn_count), mr);
    }
}

void validateOrdSpecs(keel::ArrayRef<keel::f64> wp, keel::ArrayRef<keel::f64> ws,
                      keel::f64 rp, keel::f64 rs, const char *fn)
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
    const IirFlags flags = resolveIirFlags(wnArg, ftypeArg, opt1, opt2);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = wnArg.viewDouble(scratch);
    validateWnSize(flags.ftype, wn);
    emitTfOrZpk(stem::signal::butter(n, wn, flags.ftype, flags.analog, scratch.allocator()), outs, mr);
}

void cheby1(const Value &nArg, const Value &rpArg, const Value &wnArg, const Value &ftypeArg,
            const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = extractIirOrder(nArg, "cheby1");
    const keel::f64 rp = rpArg.toScalar();
    const IirFlags flags = resolveIirFlags(wnArg, ftypeArg, opt1, opt2);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = wnArg.viewDouble(scratch);
    validateWnSize(flags.ftype, wn);
    emitTfOrZpk(stem::signal::cheby1(n, rp, wn, flags.ftype, flags.analog, scratch.allocator()), outs, mr);
}

void cheby2(const Value &nArg, const Value &rsArg, const Value &wnArg, const Value &ftypeArg,
            const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = extractIirOrder(nArg, "cheby2");
    const keel::f64 rs = rsArg.toScalar();
    const IirFlags flags = resolveIirFlags(wnArg, ftypeArg, opt1, opt2);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = wnArg.viewDouble(scratch);
    validateWnSize(flags.ftype, wn);
    emitTfOrZpk(stem::signal::cheby2(n, rs, wn, flags.ftype, flags.analog, scratch.allocator()), outs, mr);
}

void ellip(const Value &nArg, const Value &rpArg, const Value &rsArg, const Value &wnArg,
           const Value &ftypeArg, const Value &opt1, const Value &opt2,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = extractIirOrder(nArg, "ellip");
    const keel::f64 rp = rpArg.toScalar();
    const keel::f64 rs = rsArg.toScalar();
    const IirFlags flags = resolveIirFlags(wnArg, ftypeArg, opt1, opt2);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = wnArg.viewDouble(scratch);
    validateWnSize(flags.ftype, wn);
    emitTfOrZpk(stem::signal::ellip(n, rp, rs, wn, flags.ftype, flags.analog, scratch.allocator()), outs, mr);
}

void besself(const Value &nArg, const Value &woArg, const Value &ftypeArg,
             const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = extractIirOrder(nArg, "besself");
    const IirFlags flags = resolveIirFlags(woArg, ftypeArg, opt1, opt2);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wn = woArg.viewDouble(scratch);
    validateWnSize(flags.ftype, wn);
    const auto tfRes = stem::signal::besself(n, wn, flags.ftype, true, scratch.allocator());
    if (!outs.empty()) outs[0] = tfRes.is_ok() ? Value::fromRow(tfRes->b.as_ref(), mr) : Value::fromRow<keel::f64>({}, mr);
    if (outs.size() > 1u) outs[1] = tfRes.is_ok() ? Value::fromRow(tfRes->a.as_ref(), mr) : Value::fromRow<keel::f64>({}, mr);
}

void buttord(const Value &wpArg, const Value &wsArg, const Value &rpArg, const Value &rsArg,
             const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 rp = rpArg.toScalar(), rs = rsArg.toScalar();
    const bool analog = resolveAnalogOrdFlag(opt);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wp = wpArg.viewDouble(scratch), ws = wsArg.viewDouble(scratch);
    validateOrdSpecs(wp, ws, rp, rs, "buttord");
    emitOrderResult(stem::signal::buttord(wp, ws, rp, rs, analog), "buttord", outs, mr);
}

void cheb1ord(const Value &wpArg, const Value &wsArg, const Value &rpArg, const Value &rsArg,
              const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 rp = rpArg.toScalar(), rs = rsArg.toScalar();
    const bool analog = resolveAnalogOrdFlag(opt);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wp = wpArg.viewDouble(scratch), ws = wsArg.viewDouble(scratch);
    validateOrdSpecs(wp, ws, rp, rs, "cheb1ord");
    emitOrderResult(stem::signal::cheb1ord(wp, ws, rp, rs, analog), "cheb1ord", outs, mr);
}

void cheb2ord(const Value &wpArg, const Value &wsArg, const Value &rpArg, const Value &rsArg,
              const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 rp = rpArg.toScalar(), rs = rsArg.toScalar();
    const bool analog = resolveAnalogOrdFlag(opt);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wp = wpArg.viewDouble(scratch), ws = wsArg.viewDouble(scratch);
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
    const auto wp = wpArg.viewDouble(scratch), ws = wsArg.viewDouble(scratch);
    const auto res = stem::signal::ellipord(wp, ws, rp, rs, analog);
    if (!res.is_ok())
        throw Error("ellipord: invalid filter spec", 0, 0, "ellipord", "", "numkit:ellipord:BadSpec");
    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(res->order), mr);
    if (outs.size() > 1u) outs[1] = Value::fromRow(keel::ArrayRef<keel::f64>(res->wn.data(), res->wn_count), mr);
}

void kaiserord(const Value &fArg, const Value &aArg, const Value &devArg, const Value &fsArg,
               const Value &cellFlag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(cellFlag);
    const keel::f64 fs = (!fsArg.isUnset() && !fsArg.isEmpty() && !fsArg.isText()) ? fsArg.toScalar() : 2.0;
    const keel::usize mf = fArg.numel(), nbands = aArg.numel(), ndevs = devArg.numel();
    if (nbands != ndevs)
        throw Error("kaiserord: A and DEV must have same length", 0, 0, "kaiserord", "", "numkit:kaiserord:InvalidDimensionsADEV");
    if (mf != 2u * (nbands - 1u))
        throw Error("kaiserord: numel(F) must equal 2*(numel(A)-1)", 0, 0, "kaiserord", "", "numkit:kaiserord:InvalidDimensionsLengthF");
    if (fs <= 0.0)
        throw Error("kaiserord: Fs must be positive", 0, 0, "kaiserord", "", "numkit:kaiserord:BadFs");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fv = fArg.viewDouble(scratch);
    if (!stem::signal::check_freq_edges_nyquist(fv, fs, true))
        throw Error("kaiserord: F edges must be < Fs/2", 0, 0, "kaiserord", "", "numkit:kaiserord:InvalidRange");

    auto res = stem::signal::kaiserord(fv, aArg.viewDouble(scratch), devArg.viewDouble(scratch), fs, scratch.allocator());
    const stem::signal::KaiserOrdResult r = res.is_ok() ? keel::move(*res) : stem::signal::KaiserOrdResult(scratch.allocator());
    const char *ft = "low";
    if (r.ftype == stem::signal::KaiserBandType::High) ft = "high";
    else if (r.ftype == stem::signal::KaiserBandType::Stop) ft = "stop";
    else if (r.ftype == stem::signal::KaiserBandType::Dc0) ft = "DC-0";
    else if (r.ftype == stem::signal::KaiserBandType::Dc1) ft = "DC-1";

    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(r.order), mr);
    if (outs.size() > 1u) outs[1] = Value::fromRow(r.wn.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(r.beta, mr);
    if (outs.size() > 3u) outs[3] = Value::fromString(ft, mr);
}

void firpmord(const Value &fArg, const Value &aArg, const Value &devArg, const Value &fsArg,
              const Value &cellFlag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(cellFlag);
    const keel::f64 fs = (!fsArg.isUnset() && !fsArg.isEmpty() && !fsArg.isText()) ? fsArg.toScalar() : 2.0;
    const keel::usize mf = fArg.numel(), nbands = aArg.numel(), ndevs = devArg.numel();
    if (nbands != ndevs)
        throw Error("firpmord: A and DEV must have same length", 0, 0, "firpmord", "", "numkit:firpmord:MismatchedVectorLength");
    if (mf != 2u * (nbands - 1u))
        throw Error("firpmord: numel(F) must equal 2*(numel(A)-1)", 0, 0, "firpmord", "", "numkit:firpmord:InvalidLength");
    if (fs <= 0.0)
        throw Error("firpmord: Fs must be positive", 0, 0, "firpmord", "", "numkit:firpmord:BadFs");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fv = fArg.viewDouble(scratch);
    if (!stem::signal::check_freq_edges_nyquist(fv, fs, false))
        throw Error("firpmord: F edges must be <= Fs/2", 0, 0, "firpmord", "", "numkit:firpmord:InvalidRange");

    auto res = stem::signal::firpmord(fv, aArg.viewDouble(scratch), devArg.viewDouble(scratch), fs, scratch.allocator());
    const stem::signal::FirpmOrdResult r = res.is_ok() ? keel::move(*res) : stem::signal::FirpmOrdResult(scratch.allocator());

    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(r.order), mr);
    if (outs.size() > 1u) outs[1] = Value::fromRow(r.f.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = Value::fromRow(r.a.as_ref(), mr);
    if (outs.size() > 3u) outs[3] = Value::fromRow(r.w.as_ref(), mr);
}

} // namespace numkit::signal
