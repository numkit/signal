// src/filter_responses.cpp — freqz, phasez, grpdelay, impz, impzlength, stepz, phasedelay, zerophase.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>

namespace numkit::signal {

namespace {

bool isWholeStr(const Value &v)
{
    if (v.isUnset() || v.isEmpty() || !v.isText()) return false;
    return v.toString().equals_ignore_ascii_case("whole");
}

void parseFreqGridSlot(const Value &arg, const char *fn, keel::i32 argPos,
                       const Value *&wVec, keel::usize &npts, bool &whole,
                       keel::f64 &fs, keel::i32 &numericSeen)
{
    if (arg.isUnset() || arg.isEmpty()) return;
    if (arg.isText()) {
        if (isWholeStr(arg)) whole = true;
        return;
    }
    if (numericSeen == 0 && arg.numel() > 1u) {
        wVec = &arg;
        ++numericSeen;
        return;
    }
    if (numericSeen == 0) {
        npts = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(arg, argPos, "n", fn), argPos, "n", fn));
    } else if (numericSeen == 1) {
        fs = arg.toScalar();
    }
    ++numericSeen;
}

} // namespace

void freqz(const Value &b, const Value &aArg, const Value &wOrN, const Value &fsArg,
           const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value a = detail::defaultDen(aArg, mr);
    const Value *wVec = nullptr;
    keel::usize npts = 512u;
    bool whole = false;
    keel::f64 fs = 0.0;
    keel::i32 numericSeen = 0;

    parseFreqGridSlot(wOrN, "freqz", 3, wVec, npts, whole, fs, numericSeen);
    parseFreqGridSlot(fsArg, "freqz", 4, wVec, npts, whole, fs, numericSeen);
    parseFreqGridSlot(opt, "freqz", 5, wVec, npts, whole, fs, numericSeen);

    if (wVec) {
        const keel::usize n = wVec->numel();
        const keel::usize r = wVec->dims().rows(), c = wVec->dims().cols();
        Value W = Value::matrix(r, c, ValueType::DOUBLE, mr);
        Value H = Value::complexMatrix(r, c, mr);
        if (n > 0u) keel::copy_n(wVec->doubleData(), n, W.doubleDataMut());
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (b.isComplex() || a.isComplex()) {
            keel::discard(stem::signal::freqz(b.viewComplex(scratch), a.viewComplex(scratch),
                                      {wVec->doubleData(), n}, {H.complexDataMut(), n}));
        } else {
            keel::discard(stem::signal::freqz({b.doubleData(), b.numel()}, {a.doubleData(), a.numel()},
                                      {wVec->doubleData(), n}, {H.complexDataMut(), n}));
        }
        if (!outs.empty()) outs[0] = keel::move(H);
        if (outs.size() > 1u) outs[1] = keel::move(W);
        return;
    }

    Value W = Value::matrix(npts, 1u, ValueType::DOUBLE, mr);
    Value H = Value::complexMatrix(npts, 1u, mr);
    if (b.isComplex() || a.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::signal::freqz_grid(b.viewComplex(scratch), a.viewComplex(scratch), npts, whole, fs,
                                       {H.complexDataMut(), npts}, {W.doubleDataMut(), npts}));
    } else {
        keel::discard(stem::signal::freqz_grid({b.doubleData(), b.numel()}, {a.doubleData(), a.numel()},
                                       npts, whole, fs,
                                       {H.complexDataMut(), npts}, {W.doubleDataMut(), npts}));
    }
    if (!outs.empty()) outs[0] = keel::move(H);
    if (outs.size() > 1u) outs[1] = keel::move(W);
}

void phasez(const Value &b, const Value &aArg, const Value &wOrN, const Value &fsArg,
            const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value a = detail::defaultDen(aArg, mr);
    const Value *wVec = nullptr;
    keel::usize npts = 512u;
    bool whole = false;
    keel::f64 fs = 0.0;
    keel::i32 numericSeen = 0;

    parseFreqGridSlot(wOrN, "phasez", 3, wVec, npts, whole, fs, numericSeen);
    parseFreqGridSlot(fsArg, "phasez", 4, wVec, npts, whole, fs, numericSeen);
    parseFreqGridSlot(opt1, "phasez", 5, wVec, npts, whole, fs, numericSeen);
    parseFreqGridSlot(opt2, "phasez", 6, wVec, npts, whole, fs, numericSeen);

    Value phi = Value::matrix(npts, 1u, ValueType::DOUBLE, mr);
    Value W = Value::matrix(npts, 1u, ValueType::DOUBLE, mr);
    if (b.isComplex() || a.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::signal::phasez(b.viewComplex(scratch), a.viewComplex(scratch), npts, fs,
                                   {phi.doubleDataMut(), npts}, {W.doubleDataMut(), npts}));
    } else {
        keel::discard(stem::signal::phasez({b.doubleData(), b.numel()}, {a.doubleData(), a.numel()},
                                   npts, fs, {phi.doubleDataMut(), npts}, {W.doubleDataMut(), npts}));
    }
    if (!outs.empty()) outs[0] = keel::move(phi);
    if (outs.size() > 1u) outs[1] = keel::move(W);
}

void grpdelay(const Value &b, const Value &aArg, const Value &wOrN, const Value &fsArg,
              const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value a = detail::defaultDen(aArg, mr);
    const Value *fVec = nullptr;
    keel::usize npts = 512u;
    bool whole = false;
    keel::f64 fs = 0.0;
    keel::i32 numericSeen = 0;

    parseFreqGridSlot(wOrN, "grpdelay", 3, fVec, npts, whole, fs, numericSeen);
    parseFreqGridSlot(fsArg, "grpdelay", 4, fVec, npts, whole, fs, numericSeen);
    parseFreqGridSlot(opt1, "grpdelay", 5, fVec, npts, whole, fs, numericSeen);
    parseFreqGridSlot(opt2, "grpdelay", 6, fVec, npts, whole, fs, numericSeen);

    if (fVec) {
        if ((!b.isNumeric() && !b.isLogical()) || b.isComplex()
            || (!a.isNumeric() && !a.isLogical()) || a.isComplex())
            throw Error("grpdelay: filter coefficients must be real numeric",
                        0, 0, "grpdelay", "", "numkit:grpdelay:inputType");
        if ((!fVec->isNumeric() && !fVec->isLogical()) || fVec->isComplex())
            throw Error("grpdelay: frequency vector must be real numeric",
                        0, 0, "grpdelay", "", "numkit:grpdelay:inputType");
        const keel::usize nf = fVec->numel();
        Value gd = Value::matrix(nf, 1u, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto fv = fVec->viewDouble(scratch);
        if (nf > 0u) {
            keel::discard(stem::signal::grpdelay_fvec(
                b.viewDouble(scratch), a.viewDouble(scratch), fv, fs,
                {gd.doubleDataMut(), nf}, scratch.allocator()));
        }
        if (!outs.empty()) outs[0] = keel::move(gd);
        if (outs.size() > 1u) {
            outs[1] = Value::fromBuffer(Dims{nf, 1u}, fv, ValueType::DOUBLE, mr);
        }
        return;
    }

    Value W = Value::matrix(npts, 1u, ValueType::DOUBLE, mr);
    Value gd = Value::matrix(npts, 1u, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::signal::grpdelay(b.viewDouble(scratch), a.viewDouble(scratch), npts, fs,
                                 {gd.doubleDataMut(), npts}, {W.doubleDataMut(), npts},
                                 scratch.allocator()));
    if (!outs.empty()) outs[0] = keel::move(gd);
    if (outs.size() > 1u) outs[1] = keel::move(W);
}

Value impzlength(const Value &b, const Value &aArg, const Value &tol, const Value &opt,
                 keel::Allocator *mr)
{
    keel::unused(tol);
    keel::unused(opt);
    const Value a = detail::defaultDen(aArg, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::signal::impzlength(b.viewDouble(scratch), a.viewDouble(scratch),
                                              scratch.allocator());
    return Value::scalar(keel::as<keel::f64>(res.value_or(1u)), mr);
}

void impz(const Value &b, const Value &aArg, const Value &nArg, const Value &fs,
          const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(fs);
    keel::unused(opt);
    const Value a = detail::defaultDen(aArg, mr);
    keel::usize n = (!nArg.isUnset() && !nArg.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
              argcheck::expectedReal(nArg, 3, "n", "impz"), 3, "n", "impz"))
        : 0u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (n == 0u) {
        n = stem::signal::impzlength(b.viewDouble(scratch), a.viewDouble(scratch),
                                     scratch.allocator()).value_or(1u);
    }
    Value h = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value t = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::impz(b.viewDouble(scratch), a.viewDouble(scratch), n,
                             {h.doubleDataMut(), n}, {t.doubleDataMut(), n}, scratch.allocator()));
    if (!outs.empty()) outs[0] = keel::move(h);
    if (outs.size() > 1u) outs[1] = keel::move(t);
}

void stepz(const Value &b, const Value &aArg, const Value &nArg, const Value &fs,
           const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(fs);
    keel::unused(opt);
    const Value a = detail::defaultDen(aArg, mr);
    keel::usize n = (!nArg.isUnset() && !nArg.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
              argcheck::expectedReal(nArg, 3, "n", "stepz"), 3, "n", "stepz"))
        : 0u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (n == 0u) {
        n = stem::signal::impzlength(b.viewDouble(scratch), a.viewDouble(scratch),
                                     scratch.allocator()).value_or(1u);
    }
    Value s = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value t = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::stepz(b.viewDouble(scratch), a.viewDouble(scratch), n,
                              {s.doubleDataMut(), n}, {t.doubleDataMut(), n}, scratch.allocator()));
    if (!outs.empty()) outs[0] = keel::move(s);
    if (outs.size() > 1u) outs[1] = keel::move(t);
}

void phasedelay(const Value &b, const Value &aArg, const Value &wOrN, const Value &fs,
                const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(fs);
    keel::unused(opt);
    const Value a = detail::defaultDen(aArg, mr);
    const keel::usize n = (!wOrN.isUnset() && !wOrN.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
              argcheck::expectedReal(wOrN, 3, "n", "phasedelay"), 3, "n", "phasedelay"))
        : 512u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value pd = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value w = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::phasedelay(b.viewDouble(scratch), a.viewDouble(scratch), n,
                                   {pd.doubleDataMut(), n}, {w.doubleDataMut(), n}));
    if (!outs.empty()) outs[0] = keel::move(pd);
    if (outs.size() > 1u) outs[1] = keel::move(w);
}

void zerophase(const Value &b, const Value &aArg, const Value &wOrN, const Value &fs,
               const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(fs);
    keel::unused(opt1);
    keel::unused(opt2);
    const Value a = detail::defaultDen(aArg, mr);
    const keel::usize n = (!wOrN.isUnset() && !wOrN.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
              argcheck::expectedReal(wOrN, 3, "n", "zerophase"), 3, "n", "zerophase"))
        : 512u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value hr = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value w = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::zerophase(b.viewDouble(scratch), a.viewDouble(scratch), n,
                                  {hr.doubleDataMut(), n}, {w.doubleDataMut(), n}));
    if (!outs.empty()) outs[0] = keel::move(hr);
    if (outs.size() > 1u) outs[1] = keel::move(w);
}

} // namespace numkit::signal
