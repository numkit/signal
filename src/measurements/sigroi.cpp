// toolboxes/signal/src/measurements/sigroi.cpp
//
// Signal Processing Toolbox region-of-interest (ROI) utilities
// delegating ROI & range-mask kernels to stem::signal.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <stem/signal.h>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

#include <numkit/dsp/detail/signal_detail.hpp>

namespace numkit::signal {

namespace {

keel::Array<stem::signal::SigRoi> readRois(const Value &roi, keel::ArenaTemp &scratch)
{
    const keel::usize n = roi.dims().rows();
    const auto rv = roi.viewDouble(scratch);
    keel::Array<stem::signal::SigRoi> out(n, stem::signal::SigRoi{}, scratch.allocator());
    for (keel::usize i = 0; i < n; ++i) {
        out[i] = stem::signal::SigRoi{
            keel::as<keel::i64>(rv[i]) - 1,
            keel::as<keel::i64>(rv[i + n]) - 1,
        };
    }
    return out;
}

Value roisToValue(keel::ArrayRef<stem::signal::SigRoi> rois, bool narrowSingle, keel::Allocator *mr)
{
    const keel::usize m = rois.size();
    Value out = Value::matrix(m, m == 0 ? 0 : 2, ValueType::DOUBLE, mr);
    if (m == 0) return detail::narrowDoubleToSingleIf(keel::move(out), narrowSingle, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < m; ++i) {
        od[i] = keel::as<keel::f64>(rois[i].start + 1);
        od[i + m] = keel::as<keel::f64>(rois[i].end + 1);
    }
    return detail::narrowDoubleToSingleIf(keel::move(out), narrowSingle, mr);
}

inline void sigroi_argcheck(const Value &roi, const char *fn)
{
    const ValueType t = roi.type();
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE && t != ValueType::COMPLEX && !isIntegerType(t))
        detail::throwInputType(roi, fn, "roi", 1, "numeric");
    if (roi.dims().ndim() != 2 || roi.dims().cols() != 2)
        throw Error(keel::format("{}: roi must be an Nx2 matrix of [start, end] pairs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:roiCols", fn));
}

Value allocLogicalLike(const Value &x, keel::Allocator *mr)
{
    const keel::usize L = x.numel();
    if (x.dims().rows() == 1)
        return Value::matrix(1, L, ValueType::LOGICAL, mr);
    return Value::matrix(L, L == 0 ? 0 : 1, ValueType::LOGICAL, mr);
}

} // namespace

Value binmask2sigroi(const Value &m, keel::Allocator *mr)
{
    const keel::usize L = m.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> mask(L, keel::u8{0}, scratch.allocator());
    m.copyAsLogicalBytes(mask.as_mut_ref());
    const auto res = stem::signal::binmask2sigroi(mask.as_ref(), scratch.allocator());
    return res.is_ok() ? roisToValue(res->as_ref(), false, mr) : roisToValue({}, false, mr);
}

Value sigroi2binmask(const Value &roi, keel::i64 len_user, keel::Allocator *mr)
{
    sigroi_argcheck(roi, "sigroi2binmask");
    if (len_user == 0)
        throw Error("sigroi2binmask: L must be positive",
                    0, 0, "sigroi2binmask", "", "numkit:sigroi2binmask:lenPositive");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rois = readRois(roi, scratch);
    const auto res = stem::signal::sigroi2binmask(rois.as_ref(), len_user, scratch.allocator());
    const keel::usize len = res.is_ok() ? res->size() : 0;
    Value out = Value::matrix(len, len == 0 ? 0 : 1, ValueType::LOGICAL, mr);
    if (len > 0) keel::copy_n(res->data(), len, out.logicalDataMut());
    return out;
}

Value extendsigroi(const Value &roi, keel::i64 Lpre, keel::i64 Lpost, keel::Allocator *mr)
{
    sigroi_argcheck(roi, "extendsigroi");
    if (Lpre < 0 || Lpost < 0)
        throw Error("extendsigroi: SL and SR must be nonnegative",
                    0, 0, "extendsigroi", "", "numkit:extendsigroi:nonnegative");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rois = readRois(roi, scratch);
    const auto res = stem::signal::extendsigroi(rois.as_ref(), Lpre, Lpost, scratch.allocator());
    const bool isSingle = (roi.type() == ValueType::SINGLE);
    return res.is_ok() ? roisToValue(res->as_ref(), isSingle, mr) : roisToValue({}, isSingle, mr);
}

Value shortensigroi(const Value &roi, keel::i64 Lpre, keel::i64 Lpost, keel::Allocator *mr)
{
    sigroi_argcheck(roi, "shortensigroi");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rois = readRois(roi, scratch);
    const auto res = stem::signal::shortensigroi(rois.as_ref(), Lpre, Lpost, scratch.allocator());
    const bool isSingle = (roi.type() == ValueType::SINGLE);
    return res.is_ok() ? roisToValue(res->as_ref(), isSingle, mr) : roisToValue({}, isSingle, mr);
}

Value mergesigroi(const Value &roi, keel::i64 sep, keel::Allocator *mr)
{
    sigroi_argcheck(roi, "mergesigroi");
    if (sep < 0)
        throw Error("mergesigroi: S must be nonnegative",
                    0, 0, "mergesigroi", "", "numkit:mergesigroi:nonnegative");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rois = readRois(roi, scratch);
    const auto res = stem::signal::mergesigroi(rois.as_ref(), sep, scratch.allocator());
    const bool isSingle = (roi.type() == ValueType::SINGLE);
    return res.is_ok() ? roisToValue(res->as_ref(), isSingle, mr) : roisToValue({}, isSingle, mr);
}

Value removesigroi(const Value &roi, keel::i64 maxLen, keel::Allocator *mr)
{
    sigroi_argcheck(roi, "removesigroi");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rois = readRois(roi, scratch);
    const auto res = stem::signal::removesigroi(rois.as_ref(), maxLen, scratch.allocator());
    const bool isSingle = (roi.type() == ValueType::SINGLE);
    return res.is_ok() ? roisToValue(res->as_ref(), isSingle, mr) : roisToValue({}, isSingle, mr);
}

Value extractsigroi(const Value &x, const Value &roi, bool concat, keel::Allocator *mr)
{
    sigroi_argcheck(roi, "extractsigroi");
    detail::requireFloatInput(x, "extractsigroi", "x", 1);
    detail::requireVectorInput(x, "extractsigroi", "x", 1);
    const bool xComplex = x.isComplex();
    const bool xSingle = (x.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rois = readRois(roi, scratch);
    const keel::usize N = rois.size();
    const keel::i64 L = keel::as<keel::i64>(x.numel());

    if (concat) {
        if (xComplex) {
            const auto cat = stem::signal::extractsigroi_concat(
                keel::ArrayRef<keel::c64>(x.complexData(), x.numel()), rois.as_ref(), scratch.allocator());
            if (!cat.is_ok() || cat->empty()) return Value::complexMatrix(0, 1, mr);
            return Value::fromBuffer(Dims{cat->size(), 1}, cat->as_ref(), ValueType::COMPLEX, mr);
        }
        const auto xv = x.viewDouble(scratch);
        const auto cat = stem::signal::extractsigroi_concat(xv, rois.as_ref(), scratch.allocator());
        const ValueType outType = xSingle ? ValueType::SINGLE : ValueType::DOUBLE;
        if (!cat.is_ok() || cat->empty()) return Value::matrix(0, 1, outType, mr);
        return Value::fromBuffer(Dims{cat->size(), 1}, cat->as_ref(), outType, mr);
    }

    Value out = Value::cell(N, N == 0 ? 0 : 1, mr);
    const auto xv = xComplex ? keel::ArrayRef<keel::f64>{} : x.viewDouble(scratch);
    const keel::c64 *xd = xComplex ? x.complexData() : nullptr;
    const ValueType realOutType = xSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    for (keel::usize i = 0; i < N; ++i) {
        const keel::i64 s = keel::max<keel::i64>(0, rois[i].start);
        const keel::i64 e = keel::min<keel::i64>(L - 1, rois[i].end);
        const keel::usize segLen = (e >= s) ? keel::as<keel::usize>(e - s + 1) : 0u;
        if (xComplex) {
            out.cellAt(i) = (segLen == 0u)
                ? Value::complexMatrix(0, 1, mr)
                : Value::fromBuffer(Dims{segLen, 1},
                                    keel::ArrayRef<keel::c64>(xd + keel::as<keel::usize>(s), segLen),
                                    ValueType::COMPLEX, mr);
        } else {
            out.cellAt(i) = (segLen == 0u)
                ? Value::matrix(0, 0, realOutType, mr)
                : Value::fromBuffer(Dims{segLen, 1},
                                    xv.slice(keel::as<keel::usize>(s), segLen),
                                    realOutType, mr);
        }
    }
    return out;
}

Value sigrangebinmask(const Value &x, keel::f64 threshold, keel::Allocator *mr)
{
    Value out = allocLogicalLike(x, mr);
    const keel::usize L = x.numel();
    if (L == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::signal::sigrangebinmask_gt(
        x.viewDouble(scratch), threshold,
        keel::MutArrayRef<keel::u8>(out.logicalDataMut(), L));
    return out;
}

Value sigrangebinmask(const Value &x, keel::f64 lo, keel::f64 hi, keel::Allocator *mr)
{
    Value out = allocLogicalLike(x, mr);
    const keel::usize L = x.numel();
    if (L == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::signal::sigrangebinmask_range(
        x.viewDouble(scratch), lo, hi,
        keel::MutArrayRef<keel::u8>(out.logicalDataMut(), L));
    return out;
}

} // namespace numkit::signal
