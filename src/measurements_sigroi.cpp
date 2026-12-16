// src/measurements_sigroi.cpp — Region-of-interest & range-mask utilities.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

namespace {

void checkSigroiMat(const Value &roi, keel::StringRef fn)
{
    argcheck::requireNumericOrLogical(roi, fn, "roi", 1);
    if (roi.dims().ndim() != 2u || roi.dims().cols() != 2u)
        throw Error(keel::format("{}: roi must be an Nx2 matrix of [start, end] pairs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:roiCols", fn));
}

keel::i64 sigroiInt(const Value &v, keel::i32 argNum, keel::StringRef name, keel::StringRef fn)
{
    return keel::as<keel::i64>(argcheck::expectedInteger(argcheck::expectedReal(v, argNum, name, fn), argNum, name, fn));
}

keel::Array<stem::signal::SigRoi> readRois(const Value &roi, keel::ArenaTemp &scratch)
{
    const keel::usize n = roi.dims().rows();
    const auto rv = coerce::viewDouble(roi, scratch);
    keel::Array<stem::signal::SigRoi> out(n, stem::signal::SigRoi{}, scratch.allocator());
    if (n > 0u) {
        stem::signal::col_pairs_to_sigroi(
            keel::MatRef<keel::f64>(rv, n, 2u), out.as_mut_ref());
    }
    return out;
}

Value roisToValue(keel::ArrayRef<stem::signal::SigRoi> rois, bool narrowSingle, keel::Allocator *mr)
{
    const keel::usize m = rois.size();
    Value out = Value::matrix(m, 2u, ValueType::DOUBLE, mr);
    if (m > 0u) {
        stem::signal::sigroi_to_col_pairs(
            rois, keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), m * 2u), m, 2u));
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), narrowSingle, mr);
}

struct ExtractRoiCellCtx {
    Value *out;
    bool isComplex;
    ValueType realType;
    const keel::c64 *xd;
    keel::ArrayRef<keel::f64> xv;
    keel::Allocator *mr;
};

void assignRoiCell(keel::usize idx, keel::usize start, keel::usize len, void *opaque) noexcept
{
    auto *c = static_cast<ExtractRoiCellCtx *>(opaque);
    if (c->isComplex) {
        cells::atMut(*c->out, idx) = (len == 0u)
            ? createComplexMatrix(0u, 1u, c->mr)
            : fromBuffer(Dims{len, 1u}, keel::ArrayRef<keel::c64>(c->xd + start, len),
                                ValueType::COMPLEX, c->mr);
    } else {
        cells::atMut(*c->out, idx) = (len == 0u)
            ? Value::matrix(0u, 0u, c->realType, c->mr)
            : fromBuffer(Dims{len, 1u}, c->xv.slice(start, len), c->realType, c->mr);
    }
}

} // namespace

Value binmask2sigroi(const Value &msk, keel::Allocator *mr)
{
    if (msk.isComplex())
        throw Error("binmask2sigroi: msk must be a real logical or numeric vector",
                    0, 0, "binmask2sigroi", "", "numkit:binmask2sigroi:inputType");
    if (!msk.isEmpty()) argcheck::requireVector(msk, "binmask2sigroi", "msk", 1);
    const keel::usize L = msk.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> mask(L, keel::u8{0}, scratch.allocator());
    coerce::copyAsLogicalBytes(msk, mask.as_mut_ref());
    const auto res = stem::signal::binmask2sigroi(mask.as_ref(), scratch.allocator());
    return res.is_ok() ? roisToValue(res->as_ref(), false, mr) : roisToValue({}, false, mr);
}

Value sigroi2binmask(const Value &roi, const Value &siglen, keel::Allocator *mr)
{
    if (roi.type() == ValueType::LOGICAL || !roi.isNumeric() || roi.isComplex())
        throw Error("sigroi2binmask: roi must be a real numeric Nx2 matrix",
                    0, 0, "sigroi2binmask", "", "numkit:sigroi2binmask:inputType");
    checkSigroiMat(roi, "sigroi2binmask");
    const bool hasLen = (!siglen.isUnset() && !siglen.isEmpty());
    const keel::i64 lenUser = hasLen ? sigroiInt(siglen, 2, "L", "sigroi2binmask") : -1;
    if (hasLen && lenUser <= 0)
        throw Error("sigroi2binmask: L must be positive", 0, 0, "sigroi2binmask", "", "numkit:sigroi2binmask:lenPositive");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize m = roi.isEmpty() ? 0u : roi.dims().rows();
    const auto roiRes = (m == 0u)
        ? keel::Result<keel::Array<stem::signal::SigRoi>>(keel::Array<stem::signal::SigRoi>(scratch.allocator()))
        : stem::signal::parse_validate_rois_1based(
              keel::MatRef<keel::f64>(coerce::viewDouble(roi, scratch), m, 2u), true, scratch.allocator());
    if (!roiRes.is_ok())
        throw Error("sigroi2binmask: ROI indices must be positive integers with start <= end",
                    0, 0, "sigroi2binmask", "", "numkit:sigroi2binmask:badRoi");
    const auto res = stem::signal::sigroi2binmask(roiRes->as_ref(), lenUser, scratch.allocator());
    const keel::usize len = res.is_ok() ? res->size() : 0u;
    Value out = Value::matrix(len, len == 0u ? 0u : 1u, ValueType::LOGICAL, mr);
    if (len > 0u) keel::copy_n(res->data(), len, out.logicalSpanMut().data());
    return out;
}

Value extendsigroi(const Value &roi, const Value &left, const Value &right, keel::Allocator *mr)
{
    checkSigroiMat(roi, "extendsigroi");
    const keel::i64 lpre = sigroiInt(left, 2, "SL", "extendsigroi");
    const keel::i64 lpost = sigroiInt(right, 3, "SR", "extendsigroi");
    if (lpre < 0 || lpost < 0)
        throw Error("extendsigroi: SL and SR must be nonnegative",
                    0, 0, "extendsigroi", "", "numkit:extendsigroi:nonnegative");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rois = readRois(roi, scratch);
    const auto res = stem::signal::extendsigroi(rois.as_ref(), lpre, lpost, scratch.allocator());
    const bool isSingle = (roi.type() == ValueType::SINGLE);
    return res.is_ok() ? roisToValue(res->as_ref(), isSingle, mr) : roisToValue({}, isSingle, mr);
}

Value shortensigroi(const Value &roi, const Value &left, const Value &right, keel::Allocator *mr)
{
    checkSigroiMat(roi, "shortensigroi");
    const keel::i64 lpre = sigroiInt(left, 2, "Lpre", "shortensigroi");
    const keel::i64 lpost = sigroiInt(right, 3, "Lpost", "shortensigroi");
    if (lpre < 0 || lpost < 0)
        throw Error("shortensigroi: SL and SR must be nonnegative",
                    0, 0, "shortensigroi", "", "numkit:shortensigroi:nonnegative");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rois = readRois(roi, scratch);
    const auto res = stem::signal::shortensigroi(rois.as_ref(), lpre, lpost, scratch.allocator());
    const bool isSingle = (roi.type() == ValueType::SINGLE);
    return res.is_ok() ? roisToValue(res->as_ref(), isSingle, mr) : roisToValue({}, isSingle, mr);
}

Value mergesigroi(const Value &roi, const Value &maxdist, keel::Allocator *mr)
{
    checkSigroiMat(roi, "mergesigroi");
    const keel::i64 sep = sigroiInt(maxdist, 2, "S", "mergesigroi");
    if (sep < 0)
        throw Error("mergesigroi: S must be nonnegative", 0, 0, "mergesigroi", "", "numkit:mergesigroi:nonnegative");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rois = readRois(roi, scratch);
    const auto res = stem::signal::mergesigroi(rois.as_ref(), sep, scratch.allocator());
    const bool isSingle = (roi.type() == ValueType::SINGLE);
    return res.is_ok() ? roisToValue(res->as_ref(), isSingle, mr) : roisToValue({}, isSingle, mr);
}

Value removesigroi(const Value &roi, const Value &dur, keel::Allocator *mr)
{
    checkSigroiMat(roi, "removesigroi");
    const keel::i64 maxLen = sigroiInt(dur, 2, "maxLen", "removesigroi");
    if (maxLen < 0)
        throw Error("removesigroi: S must be nonnegative", 0, 0, "removesigroi", "", "numkit:removesigroi:nonnegative");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rois = readRois(roi, scratch);
    const auto res = stem::signal::removesigroi(rois.as_ref(), maxLen, scratch.allocator());
    const bool isSingle = (roi.type() == ValueType::SINGLE);
    return res.is_ok() ? roisToValue(res->as_ref(), isSingle, mr) : roisToValue({}, isSingle, mr);
}

Value extractsigroi(const Value &x, const Value &roi, const Value &concatArg, keel::Allocator *mr)
{
    checkSigroiMat(roi, "extractsigroi");
    argcheck::requireFloat(x, "extractsigroi", "x", 1);
    argcheck::requireVector(x, "extractsigroi", "x", 1);
    const bool concat = (!concatArg.isUnset() && !concatArg.isEmpty())
        ? (argcheck::expectedReal(concatArg, 3, "concat", "extractsigroi") != 0.0) : false;

    const bool xComplex = x.isComplex();
    const bool xSingle = (x.type() == ValueType::SINGLE);
    const ValueType realOutType = xSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rois = readRois(roi, scratch);

    if (concat) {
        if (xComplex) {
            const auto cat = stem::signal::extractsigroi_concat(
                coerce::viewComplex(x, scratch), rois.as_ref(), scratch.allocator());
            if (!cat.is_ok() || cat->empty()) return createComplexMatrix(0u, 1u, mr);
            return fromBuffer(Dims{cat->size(), 1u}, cat->as_ref(), ValueType::COMPLEX, mr);
        }
        const auto xv = coerce::viewDouble(x, scratch);
        const auto cat = stem::signal::extractsigroi_concat(xv, rois.as_ref(), scratch.allocator());
        if (!cat.is_ok() || cat->empty()) return Value::matrix(0u, 1u, realOutType, mr);
        return fromBuffer(Dims{cat->size(), 1u}, cat->as_ref(), realOutType, mr);
    }

    const keel::usize N = rois.size();
    Value out = cells::create(N, N == 0u ? 0u : 1u, mr);
    const auto xcv = xComplex ? coerce::viewComplex(x, scratch) : keel::ArrayRef<keel::c64>{};
    ExtractRoiCellCtx ctx{
        &out, xComplex, realOutType,
        xComplex ? xcv.data() : nullptr,
        xComplex ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(x, scratch),
        mr
    };
    stem::signal::for_each_roi_slice(rois.as_ref(), keel::as<keel::i64>(x.numel()), &assignRoiCell, &ctx);
    return out;
}

Value sigrangebinmask(const Value &x, const Value &bounds, keel::Allocator *mr)
{
    if ((!bounds.isNumeric() && !bounds.isLogical()) || bounds.isComplex())
        throw Error("sigrangebinmask: bound must be a real numeric scalar or Mx2 bounds matrix",
                    0, 0, "sigrangebinmask", "", "numkit:sigrangebinmask:BadBound");
    if (x.isComplex())
        throw Error("sigrangebinmask: x must be real numeric",
                    0, 0, "sigrangebinmask", "", "numkit:sigrangebinmask:inputType");
    const keel::usize L = x.numel();
    Value out = numkit::createForDims(x.dims(), ValueType::LOGICAL, mr);
    if (L == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::MutArrayRef<keel::u8> dst(out.logicalSpanMut().data(), L);
    if (bounds.numel() == 1u) {
        const keel::f64 thr = bounds.toScalar();
        if (keel::is_nan(thr))
            throw Error("sigrangebinmask: bound must not be NaN",
                        0, 0, "sigrangebinmask", "", "numkit:sigrangebinmask:BadBound");
        stem::signal::sigrangebinmask_gt(xv, thr, dst);
    } else if ((bounds.dims().ndim() == 2u && bounds.dims().cols() == 2u) || bounds.numel() == 2u) {
        const keel::usize m = (bounds.dims().cols() == 2u) ? bounds.dims().rows() : 1u;
        const keel::Error err = stem::signal::sigrangebinmask_bounds(
            xv, keel::MatRef<keel::f64>(coerce::viewDouble(bounds, scratch), m, 2u), dst);
        if (!err.is_ok())
            throw Error("sigrangebinmask: bounds must satisfy lower <= upper without NaNs",
                        0, 0, "sigrangebinmask", "", "numkit:sigrangebinmask:BadBound");
    } else {
        throw Error("sigrangebinmask: bound must be scalar or Mx2 matrix",
                    0, 0, "sigrangebinmask", "", "numkit:sigrangebinmask:BadBound");
    }
    return out;
}

} // namespace numkit::signal
