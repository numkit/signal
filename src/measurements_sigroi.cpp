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

namespace numkit::signal {

namespace {

void checkSigroiMat(const Value &roi, const char *fn)
{
    argcheck::requireNumericOrLogical(roi, fn, "roi", 1);
    if (roi.dims().ndim() != 2u || roi.dims().cols() != 2u)
        throw Error(keel::format("{}: roi must be an Nx2 matrix of [start, end] pairs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:roiCols", fn));
}

keel::i64 sigroiInt(const Value &v, keel::i32 argNum, const char *name, const char *fn)
{
    return keel::as<keel::i64>(argcheck::expectedInteger(argcheck::expectedReal(v, argNum, name, fn), argNum, name, fn));
}

keel::Array<stem::signal::SigRoi> readRois(const Value &roi, keel::ArenaTemp &scratch)
{
    const keel::usize n = roi.dims().rows();
    const auto rv = roi.viewDouble(scratch);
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
    Value out = Value::matrix(m, m == 0u ? 0u : 2u, ValueType::DOUBLE, mr);
    if (m > 0u) {
        stem::signal::sigroi_to_col_pairs(
            rois, keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), m * 2u), m, 2u));
    }
    return numkit::narrowDoubleToSingleIf(keel::move(out), narrowSingle, mr);
}

Value allocLogicalLike(const Value &x, keel::Allocator *mr)
{
    const keel::usize L = x.numel();
    return (x.dims().rows() == 1u)
        ? Value::matrix(1u, L, ValueType::LOGICAL, mr)
        : Value::matrix(L, L == 0u ? 0u : 1u, ValueType::LOGICAL, mr);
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
        c->out->cellAt(idx) = (len == 0u)
            ? Value::complexMatrix(0u, 1u, c->mr)
            : Value::fromBuffer(Dims{len, 1u}, keel::ArrayRef<keel::c64>(c->xd + start, len),
                                ValueType::COMPLEX, c->mr);
    } else {
        c->out->cellAt(idx) = (len == 0u)
            ? Value::matrix(0u, 0u, c->realType, c->mr)
            : Value::fromBuffer(Dims{len, 1u}, c->xv.slice(start, len), c->realType, c->mr);
    }
}

} // namespace

Value binmask2sigroi(const Value &msk, keel::Allocator *mr)
{
    const keel::usize L = msk.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> mask(L, keel::u8{0}, scratch.allocator());
    msk.copyAsLogicalBytes(mask.as_mut_ref());
    const auto res = stem::signal::binmask2sigroi(mask.as_ref(), scratch.allocator());
    return res.is_ok() ? roisToValue(res->as_ref(), false, mr) : roisToValue({}, false, mr);
}

Value sigroi2binmask(const Value &roi, const Value &siglen, keel::Allocator *mr)
{
    if (roi.type() == ValueType::LOGICAL || !roi.isNumeric() || roi.isComplex())
        throw Error("sigroi2binmask: roi must be a real numeric Nx2 matrix",
                    0, 0, "sigroi2binmask", "", "numkit:sigroi2binmask:inputType");
    checkSigroiMat(roi, "sigroi2binmask");
    const keel::i64 lenUser = (!siglen.isUnset() && !siglen.isEmpty())
        ? sigroiInt(siglen, 2, "L", "sigroi2binmask") : -1;
    if (lenUser == 0)
        throw Error("sigroi2binmask: L must be positive", 0, 0, "sigroi2binmask", "", "numkit:sigroi2binmask:lenPositive");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rois = readRois(roi, scratch);
    const auto res = stem::signal::sigroi2binmask(rois.as_ref(), lenUser, scratch.allocator());
    const keel::usize len = res.is_ok() ? res->size() : 0u;
    Value out = Value::matrix(len, len == 0u ? 0u : 1u, ValueType::LOGICAL, mr);
    if (len > 0u) keel::copy_n(res->data(), len, out.logicalDataMut());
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
                x.viewComplex(scratch), rois.as_ref(), scratch.allocator());
            if (!cat.is_ok() || cat->empty()) return Value::complexMatrix(0u, 1u, mr);
            return Value::fromBuffer(Dims{cat->size(), 1u}, cat->as_ref(), ValueType::COMPLEX, mr);
        }
        const auto xv = x.viewDouble(scratch);
        const auto cat = stem::signal::extractsigroi_concat(xv, rois.as_ref(), scratch.allocator());
        if (!cat.is_ok() || cat->empty()) return Value::matrix(0u, 1u, realOutType, mr);
        return Value::fromBuffer(Dims{cat->size(), 1u}, cat->as_ref(), realOutType, mr);
    }

    const keel::usize N = rois.size();
    Value out = Value::cell(N, N == 0u ? 0u : 1u, mr);
    const auto xcv = xComplex ? x.viewComplex(scratch) : keel::ArrayRef<keel::c64>{};
    ExtractRoiCellCtx ctx{
        &out, xComplex, realOutType,
        xComplex ? xcv.data() : nullptr,
        xComplex ? keel::ArrayRef<keel::f64>{} : x.viewDouble(scratch),
        mr
    };
    stem::signal::for_each_roi_slice(rois.as_ref(), keel::as<keel::i64>(x.numel()), &assignRoiCell, &ctx);
    return out;
}

Value sigrangebinmask(const Value &x, const Value &bounds, keel::Allocator *mr)
{
    if ((!bounds.isNumeric() && !bounds.isLogical()) || bounds.isComplex())
        throw Error("sigrangebinmask: bound must be a real numeric scalar or 2-element vector",
                    0, 0, "sigrangebinmask", "", "numkit:sigrangebinmask:BadBound");
    const keel::usize L = x.numel();
    Value out = allocLogicalLike(x, mr);
    if (L == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    keel::MutArrayRef<keel::u8> dst(out.logicalDataMut(), L);
    if (bounds.numel() == 1u) {
        stem::signal::sigrangebinmask_gt(xv, bounds.toScalar(), dst);
    } else if (bounds.numel() == 2u) {
        const auto bv = bounds.viewDouble(scratch);
        stem::signal::sigrangebinmask_range(xv, bv[0], bv[1], dst);
    } else {
        throw Error("sigrangebinmask: bound must be scalar or 2-element vector",
                    0, 0, "sigrangebinmask", "", "numkit:sigrangebinmask:BadBound");
    }
    return out;
}

} // namespace numkit::signal
