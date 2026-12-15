// src/quantizers_poly.cpp — uencode, udecode, polyscale, polystab.

#include "signal_internal.hpp"
#include <numkit/signal.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::signal {

Value uencode(const Value &u, const Value &nArg, const Value &vArg,
              const Value &signedArg, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nArg, 2, "N", "uencode"), 2, "N", "uencode");
    const keel::f64 vPeak = (!vArg.isUnset() && !vArg.isEmpty())
        ? argcheck::expectedReal(vArg, 3, "V", "uencode")
        : 1.0;

    bool signedOut = false;
    if (!signedArg.isUnset() && !signedArg.isEmpty()) {
        const keel::StringRef s = argcheck::expectedTextScalar(
            signedArg, 4, "signFlag", "uencode", "BadSignFlag");
        if (s.equals_ignore_ascii_case("signed")) signedOut = true;
        else if (!s.equals_ignore_ascii_case("unsigned"))
            throw Error("uencode: sign flag must be 'signed' or 'unsigned'",
                        0, 0, "uencode", "", "numkit:uencode:BadSignFlag");
    }

    if (n < 2 || n > 32)
        throw Error("uencode: N must be in [2, 32]", 0, 0, "uencode", "", "numkit:uencode:BadN");
    if (vPeak <= 0.0)
        throw Error("uencode: V must be positive", 0, 0, "uencode", "", "numkit:uencode:NeedPosRealScalar");

    const ValueType vt = intTypeForBits(keel::as<keel::usize>(n), signedOut);
    if (u.numel() == 0u) return Value::forDims(u.dims(), vt, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto uView = coerce::viewDouble(u, scratch);
    auto qBuf = scratch.alloc_slice<keel::f64>(u.numel());
    stem::signal::uencode_quantize(uView, vPeak, n, signedOut, qBuf);
    return fromBuffer(u.dims(), keel::ArrayRef<keel::f64>(qBuf.data(), qBuf.size()), vt, mr);
}

Value udecode(const Value &u, const Value &nArg, const Value &vArg,
              const Value &satArg, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nArg, 2, "N", "udecode"), 2, "N", "udecode");
    const keel::f64 vPeak = (!vArg.isUnset() && !vArg.isEmpty())
        ? argcheck::expectedReal(vArg, 3, "V", "udecode")
        : 1.0;

    bool wrap = false;
    if (!satArg.isUnset() && !satArg.isEmpty()) {
        const keel::StringRef s = argcheck::expectedTextScalar(
            satArg, 4, "peakMode", "udecode", "BadMode");
        if (s.equals_ignore_ascii_case("wrap")) wrap = true;
        else if (!s.equals_ignore_ascii_case("saturate"))
            throw Error("udecode: overflow mode must be 'saturate' or 'wrap'",
                        0, 0, "udecode", "", "numkit:udecode:BadMode");
    }

    if (n < 2 || n > 32)
        throw Error("udecode: N must be in [2, 32]", 0, 0, "udecode", "", "numkit:udecode:BadN");
    if (vPeak <= 0.0)
        throw Error("udecode: V must be positive", 0, 0, "udecode", "", "numkit:udecode:NeedPosRealScalar");

    const ValueType ut = u.type();
    const keel::usize bw = intBitWidth(ut);
    if (bw == 0u || bw > 32u)
        throw Error("udecode: input must be int8/16/32 or uint8/16/32",
                    0, 0, "udecode", "", "numkit:udecode:BadInputType");
    const bool isSigned = isSignedIntegerType(ut);

    Value out = Value::forDims(u.dims(), ValueType::DOUBLE, mr);
    if (u.numel() == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::signal::udecode_values(coerce::viewDouble(u, scratch), n, vPeak, isSigned, wrap,
                                 {out.dataMut<keel::f64>(), out.numel()});
    return out;
}

Value polyscale(const Value &p, const Value &scale, keel::Allocator *mr)
{
    argcheck::requireFloat(p, "polyscale", "p", 1);
    argcheck::requireFloat(scale, "polyscale", "scale", 2);
    const bool pSingle = (p.type() == ValueType::SINGLE);
    if (p.isEmpty())
        return Value::matrix(0u, 0u, pSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    const bool pIsColVec = (p.dims().ndim() == 2u && p.dims().rows() > 1u && p.dims().cols() == 1u);
    if (pIsColVec) {
        const keel::usize m = p.dims().rows();
        const keel::usize scaleN = scale.numel();
        if (scaleN != 1u && scaleN != m)
            throw Error("polyscale: scale must be a scalar or a vector matching the polynomial length",
                        0, 0, "polyscale", "", "numkit:polyscale:BadScale");
        const keel::usize total = m * m;
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (p.isComplex() || scale.isComplex()) {
            Value out = Value::matrix(m, m, ValueType::COMPLEX, mr);
            keel::discard(stem::signal::polyscale_outer(
                coerce::viewComplex(p, scratch), coerce::viewComplex(scale, scratch),
                keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), total}, m, m),
                scratch.allocator()));
            return out;
        }
        Value out = Value::matrix(m, m, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::polyscale_outer(
            coerce::viewDouble(p, scratch), coerce::viewDouble(scale, scratch),
            keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), total}, m, m),
            scratch.allocator()));
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), pSingle, mr);
    }

    const bool pIsVec = p.dims().isVector();
    const keel::usize n = pIsVec ? p.numel() : p.dims().cols();
    const keel::usize scaleN = scale.numel();
    if (scaleN != 1u && scaleN != n)
        throw Error("polyscale: scale must be a scalar or a vector matching the polynomial length",
                    0, 0, "polyscale", "", "numkit:polyscale:BadScale");

    const keel::usize m = pIsVec ? 1u : p.dims().rows();
    const keel::usize total = m * n;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (p.isComplex() || scale.isComplex()) {
        Value out = Value::matrix(m, n, ValueType::COMPLEX, mr);
        keel::discard(stem::signal::polyscale(
            keel::MatRef<keel::c64>(coerce::viewComplex(p, scratch), m, n),
            coerce::viewComplex(scale, scratch),
            keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), total}, m, n),
            scratch.allocator()));
        return out;
    }

    Value out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::polyscale(
        keel::MatRef<keel::f64>(coerce::viewDouble(p, scratch), m, n),
        coerce::viewDouble(scale, scratch),
        keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), total}, m, n),
        scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), pSingle, mr);
}

Value polystab(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "polystab", "a", 1);
    const bool aSingle = (a.type() == ValueType::SINGLE);
    if (a.dims() == Dims())
        return Value::matrix(0u, 0u, aSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    argcheck::requireFloat(a, "polystab", "a", 1, argcheck::Attr::Vector);
    if (a.isEmpty())
        return Value::matrix(0u, 0u, aSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) {
        keel::Array<keel::c64> res(scratch.allocator());
        keel::discard(stem::signal::polystab_trim(coerce::viewComplex(a, scratch), res, scratch.allocator()));
        return fromRow(res.as_ref(), mr);
    }

    keel::Array<keel::f64> res(scratch.allocator());
    keel::discard(stem::signal::polystab_trim(coerce::viewDouble(a, scratch), res, scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(fromRow(res.as_ref(), mr), aSingle, mr);
}

} // namespace numkit::signal
