// src/module.cpp — Table-driven Signal Processing Toolbox registration & plugin entry point.

#include "signal_internal.hpp"
#include <numkit/dsp.hpp>
#include <numkit/signal.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

#include <keel/ref.h>

namespace numkit::signal {

namespace {

using sys::entry;
using sys::entryMulti;
using sys::entryMultiOpts;

constexpr BuiltinEntry kSignalEntries[] = {
    // DSP primitives re-exported under signal
    entry<"fft",       &dsp::fft,       1u>(),
    entry<"ifft",      &dsp::ifft,      1u>(),
    entry<"fft2",      &dsp::fft2,      1u>(),
    entry<"ifft2",     &dsp::ifft2,     1u>(),
    entry<"fftn",      &dsp::fftn,      1u>(),
    entry<"ifftn",     &dsp::ifftn,     1u>(),
    entry<"czt",       &dsp::czt,       1u>(),
    entry<"fftshift",  &dsp::fftshift,  1u>(),
    entry<"ifftshift", &dsp::ifftshift, 1u>(),
    entry<"interpft",  &dsp::interpft,  2u>(),
    entry<"nextpow2",  &dsp::nextpow2,  1u>(),
    entry<"conv",      &dsp::conv,      2u>(),
    entryMulti<"deconv", 2u, 3u, 2u, &dsp::deconv>(),
    entryMulti<"xcorr",  1u, 4u, 2u, &dsp::xcorr>(),
    entry<"conv2",     &dsp::conv2,     2u>(),
    entry<"filter2",   &dsp::filter2,   2u>(),
    entry<"convn",     &dsp::convn,     2u>(),
    entryMulti<"xcov",   1u, 4u, 2u, &dsp::xcov>(),
    entryMulti<"filter", 3u, 5u, 2u, &dsp::filter>(),
    entry<"filtfilt",  &dsp::filtfilt,  3u>(),

    // Transforms
    entry<"dct",         &dct,         1u>(),
    entry<"idct",        &idct,        1u>(),
    entry<"fwht",        &fwht,        1u>(),
    entry<"ifwht",       &ifwht,       1u>(),
    entry<"hilbert",     &hilbert,     1u>(),
    entryMulti<"envelope", 1u, 3u, 2u, &envelope>(),
    entry<"goertzel",    &goertzel,    1u>(),
    entry<"unwrap",      &unwrap,      1u>(),
    entry<"dftmtx",      &dftmtx,      1u>(),
    entryMulti<"bitrevorder", 1u, 1u, 2u, &bitrevorder>(),
    entry<"dst",         &dst,         1u>(),
    entry<"idst",        &idst,        1u>(),
    entryMulti<"rceps",  1u, 1u, 2u,   &rceps>(),
    entryMulti<"cceps",  1u, 2u, 2u,   &cceps>(),
    entry<"icceps",      &icceps,      1u>(),

    // Convolution & Delay
    entry<"cconv",       &cconv,       2u>(),
    entry<"convmtx",     &convmtx,     2u>(),
    entry<"xcorr2",      &xcorr2,      1u>(),
    entry<"finddelay",   &finddelay,   2u>(),
    entryMultiOpts<"alignsignals", 2u, 2u, 3u, &alignsignals>(),

    // Digital Filtering & Smoothing
    entryMulti<"buffer", 2u, 4u, 3u, &buffer>(),
    entry<"uencode",     &uencode,     2u>(),
    entry<"udecode",     &udecode,     2u>(),
    entry<"polyscale",   &polyscale,   2u>(),
    entry<"polystab",    &polystab,    1u>(),
    entryMulti<"shiftdata", 1u, 2u, 3u, &shiftdata>(),
    entry<"unshiftdata", &unshiftdata, 3u>(),
    entry<"sosfilt",     &sosfilt,     2u>(),
    entry<"sosfiltfilt", &sosfiltfilt, 2u>(),
    entry<"medfilt1",    &medfilt1,    1u>(),
    entry<"fillgaps",    &fillgaps,    1u>(),
    entry<"lowpass",     &lowpass,     2u>(),
    entry<"highpass",    &highpass,    2u>(),
    entry<"bandpass",    &bandpass,    2u>(),
    entry<"bandstop",    &bandstop,    2u>(),

    // Filter Analysis & Predicates
    entryMulti<"freqz",      1u, 5u, 2u, &freqz>(),
    entryMulti<"phasez",     1u, 6u, 2u, &phasez>(),
    entryMulti<"grpdelay",   1u, 6u, 2u, &grpdelay>(),
    entryMulti<"impz",       1u, 5u, 2u, &impz>(),
    entry<"impzlength",      &impzlength, 1u>(),
    entryMulti<"stepz",      1u, 5u, 2u, &stepz>(),
    entryMulti<"phasedelay", 1u, 5u, 2u, &phasedelay>(),
    entryMulti<"zerophase",  1u, 6u, 3u, &zerophase>(),
    entry<"isfir",       &isfir,       1u>(),
    entry<"isstable",    &isstable,    1u>(),
    entry<"isminphase",  &isminphase,  1u>(),
    entry<"ismaxphase",  &ismaxphase,  1u>(),
    entry<"islinphase",  &islinphase,  1u>(),
    entry<"isallpass",   &isallpass,   1u>(),
    entry<"filtord",     &filtord,     1u>(),
    entry<"firtype",     &firtype,     1u>(),
    entry<"filternorm",  &filternorm,  2u>(),

    // FIR / IIR / Analog Filter Design
    entryMulti<"butter",    2u, 5u, 4u, &butter>(),
    entry<"fir1",           &fir1,      2u>(),
    entry<"firls",          &firls,     3u>(),
    entry<"fir2",           &fir2,      3u>(),
    entryMulti<"firpm",     3u, 6u, 2u, &firpm>(),
    entryMulti<"sgolay",    2u, 3u, 2u, &sgolay>(),
    entry<"sgolayfilt",     &sgolayfilt, 3u>(),
    entryMulti<"buttap",    1u, 1u, 3u, &buttap>(),
    entryMulti<"cheb1ap",   2u, 2u, 3u, &cheb1ap>(),
    entryMulti<"cheb2ap",   2u, 2u, 3u, &cheb2ap>(),
    entryMulti<"ellipap",   3u, 3u, 3u, &ellipap>(),
    entryMulti<"besselap",  1u, 1u, 3u, &besselap>(),
    entryMulti<"lp2lp",     3u, 5u, 4u, &lp2lp>(),
    entryMulti<"lp2hp",     3u, 5u, 4u, &lp2hp>(),
    entryMulti<"lp2bp",     4u, 6u, 4u, &lp2bp>(),
    entryMulti<"lp2bs",     4u, 6u, 4u, &lp2bs>(),
    entryMulti<"bilinear",  3u, 6u, 4u, &bilinear>(),
    entryMulti<"impinvar",  2u, 4u, 2u, &impinvar>(),
    entryMulti<"freqs",     2u, 3u, 2u, &freqs>(),
    entryMulti<"cheby1",    3u, 6u, 4u, &cheby1>(),
    entryMulti<"cheby2",    3u, 6u, 4u, &cheby2>(),
    entryMulti<"ellip",     4u, 7u, 4u, &ellip>(),
    entryMulti<"besself",   2u, 5u, 4u, &besself>(),
    entryMulti<"buttord",   4u, 5u, 2u, &buttord>(),
    entryMulti<"cheb1ord",  4u, 5u, 2u, &cheb1ord>(),
    entryMulti<"cheb2ord",  4u, 5u, 2u, &cheb2ord>(),
    entryMulti<"kaiserord", 3u, 5u, 4u, &kaiserord>(),
    entryMulti<"ellipord",  4u, 5u, 2u, &ellipord>(),
    entryMulti<"firpmord",  3u, 5u, 4u, &firpmord>(),

    // Filter Conversions
    entryMulti<"cell2sos", 1u, 1u, 2u, &cell2sos>(),
    entryMulti<"ctf2zp",   1u, 3u, 3u, &ctf2zp>(),
    entry<"scaleFilterSections", &scaleFilterSections, 2u>(),
    entryMulti<"tf2sos",   2u, 4u, 2u, &tf2sos>(),
    entryMulti<"zp2sos",   2u, 6u, 2u, &zp2sos>(),
    entryMulti<"sos2tf",   1u, 2u, 2u, &sos2tf>(),
    entryMulti<"sos2zp",   1u, 2u, 3u, &sos2zp>(),
    entryMulti<"tf2zpk",   1u, 2u, 3u, &tf2zpk>(),
    entryMulti<"tf2ss",    2u, 2u, 4u, &tf2ss>(),
    entryMulti<"ss2tf",    4u, 5u, 2u, &ss2tf>(),
    entryMulti<"ss2zp",    4u, 5u, 3u, &ss2zp>(),
    entryMulti<"zp2ss",    3u, 3u, 4u, &zp2ss>(),
    entryMulti<"sos2ss",   1u, 2u, 4u, &sos2ss>(),
    entryMulti<"ss2sos",   4u, 7u, 2u, &ss2sos>(),

    // Multirate
    entry<"downsample", &downsample, 2u>(),
    entry<"upsample",   &upsample,   2u>(),
    entry<"decimate",   &decimate,   2u>(),
    entryMultiOpts<"resample", 2u, 2u, 3u, &resample>(),
    entry<"upfirdn",    &upfirdn,    2u>(),
    entryMulti<"interp",     2u, 4u, 2u, &interp>(),
    entry<"intfilt",    &intfilt,    3u>(),
    entry<"fftfilt",    &fftfilt,    2u>(),

    // Spectral & Time-Frequency Analysis
    entryMultiOpts<"pspectrum",   1u, 1u, 3u, &pspectrum>(),
    entryMultiOpts<"periodogram", 1u, 1u, 3u, &periodogram>(),
    entryMultiOpts<"pmusic",      2u, 2u, 2u, &pmusic>(),
    entryMultiOpts<"peig",        2u, 2u, 2u, &peig>(),
    entryMultiOpts<"pwelch",      1u, 1u, 3u, &pwelch>(),
    entryMultiOpts<"cpsd",        2u, 2u, 2u, &cpsd>(),
    entryMultiOpts<"mscohere",    2u, 2u, 2u, &mscohere>(),
    entryMultiOpts<"tfestimate",  2u, 2u, 2u, &tfestimate>(),
    entryMultiOpts<"pyulear",     2u, 2u, 3u, &pyulear>(),
    entryMultiOpts<"pburg",       2u, 2u, 3u, &pburg>(),
    entryMultiOpts<"spectrogram", 1u, 1u, 6u, &spectrogram>(),
    entryMultiOpts<"stft",        1u, 1u, 3u, &stft>(),
    entryMultiOpts<"istft",       1u, 1u, 2u, &istft>(),
    entryMulti<"iscola",          2u, 3u, 3u, &iscola>(),

    // Windows
    entry<"hamming",        &hamming,        1u>(),
    entry<"hann",           &hann,           1u>(),
    entry<"hanning",        &hanning,        1u>(),
    entry<"blackman",       &blackman,       1u>(),
    entry<"kaiser",         &kaiser,         1u>(),
    entry<"rectwin",        &rectwin,        1u>(),
    entry<"bartlett",       &bartlett,       1u>(),
    entry<"triang",         &triang,         1u>(),
    entry<"tukeywin",       &tukeywin,       1u>(),
    entry<"flattopwin",     &flattopwin,     1u>(),
    entry<"gausswin",       &gausswin,       1u>(),
    entry<"chebwin",        &chebwin,        1u>(),
    entry<"parzenwin",      &parzenwin,      1u>(),
    entry<"nuttallwin",     &nuttallwin,     1u>(),
    entry<"taylorwin",      &taylorwin,      1u>(),
    entry<"blackmanharris", &blackmanharris, 1u>(),
    entry<"bohmanwin",      &bohmanwin,      1u>(),
    entry<"barthannwin",    &barthannwin,    1u>(),
    entryMulti<"dpss", 2u, 4u, 2u, &dpss>(),

    // Waveforms
    entry<"chirp",     &chirp,     1u>(),
    entry<"vco",       &vco,       1u>(),
    entryMulti<"modulate",  3u, 5u, 2u, &modulate>(),
    entryMulti<"demod",     3u, 5u, 2u, &demod>(),
    entry<"rectpuls",  &rectpuls,  1u>(),
    entry<"tripuls",   &tripuls,   1u>(),
    entryMulti<"gauspuls",  1u, 5u, 3u, &gauspuls>(),
    entry<"pulstran",  &pulstran,  3u>(),
    entry<"square",    &square,    1u>(),
    entry<"sawtooth",  &sawtooth,  1u>(),
    entry<"sinc",      &sinc,      1u>(),
    entry<"gmonopuls", &gmonopuls, 1u>(),
    entry<"diric",     &diric,     2u>(),

    // Spectral Metrics & Tones
    entry<"bandpower",        &bandpower,        1u>(),
    entryMulti<"meanfreq",    1u, 4u, 2u,        &meanfreq>(),
    entryMulti<"medfreq",     1u, 4u, 2u,        &medfreq>(),
    entry<"enbw",             &enbw,             1u>(),
    entryMultiOpts<"obw",     1u, 1u, 4u,        &obw>(),
    entryMulti<"powerbw",     1u, 5u, 4u,        &powerbw>(),
    entry<"spectralcrest",    &spectralcrest,    1u>(),
    entry<"spectralflatness", &spectralflatness, 1u>(),
    entry<"spectralentropy",  &spectralentropy,  1u>(),
    entry<"spectralkurtosis", &spectralkurtosis, 1u>(),
    entry<"spectralskewness", &spectralskewness, 1u>(),
    entryMulti<"snr",         1u, 6u, 2u,        &snr>(),
    entryMulti<"sinad",       1u, 4u, 2u,        &sinad>(),
    entryMulti<"thd",         1u, 6u, 3u,        &thd>(),
    entryMulti<"sfdr",        1u, 4u, 3u,        &sfdr>(),
    entryMultiOpts<"instfreq", 1u, 1u, 2u,       &instfreq>(),
    entryMultiOpts<"instbw",   1u, 1u, 2u,       &instbw>(),

    // Parametric Modeling
    entryMulti<"levinson",  1u, 2u, 3u, &levinson>(),
    entryMulti<"rlevinson", 2u, 2u, 4u, &rlevinson>(),
    entryMulti<"aryule",    2u, 2u, 3u, &aryule>(),
    entryMulti<"arburg",    2u, 2u, 3u, &arburg>(),
    entryMulti<"lpc",       1u, 2u, 2u, &lpc>(),
    entryMulti<"ac2poly",   1u, 1u, 2u, &ac2poly>(),
    entry<"poly2ac",        &poly2ac,   1u>(),
    entryMulti<"ac2rc",     1u, 1u, 2u, &ac2rc>(),
    entryMulti<"schurrc",   1u, 1u, 2u, &schurrc>(),
    entry<"rc2ac",          &rc2ac,     2u>(),
    entryMulti<"poly2rc",   1u, 2u, 2u, &poly2rc>(),
    entryMulti<"rc2poly",   1u, 2u, 2u, &rc2poly>(),
    entry<"is2rc",          &is2rc,     1u>(),
    entry<"rc2is",          &rc2is,     1u>(),
    entry<"lar2rc",         &lar2rc,    1u>(),
    entry<"rc2lar",         &rc2lar,    1u>(),
    entryMulti<"arcov",     2u, 2u, 2u, &arcov>(),
    entryMulti<"armcov",    2u, 2u, 2u, &armcov>(),
    entryMulti<"prony",     3u, 3u, 2u, &prony>(),
    entryMulti<"stmcb",     3u, 6u, 2u, &stmcb>(),
    entryMulti<"corrmtx",   2u, 3u, 2u, &corrmtx>(),
    entry<"poly2lsf",       &poly2lsf,  1u>(),
    entry<"lsf2poly",       &lsf2poly,  1u>(),
    entryMultiOpts<"invfreqs", 4u, 4u, 2u, &invfreqs>(),
    entryMultiOpts<"invfreqz", 4u, 4u, 2u, &invfreqz>(),

    // Peaks, dB, Pulse, ROI, Utils & Vibration
    entryMultiOpts<"findpeaks",     1u, 1u, 4u, &findpeaks>(),
    entry<"db",              &db,             1u>(),
    entry<"db2mag",          &db2mag,         1u>(),
    entry<"mag2db",          &mag2db,         1u>(),
    entry<"db2pow",          &db2pow,         1u>(),
    entry<"pow2db",          &pow2db,         1u>(),
    entryMulti<"statelevels",        1u, 4u, 3u, &statelevels>(),
    entryMultiOpts<"midcross",       1u, 1u, 2u, &midcross>(),
    entryMultiOpts<"risetime",       1u, 1u, 5u, &risetime>(),
    entryMultiOpts<"falltime",       1u, 1u, 5u, &falltime>(),
    entryMultiOpts<"slewrate",       1u, 1u, 5u, &slewrate>(),
    entryMultiOpts<"overshoot",      1u, 1u, 3u, &overshoot>(),
    entryMultiOpts<"undershoot",     1u, 1u, 3u, &undershoot>(),
    entryMultiOpts<"settlingtime",   2u, 1u, 3u, &settlingtime>(),
    entryMultiOpts<"pulsewidth",     1u, 1u, 4u, &pulsewidth>(),
    entryMultiOpts<"pulseperiod",    1u, 1u, 5u, &pulseperiod>(),
    entryMultiOpts<"pulsesep",       1u, 1u, 5u, &pulsesep>(),
    entryMultiOpts<"dutycycle",      1u, 1u, 5u, &dutycycle>(),
    entry<"binmask2sigroi",  &binmask2sigroi, 1u>(),
    entry<"sigroi2binmask",  &sigroi2binmask, 1u>(),
    entry<"extendsigroi",    &extendsigroi,   3u>(),
    entry<"shortensigroi",   &shortensigroi,  3u>(),
    entry<"mergesigroi",     &mergesigroi,    2u>(),
    entry<"removesigroi",    &removesigroi,   2u>(),
    entry<"extractsigroi",   &extractsigroi,  2u>(),
    entry<"sigrangebinmask", &sigrangebinmask, 2u>(),
    entryMulti<"seqperiod",  1u, 2u, 2u,      &seqperiod>(),
    entryMultiOpts<"zerocrossrate", 1u, 1u, 2u, &zerocrossrate>(),
    entryMulti<"cusum",      1u, 6u, 4u,      &cusum>(),
    entry<"rms",             &rms,            1u>(),
    entry<"rssq",            &rssq,           1u>(),
    entry<"peak2peak",       &peak2peak,      1u>(),
    entry<"peak2rms",        &peak2rms,       1u>(),
    entryMultiOpts<"envspectrum",   1u, 1u, 4u, &envspectrum>(),
    entryMultiOpts<"tachorpm",      2u, 2u, 3u, &tachorpm>(),
    entryMulti<"rainflow",          1u, 3u, 5u, &rainflow>(),
    entryMultiOpts<"tsa",           3u, 3u, 4u, &tsa>(),
};

constexpr BuiltinEntry kDspEntries[] = {
    entry<"IIRFilter",               &iirFilter,               0u>(),
    entry<"FIRInterpolator",         &firInterpolator,         0u>(),
    entry<"VariableFractionalDelay", &variableFractionalDelay, 0u>(),
    entry<"ArrayPlot",               &arrayPlot,               0u>(),
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("signal", keel::ArrayRef<BuiltinEntry>(kSignalEntries));
    ctx.registerFunctions("dsp", keel::ArrayRef<BuiltinEntry>(kDspEntries));
    detail::registerDspClasses(ctx);
}

} // namespace numkit::signal

#if !defined(NUMKIT_STATIC_PLUGIN)
extern "C" NUMKIT_PLUGIN_EXPORT keel::u32 numkit_plugin_abi_version() noexcept
{
    return NUMKIT_PLUGIN_ABI_VERSION;
}

extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::signal::install(ctx);
    return true;
}
#endif
