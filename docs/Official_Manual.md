---
title: DecayCore Technical Reference
description: Technical reference for the DecayCore DSP pipeline, correction controls, phase strategies, safety policies, and exported filters.
hide_page_heading: true
permalink: /how-it-works/pipeline/
---

# DecayCore Technical Reference

## In brief

DecayCore separates measurement alignment, target matching, phase construction, decay control, safety limiting, FIR synthesis, and export. This page describes that pipeline and the controls that affect it. For operating instructions, use the [User Manual]({{ '/manual/' | relative_url }}).

## 1. Processing model

DecayCore treats a room measurement as several related problems rather than one response to invert:

- propagation delay and channel alignment
- broad magnitude error relative to a target
- unreliable reflection cancellations and narrow detail
- minimum- and excess-phase behavior
- low-frequency energy decay
- playback headroom and FIR realization

The correction remains cuts-first. Boost is allowed only within configured limits and acoustic-confidence policy; deep-null filling is not a design goal.

## 2. Pipeline order

The high-level processing sequence is:

1. Read and validate Left and Right measurements.
2. Establish frequency grids, timing anchors, and measurement metadata.
3. Remove time of flight before excess-phase analysis.
4. Align measurements and the selected target for comparison.
5. Estimate acoustic confidence and apply smoothing or frequency-dependent windowing.
6. Form bounded magnitude correction.
7. Apply low-bass, excursion, slope, and boost/cut guards.
8. Apply optional Temporal Decay Control and Hybrid IIR modal cuts. In Hybrid IIR and miniDSP modes, the finished magnitude correction moves into a PEQ bank and the FIR keeps phase only.
9. Construct the selected phase response and apply phase safety guards.
10. Synthesize, align, gain-stage, and window the FIR impulse.
11. In Bounded Phase and Split Phase, apply DecayTrim to the finished FIR pair, then CounterBass when it is switched on (see section 7).
12. Validate the final response and export filters, configurations, plots, and summary data.

Automatic mode wraps this pipeline in target selection, candidate search, ranking, refinement, and final validation. It does not replace the DSP guards. Its **Full range** goal adds one bounded 1/1-octave stage above the bass correction band (see section 5).

## 3. Measurement inputs

### Text frequency response

Text input supplies frequency, magnitude, and phase. Phase authority depends on valid, consistently referenced phase data. Header and comment rows are ignored.

### WAV impulse response

WAV input preserves time-domain information used for alignment and metadata extraction. Files from one measurement set must keep common timing and relative gain. Per-channel normalization or independent peak movement destroys information needed by stereo and bass-integration workflows.

### Measurement metadata

Packaged measurement sessions can provide repeat quality, timing, harmonic curves, interaural cross-correlation evidence, and RT60 estimates. Features degrade conservatively when optional metadata is absent; missing evidence must not be invented from unrelated cached data.

## 4. Target formation

Manual modes use the selected built-in or custom target. Automatic mode supports three strategies:

- **Auto: search best built-in** compares supported built-in curves using the same measurement context.
- **Adaptive: derive target from room acoustics** scores built-in curves to select a base, then makes bounded low-frequency changes from broad stereo evidence.
- **Use selected target curve from Target page** locks the manually selected target.

Target leveling and correction are separate operations. Leveling establishes the reference offset; magnitude correction then shapes the measured response toward the target within the permitted band and limits.

## 5. Magnitude controls

| Control | Technical role |
|---|---|
| Correction lower/upper limit | Bounds the frequency region where correction is active. |
| Max boost / Max cut | Limits positive and negative correction demand. |
| Smoothing | Reduces sensitivity to narrow response detail. |
| Ignore local correction below | Removes small local correction features while retaining broader shape. |
| Slope limits | Bound rapid correction changes per octave. |
| Low-bass boost lock | Blocks boost below the selected frequency while retaining permitted cuts. |
| Excursion Protection | Reduces risky low-frequency boost demand. |
| Stereo Link | Coordinates channel decisions without requiring identical filters. |

The configured boost limit is a maximum authority, not a requested amount. Below 200 Hz it rises by up to 5 dB with measurement confidence, except in Raw DSP. Automatic mode may apply a stricter effective limit during search and finalization.

### Full range goal (Automatic mode)

By default, magnitude correction stops at the upper correction limit. The Automatic goal **Full range** adds a post-limit stage after the bass band's transition fade:

1. The error is the target minus the levelled measurement, smoothed to 1/1 octave, with the same soft dead band as the bass correction.
2. It is limited to +3 dB boost and -6 dB cut, or to the filter's own boost and cut limits if those are lower.
3. Boost fades out between 10 and 16 kHz and is zero above 16 kHz; cuts apply up to the top. Treble roll-off at the microphone is mostly tweeter directivity and microphone angle, not room.
4. The stage fades in above the bass band with the complement of the band's transition fade, and measurement coverage limits it like the bass correction.

Target selection, search, ranking and the bass correction run as **Balanced**, so the bass part of the filter and the score are Balanced's. Basic and Advanced never apply the stage, and subwoofer outputs are always built without it.

## 6. Frequency-dependent analysis

Adaptive Frequency-Domain Windowing (A-FDW) adjusts analysis bandwidth across frequency and confidence. Lower frequencies need enough resolution to describe room modes; higher frequencies need stronger protection from reflection-driven fine structure. The resulting bandwidth is analysis policy, not a separate output filter.

Confidence weighting reduces correction authority where measurements are inconsistent, cancellation-dominated, or otherwise weak. Smoothing and regularization still apply alongside it.

## 7. Temporal Decay Control

Temporal Decay Control (TDC) addresses supported low-frequency energy decay separately from magnitude matching. It uses decay evidence to form bounded reduction, subject to strength, maximum-reduction, slope, and frequency policies.

TDC must not create boost or substitute a visually attractive decay estimate for reliable measurement evidence. When decay metadata is unavailable or fails quality checks, the workflow uses its documented conservative fallback and reports it.

### DecayTrim

TDC works on the target per frequency. What still rings after the finished correction is a mismatch between a mode's level and its phase, which shows only in the impulse response. Bounded Phase and Split Phase therefore end with DecayTrim: one short causal least-squares filter per speaker, designed on the measured impulse responses after the finished FIR and convolved into it.

- **Input:** the impulse response of every microphone position of a DecayCore session, solved together. Both speakers need at least five positions; with fewer, the solution would fit those points only. If a position is missing, belongs to another session or has an unusable response, DecayTrim is left out.
- **Goal:** the corrected level itself, smoothed to half an octave and made minimum phase, with the natural timing between subwoofer and main speaker kept. What is left after the first 50 ms weighs most. It does not flatten the response further.
- **Left and right together:** when the time between the speakers is verified, both filters are solved at once and their sum is a goal too. Otherwise, or when that pair is refused, each speaker is designed alone.
- **Range:** about 30–160 Hz, no added latency, average 30–150 Hz level held. Every departure from the finished correction costs, so frequencies the positions disagree on stay as they were.
- **Limits:** at most 3 dB of added gain and 25 ms of added group delay; no meaningful increase in energy before the direct sound; decay in the 63 Hz octave must not get longer, and in the 31.5 and 125 Hz octaves by at most 10 %.
- **Final check:** the pair must shorten the 63 Hz decay by at least 3 % on average, pass FIR validation, and not worsen the bass deviation or the left/right sum beyond fixed limits. A design that fails is tried again closer to the finished correction, then dropped. Both channels get the filter or neither does.

It runs once per exported sample rate on the selected filter, never during the Automatic search. It is not used with other filter types, Bass Integration or separate subwoofer outputs, Hybrid IIR, miniDSP PEQ, FIRs with less than 450 ms after the main peak, corrections that do not cover 40–160 Hz, or measurements made with other programs. The Summary reports the result or the reason.

### CounterBass

CounterBass is optional and off by default. It follows DecayTrim and solves four filters together: each speaker's own, and a support filter that plays the other channel from it. Its goals are those of DecayTrim.

- **Support filters:** below about 90 Hz, starting 10 ms after the direct sound and held 12 dB below the speaker's correction filter.
- **Input:** at least five microphone positions of one DecayCore session at which both speakers have verified timing. With fewer, the solution would fit those points only.
- **Judged:** left, right, their sum and their difference, with the limits of DecayTrim. The 63 Hz decay must shorten by at least 3 % on average over left, right and the sum. Otherwise the export keeps the filters it had.
- **Headroom:** covers the own and the support filter playing in phase.

It works with Bounded Phase and Split Phase, under the same conditions as DecayTrim, and with players that can route each channel to both speakers. The Automatic search never sees the choice, so it does not change the winner. When only some exported rates can use it, the others get silent support files. The gain depends on the room.

## 8. Phase strategies

### Minimum Phase

Constructs a causal minimum-phase realization from the selected magnitude behavior. It normally offers the lowest latency and avoids linear-phase pre-energy.

### Linear Phase

Uses a symmetric linear-phase realization. It preserves linear phase at the cost of latency and potential energy before the main impulse, which is bounded by FIR and export guards.

### Split Phase

Formerly Mixed Phase; saved settings store it as `Mixed`. Applies the magnitude correction in minimum phase everywhere and adds bounded excess-phase correction only below the split frequency, fading to plain minimum phase across the transition width (defaults 180 Hz and 100 Hz). It does not correct crossover phase. The filter itself is not linear-phase in the bass: the aim is a more linear system phase there, while room modes keep the minimum-phase correction that shortens their decay. Correction strength also fades between the full-correction and end frequencies, and the same guards as Bounded Phase apply.

### Bounded Phase

Applies the magnitude correction in minimum phase and adds bounded excess-phase and crossover phase correction up to the phase limit, with an asymmetric impulse layout that balances useful correction, latency, and pre-ringing containment. It is the default filter type. Saved settings store it as `Asymmetric`.

### Phase guards

The phase path includes bounded correction strength, full/fade frequency limits, group-delay gradient containment, alignment checks, and pre-energy validation. Split Phase and Bounded Phase processing also use mode-specific containment. Frequent last-resort guard activation indicates an upstream measurement or policy problem.

## 9. Hybrid IIR + FIR

Hybrid IIR moves the magnitude correction into CamillaDSP peaking filters, so the FIR keeps only phase and group-delay correction and can be short. It is available only when CamillaDSP is the sole player. miniDSP export and FIR-only player files (Equalizer APO, PipeWire, HLC, Roon, JRiver, HQPlayer) turn it off for the run. Subwoofer outputs keep their EQ in the FIR. The workflow:

1. identifies room modes between 20 and 200 Hz from peak height, Q, confidence, group-delay excess, and voice-clarity risk
2. designs up to the configured number of modal cuts (default 3, 0 = off); each transfers the supported FIR cut into a biquad and adds a residual cut only where the mode still rings and passes the residual-authority guard
3. fits a PEQ bank (default 10 filters, up to 100) to the finished FIR gain curve, after boost caps, LF guards, and excursion limits; a FIR shorter than 65,536 taps gets its PEQ from a design pass at that length
4. builds the FIR with a flat magnitude and headroom that covers the IIR chain's true peak
5. moves the high-pass to a CamillaDSP IIR stage and shortens the FIR with tap automation
6. exports the modal cuts and the fitted PEQ as Peaking biquads ahead of the FIR convolver

A modal cut is at most 6 dB and never deeper than the measured peak. The modal-cut gates are internal policy, so saved values from older versions no longer apply. Final IR validation, Automatic mode's realized group-delay check, and the Results plots evaluate the FIR and the IIR chain together. If the PEQ fit fails, the FIR keeps its magnitude correction. A Hybrid result is incomplete if only the FIR WAV is deployed: the FIR alone corrects phase, not magnitude. See [Hybrid IIR + FIR]({{ '/hybrid-iir-fir/' | relative_url }}).

## 10. Bass Integration

Bass Integration analyzes separately measured main and subwoofer impulse responses while preserving their relative timing. It searches crossover, delay, gain, polarity, and optional phase-model choices against left, right, and mono-centre validation scenarios.

With two subwoofers, the Direct DAC / CamillaDSP path combines their measured pressure responses into one reference and exports one shared mono Sub FIR. Reported delay, polarity, gain trim, and all-pass values apply to that shared branch. The result must be verified after deployment because real routing and crossover implementation affect the acoustic sum.

## 11. FIR synthesis and export windowing

After magnitude and phase construction, inverse transformation produces the FIR impulse. Gain staging reserves the requested margin and keeps stereo behavior consistent. The final headroom covers the sinusoidal peak and the step/pulse sample peak; each exported output also passes a deterministic limited pink-noise music test, and one common attenuation keeps the loudest output at least the gain margin below full scale. Alignment places the main impulse according to the filter strategy and convolver requirements.

Export windowing is a later realization step:

- **auto** selects the normal bounded layout
- **rew_asym** applies REW-style asymmetric windowing
- legacy configuration values remain accepted for compatibility when supported

Windowing can change onset, symmetry, tail length, and practical latency. It does not redefine the target or rerun the correction policy. See [IR Export Windowing]({{ '/how-it-works/ir-export-windowing/' | relative_url }}) for the focused explanation.

## 12. Output contract

A normal export can contain:

- Left and Right FIR WAV files in the selected output format
- bypass impulses aligned to the correction filter peak
- CamillaDSP configuration and filter snippets
- `Support_...wav` filters when CounterBass is used
- multi-rate variants when requested
- Sub FIR and crossover information when Bass Integration is active
- `Summary_...txt` with effective settings, guards, warnings, and Automatic-mode decisions

Multi-rate export changes sample rate and tap count by rate family while preserving the intended time span and correction policy. Each rate receives final validation.

### Measuring with the filter

The packaged Measure page can measure the room through a finished 48 kHz filter. The whole playback buffer, reference chirps included, passes through each speaker's chain in software: the exported FIR (f64 overlap-add FFT convolution) and, with Hybrid IIR, the exported peaking filters. The deconvolution keeps the clean sweep, so the captured IR is room × filter. If the filtered buffer would peak above -1 dBFS, the whole buffer is lowered by one gain and the attenuation is reported. The curve is read with the run's IR window widened by the filter's span, so a linear-phase filter's pre-ringing stays inside it, as in the prediction.

Left and right can also be measured at once (from version 1.5.4): both play the same sweep, each through its own filter, and the reference chirps stay on the left speaker. The prediction is then the sum of both measured impulse responses, each through its filter, on the reference chirp's shared time axis. It is drawn only when both measurements come from one DecayCore session with verified timing, because the sum depends on when each speaker arrives.

The result is levelled to the prediction over the run's levelling window and compared in octave bands. Crossovers, subwoofer routing and player gains are not simulated, and the measurement is never saved or offered as the source of a run.

Where the measurement stays off the prediction over at least half an octave of the bass, outside dips of the room and mains hum, the page suggests a refinement: at most three peaking filters that remove half of the difference, limited to -3 dB and +1.5 dB. The refined FIR is measured the same way against the same prediction. It can be saved, as a new run folder with a list of the adjustments, only when that measurement is closer to the prediction; the original filter is not changed and a refined filter is not refined again.

## 13. Reproducibility and caches

Comparable runs require the same application version, measurement content, source type, target policy, sample-rate/tap context, correction limits, phase strategy, and relevant feature settings. Automatic search uses deterministic context and recorded parameters.

Cache entries are reusable only when their signatures cover every input that changes the meaning of the result. Version or compatibility changes invalidate stored work when required. The summary and logs expose enough context to distinguish a fresh computation from compatible reuse.

## 14. Related references

- [Why DecayCore Works]({{ '/how-it-works/why/' | relative_url }}): practical design rationale
- [Academic DSP Explanation]({{ '/how-it-works/math/' | relative_url }}): mathematical model
- [DSP Guards Reference]({{ '/how-it-works/guards/' | relative_url }}): guard taxonomy and triggers
- [Stability and Reproducibility]({{ '/how-it-works/stability/' | relative_url }}): repeatable-run requirements
- [Modes]({{ '/manual/modes/' | relative_url }}): AUTO, Basic, and Advanced policy
