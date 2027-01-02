---
title: DecayCore DSP Guards Reference
description: Reference for DecayCore's acoustic correction limits, phase and pre-ringing guards, numerical safeguards, dependency clusters, and operational triggers.
hide_page_heading: true
permalink: /how-it-works/guards/
---

# DecayCore DSP Guards Reference

## In brief

Principled guards define acceptable acoustic behavior. Technical guards prevent invalid math, unsafe array state, and unstable FIR output. This page is the complete guard reference, not a tuning guide.

Each entry gives the module, the pipeline stage, typical config keys where there are any, why the guard exists, and what it prevents.

## Principled guards

These define how DecayCore is *intended* to behave acoustically.

### 1. Mixed Excess Mask (LF-only phase blending)
**Location:** dsp/phase_ir_phase_parts/, dsp/phase_ir_phase_models.py
**Stage:** Phase construction

**Why:**
Restricts excess-phase correction primarily to low frequencies with a soft transition band.

**Prevents:**
- Unrealistic full-band phase manipulation
- Audible timing artifacts in mid/high frequencies
- Excessive group delay distortion

### 2. Pre-Energy / Pre-Ringing Guard
**Location:** dsp/phase_ir_guards.py
**Stage:** Post phase-IR generation

**Config (typical):**
- enable_ir_pre_energy_guard
- pre_energy_ratio_max
- max_pre_ringing_db

**Why:**
Limits excessive energy before the main impulse peak to preserve transient realism.

**Prevents:**
- Strong pre-ringing
- Non-physical impulse shapes
- Audible temporal smearing

### 3. Max Boost / Max Cut Limits
**Location:** dsp/correction_mag_parts/, dsp/limits.py
**Stage:** Magnitude correction

**Config (typical):**
- max_boost_db
- max_cut_db
- bass_boost_cap_* (optional LF refinement)

**Why:**
Prevents unrealistic amplification demands on the system.

The Automatic **Full range** goal (`full-range`) adds a correction above `mag_c_max` with its own fixed limits: +3 dB boost and -6 dB cut, never above `max_boost_db` / `max_cut_db`, on a 1/1-octave smoothed error. Its boost fades out from 10 to 16 kHz and is 0 above 16 kHz (`dsp/full_range_correction.py`).

**Prevents:**
- Clipping
- Driver overload
- Unrealistic correction into deep nulls

### 4. Peak Priority Shaping
**Location:** dsp/correction_mag_parts/
**Stage:** Error shaping

**Config (typical):**
- peak_priority_enable
- peak_priority_strength

**Why:**
Reduces boost into narrow dips/nulls where correction is physically ineffective.

**Prevents:**
- Aggressive null-filling
- Excessive localized boost

### 5. Regularization
**Location:** dsp/correction_mag_parts/
**Stage:** Target shaping

**Config (typical):**
- reg_strength

**Why:**
Globally pulls correction toward 0 dB to improve robustness.

**Prevents:**
- Over-aggressive full-band correction
- Excess reliance on hard caps

### 6. Smoothing (Magnitude Domain)
**Location:** dsp/correction_mag_parts/
**Stage:** Target conditioning

**Why:**
Smooths the correction curve to improve spatial robustness and perceptual stability.

**Prevents:**
- Sawtooth filters
- Overfitting to measurement noise

### 7. Confidence-Based Weighting / Target Pull
**Location:** dsp/correction_mag_parts/, dsp/decaycore_dsp.py
**Stage:** Target blending

**Config (typical):**
- conf_floor / conf_ceil
- gamma_cut / gamma_boost

**Why:**
Reduces correction strength in low-confidence regions.

**Prevents:**
- Overcorrection in unreliable measurement areas
- Excess boost in cancellation-dominated regions

### 8. Auto Headroom / Auto Gain
**Location:** dsp/phase_ir_autogain.py, dsp/final_headroom.py
**Stage:** Final normalization

**Config (typical):**
- auto_gain_spike_threshold_db
- gain margin (Automatic mode: 1.10 dB)

**Why:**
Keeps the global output level safe. The final headroom gain covers the sinusoidal peak and the step/pulse sample peak plus the margin. Each exported output is then convolved with a deterministic, limited pink-noise music test, and one common gain (attenuation only) keeps the loudest output's peak at least the margin below full scale, so L/R/sub balance is kept. The summary reports it as `Music-test peak (limited pink noise)`.

**Prevents:**
- Clipping after filter export
- Hidden overload caused by combined boosts

### 9. GD Gradient Limiter
**Location:** dsp/phase_ir_phase_gradient.py
**Stage:** Phase-domain limiting

**Why:**
Constrains extreme group delay slope (ms/octave), especially in LF.

**Prevents:**
- Unrealistic timing behavior
- Excessively steep excess-phase transitions

### 10. Null Guard
**Location:** dsp/correction_baseline.py, dsp/mag_shape.py
**Stage:** Target shaping

**Config (typical):**
- residual_null_guard_enable
- null_guard_depth_db (starts at a 5 dB dip, full weight at 10 dB)

**Why:**
Lowers the target at narrow cancellation nulls, by at most 85 % of the dip's depth and 12 dB. It can only remove boost; it never adds or deepens a cut.

**Prevents:**
- Boost into cancellation nulls

### 11. DecayTrim and CounterBass Limits
**Location:** dsp/bass_ringing.py, dsp/bass_support.py, engine_run_parts/bass_ringing_stage.py, engine_run_parts/bass_support_stage.py
**Stage:** After FIR synthesis (Bounded Phase and Split Phase)

**Why:**
These filters may only shorten bass ringing. Both need at least five microphone positions of a DecayCore measurement, because a filter fitted to fewer holds at those points only. Added gain is limited to 3 dB and added group delay to 25 ms; decay, pre-ringing, bass deviation, and the left/right sum are compared with the finished correction. A design that fails is retried closer to that correction, then dropped for both channels. CounterBass is also held below about 90 Hz and 12 dB below the speaker's correction filter, and its headroom covers both filters playing in phase.

**Prevents:**
- Longer ringing in neighbouring octaves
- Audible pre-ringing
- Different bass timing treatment in the two speakers
- A stereo image pulled towards the other speaker

## Technical guards

These keep the math and array structure valid.
They are always on and are not user-facing.

### 1. IR Shift / Alignment Bounds
**Location:** dsp/phase_ir_align.py
**Stage:** IR alignment

**Why:**
Prevents illegal impulse shifts beyond window boundaries.

**Prevents:**
- Lost impulse peaks
- Index overflow
- Truncated IR

### 2. Alignment Fallback Logic
**Location:** dsp/phase_ir_align.py
**Stage:** Alignment target computation

**Why:**
Falls back to safe defaults if centroid/peak detection fails.

**Prevents:**
- Undefined alignment targets
- Broken timing

### 3. Window Auto-Asymmetry Cap
**Location:** dsp/phase_ir_window.py
**Stage:** Windowing

**Why:**
Limits extreme asymmetric window selections.

**Prevents:**
- Impulse truncation
- Edge instability

### 4. NaN / Inf Sanitization
**Location:** Multiple modules
**Stage:** Throughout pipeline

**Why:**
Keeps numerical behavior stable.

**Prevents:**
- FFT explosions
- Derivative instability
- Invalid magnitude/phase arrays

### 5. Frequency Axis Sanitization
**Location:** dsp/dsp_preprocess.py, dsp/dsp_correction.py
**Stage:** Preprocessing

**Why:**
Guarantees monotonic and unique frequency axis.

**Prevents:**
- Derivative math failure
- Interpolation instability

## Dependency map

This map shows which guards usually dominate when several of them affect the same risk.

Legend:
- A → B : If A is strong, B becomes mostly a safety net.
- A ⇄ B : Partial overlap or tuning interaction.

### Boost / Headroom Cluster
Regularization → Peak Priority → Max Boost/Cut → Auto Headroom

Upstream shaping should reduce how often hard caps are needed.

### Overfitting / Sawtooth Cluster
Smoothing → (reduces need for) Slope Limits
Smoothing ⇄ Regularization
Confidence Weighting ⇄ Regularization

Slope limiting should rarely dominate if smoothing is well tuned.

### Mixed-Phase Stability Cluster
Mixed Excess Mask → (reduces need for) GD Gradient Limiter

If GD limiter activates frequently, the excess mask is too permissive.

### Time-Domain Stability Cluster
Alignment Bounds → Window Cap → Pre-Energy Guard

If pre-energy guard activates often, upstream alignment/window policy should be revised.

## Trigger matrix

Healthy system expectations:

Often active but gentle:
- Confidence weighting
- Smoothing
- Regularization
- Auto headroom

Occasional safety nets:
- Max boost/cut
- Peak priority
- Alignment clamp

Rare last-resort guards:
- Slope limit
- Pre-energy guard
- GD gradient limiter
- Spike guard
- NaN sanitization

If a rare guard triggers frequently, look for the cause upstream instead of tuning the guard.

## Design rule

Principled guards may be user-adjustable.
Technical guards must never be disabled.

## Overview
![Overview of DecayCore DSP guard relationships]({{ '/pics/DecayCore_dsp_guards.png' | relative_url }})
