---
title: Reading DecayCore Output
description: Interpret DecayCore result files, plots, metrics, confidence indicators, target selection, and automatic-mode decision summaries.
hide_page_heading: true
permalink: /manual/reading-output/
---

# Reading DecayCore Output

## In brief

Use the graphs to catch obvious problems, not to choose what sounds best. Start with System Health and the summary, then check magnitude, filter demand, phase, group delay, and the final impulse. After that, load the filter and listen.

## 1. What you get after a run

DecayCore produces:

1. Interactive graphs in the UI for each channel.
2. A ZIP package saved to `Documents/DecayCore/filters/<version>/` (safe fallback used if needed):
   - FIR WAV files (either `L_...wav` + `R_...wav` or a single `Stereo_...wav`, depending on layout)
   - Summary report (`Summary_<type>_<fs>Hz.txt`)
   - Convolver configs (`Config_...cfg`, `camilladsp_...yml`)

The ZIP focuses on filters, configurations, and summary data. Use the interactive result graphs in the application for visual inspection.

## 2. Reading the graphs (UI)

The **Graphs** tab has one tab for each channel and two groups of views: **In the room** (Response, Phase & group delay, Decay heatmap, Waterfall, Quality) and **Filter alone** (Filter magnitude; Filter phase, delay & impulse). L/R overview shows both channels together. Bass Integration adds the subwoofer views.

### 2.1 Response

Shows:
- Measured (thin neutral grey context line)
- Effective target (green dashed)
- Predicted with the exported filter (the channel's colour)
- **Deviation from target** panel under the response: predicted minus effective target, orange above and blue below
- The correction range and LF guard named as bands above the plot (for example "Correction range 48–240 Hz")
- Auto gain, headroom and removed filter delay as figures in the plot header

Read it like this:
- Predicted should track target without narrow high-Q spikes.
- Strong LF lift means headroom risk; check Summary headroom section.
- With the Automatic **Full range** goal, the prediction also follows the target above the correction range, but only as broad 1/1-octave trends. Narrow deviations there are expected and are not corrected.
- The prediction is arithmetic. To check it in the room, use **Measure with the filter** on the Measure page.

### 2.2 Phase & group delay

Shows the room's phase and group delay, measured and predicted with the filter. It needs the channel's own measurement as a WAV impulse response.
- Each curve is timed from its own main peak and the filter's latency is removed, so a constant offset is not a difference made by the filter.
- Broad LF structures often relate to room modes.
- Sharp local spikes can indicate reflection-related behavior.

### 2.3 Decay heatmap and Waterfall

Both show how the room's sound dies away at each frequency, measured and predicted with the filter. They are drawn only from measurements made with DecayCore 1.5.3 or later. Grey in the heatmap lies past the end of the measured data.

### 2.4 Quality

Shows the **Correction Confidence Map** and, when A-FDW data is available, **A-FDW effective bandwidth**. Low confidence reduces correction authority and is a reason to inspect the measurement before increasing correction strength.

### 2.5 Filter magnitude

This is the gain of the filter alone, as exported or with the headroom removed.
Use it to confirm boost/cut aggressiveness and low-frequency policy behavior.

### 2.6 Filter phase, delay & impulse

Shows the filter's own phase and group delay with its delay removed, its impulse near the main peak, and the impulse envelope in dB. Use the envelope to check pre-ringing and decay.

## 3. Reading `Summary_...txt`

The summary is layered. Main blocks:

### 3.1 Executive Summary

Includes:
- Acoustic Score (L/R)
- Target Match (percentage + RMS dB)
- Confidence (L/R)
- RT60 wideband (L/R)
- Worst detected event (L/R)

### 3.2 Core Settings and Analysis Mode

Includes:
- Key settings used for generation
- Analysis mode (`native` or `comparison`)
- Comparison grid metadata when comparison mode is active
- Automatic-mode export block when `AUTO` was used:
  - selected target curve and selection method
  - target-selection trial grid (`top-N x trials`)
  - cached or searched best preset summary
  - excursion protection seed -> final frequency when auto-tuned
  - winner-polish results for `phase_limit` and `mag_c_min`:
    - `Phase-limit winner polish: applied (X -> Y Hz, rank A -> B, tested [...] Hz)` when the post-search polish improved the winner
    - `Phase-limit winner polish: tested, no change (kept X Hz, tested [...] Hz)` when no improvement was found
    - the same two forms for `Mag-c-min winner polish`

### 3.3 Guards and control blocks

Includes:
- Correction Guards (max cut, slope limits, low-bass cut policy)
- Temporal Decay Control (TDC) status and limits
- A-FDW status and effective bandwidth stats
- XO and phase clamp lines
- `DECAYTRIM, BASS RINGING FILTER`: whether it was applied, from how many microphone positions, the predicted 63 Hz octave decay with and without it, its largest added gain and timing change, or the reason it was left out
- `COUNTERBASS`, when it was switched on: the predicted 63 Hz octave decay of left, right and both without and with it, or the reason it was left out. Each channel's frequency-response and phase figures are its own filter without CounterBass

### 3.4 RT60 and matching blocks

Includes:
- RT60 wideband and optional per-band values
- Confidence and leveling window info
- Target curve match lines for left/right

### 3.5 Alignment and gain staging

Includes:
- Peak (pre-norm), global offset, auto gain margin, applied auto gain
- Additional sections appended during export:
  - `DSP EFFECTIVE PARAMS`
  - `LEVELING`
  - `HEADROOM MANAGEMENT`
  - `BOOST/CUT DIAGNOSTICS`
  - `CLAMP DIAGNOSTICS`
  - `STAGE CHECKPOINTS`
  - `L/R DIFFERENCE METRICS`
  - `ACOUSTIC EVENTS` (when detected)

## 4. Practical pass/fail checks

Use these first:

1. `Target Match` improves clearly versus uncorrected.
2. `Net boost peak (post global/headroom)` is not positive or only slightly positive.
3. `hard_clamp`/`soft_clip` counters are not excessive.
4. No unexpected large tilt in `LEVELING`.
5. `Final Max (filter+auto_gain+headroom)` stays sensible for your playback headroom.

## 5. If the result sounds wrong

- Too little bass:
  - Check `low_bass_cut_hz`
  - Check effective max boost and blocked boost reason
  - Check correction range upper/lower bounds
- Too bright or sharp:
  - Reduce correction range in upper mids/highs
  - Increase smoothing / reduce aggressive slope behavior
- Unstable imaging or odd timing:
  - Check the R-L arrival and coherent-sum loss in `L/R DIFFERENCE METRICS`
  - Re-verify measurement consistency

The graphs are for diagnosis. Compare the filter with bypass at the same volume and trust what you hear.

If you want to measure with correction active, the sweep must be routed through your convolver. See [Results]({{ '/results/' | relative_url }}) for details.
