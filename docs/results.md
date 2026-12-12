---
title: Check it is safe, then trust your ears
nav_title: Results
description: Check DecayCore's result for safety problems, then judge the filter by listening.
permalink: /results/
---

The filters are ready. Before reaching for the volume knob, check the result view for warnings, clipping risk, excessive boost, or odd timing. Then comes the interesting part: finding out what happened to the music.

## Before playback

<figure class="report-figure">
  <a href="{{ '/pics/result-response-example.png' | relative_url }}">
    <img src="{{ '/pics/result-response-example.png' | relative_url }}" alt="DecayCore result: the left channel response with measured, predicted and target curves" width="1232" height="712" loading="lazy">
  </a>
  <figcaption>Completed result: the left channel response with measured, predicted and target curves. DecayCore predicts the exported filter's effect here. To check the prediction in the room, see [Measured with the filter](#measured-with-the-filter).</figcaption>
</figure>

Resolve every critical System Health finding and understand the warnings. Check headroom, boost, channel routing, and the sample rate. These checks keep the playback safe. They do not tell you whether the filter sounds better.

## Listen

1. Load the correct Left and Right filters and any required subwoofer or Hybrid IIR stages.
2. Check the sample rate, channel routing, and headroom.
3. Start at a low volume.
4. Use recordings you know well.
5. Compare with bypass at the same volume.

Try a bass line with a few different notes. Are some still much louder than the others? Listen to a familiar voice and the space around it, then something busy enough to test whether the bass keeps its shape. Pay attention to tonal balance, bass integration, clarity, and imaging. A leaner sound can seem clearer at first while losing some of the body you enjoyed, so give it a few tracks.

If the filter sounds worse, do not keep it just because the curves look cleaner. You have to live with the sound; the graph gets to sit in a folder.

At some point, you are allowed to finish the album instead of restarting the same thirty seconds.

## Why a flatter result can sound worse

A result can measure flatter and still sound brighter, thinner or smaller. The microphone hears one point; you hear the room with two ears and a moving head. A good speaker in a room measures with more bass than treble, so pulling the response flat pushes the treble forward. A deep dip is usually a cancellation, and filling it costs headroom without adding much you can hear.

If the corrected version loses something you liked, trust that. Try a target with more tilt or a lower correction limit, and listen again. The [home page]({{ '/#listen' | relative_url }}) has the short version.

## When it sounds wrong, read the graphs

The magnitude, phase, group-delay, and filter plots can help show why something sounds wrong.

| Check | What you are looking for |
|---|---|
| **System Health** | Resolve every critical finding and understand the warnings. |
| **Magnitude** | Broad improvement without implausible boost into deep cancellations. |
| **Phase and Group Delay** | Smooth, contained timing correction inside the supported range. |
| **Filter and headroom** | Correction demand that stays inside the reported gain and safety limits. |
| **Impulse** | Controlled energy around the main peak, especially for Linear Phase and Split Phase filters. |
| **Summary** | The intended mode, target, filter type, limits, and Automatic winner details. |

[Open the complete Reading DecayCore Output guide]({{ '/manual/reading-output/' | relative_url }}).

## Compare phase strategies interactively

The [interactive FIR comparison]({{ '/fir-comparison-demo/' | relative_url }}) puts DecayCore's Mixed, Minimum, Linear, and Asymmetric phase filters beside the same reference filter. Change the reference, inspect signed differences, and compare magnitude, timing, phase, and impulse behavior without reducing the result to a single winner.

<p class="action-row"><a class="button button--primary" href="{{ '/fir-comparison-demo/' | relative_url }}">Open the FIR comparison</a></p>

## Compare Automatic goals

The [Automatic goal comparison]({{ '/auto-mode-goals-demo/' | relative_url }}) shows the filters Automatic mode picks with the Balanced, Room-safe, and Low-ripple goals on the same measurement. See how much boost each goal allows and what that costs in target error. The newer Full range goal is not in that comparison: its bass correction is Balanced's, and it adds a gentle 1/1-octave correction above the bass ([Full range goal]({{ '/manual/#full-range-goal' | relative_url }})).

<p class="action-row"><a class="button button--primary" href="{{ '/auto-mode-goals-demo/' | relative_url }}">Open the goal comparison</a></p>

## Measured with the filter

From version 1.5.0 the Measure page has a **Measure with the filter** card. It plays the sweep through the filter in software and measures the room again, so nothing has to be loaded into a player. The new measurement is drawn over the prediction after one level offset, so the shapes can be compared. It works with 48 kHz filters and the left and right speakers.

This is one real room, measured with DecayCore 1.5.1.1: left and right speakers, mic at the listening position, Automatic mode with the Balanced goal, HiFi target and a Bounded Phase filter of 65,536 taps at 48 kHz. The speaker's crossovers at 60, 500 and 2,800 Hz were entered on the XO tab. The filter corrects level from 14 to 262 Hz and lowers the overall level by 9.1 dB for headroom, so the grey line sits above the others.

<p class="verify-legend" aria-label="Line colours in the graphs below">
  <span><i class="verify-key verify-key--without"></i>Without the filter</span>
  <span><i class="verify-key verify-key--pred"></i>Predicted with the filter</span>
  <span><i class="verify-key verify-key--meas"></i>Measured with the filter</span>
  <span><i class="verify-key verify-key--tgt"></i>Target (magnitude only)</span>
</p>

<figure class="report-figure">
  <a href="{{ '/pics/verify/left-magnitude.png' | relative_url }}">
    <img src="{{ '/pics/verify/left-magnitude.png' | relative_url }}" alt="Left speaker magnitude from 20 to 500 Hz with and without the filter: the measured line follows the predicted one within about 1 to 2 dB below 140 Hz, and above 140 Hz its dips run deeper than predicted" width="1574" height="428" loading="lazy">
  </a>
  <figcaption>Left speaker, magnitude, 20–500 Hz. The room peaks and the level come down, and below 140 Hz the measurement agrees with the prediction within 1–2 dB. Above 140 Hz the measured dips run deeper than predicted. The dips at 72 and 110 Hz are not filled. The target is levelled at 1.1–2.3 kHz, so here it sits about 7 dB above the corrected curves; compare its shape.</figcaption>
</figure>

<figure class="report-figure">
  <a href="{{ '/pics/verify/right-magnitude.png' | relative_url }}">
    <img src="{{ '/pics/verify/right-magnitude.png' | relative_url }}" alt="Right speaker magnitude from 20 to 500 Hz with and without the filter: below 100 Hz the measured and predicted lines follow the target apart from a dip at 47 Hz, and the cancellation at 110 Hz is not filled" width="1574" height="428" loading="lazy">
  </a>
  <figcaption>Right speaker, magnitude, 20–500 Hz. Below 100 Hz the room peaks are brought down to the target, and the measurement agrees with the prediction. The dip at 47 Hz and the cancellation at 110 Hz are not filled.</figcaption>
</figure>

<figure class="report-figure">
  <a href="{{ '/pics/verify/left-phase.png' | relative_url }}">
    <img src="{{ '/pics/verify/left-phase.png' | relative_url }}" alt="Left speaker phase from 20 to 500 Hz: the measured line lies on the predicted line across the range" width="1574" height="428" loading="lazy">
  </a>
  <figcaption>Left speaker, phase, 20–500 Hz. The filter turns the phase in the bass, and the measured line lies on the prediction across the range, including each wrap at ±180°.</figcaption>
</figure>

<figure class="report-figure">
  <a href="{{ '/pics/verify/right-phase.png' | relative_url }}">
    <img src="{{ '/pics/verify/right-phase.png' | relative_url }}" alt="Right speaker phase from 20 to 500 Hz: the measured line lies on the predicted line across the range" width="1574" height="428" loading="lazy">
  </a>
  <figcaption>Right speaker, phase, 20–500 Hz. As on the left, the measured line lies on the prediction across the range.</figcaption>
</figure>

<figure class="report-figure">
  <a href="{{ '/pics/verify/left-gd.png' | relative_url }}">
    <img src="{{ '/pics/verify/left-gd.png' | relative_url }}" alt="Left speaker group delay from 20 to 500 Hz: the delay peaks near 30 and 40 Hz are lowered, and the measured line follows the predicted one" width="1574" height="428" loading="lazy">
  </a>
  <figcaption>Left speaker, group delay, 20–500 Hz. The delay peaks of the room modes near 30 and 40 Hz come down, and the measurement follows the prediction.</figcaption>
</figure>

<figure class="report-figure">
  <a href="{{ '/pics/verify/right-gd.png' | relative_url }}">
    <img src="{{ '/pics/verify/right-gd.png' | relative_url }}" alt="Right speaker group delay from 20 to 500 Hz: the delay peak at 40 Hz drops from about 54 to 36 milliseconds, and the measured line follows the predicted one" width="1574" height="428" loading="lazy">
  </a>
  <figcaption>Right speaker, group delay, 20–500 Hz. The delay peak of the 40 Hz room mode drops from about 54 to 36 ms, and the measurement follows the prediction.</figcaption>
</figure>

What this shows: the filter does in the room what DecayCore said it would, in level and in timing. What it does not show: that it sounds better. That part is still your ears, at matched volume, with recordings you know.

### Measuring through your own convolver

Measure with the filter does not include your player: its crossovers, subwoofer routing and gains are not simulated. To check those, route DecayCore's sweep through the convolver yourself.

This can catch routing, gain, crossover, polarity, and sample-rate mistakes. Do it only if you understand the routing. The measurement is an extra check, not a replacement for listening. On Linux, [Measuring through CamillaDSP]({{ '/measurement-workflow/#linux-measuring-through-camilladsp' | relative_url }}) shows how to pick the devices, sample rate and channels.

## Keep comparisons honest

One room does not prove how a filter will work in another. When sharing comparisons, include the microphone method, smoothing, level, frequency range, target, and playback chain. Share the measurement files when possible. It gives the next curious listener something more useful than “the bass is tighter”, a phrase that has already done several lifetimes of service on hi-fi forums.

For deployment details, use the [User Manual]({{ '/manual/#8-export-and-deploy' | relative_url }}). For the correction rationale, see [How DecayCore works]({{ '/how-it-works/' | relative_url }}).
