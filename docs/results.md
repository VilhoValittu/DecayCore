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
  <figcaption>Completed result: the left channel response with measured, predicted and target curves. DecayCore predicts the exported filter's effect here; measuring the corrected playback requires a separate sweep through your convolver.</figcaption>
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
| **Impulse** | Controlled energy around the main peak, especially for linear- and mixed-phase filters. |
| **Summary** | The intended mode, target, filter type, limits, and Automatic winner details. |

[Open the complete Reading DecayCore Output guide]({{ '/manual/reading-output/' | relative_url }}).

## Compare phase strategies interactively

The [interactive FIR comparison]({{ '/fir-comparison-demo/' | relative_url }}) puts DecayCore's Mixed, Minimum, Linear, and Asymmetric phase filters beside the same reference filter. Change the reference, inspect signed differences, and compare magnitude, timing, phase, and impulse behavior without reducing the result to a single winner.

<p class="action-row"><a class="button button--primary" href="{{ '/fir-comparison-demo/' | relative_url }}">Open the FIR comparison</a></p>

## Compare Automatic goals

The [Automatic goal comparison]({{ '/auto-mode-goals-demo/' | relative_url }}) shows the filters Automatic mode picks with the Balanced, Room-safe, and Low-ripple goals on the same measurement. See how much boost each goal allows and what that costs in target error.

<p class="action-row"><a class="button button--primary" href="{{ '/auto-mode-goals-demo/' | relative_url }}">Open the goal comparison</a></p>

## Optional measurement through the convolver

DecayCore does not apply exported filters to its own measurement sweep. To measure with correction active, you must route the sweep through the convolver yourself.

This can catch routing, gain, crossover, polarity, and sample-rate mistakes. Do it only if you understand the routing. The measurement is an extra check, not a replacement for listening. On Linux, [Measuring through CamillaDSP]({{ '/measurement-workflow/#linux-measuring-through-camilladsp' | relative_url }}) shows how to pick the devices, sample rate and channels.

## Keep comparisons honest

One room does not prove how a filter will work in another. When sharing comparisons, include the microphone method, smoothing, level, frequency range, target, and playback chain. Share the measurement files when possible. It gives the next curious listener something more useful than “the bass is tighter”, a phrase that has already done several lifetimes of service on hi-fi forums.

For deployment details, use the [User Manual]({{ '/manual/#8-export-and-deploy' | relative_url }}). For the correction rationale, see [How DecayCore works]({{ '/how-it-works/' | relative_url }}).
