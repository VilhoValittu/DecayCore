---
title: Temporal Decay Control
description: Temporal Decay Control is a DecayCore feature for controlling low-frequency room behavior independently from simple amplitude flattening.
permalink: /temporal-decay-control/
---

You know the bass note that is still hanging around when the next one arrives? That lingering energy is why DecayCore pays attention to decay as well as level. The room does not always share the drummer's sense of when to stop.

## In brief

Temporal Decay Control (TDC) reduces supported low-frequency energy that lasts too long. It complements magnitude correction; it is not another target curve or a bass-boost tool.

## Why frequency response is not enough

A frequency-response plot tells you about level across frequencies. It does not tell the whole story of how long the bass hangs around. Low-frequency room modes can store energy and decay slowly, leaving notes heavy or detached even after ordinary equalization. You may have the level about right and still struggle to follow a quick bass line.

## What Temporal Decay Control does

TDC uses decay evidence to form a low-frequency reduction separate from target matching. Strength, maximum reduction, slope, and frequency limits contain the result. It does not add boost or treat every response peak as a decay problem.

## The bass ringing filter

TDC is no longer the only part that works on decay. **Bounded Phase** and **Split Phase** filters end with a short extra filter, fitted to the measured impulse responses after the rest of the correction is finished. TDC cuts level where energy lingers; the bass ringing filter adjusts level and timing together so that the note stops sooner. It works at about 30–160 Hz, keeps the average bass level, adds no latency, and is built into the exported FIR.

It uses every microphone position of a guided session at once, so measuring several positions helps. If it would not shorten the ringing clearly, or a safety limit would be exceeded, it is left out and the Summary says why.

In one real room, with a filter made from seven positions, the Summary's calculated decay in the 63 Hz octave (from -5 to -20 dB) went from 68 to 63 ms in the left speaker and from 83 to 79 ms in the right when this filter was added. In earlier sessions in the same room it went from 73 to 63 ms with Bounded Phase and from 77 to 63 ms with Split Phase.

The [manual]({{ '/manual/#bass-ringing-filter' | relative_url }}) tells what it needs, and the [Technical Reference]({{ '/how-it-works/pipeline/#bass-ringing-filter' | relative_url }}) lists its limits.

## Measured in a real room

<figure class="report-figure">
  <a href="{{ '/pics/verify/left-waterfall.webp' | relative_url }}">
    <img src="{{ '/pics/verify/left-waterfall.webp' | relative_url }}" alt="Left speaker waterfall from 20 to 500 Hz over 300 ms: without the filter, predicted and measured with the filter. The measured waterfall looks like the predicted one, and the ringing around 40 and 60 Hz is much quieter" width="1848" height="610" loading="lazy">
  </a>
  <figcaption>Left speaker: without the filter, predicted, and measured with the filter. Green is where the sound is quieter than without it. The whole correction is at work here: level, TDC, phase and the bass ringing filter.</figcaption>
</figure>

With the filter playing, the 40 Hz room mode measured more than 10 dB quieter from about 100 to 350 ms in both speakers. See [all the graphs]({{ '/results/#measured-with-the-filter' | relative_url }}).

## When to use it

Start with DecayCore's guided measurement where supported. It saves RT60 from the recorded decay, giving TDC measured evidence to work with. A suitable imported impulse response can also provide that evidence; a decay estimate reconstructed from magnitude alone is diagnostic and cannot authorise decay correction.

Use TDC when repeatable measurements show excessive low-frequency decay. Leave it conservative when decay evidence is missing, noisy, or changes strongly with microphone position. Speaker placement, listening position, crossover work, and acoustic treatment remain better solutions for problems that correction cannot address reliably.

## Related pages

- [Measurement workflow]({{ '/measurement-workflow/' | relative_url }})
- [FIR room correction]({{ '/fir-room-correction/' | relative_url }})
- [Split Phase Room Correction]({{ '/mixed-phase-room-correction/' | relative_url }})
- [CamillaDSP FIR room correction]({{ '/playback/camilladsp/' | relative_url }})
