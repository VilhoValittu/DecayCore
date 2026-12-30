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

## Measured in a real room

<figure class="report-figure">
  <a href="{{ '/pics/verify/left-waterfall.webp' | relative_url }}">
    <img src="{{ '/pics/verify/left-waterfall.webp' | relative_url }}" alt="Left speaker waterfall from 20 to 500 Hz over 300 ms: without the filter, predicted and measured with the filter. The measured waterfall looks like the predicted one, and the ringing around 40 and 60 Hz is much quieter" width="1848" height="610" loading="lazy">
  </a>
  <figcaption>Left speaker: without the filter, predicted, and measured with the filter. Green is where the sound is quieter than without it.</figcaption>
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
