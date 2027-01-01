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

## DecayTrim

From version 1.5.4 on, TDC is no longer the only part that works on decay. **Bounded Phase** and **Split Phase** filters end with DecayTrim, a short extra filter fitted to the measured impulse responses after the rest of the correction is finished. TDC cuts level where energy lingers; DecayTrim adjusts level and timing together so that the note stops sooner. It works at about 30–160 Hz, keeps the average bass level, adds no latency, and is built into the exported FIR.

It uses every microphone position of a guided session at once, so measuring several positions helps. If it would not shorten the ringing clearly, or a safety limit would be exceeded, it is left out and the Summary says why.

## CounterBass

CounterBass lets the other speaker help. Each speaker also plays the other channel, quietly and below about 90 Hz, to cancel part of the ringing the other one leaves behind. It is off by default and needs left and right measured with DecayCore at five or more positions, and a player that can send each channel to both speakers.

In one real room, with a Bounded Phase filter made from seven positions, the predicted time for the 63 Hz octave to fall from -5 to -20 dB was:

| | Correction only | With DecayTrim | With DecayTrim and CounterBass |
|---|---|---|---|
| Left | 67 ms | 55 ms | 49 ms |
| Right | 82 ms | 69 ms | 58 ms |
| Both, same bass | 74 ms | 40 ms | 35 ms |

How much CounterBass adds depends on the room. In simulated rooms the average gain was only about 1 %, so compare by ear with a run without it.

The manual tells what [DecayTrim]({{ '/manual/#decaytrim' | relative_url }}) and [CounterBass]({{ '/manual/#counterbass' | relative_url }}) need, and the [Technical Reference]({{ '/how-it-works/pipeline/#decaytrim' | relative_url }}) lists their limits.

## Measured in a real room

<figure class="report-figure">
  <a href="{{ '/pics/verify/left-waterfall.webp' | relative_url }}">
    <img src="{{ '/pics/verify/left-waterfall.webp' | relative_url }}" alt="Left speaker waterfall from 20 to 500 Hz over 300 ms: without the filter, predicted and measured with the filter. The measured waterfall looks like the predicted one, and the ringing around 40 and 60 Hz is much quieter" width="1848" height="610" loading="lazy">
  </a>
  <figcaption>Left speaker: without the filter, predicted, and measured with the filter. Green is where the sound is quieter than without it. The whole correction is at work here: level, TDC, phase and an early version of DecayTrim, without CounterBass.</figcaption>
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
