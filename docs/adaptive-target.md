---
title: Adaptive Target
nav_title: Adaptive Target
description: How DecayCore selects a built-in base curve and adjusts it using room measurements.
permalink: /adaptive-target/
---

Choosing a target curve can easily become the whole evening. Adaptive Target scores the built-in curves to choose a base, then makes small changes using your room's measurements. It is one of three target strategies in AUTO mode.

## In brief

Adaptive Target starts from a built-in curve and makes small, bounded changes when both channels provide consistent evidence: a bass shelf sets the bass amount, and a gentle broadband tilt follows part of the room's tonal slope. Start with DecayCore's own measurement so the target has the session's RT60 decay data available. Use the built-in target search when measurement metadata is limited.

## What it is

In AUTO mode, DecayCore can determine the target curve in three ways:

- **Adaptive: derive target from room acoustics** (default): scores built-in curves to choose a base, then adjusts it using broad, stereo-consistent bass evidence.
- **Auto: search best built-in**: evaluates multiple built-in target curves in parallel and picks the best-ranked match.
- **Use selected target curve from Target page**: uses the target curve manually selected in the Target tab and disables automatic target search.

Best-ranked means the closest fit to your measurement, not the sound you will prefer. If the result sounds off, try another target and listen again.

Adaptive Target uses the built-in curves for base selection but skips the full candidate search across those targets.

## How it works

When adaptive target is selected, DecayCore:

1. Scores the built-in curves against the measurements and selects a base target. When the fit cannot tell the curve families apart (less than 0.5 dB between the best two), it uses Harman6. A confident Flat base keeps Flat above 250 Hz and takes the Harman4 bass below it. Speech and Cinema are use-case curves and are never chosen as a base; you can still select them yourself.
2. Aligns each channel to the reference before measuring broad bass residuals, so the reference curve's own bass shelf is not mistaken for room buildup.
3. Smooths and evaluates the channels separately, then reduces adaptation when they disagree.
4. Sets the bass amount with a shelf below 500 Hz: room bass above the base lowers it by up to 3 dB, and a dry room short of bass raises it by up to 1 dB.
5. Allows that bass lift only when reliable stereo RT60 bands are available, and suppresses it in a slow-decay room.
6. Tilts the whole target around 1 kHz by half of the room's measured slope between 500 Hz and 10 kHz, at most ±0.3 dB per octave and held constant outside that band. Channel disagreement and low signal-to-noise ratio reduce the tilt.
7. Keeps the combined change within -3 to +1 dB of the base at every frequency and passes the target to Automatic mode's filter search.

RT60 never creates a tonal adjustment on its own. A change smaller than 0.25 dB is reported as the base curve.

## When to use adaptive target

Adaptive target is useful when:

- you want to skip the full multi-curve candidate search
- the room has unusual bass characteristics that may not match any single built-in target well
- you are using DecayCore's built-in measurement tool, which captures RT60 data automatically

## RT60 is useful but not required

DecayCore's built-in measurement is the recommended source: it analyses the recorded decay and saves RT60 automatically. The session also includes harmonic curves for boost-risk guidance elsewhere in the correction workflow. Adaptive Target itself uses reliable stereo RT60 data to decide whether additional bass lift is permissible and to restrain it in a slow-decay room. RT60 alone does not determine the target's tonal shape.

Ordinary REW frequency-response text exports do not carry recorded decay. A suitable imported impulse-response WAV can supply RT60 through analysis of its decay, though it does not include the separate harmonic curves from a DecayCore session. If reliable RT60 remains unavailable, the target can still reduce an overly strong broad bass shelf, but it will not add bass lift.

**If you are using external measurements and RT60 data is not available, switching to the `Auto: search best built-in` strategy is generally the safer choice.** The built-in curve search evaluates how well different targets match the measured room and picks the best-ranked result regardless of RT60 data.

## Related pages

- [Getting Started]({{ '/getting-started/' | relative_url }})
- [Modes: AUTO, BASIC, ADVANCED]({{ '/manual/modes/' | relative_url }})
- [Built-in Measurement]({{ '/measurement-workflow/' | relative_url }})
- [Technical Reference: Target formation]({{ '/how-it-works/pipeline/' | relative_url }})
