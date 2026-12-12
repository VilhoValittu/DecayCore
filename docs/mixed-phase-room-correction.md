---
title: Split Phase Room Correction in DecayCore
description: Learn how DecayCore applies bounded excess-phase correction and when Split Phase is appropriate.
permalink: /mixed-phase-room-correction/
---

## When should I use Split Phase?

Split Phase was called Mixed Phase before; saved settings and export file names still use `Mixed`.

Choose **Split Phase** when measurements show useful excess-phase behavior that you want to correct below a split frequency you set. Above the split the filter is plain minimum phase. The filter is not linear-phase in the bass: the magnitude correction stays minimum-phase there too, because that is what shortens the decay of minimum-phase room modes. The phase correction aims at a more linear system response below the split.

DecayCore calculates extra phase correction from the predicted response after
frequency-response correction. This avoids correcting the same bass resonance's
timing twice. The remaining phase correction stays within the selected frequency
range and passes through the delay and pre-ringing guards.

Split Phase asks for more judgment than Minimum Phase. Correction strength, full-correction frequency, fade frequency, group-delay limits, and pre-energy guards all affect the result. Take it one change at a time. A setting that looks wonderful at one microphone position may be less convincing when you lean over to pick up your drink, especially where reflections dominate the measurement.

Start with the mode defaults and check the final impulse and group delay for obvious problems. Then listen. Bounded Phase is the default filter type; choose Split Phase when you want to set the split frequency yourself. Use **Bounded Phase** when you want a starting point without a split frequency to tune.

Read the [Technical Reference]({{ '/how-it-works/pipeline/' | relative_url }}) for the phase pipeline or [Getting Started]({{ '/getting-started/' | relative_url }}) for the normal workflow.
