---
title: Hybrid IIR + FIR Room Correction
nav_title: Hybrid IIR
description: How DecayCore splits room correction between CamillaDSP PEQ filters, which carry the EQ, and a short phase-only FIR.
permalink: /hybrid-iir-fir/
---

Hybrid IIR + FIR moves DecayCore's magnitude correction into CamillaDSP peaking (PEQ) filters and leaves the FIR to correct phase and group delay only. Because the FIR no longer has to resolve narrow bass EQ, it can be much shorter, which keeps the latency low. It is optional and works with CamillaDSP only.

## In brief

With Hybrid IIR on, fitted PEQ filters carry the whole EQ, boosts included. Optional modal cuts add a little extra attenuation where a room mode still rings. The FIR corrects only phase and group delay, and DecayCore shortens it automatically. Load the PEQ filters and the FIR together: either one alone is an incomplete correction.

## What it does

DecayCore first designs the correction as usual. The finished FIR gain curve is the one left after every boost cap, low-frequency guard and excursion limit. Hybrid IIR then splits that correction in two:

- **IIR chain (Peaking EQ biquads):** fitted PEQ filters follow the FIR gain curve, and modal cuts handle the room modes that still ring. The fit never asks for more than the FIR design allowed.
- **FIR:** keeps the phase and group-delay correction, with a flat magnitude.

The high-pass also moves out of the FIR to a CamillaDSP IIR stage (`main_hpf`), because PEQ filters cannot reproduce a high-pass slope.

## How it works

When Hybrid IIR is enabled, DecayCore:

1. Detects room modes between 20 and 200 Hz using peak height, Q, confidence, group-delay excess and voice-clarity risk.
2. Designs up to the configured number of modal cuts. Each cut moves the part the FIR would already have cut into the IIR. It adds a bounded residual cut only where the mode still rings after correction and passes the residual-authority guard. A cut is at most 6 dB and never deeper than the measured peak.
3. Fits the PEQ bank to the remaining FIR magnitude correction. When the FIR is shorter than 65,536 taps, the PEQ comes from a design pass at 65,536 taps, so narrow modes are resolved even when the short FIR's frequency grid is too coarse to show them.
4. Builds the FIR with a flat magnitude, so it keeps only phase and group-delay correction. Its headroom covers the true peak of the IIR chain, including narrow boosts that fall between FFT bins.
5. Shortens the exported FIR with tap automation, which is always on while Hybrid IIR is on (the packaged FIR engine is needed for this; without it the FIR keeps its design length).
6. Exports the modal cuts and the fitted PEQ as Peaking biquads in the CamillaDSP YAML, ahead of the FIR convolver.

The final IR validation, Automatic mode's realized group-delay check and the Results plots all judge the FIR and the IIR chain together, as CamillaDSP runs them.

If the modal-cut design fails, the run continues without modal cuts. If the PEQ fit fails, the FIR keeps its magnitude correction and no PEQ is exported.

Subwoofer outputs always keep their EQ in the FIR. Hybrid IIR applies to the left and right main channels.

## When to use

Consider Hybrid IIR when:

- you play through CamillaDSP and can run an IIR stage before the FIR convolver
- you want low FIR latency without losing bass EQ resolution
- your CamillaDSP host has limited CPU for long convolution

Leave it off when:

- you also need Equalizer APO, PipeWire, HLC, Roon, JRiver or HQPlayer files. These players load the FIR alone and would miss the EQ, so DecayCore turns Hybrid IIR off while any of them is ticked in Output settings.
- you export for miniDSP. miniDSP mode already splits the correction the same way and fits all IIR filters, modal cuts included, into its own PEQ bank. See [miniDSP FIR and PEQ filters]({{ '/playback/minidsp/' | relative_url }}).

## Output and CamillaDSP deployment

The CamillaDSP YAML lists the filters per main channel in this order: master gain, delay, `main_hpf`, `l_hybrid_iir_N` / `r_hybrid_iir_N` (modal cuts first, then the fitted PEQ), and finally the FIR convolver.

Keep every stage active. Without the IIR filters, the FIR plays with phase correction only and no EQ.

## Settings

Hybrid IIR lives in the **Hybrid FIR-IIR** group of Output settings, next to the player files it depends on.

| Setting | Default | Description |
|---------|---------|-------------|
| Enable Hybrid IIR EQ (`hybrid_iir_enabled`) | off | Moves the EQ into CamillaDSP PEQ filters and keeps a phase-only FIR |
| Max modal cuts / channel (`hybrid_iir_max_filters_per_channel`) | 3 | Number of modal cuts on top of the fitted PEQ; 0 turns modal cuts off |
| Fitted PEQ filters / channel (`hybrid_iir_peq_max_filters`) | 10 | Size of the fitted PEQ bank, 1 to 100 |

While Hybrid IIR is on, the Run page's automatic tap count is ticked and locked. Your own choice comes back when you turn Hybrid IIR off.

The modal-cut gates are internal policy. Saved values from older versions no longer apply:

| Gate | Value |
|------|-------|
| Frequency range | 20–200 Hz |
| Minimum peak height | 4.0 dB |
| Q range | 3.0–12.0 |
| Maximum cut per biquad (transfer + residual) | 6.0 dB |
| Minimum confidence | 0.30 (0.25 for a room mode with strong modal evidence) |
| Minimum group-delay excess | 10 ms |
| Maximum voice-clarity risk | 0.45 |

## Related pages

- [FIR Room Correction]({{ '/fir-room-correction/' | relative_url }})
- [CamillaDSP FIR Room Correction]({{ '/playback/camilladsp/' | relative_url }})
- [miniDSP FIR and PEQ filters]({{ '/playback/minidsp/' | relative_url }})
- [Technical Reference: Hybrid IIR + FIR]({{ '/how-it-works/pipeline/' | relative_url }})
- [Temporal Decay Control]({{ '/temporal-decay-control/' | relative_url }})
