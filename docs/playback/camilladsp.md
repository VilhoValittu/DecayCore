---
title: CamillaDSP FIR Room Correction with DecayCore
description: Generate and deploy DecayCore FIR filters and optional Hybrid IIR stages in CamillaDSP.
permalink: /playback/camilladsp/
---

## How does DecayCore work with CamillaDSP?

DecayCore makes the filters, and CamillaDSP runs them while you listen. A normal export includes Left and Right FIR WAV files plus CamillaDSP configuration material. Load each filter into the matching channel, keep the exported sample-rate and gain settings, and leave enough headroom to avoid clipping. Getting Left and Right the right way round is still one of hi-fi's more cost-effective adjustments.

If [Hybrid IIR]({{ '/hybrid-iir-fir/' | relative_url }}) is active, the exported peaking filters carry the EQ and the short FIR corrects only phase. Keep the `main_hpf` stage (when a high-pass is set), the `l_hybrid_iir_N` and `r_hybrid_iir_N` filters, and the FIR convolution stage together. Loading only the WAV leaves the room uncorrected in magnitude. Bass Integration exports a shared Sub FIR and the crossover, delay, gain, and polarity settings needed by the sub branch.

With [CounterBass]({{ '/manual/#counterbass' | relative_url }}), use the exported configuration file. It sends each channel to both speakers and loads the `Support_…` WAV files together with the main filters, which are not meant to be used alone.

Start at a low volume and listen to familiar music. Compare with bypass at the same volume. The graphs can help find problems, but your ears make the final decision.

For other players, see [all players]({{ '/playback/' | relative_url }}). Use [Getting Started]({{ '/getting-started/' | relative_url }}) for filter creation, the [User Manual]({{ '/manual/' | relative_url }}) for deployment, and [Results]({{ '/results/' | relative_url }}) for optional measurement through CamillaDSP.
