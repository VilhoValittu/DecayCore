---
title: DecayCore FAQ
nav_title: FAQ
description: Frequently asked questions about DecayCore, acoustic measurement, CamillaDSP, FIR filters and room correction.
permalink: /faq/
---

## What is DecayCore?

DecayCore measures how your speakers and room behave together, then makes FIR correction filters for your playback system. It is for the familiar situation where you like your speakers, love your records, and suspect the room is getting rather too involved in the bass line.

## Was DecayCore formerly called CamillaFIR?

Yes. The name changed from CamillaFIR to DecayCore to avoid confusion with CamillaDSP. They still work together. There are already enough similar names to remember in a hi-fi rack.

## Does DecayCore work only with CamillaDSP?

No. CamillaDSP is one option. DecayCore also writes ready-made files for Roon, JRiver Media Center, HQPlayer, Equalizer APO, PipeWire and the HLC convolver, and FIR and PEQ files for miniDSP plugins such as the 2x4 HD. Other convolvers take the WAV filters directly. [Playback]({{ '/playback/' | relative_url }}) has a loading guide for each.

## Is DecayCore mainly a boost tool?

No. Most of the work comes from controlled cuts and modest shaping. Boost is deliberately limited. If the room cancels a note at your seat, asking the woofer to try harder can use up headroom without solving much. That is a good moment to look at placement, rather than reach for another 6 dB.

## Should the corrected curve be flat?

No. In a room, most listeners prefer a gentle downward tilt, and the right amount depends on the speakers, the room and the music. A response pulled flat at the microphone often sounds bright or thin. Treat the target as a starting point and adjust it by ear. [Why a flatter graph is not a better sound]({{ '/#listen' | relative_url }}).

## Does DecayCore correct only the bass?

By default, yes: the correction range covers the bass, where the room does most of its damage and the measurement is most reliable. In Automatic mode the **Full range** goal also corrects the broad tonal balance above it. That part is smoothed to 1/1 octave and limited to +3/-6 dB, and it adds no boost above 16 kHz, so it follows broad trends rather than every reflection. It depends more on the target and on a calibrated microphone than bass correction does.

## Can I check the filter in the room?

Yes. **Measure with the filter** on the Measure page plays the sweep through a 48 kHz filter in software, measures the left or right speaker again, or both at once from version 1.5.4, and compares the result with the prediction, including phase and group delay. Nothing has to be loaded into a player. Your player's crossovers, subwoofer routing and gains are not included; route the sweep through your convolver to check those. The [Results guide]({{ '/results/#measured-with-the-filter' | relative_url }}) shows an example.

## Does DecayCore include measurement?

Yes, and it is the recommended starting point. Packaged releases include guided measurement of the speaker response, RT60 decay, and harmonic distortion. See [Measurement]({{ '/measurement-workflow/' | relative_url }}) for current platform support and routing requirements.

## Should I measure with DecayCore or REW?

**Choose DecayCore's guided measurement when your setup supports it.** It records the sweep and saves RT60 decay data and harmonic distortion curves alongside the speaker response. The correction gets measured information about lingering bass and where extra boost may be unwise. Hi-fi has enough educated guesswork around the equipment rack already.

REW imports are still supported. A suitable impulse-response WAV can provide RT60, but a standard frequency-response text export does not contain the recorded decay, and normal linear IR exports do not bring the separate harmonic curves with them. The advantage is the complete measurement session available to DecayCore. If you import files, keep phase, timing, gain, and channel references consistent.

## Where can I download DecayCore?

Download DecayCore from the official GitHub releases page:

[DecayCore releases](https://github.com/VilhoValittu/DecayCore/releases)

The packaged release also includes guided measurement and Automatic mode.

## DecayCore behaves strangely. What should I try first?

Open **About DecayCore → Maintenance**. Use **Clear automatic-mode caches** for unexpected Automatic results or **Reset settings to defaults** for a damaged configuration. Neither action removes measurements, target presets, or exported filters.

To report a problem, tick **Save a log file** in **About DecayCore**, repeat the steps, and click **Email the log**. Your email app opens a draft to the developer with the end of the log. An email link cannot attach files, so attach the file named in the message, the newest one in `Documents/DecayCore/logs`. On macOS this is also the way to get the log, because `Start_Decay.command` hides the terminal output.

If the app does not start, use the platform cleanup script in `config_delete/`. [Configuration and Data Paths]({{ '/manual/paths/#resetting-caches-and-configuration-troubleshooting' | relative_url }}) lists the affected files.

## Is DecayCore open source?

No. The public source repository is source-available for non-commercial use and is frozen at version 1.2.5. It includes Basic and Advanced manual filter generation. Releases after 1.2.5 are built from a private repository and are free for non-commercial use. Guided measurement and the Automatic mode decision engine are proprietary and available in packaged releases. See the [source repository](https://github.com/VilhoValittu/DecayCore) for the available code and license terms.
