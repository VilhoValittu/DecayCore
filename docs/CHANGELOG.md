---
title: DecayCore Changelog
description: Recent user-visible changes to DecayCore measurement, correction, export, and platform support.
hide_page_heading: true
permalink: /changelog/
---

# Changelog

This page contains the five latest stable releases. [Older releases and Finnish translations are preserved in the archive]({{ '/changelog/archive/' | relative_url }}).

## [Unreleased]

## [1.5.2] - 13-12-2026

### Steadier Automatic results

Automatic mode tries more settings before it refines the winner, so separate runs land closer to the best one. A run takes 10 to 23 % longer. Earlier Automatic results are rebuilt.

### Filters saved in a folder

Each run saves its filters in a folder of its own under Documents/DecayCore/filters, so there is nothing to unpack. **Download filters (.zip)** on the Results page still gives you a ZIP, and headless runs still write one.

### Raw DSP inverts the measurement

The Raw DSP switch in Advanced → Expert / Raw DSP now makes the correction the plain inverse of the measured response in the correction band, and stops at Max boost. Before, it could boost past the limit. 12dB boost is still limit. Automatic mode is unchanged.

### Early reflections in Results

Results → Measurement lists the early reflections in each speaker's measurement: how late each one arrives, how loud it is and how much longer its path is. The export summary lists them too. The filter stays the same.

### Measure with the filter follows the speaker you measured

The page shows one speaker at a time and switches to the one you just measured. Pick the other with **Speaker**.

### Clearer settings

Max modal cuts and Fitted PEQ filters are greyed out while Hybrid IIR EQ is off. Every page names the Harman targets the same way, for example "Harman 6 dB".

## [1.5.1] - 11-12-2026

### Filter types with clearer names

Asymmetric is now Bounded Phase and Mixed is Split Phase, so each name says what the filter does. Saved settings, profiles and file names stay the same. New installs start with Bounded Phase.

### Linear Phase is now a linear-phase filter

Linear Phase now builds a symmetric FIR that corrects magnitude only, with no phase or crossover correction. Choose Bounded Phase or Split Phase for phase correction. Earlier Automatic results are rebuilt.

### Less stereo cancellation in the bass

With DecayCore's own measurements, Automatic mode predicts how L and R add up at the seat and avoids corrections that make them cancel more in the bass. Imported and TXT measurements are not checked. Earlier Automatic results are rebuilt.

### Room phase and group delay in Results

Results shows the room's predicted phase and group delay with the filter. Switch between Room and Filter views with Show. Phase curves no longer jump at ±180°, and each result card shows its own filter.

### Bypass at the level of the correction

Bypass filters now play as loud as the correction, so an A/B no longer favours the louder bypass. Export again to get them.

### Two sample rates, one level

Generate filters for several sample rates can now stop at 44.1 and 48 kHz.

### Super search

Super search (much longer), under Keep improving after the search, refines the winner for 4096 more trials. The progress bar and time left follow it.

### Fewer dips with Bass Integration

Bass Integration avoids cancellation dips between the crossover and the sub low-pass, and tunes crossover and sub gain on the finished filters. In my tests the deepest dip went from 28 dB to about 1 dB.

### No clipping through Hybrid IIR and miniDSP

The loud-music headroom test now plays the whole chain, including Hybrid IIR, miniDSP PEQ and an external high-pass. Before, only the FIR was tested, and the chain could clip by up to 1.5 dB.

## [1.5.0] - 5-12-2026

### Measure with the filter

Measure a speaker through your last filter or a saved one on the Measure page, and see how close it comes to the prediction. DecayCore applies the filter itself, so no player setup is needed. Only 48 kHz filters are supported.

The graph shows magnitude, phase or group delay, with the filter's target behind the magnitude curve.

### New Automatic mode goal: Full range

Full range corrects the bass the way Balanced does, then evens out the rest of the range in gentle 1/1 octave steps, by at most +3 or -6 dB. Boost fades out above 10 kHz.

### No clipping on loud music

Each final filter is tested with loud, limited pink noise and turned down if it would clip. Automatic filters play at least 1 dB quieter, and their high-pass stops at 24 dB/oct. Earlier Automatic results are rebuilt.

### Same bass at every tap count and sample rate

The bass correction no longer changes with the tap count or sample rate. Before, the same measurement could give filters up to 3 dB apart in the bass.

### More bass from Prefer bass

Prefer bass now gives more bass, without boosting into room peaks. The finish line shows the real correction boost instead of 0.0 dB.

### Run progress you can follow

The run card names the filter type and current step, shows the time left once it can be measured, and has a Stop button. With All four filter types, each finished type shows its score while the next one runs.

### Warning for measurements from other programs

DecayCore tells you when a measurement was not made with DecayCore, in the sidebar, the Choose files dialog and the result. Such files still work, but DecayCore's own measurements give the best result.

### Clearer graphs

Response graphs show the deviation from the target in a panel of their own, with the measurement as a thin grey line. Hovering shows every curve's value at once. Measure and Target graphs follow the light or dark theme.

### Also fixed

- TXT measurements without phase data no longer get phase correction for timing that was never measured.
- TXT files with duplicated or out-of-order rows load, and errors name the file.
- In Advanced mode with manual level, the target tilt reaches the filter once instead of twice.
- With a gain margin set, the subwoofer no longer plays louder than the mains.

## [1.4.9] - 2-12-2026

### Full speed on Windows in the background

Windows 11 slowed DecayCore down to save power when its console window was minimized or behind other windows, which is usual during an Automatic run. DecayCore now turns this off. A test run took 74 s instead of 115 s. The filters stay the same.

### Same inputs, same filter

Earlier runs no longer steer Automatic mode, so the same measurement and settings give the same filter every time. Repeating a finished run reuses its filter and takes seconds instead of minutes. Earlier Automatic results are rebuilt.

### Steadier pre-ringing guard

The pre-ringing guard on the final filter now acts in proportion to how far the filter is over its limit. Before, going just over could change the response by up to 4.7 dB.

## [1.4.8] - 29-11-2026

### Better group delay correction

Phase correction now evens out bass group delay where it fades in or out, instead of adding delay there. Bass timing usually ends closer to flat, and in my tests no filter came out worse than no correction. Earlier Automatic results are rebuilt.

### Check that the microphone is centred

Check mic position on the Measure page plays two short sweeps from each main speaker and says how far to move the mic, for example "Move the mic about 14 cm toward the left." Guided sessions report it too.

### Check the measurement level in dB SPL

With a calibration file, Check level plays four seconds of pink noise and shows the level in dB SPL, with how many dB to turn the volume up or down. Aim for about 80 dB. Tested with UMIK-1.

### Clearer Measure page

One button starts the guided measurement. Sound check has a card each for Routing, Mic position and Level, with its own result. Review and use opens with a verdict, tiles for level, SNR, headroom and calibration, and a button that uses the take for its channel.

### Fewer measurement faults

Averages of repeated takes keep their treble; before, they could lose up to 10 dB above 10 kHz. A speaker nearer the mic keeps its direct sound, timing ignores strong reflections, and takes that silently lost audio samples are measured again. Re-measure sessions from earlier versions.
