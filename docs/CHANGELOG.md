---
title: DecayCore Changelog
description: Recent user-visible changes to DecayCore measurement, correction, export, and platform support.
hide_page_heading: true
permalink: /changelog/
---

# Changelog

This page contains the five latest stable releases. [Older releases and Finnish translations are preserved in the archive]({{ '/changelog/archive/' | relative_url }}).

## [Unreleased]

## [1.5.5] - 2-1-2027

Earlier Automatic results are rebuilt.

### Less ringing at the very bottom

When the filter cuts the lowest bass, the cut now continues below the point where your subwoofers roll off. Before, it ended in a step that could ring around 20 Hz. In my test with subwoofers, the predicted decay at 20 Hz went from 177 to 151 ms; in one other room it got longer. Speakers that roll off above 25 Hz are not affected.

### DecayTrim and CounterBass respect the left-right limit

Both now stay within the limit that the rest of the correction has for the left-right difference in the bass. If one of them would go over it, DecayCore tries a gentler version, or leaves it out.

### DecayTrim and CounterBass in the manual

The manual in the program now explains what they do and what they need.

## [1.5.4_beta7] - 1-1-2027

This is a beta. Earlier Automatic results are rebuilt.

### DecayTrim: bass stops ringing sooner

Bounded Phase and Split Phase filters end with a short extra filter that shortens what still rings in the bass. It is automatic, adds no latency and keeps the average bass level. It needs a measurement with an impulse response, and is left out if it would not help.

### CounterBass: the other speaker helps damp the bass

With **Let the other speaker help damp the bass** in Output settings, each speaker also plays the other channel quietly below about 90 Hz, to cancel part of the ringing. It is off by default, and how much it helps depends on the room.

- Measure left and right with DecayCore in one session, at five or more microphone positions.
- Use Bounded Phase or Split Phase, without Bass Integration or Hybrid IIR.
- Use the exported configuration file for CamillaDSP, Equalizer APO, PipeWire, HLC, Roon or JRiver. HQPlayer and miniDSP cannot play it.

### Measure both speakers with the filter

**Measure both with the filter** plays left and right at once, so you see how they add up in the bass. Measure with the filter also reads Linear Phase filters correctly and uses your microphone calibration in every comparison.

### See where the microphone goes

The guided measurement shows each microphone position in a picture and tells you how far to move, in centimetres or inches. Seven positions is the new default; choose fewer repeats when time is short.

### Steadier bass alignment and cleaner band edge

Bass Integration avoids alignments that small timing changes would spoil. The correction also ends cleanly at the top of its range, without a small step in level and timing.

### A more consistent window

In DecayCore's own window, pages share one look and START stays in one place. Longer help opens from the info buttons. Saved graph pictures show every panel whole.

## [1.5.3] - 28-12-2026

### DecayCore in its own window

New packages open DecayCore in a window of its own, so you no longer need a browser except for ARM Linux. There is an installer for Windows, an AppImage for Linux and a .dmg for macOS.

### Faster runs at high sample rates

Automatic mode searches at your measurement's sample rate and builds the winner at the rate you chose. In my test a 352.8 kHz run from a 48 kHz measurement took 113 s instead of 741 s. Earlier Automatic results are rebuilt.

### Each speaker keeps its own level

When one speaker measured louder than the other, its filter cut too much bass. Each speaker is now matched to the target on its own, and Results shows the level difference. The filters do not move the stereo balance.

### Crossovers read from your measurement

**Suggest from measurement** on the XO page estimates your speaker's crossovers, and tells you when it cannot. Nothing changes until you press **Use these**. Bounded Phase leaves out a crossover that the measurement contradicts, and Results tells you so.

### See how the bass decays

Results and Measure with the filter have two new graphs, **Decay heatmap** and **Waterfall**. Green rings less with the filter, red rings more. They need DecayCore's own measurements; measure again to see the whole decay.

### Measure with the filter shows where it missed

DecayCore averages three takes and marks where the result is more than 2 dB from the prediction. For a broad miss in the bass it suggests a small refinement, which you can save only if a new measurement shows that it helped.

### Results at a glance

Results opens with the verdict and the target error before and after for each speaker. The rest is under **Run details**, and **Open folder** shows the filters. The predicted response is drawn at the level the filter was made for.

### Readable CamillaDSP configs

Exported configs have a clear title and describe the settings, measurements and every filter in them. Add a note of your own with **CamillaDSP notes** in Output settings.

### Changed defaults and pages

- **Shorten FIRs automatically** is on. Untick it to keep the full tap count.
- New installs start with Max boost 4 dB, Max cut 15 dB and correction from 18 Hz. Your saved settings stay the same.
- The Strict, Balanced and Loose presets cut at most 8, 12 and 15 dB.
- A measurement starts after 3 seconds unless you set another start delay.
- The Advanced page is now called Correction, and Hybrid IIR is in Output settings. Basic mode shows the limits its runs use.
- The Retro and North styles are gone.
- The update notice also tells you about betas.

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
