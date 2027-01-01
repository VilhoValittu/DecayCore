---
title: Getting Started with DecayCore
nav_title: Start here
description: Download DecayCore, create your first FIR filters, and try them with familiar music.
permalink: /getting-started/
---

Let's get your first pair of filters playing. Pick a few recordings you know well: a voice you recognise immediately, a bass line you can hum, perhaps that live album where you know exactly when someone coughs. Those will be useful once the measuring is done.

## Your first DecayCore filter

1. Download and install DecayCore.
2. Open DecayCore.
3. Measure Left and Right with DecayCore's guided workflow to include RT60 and harmonic data.
4. Select **Automatic**, **Bounded Phase** (the default), and the **balanced** goal.
5. Press **START**.
6. Check the warnings and selected result.
7. Export and load the filters into your convolver.
8. Listen to familiar music. Keep the comparison level-matched. Do not keep a filter just because its graph looks better.

> **Need more detail?** Use the [Measurement guide]({{ '/measurement-workflow/' | relative_url }}), [Installation guide]({{ '/installation/' | relative_url }}), or the complete [User Manual]({{ '/manual/' | relative_url }}).

## Detailed steps

### Before you start

You need a calibrated measurement microphone, a way to play the measurement sweep, and a playback system that accepts FIR convolution filters. Download the packaged release for guided measurement and Automatic mode. Give yourself a quiet stretch of time; the microphone will happily include the dishwasher in its assessment of your system.

### 1. Download and open DecayCore

1. Download the package for your operating system from [GitHub Releases](https://github.com/VilhoValittu/DecayCore/releases/latest).
2. Install and start DecayCore. From version 1.5.3 on, two kinds of package are offered:
   - **DecayCore in its own window** (recommended): on Windows, extract `_windows_native.7z` and run the setup program in it. On Linux, make the `.AppImage` executable and run it. On a Mac, open the `.dmg` and drag DecayCore to Applications.
   - **DecayCore in your browser:** extract the `.7z` archive and start DecayCore. If the browser does not open, go to `http://127.0.0.1:8080`. This is the package for Linux ARM64 and for computers without a display.

Not every release has every package.

See the [Installation guide]({{ '/installation/' | relative_url }}) for platform-specific steps or source installation.

### 2. Measure your speakers

Use the guided workflow on the **Measure** page whenever your platform and audio routing support it. It captures RT60 decay data and harmonic distortion along with the speaker response. That gives DecayCore measured evidence about how long the bass hangs around and where extra boost deserves caution. The woofer gets a say before anyone orders another few decibels.

1. Connect your calibrated microphone.
2. Load its calibration file.
3. Measure Left and Right separately.
4. Save the session and press **Use final measurements** to apply the results. Keep the accompanying session files beside the WAVs so the saved RT60 and harmonic data remain available when you reload them.

If built-in measurement is unavailable, or you need to use existing files, import compatible REW text exports containing frequency, magnitude, and phase, or mono impulse-response WAV files. A suitable imported IR can provide RT60, but ordinary response exports do not carry DecayCore's full session data, including the separate harmonic curves. See [Measurement]({{ '/measurement-workflow/' | relative_url }}) for platform support, subwoofer routing, and export requirements.

Open **Choose files…** in the sidebar and select the Left and Right files in the
window. You can choose from the measurement folder, use **Suggest files**, or
expand **Load file or enter path manually** to upload files or enter their paths.
Check the channel assignments and the file names shown in the sidebar before
starting. To replace loaded measurements, use **Change files…**.

![Choose Left and Right measurement files in one window]({{ '/pics/measurement-file-selection.png' | relative_url }})

### 3. Start with Automatic mode

For a first run in a packaged release:

- Mode: **DecayCore automatic mode (recommended)**
- Filter type: **Bounded Phase** (the default)
- AUTO goal: **balanced**
- Target strategy: **Adaptive: derive target from room acoustics**

Automatic mode tries several presets within safety limits and ranks the results. Balanced corrects the bass. Once you trust the measurement and the target, the **Full range** goal also corrects broad tonal balance above the bass, gently and smoothed to 1/1 octave. Leave the boost limit alone for now. A deep dip can tempt you into adding another few decibels, but a cancellation is remarkably unimpressed by amplifier effort. Speaker placement, crossover changes, or room treatment are usually more useful there.

Source checkouts do not include the packaged Automatic mode engine. Use **Basic** for a conservative manual starting point when running from source.

### 4. Generate and inspect

1. Open **START / Results** and press **START**.
2. Wait for the run to finish.
3. Review warnings, the selected solution, response plots, and the summary.
4. If a critical health check appears, correct its cause before exporting.

### 5. Export and load the filters

Download the result ZIP or open the output folder shown on the results page. It contains convolution-ready WAV filters and supporting configuration files.

- **CamillaDSP:** use the generated YAML or load the left and right WAV files into convolution filters.
- **Roon:** tick Roon convolution ZIP in Output settings and load the `Roon_Convolution_...zip` from the export in Convolution.
- **JRiver:** tick JRiver convolution folder and load the `.cfg` for your rate from the `JRiver` folder.
- **Equalizer APO:** tick Equalizer APO file for a ready-made config, use the Convolution filter and leave enough preamp headroom.
- **HQPlayer:** tick HQPlayer convolution folder, export at the highest rate you play, and load the left and right WAV files from the `HQPlayer` folder.
- **miniDSP:** tick miniDSP files, load each `.bin` into the FIR block and each `_PEQ.txt` into the PEQ bank of the same output.

[Playback]({{ '/playback/' | relative_url }}) has step-by-step guides for every player.

### 6. Listen and optionally verify

Start at a low volume with those familiar recordings. Can you follow the bass line through the busy passages? Does a voice still have its body? Is the centre image where you expect it? Listen for tonal balance, bass integration, clarity, and anything that now sounds unnatural.

Compare with bypass at the same volume. A louder result will often seem better. The volume knob has won enough unfair comparisons already.

A result that measures flatter can still sound brighter, thinner or smaller. Believe what you hear, then change the target or the limits.

Use a few different records before making up your mind. One beautifully recorded acoustic guitar cannot speak for your entire collection. If the filter sounds worse, go back and change it; the plots can help you work out why.

To check the filter in the room, open **Measure** and use **Measure with the filter**. DecayCore plays its sweep through the filter in software, so nothing has to be loaded into a player, and compares the new measurement with the prediction. Leave the microphone where it was, load the same calibration file, and use a 48 kHz filter. It does not include your player's crossovers, subwoofer routing or gains; for those, route the sweep through your convolver. See [Measure with the filter]({{ '/manual/#measure-with-the-filter' | relative_url }}) in the manual.

## Next steps

- [User Manual]({{ '/manual/' | relative_url }}): settings, outputs, deployment, and troubleshooting
- [Reading DecayCore Output]({{ '/manual/reading-output/' | relative_url }}): result graphs and summary fields
- [How DecayCore works]({{ '/how-it-works/' | relative_url }}): correction principles and technical references
