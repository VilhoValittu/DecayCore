---
title: DecayCore User Manual
nav_title: Manual
description: Practical instructions for measuring, creating, exporting, deploying, and troubleshooting DecayCore FIR filters.
toc: manual
permalink: /manual/
---

This manual follows the work you do in DecayCore: prepare measurements, choose a workflow, generate filters, inspect the result, and deploy it safely.

## 1. Before you start

You need:

- a calibrated measurement microphone
- separate Left and Right measurements
- a playback system that accepts FIR convolution filters
- a way to start playback at a low volume

DecayCore accepts impulse-response WAV files and text exports containing frequency, magnitude, and phase. Packaged releases also include guided measurement and **DecayCore automatic mode (recommended)**.

> **Source-build note:** the public source checkout provides the complete **Basic** and **Advanced** manual workflows. Guided measurement and the native Automatic mode decision engine are included only in packaged releases.

### A safe first run

1. Use **Measure** for guided Left and Right measurements with RT60 and harmonic data, then press **Use final measurements**. To import existing measurements, open **Choose files…** in the sidebar.
2. Select **DecayCore automatic mode (recommended)** and **Bounded Phase** (the default).
3. Keep the **balanced** goal and **Adaptive: derive target from room acoustics** target strategy.
4. Press **START** on **START / Results**.
5. Check the warnings and selected solution.
6. Export the ZIP, load the filters, and listen to familiar music.
7. Optionally, check the filter in the room with **Measure with the filter** on the Measure page (48 kHz filters).

When running from source, use **Basic** instead of Automatic mode.

## 2. Measure or import

### Select measurement files

Open **Choose files…** in the sidebar's current setup summary. The window shows
the measurement folder and the Left and Right channels side by side. Select
each channel's file from the folder, or expand **Load file or enter path manually**
to upload a file or enter its path. **Suggest files** uses file names to suggest
channel assignments; check the assignments before running correction.

In the desktop window you can also drag measurement files, or a folder of them,
from the file manager onto the window. The file names decide the channels, and
DecayCore asks when a single file's name does not tell its channel.

The sidebar shows the selected file for each channel. Once all required channels
are loaded, the button changes to **Change files…**. With bass integration enabled,
the same window shows the main and subwoofer channels.

![Measurement file selection window with the folder and Left and Right channels]({{ '/pics/measurement-file-selection.png' | relative_url }})

### Guided measurement

This is the recommended source for correction when your platform and routing support it. DecayCore analyses the recorded sweep for RT60 decay and harmonic distortion as well as the speaker response. RT60 provides measured decay information; the harmonic curves support boost-risk guidance. Keep the saved session files together so these results remain available when reloading the WAVs.

Open **Measure** and configure the input device, output device, microphone calibration, selected channels, positions, and repeats. A picture shows the microphone positions: position 1 is between your ears and the others are within 50 cm of it (available from version 1.5.4 on). The guided session measures each selected channel, pauses when the microphone must move and shows where the next position is, rejects unusable takes, and saves one impulse-response WAV per channel.

Set measurement volume at the end of the signal chain, such as the amplifier or an analog volume control. Digital attenuation earlier in the chain also lowers measurement signal-to-noise ratio.

Keep all WAV files from one session at their original gain and timing. Do not normalize channels separately or move each impulse to a different time origin.

On Windows, subwoofer measurement requires the playback device to be configured for 5.1 or 7.1. The sweep uses the LFE channel. Main-speaker measurement has also been verified on Ubuntu 22.04; macOS measurement has not been verified on project hardware.

### REW text files

Export Left and Right separately with:

- frequency in hertz
- magnitude in decibels
- phase in degrees

Normal REW headers and comments are accepted. Phase is required for phase-aware correction.

### Impulse-response WAV files

Use mono WAV files with consistent sample rate, gain, and timing. When exporting from REW, use the same options for every channel; `float32`, normalization, and consistent `t=0` placement are suitable defaults.

A suitable imported IR can provide RT60 from its recorded decay. Standard frequency-response text exports lack that decay information, and ordinary linear IR WAVs do not include the separate harmonic curves saved by DecayCore. Imports remain supported, but use DecayCore's own measurement when possible to supply the fuller set of measurement data.

When a loaded measurement was not made with DecayCore, a yellow line in the sidebar, the **Choose files…** window and the Measure page says so, and the result card repeats it. Nothing is blocked. DecayCore recognises its own measurements by the session files saved beside each WAV, so a DecayCore WAV that was uploaded on its own also counts as imported. Choose it from the measurement folder or by path instead.

### Input checklist

- Avoid clipping, background noise, and changed routing between channels.
- Use the same microphone position and procedure for corresponding measurements.
- Keep sample rates consistent when practical.
- Check that Left and Right files are not swapped.

## 3. Choose the operating mode

Select the operating mode on **Setup**. Opening **Correction** or **IR Window & Decay** keeps the selected mode.

All modes use the same DSP engine. The mode changes who chooses the settings and how tightly the interface constrains them.

### Automatic mode

Automatic mode evaluates candidate presets, ranks them against the current measurements, refines the winner, and applies it before export. It is the recommended starting point in packaged releases.

Choose an AUTO goal:

- **balanced**: general-purpose default
- **room-safe**: more conservative for difficult measurements
- **low-ripple**: prioritizes smoother low-frequency response around modes
- **prefer bass**: gives bass target matching more weight. It always uses the target curve selected on the Target page
- **subwoofers**: focuses analysis and leveling on subwoofer work
- **full range**: corrects the bass exactly as **balanced** does, then adds a gentle correction above the bass correction range (see below)

The scores compare candidates from the same measurement set. Do not use them to compare unrelated speakers or rooms.

#### Full range goal

The other goals correct only inside the correction range, normally the bass. **Full range (Balanced bass + 1/1 octave above it)** also corrects broad tonal balance above it:

- The target choice, search and bass correction are the same as with **balanced**, so the bass part of the filter is Balanced's.
- Above the correction range, the difference between the target and the measurement is smoothed to 1/1 octave. Only broad trends are corrected: no narrow peaks, dips or reflections.
- That correction is limited to +3 dB boost and -6 dB cut, or less if your own boost and cut limits are lower.
- Boost fades out between 10 and 16 kHz and stops above 16 kHz. Treble roll-off at the microphone comes mostly from tweeter directivity and microphone angle, and lifting it costs headroom. Cuts still apply there.
- It applies only in Automatic mode. In Basic and Advanced the saved Full range goal acts as Balanced. Subwoofer outputs never get correction above their own band.

Use it when the measurement is trustworthy across the band, ideally with a microphone calibration file, and the target's treble tilt suits you. Above the bass, the result depends much more on the target than in the bass. If the treble sounds forward or dull, change the target before blaming the filter.

To see how the goals differ on one real measurement, open the [Automatic goal comparison](https://vilhovalittu.github.io/DecayCore/auto-mode-goals-demo/).

Automatic mode manages most settings on Correction and IR Window & Decay. They are collapsed under **Show detailed settings** there. Fields the run sets itself are locked; fields that remain enabled are values the run keeps. Room dimensions (on Setup) and Hybrid IIR (in Output settings) stay editable in every mode. The final summary reports the effective values used, including any winner refinement.

### Basic

Basic provides manual control with conservative defaults and hard safety clamps. Use it for source builds, learning the controls, or making a repeatable manual reference filter. On **Correction**, a value outside Basic's range gets a note with the value the run uses instead, and the switches Basic always keeps on (low-bass boost lock, stereo link) are locked.

### Advanced

Advanced exposes more correction, phase, timing, and protection controls. It is intended for measured experiments where you understand the effect of each change. Safety-critical numerical guards remain active.

At the top of **Correction limits** on the Correction page, choose **Strict**, **Balanced** or **Loose**, review the
preview, then press **Apply**. Strict uses tighter correction limits; Balanced is
the recommended starting point; Loose allows more freedom for fine-tuning. Each
preset sets the correction slope limit, maximum cut and transition width. Your boost limits, correction range, phase settings and bass
protection retain their current values. Changing a preset value manually shows
**Custom** and names the closest preset and the values that differ from it. Automatic mode locks the preset controls because it manages these
settings itself.

Selecting a mode does not rewrite every visible value. Use **Apply mode defaults** when you want to reset the controls to that mode's baseline.

## 4. Choose the target and filter type

### Target strategies in Automatic mode

- **Adaptive: derive target from room acoustics** (default) scores built-in curves to select a base, then sets the bass amount from stereo measurement evidence (up to 3 dB less or 1 dB more bass) and follows part of the room's broad tonal slope (at most ±0.3 dB per octave). Reliable RT60 data can permit bass lift, but never creates it by itself.
- **Auto: search best built-in** evaluates several built-in curves and selects the best-ranked result. Best-ranked means the closest fit to your measurement, not the sound you will prefer. A good alternative when measurement metadata is limited or the sources are external.
- **Use selected target curve from Target page** uses the curve you chose or imported and skips automatic target selection.

In Basic and Advanced modes, select the target directly on **Target**. A mild house curve is usually a safer starting point than a perfectly flat in-room target. A good speaker in a room measures with more bass than treble, so a flat target usually sounds bright. Bright or thin? Choose more tilt. Dull or heavy? Less.

### Filter types

| Filter type | Use it when | Main tradeoff |
|---|---|---|
| **Bounded Phase** (formerly Asymmetric) | You want the default: general-purpose correction with phase correction and pre-ringing kept in check. | Magnitude EQ in minimum phase (so it also undoes the room's minimum-phase timing) plus bounded excess-phase and crossover phase correction. The main peak sits at the left IR window, 85 ms into the filter by default (at most 0.4 of the filter length, so 34 ms at 4,096 taps and 48 kHz). Bounded Phase always uses the asymmetric IR window. Export file names and saved settings still use `Asymmetric`. Balances latency, phase correction and pre-ringing containment. |
| **Minimum Phase** | Low latency and causal behavior matter most. | Corrects magnitude only: no excess-phase or crossover-phase correction. |
| **Split Phase** (formerly Mixed Phase) | You want excess-phase correction only below a split frequency you set, minimum phase above it. | The filter is not linear-phase in the bass: like Bounded Phase it keeps the magnitude EQ in minimum phase and adds bounded phase correction, but only below the split. Saved settings and export file names still use `Mixed`. Main peak about 80 ms into the filter (at most half its length). Needs careful phase limits and verification. |
| **Linear Phase** | You want a linear-phase FIR: magnitude correction that adds no phase change of its own. | The FIR is symmetric and its main peak sits in the middle, so latency is half the filter length (683 ms at 65,536 taps and 48 kHz). It corrects magnitude only: no excess-phase, crossover or room timing correction, and every correction rings as much before the peak as after it. A manual asymmetric IR window is used as a symmetric one. |

The filter type card on Setup shows each type's latency at the current rate and length.

[Split Phase](https://vilhovalittu.github.io/DecayCore/mixed-phase-room-correction/) and [Minimum Phase](https://vilhovalittu.github.io/DecayCore/minimum-phase-fir-generator/) have their own pages on the website.

## 5. Set practical limits

For a first run, leave mode defaults in place. These controls matter most when diagnosing or comparing results.

### Sample rate and taps

Match the sample rate to the playback pipeline. More taps give better low-frequency and time resolution but increase processing cost and latency. Multi-rate export scales the tap count for each sample-rate family.

### Shorten FIRs automatically

In packaged builds, **Shorten FIRs automatically** under **Run** on
**START / Results** is ticked by default; untick it before **START** to keep
the full design length. It works with **Standard** and with
**All four filter types**, where each type gets its own tap count. This generates filters with
the current settings and then shortens their exported support within a strict
response-error bound: at every frequency the exported filter stays within 1%
(about 0.09 dB) of the design response, measured against the local response with
a floor of 0.1% of the response peak. It works with Bounded Phase, Minimum, Split
and Linear Phase.
The taps setting still controls the design resolution; it is not replaced by
the final export length. Each sample rate is checked separately.

All output channels share the same crop and removed delay, preserving their
relative timing. Odd final lengths receive one trailing zero. If no shorter
support passes, the existing support is retained, with even-length padding when
needed. The results show design/output taps and the actual common delay removed.
Response and scoring diagnostics describe the design before this final step;
impulse metrics describe the exported filters. Shorter support does not always
mean lower delay, particularly with minimum-phase filters.

When the usual tap-count check cannot find a shorter filter, an enabled
high-pass filter permits a small additional absolute response error below its
cutoff (0.002% of each channel's response peak). Limits at and above the cutoff
remain unchanged. Results and the export summary identify when this allowance
was used. Runs without a high-pass filter, and runs with a separate sub output,
retain the original error limits.

### Correction range

Use the lower and upper correction limits to keep correction inside the measured, trustworthy band. Broad full-range correction requires better measurement quality than bass-focused correction. In Automatic mode, the **full range** goal adds a limited 1/1-octave correction above the upper limit; the other goals and modes correct only inside the range.

### Maximum boost and cut

Maximum boost is a limit, not a target. Below 200 Hz the limit rises by up to 5 dB where the measurement is reliable, so with 4 dB set the bass can be boosted by up to 9 dB. Raw DSP keeps to the value you set. Deep cancellation dips often change with microphone position and should not be filled aggressively. Cuts are usually more reliable for reducing peaks.

Maximum cut controls the strongest permitted attenuation. Leave enough headroom for the target and any boost that remains.

### Local correction threshold

**Ignore local correction below (dB)** removes narrow correction details smaller than the threshold while keeping the broad response shape. The range is `0–3 dB`; `0` keeps all local detail and larger values produce a smoother filter.

### HPF and low-bass protection

A high-pass filter (HPF) protects the system below its useful range. In Automatic mode, enabling HPF lets the search choose its frequency and slope. Low-bass boost lock and Excursion Protection can block risky boost while still allowing cuts.

Bounded Phase, Split Phase and Minimum Phase filters keep the HPF's natural minimum-phase response, so it adds no pre-ringing. Linear Phase makes it linear-phase, which rings equally before and after the peak. Below 65,536 taps the HPF runs as a separate IIR filter and the FIR leaves it alone, so it stays minimum-phase with every filter type. **HPF in the final FIR** in the Results tab compares the exported filter with the HPF you set. Very steep settings reach a floor near -60 dB because the filter is finite.

### Level matching and Stereo Link

Level matching establishes the reference between measurement and target. Each channel is matched at its own level. Stereo Link gives both filters the same overall gain, so the filters do not move the left/right balance. If one speaker measured louder, that difference stays: the results show it as **Measured level vs other channel**, and you can even it out with the balance control or the speaker levels.

## 6. Advanced correction features

### Temporal Decay Control

Temporal Decay Control (TDC) reduces supported low-frequency energy that decays too slowly. It is separate from ordinary magnitude matching. Use it only where measurement evidence indicates a decay problem, and keep strength and maximum reduction bounded.

### DecayTrim

From version 1.5.4 on, **Bounded Phase** and **Split Phase** filters end with DecayTrim, a short extra filter that makes bass notes stop sooner. It is built into the exported FIR, runs by itself and has no setting. It works at about 30–160 Hz and adds no latency.

TDC decides how much to cut. DecayTrim comes after the finished correction and looks at what still rings in the measured impulse responses, then adjusts level and timing together. The average bass level stays the same. When the measurement verifies the time between the speakers, left and right are designed together, so that bass playing from both also stops sooner.

What it needs:

- Left and right measured with DecayCore at five or more microphone positions. Seven is the default. The filter is then fitted to all of them at once, not to one microphone spot. Files from other programs do not qualify.
- The whole session folder. For a saved session the `position_01`, `position_02`… folders must stay beside `final`. If one is missing, DecayTrim is left out.

It is also left out with Bass Integration, Hybrid IIR and miniDSP files, with short FIRs, when the correction range does not cover 40–160 Hz, and when it would not shorten the ringing clearly or would break a safety limit. Both speakers get it or neither does.

On **Setup**, the Bounded Phase and Split Phase cards name DecayTrim only when your settings and the loaded measurement allow it. Otherwise the card tells why not. The results page notes when it was used. **DECAYTRIM, BASS RINGING FILTER** in the Summary gives the predicted decay with and without it, the number of microphone positions, or the reason it was left out.

### CounterBass

Both speakers make the room ring, so one can cancel part of the ringing the other leaves behind. With CounterBass each speaker also plays the other channel, quietly and below about 90 Hz. That sound starts 10 ms after the direct sound and is held 12 dB below the speaker's own correction filter, to keep the stereo image in place. The main filters are refitted to go with it.

Tick **Let the other speaker help damp the bass** in **Output settings** before the run. It is off by default and available from version 1.5.4 on. It needs:

- left and right measured with DecayCore in one session, at five or more microphone positions, with verified timing. Keep the `position_…` folders beside `final`
- **Bounded Phase** or **Split Phase**. A run of all four filter types uses it for those two
- a player that can send each channel to both speakers through its own filter: CamillaDSP, Equalizer APO, PipeWire, HLC, Roon or JRiver. HQPlayer and miniDSP cannot
- Bass Integration and Hybrid IIR off.

Use the exported configuration file. The `Support_…` WAV files beside the main filters belong to it, and the main filters are not meant to be used alone.

How much it helps depends on the room, and is usually a few milliseconds. Compare by ear with a run without it. DecayCore leaves it out when it does not shorten the ringing or a safety limit is not met. **COUNTERBASS** in the Summary gives the predicted decay without and with it, or the reason.

The decay table, the headroom and the left/right sum include CounterBass. The graphs of each speaker on the results page and in Compare FIRs show its own filter without it. To check the whole in the room, use **Measure both with the filter**.

### Adaptive Frequency-Domain Windowing

Adaptive Frequency-Domain Windowing (A-FDW) changes analysis resolution with frequency and acoustic confidence. It helps the filter follow broad, repeatable behavior instead of narrow reflection detail.

### Phase correction

Phase correction has its own card on **Correction**. Excess-phase strength controls how much supported phase error is corrected; only Split Phase reads it. **Full phase correction up to** and **Phase correction faded out by** bound the correction band, and nothing is corrected above **Phase limit**. The group-delay gradient limit contains abrupt timing changes.

### Hybrid IIR + FIR

Hybrid IIR, in **Output settings**, moves the magnitude correction, boosts included, into CamillaDSP peaking filters. The FIR then corrects only phase and group delay, and DecayCore shortens it automatically to keep the delay low. Optional modal cuts add a little more attenuation where a room mode still rings. Subwoofer outputs keep their EQ in the FIR.

Load the exported CamillaDSP configuration with both the peaking filters and the FIR stage. The WAV alone leaves the magnitude uncorrected. Hybrid IIR can't be ticked while Output settings adds Equalizer APO, PipeWire, HLC, Roon, JRiver or HQPlayer files, because those players use the FIR alone, or while miniDSP files are ticked, because they fit their own PEQ filters. Ticking one of them unticks Hybrid IIR. While Hybrid IIR is on, the setup panel shows a **Hybrid IIR** chip.

### Bass Integration

Bass Integration uses separate main and subwoofer impulse measurements to create a phase-aligned shared sub branch. With two subwoofers, DecayCore combines their measured responses and exports one shared mono Sub FIR. Apply the reported crossover, delay, polarity, and gain settings, then verify them in the room.

### IR export windowing

Impulse-response export windowing controls how the final FIR is placed and shaped in time. It does not change the target or the correction policy used to design the filter. **auto** is the normal choice; **rew_asym** provides a REW-style asymmetric window.

### XO Phase Model

The crossover phase model describes expected crossover rotation so phase correction does not mistake it for an unrelated loudspeaker error. It describes the speaker's own crossovers. Only **Bounded Phase** uses it: the other filter types do not correct crossover phase, so their slots are hidden.

Each of the five XO slots takes a corner frequency, a slope and a type. **Butterworth** is the default. **Linkwitz-Riley** applies to 12, 24, 36 and 48 dB/oct; 6 and 18 dB/oct are always Butterworth. The type sets the modelled phase turn around the corner, not the frequency response. At 80 Hz the two differ by 1 to 3.5 ms of group delay, depending on the slope. At 2 kHz the difference is under 0.15 ms.

**Suggest from measurement** reads the crossovers from the loaded left and right measurements. It looks at the direct sound only, before most room reflections arrive.

- With the slots empty, it estimates one or two crossovers between 250 Hz and 6 kHz. The estimate can be off by a few tenths of an octave, so use the manufacturer's figures if you have them.
- With frequencies entered, it keeps them and finds the slope and type that fit the measurement best.
- It says so when the measurement shows no crossover, or when reflections hide the answer. It cannot judge a crossover below 250 Hz, such as the one to a subwoofer.

Nothing changes until you press **Use these**. The slope and type describe the phase of the summed speaker, so they can differ from the electrical slopes the manufacturer states.

The filter inverts the phase of every crossover you enter, so an entry the speaker does not have adds phase error instead of removing it. Before the filters are built, DecayCore compares each crossover with the direct sound of both measurements. **XO model fit** in the Results tab shows the outcome:

- **good** or **partial**: the measurement contains the crossover; the percentage is the share of the leftover phase error it removes.
- **weak**: the crossover explains little of the measurement. It is still inverted.
- **mismatch - not inverted, check XO**: the measurement fits better without this crossover than with it. The filter leaves it out on both channels, unless the other channel shows a good fit. Recheck the frequency, slope and type. The log carries the same warning.
- **not verifiable - used as entered**: room reflections hide the crossover, it turns no phase (6 dB/oct), or it lies outside the measured range. The filter still inverts it, so enter it only if you know it is right.

With a low crossover, a Bounded Phase filter also limits room phase correction so the filter adds no pre-ringing beyond the crossover's own.

## 7. Generate and read the result

Open **START / Results** and press **START**. For separate results for all four filter types, choose **All four filter types** under **Run** first. This runs the full calculation for each type and takes longer than a single run. The choice isn't saved, so DecayCore starts with **Standard** next time. During an Automatic run, DecayCore may evaluate targets, search preset candidates, refine finalists, and validate the winner. Repeated runs with the same measurements and relevant settings may reuse compatible cache data.

While it runs, the run card names the filter type and the current step, shows the time left once DecayCore has timed a finished filter type, and has a **Stop run** button. A stopped run keeps the results already finished; a filter type that has started saving its files finishes first.

Review these items before export:

- **System Health:** resolve every `CRIT`; inspect each `WARN`.
- **Magnitude:** confirm the broad target match improved without implausible boost. The **Deviation from target** panel under the response shows the predicted response minus the target.
- **Phase and Group Delay:** look for contained, smooth timing behavior. The filter's delay is removed first. A Linear Phase filter is flat here. Every magnitude change in the other types turns phase as well: a Minimum Phase filter shows the minimum phase of its EQ (for example tens of milliseconds of group delay below 20 Hz under a bass boost), which is not an excess-phase correction.
- **Filter:** check the actual correction demand and headroom.
- **Impulse:** inspect energy around the main peak, especially with Linear Phase or Split Phase filters.
- **Summary:** confirm mode, target, effective limits, warnings, and Automatic winner details.

Automatic ranking compares filters made from the same measurements. It is not a sound-quality score.

### Compare filters

**Compare… → With other filters** on the results page opens **Compare FIRs** with the run selected; **With the previous run** also selects the newest earlier saved run of the same filter type; after a run of **All four filter types**, every result of the batch is selected. The page lists saved runs from the filters folder, newest first, and accepts other FIR WAV files. Choose a channel and press **Create comparison**. The built-in FIR Compare saves an HTML report in `Documents/DecayCore/Analyze` and opens it in your browser.

With **Include predicted response and target tracking**, each filter is applied to the current WAV measurement and compared with the target saved with the newest selected run. FIR Compare analyzes the full impulse response without DecayCore's IR window, so its numbers can differ from the results page. Its differences are descriptive, not a ranking.

## 8. Export and deploy

The result ZIP normally includes:

- Left and Right FIR WAV files in the selected output format
- bypass FIR files for level- and timing-matched comparison
- `Summary_...txt`
- `Target_L_...txt` and `Target_R_...txt`: the target each channel was designed for, as REW-compatible text. An all-rates ZIP holds them once, at the selected sample rate
- CamillaDSP configuration files
- `Support_...wav` files when **CounterBass** is used; the configuration files load them together with the main filters
- Sub FIR and crossover settings when Bass Integration is used
- `Config_...cfg` and `bypass/Bypass_Config_...cfg` for the HLC convolver, when you tick **HLC convolver file** in Output settings
- `MiniDSP/` with one `.bin` FIR file per output, the PEQ filters as `_PEQ.txt` biquad files and a short loading note, when you tick **miniDSP files (FIR .bin, PEQ .txt)** in Output settings

When you tick the Roon ZIP or the JRiver folder and no Equalizer APO, PipeWire or HLC file, the export leaves out the main FIR WAV files and the CamillaDSP files that load them. The Roon ZIP or the JRiver folder then holds the only copy of the filters.

The default output location is `Documents/DecayCore/filters/<version>/`. If it is not writable, the results page reports the fallback location.

Step-by-step guides for each player are on the website under [Playback](https://vilhovalittu.github.io/DecayCore/playback/).

### CamillaDSP

Use the generated YAML when possible, or add each WAV to the correct convolution channel. Hybrid IIR requires the exported peaking filters as well as the FIR stage. Confirm sample rate, channel routing, and gain.

### Roon

Tick **Roon convolution ZIP** in Output settings before the run. Load the `Roon_Convolution_...zip` from inside the export into **DSP Engine → Convolution**. Don't load the export ZIP itself: it also holds the bypass filters, and Roon may pick those. Roon picks the filter for the playback rate. The Roon ZIP is left out when the filters include subwoofer outputs.

### JRiver Media Center

Tick **JRiver convolution folder** in Output settings. Copy the `JRiver` folder from the export and choose a `.cfg` in **Tools → Options → Audio → DSP Studio & Output Format → Convolution**. The files are named, for example, `DecayCore2.0_441.cfg`, so JRiver switches to the matching file when the playback rate changes. JRiver keeps a loaded filter until it restarts, so restart it after you replace the files. The folder is left out when the filters include subwoofer outputs.

### HQPlayer

Tick **HQPlayer convolution folder** in Output settings before the run and export at the highest rate you play. HQPlayer takes one filter per channel and scales it to the playback rate. Copy the `HQPlayer` folder from the export to the playback computer, then load `L_<rate>.wav` and `R_<rate>.wav` in **Convolution → Engine setup…**. The folder is left out when the filters include subwoofer outputs.

### Equalizer APO

Tick **Equalizer APO file** in Output settings for a ready-made config. Load each WAV through Convolution, verify channel assignment, and add enough preamp reduction to prevent clipping.

### miniDSP

miniDSP plugins don't load WAV files and run short FIR blocks next to a PEQ bank. Tick **miniDSP files (FIR .bin, PEQ .txt)** in Output settings before the run. The run then changes how the filter is built:

- The main-channel FIR corrects phase and group delay only, so all of its taps go to timing.
- The magnitude correction moves to peaking filters, cuts and boosts, fitted to the same safe correction curve the FIR would have used. Every boost limit still applies, and narrow room-mode cuts are part of the same filters.
- **miniDSP PEQ filters / output** sets the budget, 10 by default to match the 2x4 HD. It sits under the miniDSP choice in Output settings and shows while that box is ticked.
- Below 65,536 taps the PEQ is fitted on a 65,536-tap design grid, so a short FIR doesn't limit the EQ resolution.
- The FIR carries the attenuation the largest boost needs, so the FIR and PEQ together don't clip.
- Equalizer APO, PipeWire, HLC, Roon, JRiver and HQPlayer files are unavailable, because they would play the FIR without any EQ. The CamillaDSP file carries the same PEQ.
- Subwoofer outputs keep their EQ in the FIR.

Set the sample rate to the fixed rate your plugin runs at, for example 96 kHz on the 2x4 HD. The four outputs of a 2x4 HD or Flex share 4,096 FIR taps, so DecayCore shortens a longer tap setting for the run: 2,042 taps per output for left and right, 1,362 with one subwoofer, 1,024 with two. Your saved tap setting stays as it is. Output settings, Setup and START show the limit. Load each `.bin` from the `MiniDSP` folder into the FIR block of the matching output, and each `_PEQ.txt` into the PEQ bank of the same output with the plugin's advanced biquad import. Without the PEQ files the correction has no EQ at all. With subwoofers, set the crossover, delay, gain and polarity in the plugin's own blocks, using the values in the CamillaDSP file. Choose Split Phase or Bounded Phase: Minimum Phase and Linear Phase have no phase correction for the FIR to do.

## 9. Listen

A filter is successful only if it sounds better. A flatter graph on its own proves nothing.

1. Start playback at reduced level.
2. Confirm Left, Right, and any Sub output are routed correctly.
3. Use recordings you know well.
4. Compare with bypass at the same volume.
5. Listen for missing bass, excess brightness, unstable imaging, or anything that sounds unnatural.

If it sounds worse, do not keep the filter because the graph looks better. Change one major setting at a time and listen again.

### Measure with the filter

The **Measure with the filter** card on the **Measure** page measures the room again through a filter and compares the result with the response DecayCore predicted. DecayCore plays its sweep through the filter in software, so nothing has to be loaded into a player.

1. Keep the microphone where it was for the measurement the filter was made from, and load the same microphone calibration file in step 1. Without it, the microphone's own error shows up as a difference from the prediction, and DecayCore asks before it measures.
2. Set the Measure page to 48000 Hz. Only 48 kHz filters can be measured.
3. Under **Choose filter**, keep **Last run** or pick a saved 48 kHz filter ZIP from the filters folder. Multi-rate and older exports are listed when they contain 48 kHz filters.
4. Press **Measure left with the filter** or **Measure right with the filter**. DecayCore measures the speaker three times and averages the takes. From version 1.5.4 on, **Measure both with the filter** plays both speakers at once and shows how they add up in the bass. A filter with CounterBass can be measured only this way, because each channel plays from both speakers.

A filter's headroom would lower the sweep but not the noise in the room, so DecayCore gives it back in the playback. This stops where a frequency would play 3 dB louder than without the filter.

The card levels the new measurement to the prediction and reports the difference per octave band: within 2 dB is a match, within 4 dB is close. The **Graph** choice shows Magnitude (with the filter's target), Phase or Group delay, over 20–500 Hz or the full range. The curve without the filter and the prediction for a saved filter need that speaker's measurement loaded as a WAV at the filter's sample rate.

What is applied: the FIR and, with Hybrid IIR, its peaking filters. Not simulated: crossovers, subwoofer routing and gains from a player or convolver config. Only the left and right speakers can be measured. A measurement made here is never saved, and a run never corrects from it.

Differences usually come from a moved microphone, a different level, or parts of the playback chain that are not simulated. To check those too, route DecayCore's sweep through your own convolver. Neither measurement replaces listening.

#### Suggested refinement

When the prediction missed over a broad range in the bass, the card suggests a small refinement of the filter: at most three peaking filters, each a cut of up to 3 dB or a boost of up to 1.5 dB. They go halfway towards the prediction, because the difference can also come from the microphone or the room having changed since the first measurement. Dips, differences narrower than half an octave and mains hum are left alone, and nothing is boosted where the speaker rolls off or where the filter would need more headroom.

1. Keep the microphone in place and press **Measure the refined filter**.
2. The card compares that measurement with the same prediction and says whether the refined filter was better. Only then can it be saved.
3. **Save filter with the left speaker refined** (or right, or both) writes a new 48 kHz run folder ending in `_refined` beside the original, which is not changed. `Refinement_48000Hz.txt` in it lists the adjustments; they are already in the FIR, so do not add them in a player.

A refinement needs a microphone calibration file and a filter saved in the filters folder. Filters made with crossovers or a subwoofer, and filters refined once already, are not refined. Better here means closer to the prediction at this microphone position; whether it sounds better is for you to hear.

## 10. Troubleshooting

### The run will not start

Check that Left and Right files exist, are readable, and match the selected workflow. Resolve `CRIT` health checks. If the app still behaves unexpectedly, use **About DecayCore → Maintenance** to clear Automatic-mode caches or reset settings.

### The result sounds thin or bass is weak

Check target selection, HPF, Low-bass boost lock, Excursion Protection, TDC strength, channel routing, and subwoofer polarity. Make sure the convolver has not loaded a bypass or wrong-rate filter.

### The result sounds bright or aggressive

Lower the upper correction limit, choose a gentler target, increase smoothing, or compare with Basic mode defaults. Do not compensate by adding broad gain without checking headroom.

### Bass still rings

Confirm that the measurement is reliable and TDC is active where needed. Check **DECAYTRIM, BASS RINGING FILTER** in the Summary: if it was not applied, the reason is there. It needs at least five microphone positions measured with DecayCore. With them you can also try **CounterBass**. A persistent room mode may need speaker or listening-position changes, acoustic treatment, or a carefully verified Hybrid IIR cut.

### Stereo image is unstable

Confirm consistent Left and Right measurements, correct file assignment, Stereo Link settings, and alignment. Re-measure if either channel was captured from a different microphone position or routing state.

### Many measurement takes are rejected

Check clipping, noise, cables, device selection, sweep level, and microphone movement. Fix the measurement before weakening quality checks.

## 11. Essential terms

- **FIR:** a finite impulse response filter used by a convolution engine.
- **IR:** an impulse response containing timing, phase, and magnitude information.
- **Target curve:** the response shape the correction aims toward.
- **Headroom:** unused digital level reserved to prevent clipping.
- **Excess phase:** phase behavior left after ordinary propagation delay and the chosen baseline are removed.
- **Group delay:** frequency-dependent delay, used to inspect timing behavior.
- **RT60:** an estimate of how long sound energy takes to decay by 60 dB.
- **Taps:** the number of samples in the FIR; more taps increase time span and processing cost.
