---
title: DecayCore Measurement Workflow
nav_title: Measurement
description: Use DecayCore's guided measurement to capture speaker response, RT60 decay, and harmonic distortion for better-informed correction.
permalink: /measurement-workflow/
---

The microphone helps explain why the bass changes when you lean forward in your favourite chair. Give it a quiet room and a repeatable setup, and you have a useful starting point for correction. **I recommend DecayCore's own guided measurement** in the packaged release whenever your platform and routing support it.

The same session captures the speaker response, RT60 decay data, and harmonic distortion curves. RT60 helps DecayCore assess how long sound energy lingers in the room. Harmonic data helps identify frequencies where adding boost may ask too much of the system. That is useful information before telling a small woofer to audition as a subwoofer.

These values come from the recorded sweep: DecayCore analyses the measured impulse response for RT60 and separates harmonic responses from the sweep recording. The correction can use those saved results directly. There is no need to reconstruct decay from a frequency-response curve when the session already contains usable decay data.

## Platform support

| Platform | Main speaker measurement | Subwoofer measurement | Notes |
|---|---|---|---|
| Windows | Verified | Supported with multichannel output | Configure the playback device for 5.1 or 7.1 so the LFE channel is available. |
| Ubuntu Linux | Verified on Ubuntu 22.04 | Routing depends on the audio setup | Measurement audio requires the PortAudio system library. |
| macOS | Not verified on project test hardware | Not supported as a guaranteed workflow | Compatible external measurements can be imported. |

The measurement engine is included in packaged releases, not in the public source checkout.

## Guided measurement

1. Connect the measurement microphone and select the input and output devices.
2. Load the microphone calibration file.
3. Select Left and Right, the number of microphone positions, and repeats per channel. From version 1.5.4 on, a picture shows where the positions are.
4. Set measurement volume at the end of the signal chain, such as the amplifier or an analog volume control. Avoid reducing level digitally before the amplifier because that also reduces measurement signal-to-noise ratio.
5. Run the guided session and follow the prompts when moving the microphone.
6. Review rejected takes. If many are rejected, check levels, connections, noise, and microphone placement before increasing rejection strictness.
7. Save the session. Keep all files from the session at the same gain and timing reference, and keep the accompanying metadata and harmonic files beside the WAVs when moving or reusing them. Keep the `position_…` folders beside `final` as well.

The position picture is available from version 1.5.4 on. There, seven positions is the default and three is a good start when time is short. Position 1 is between your ears, where your head is when you listen; the others are within 50 cm of it. When it is time to move the microphone, the program shows the next position in the picture and gives its distance from position 1, for example "25 cm left, 40 cm forward, 10 cm down". You can choose centimetres or inches. [DecayTrim]({{ '/manual/#decaytrim' | relative_url }}) is fitted to every measured position at once, so it does not depend on one microphone spot. It and [CounterBass]({{ '/manual/#counterbass' | relative_url }}) need at least five positions.

For subwoofer measurement on Windows, configure the output device for 5.1 or 7.1 in Windows Sound settings before starting. DecayCore sends the subwoofer sweep to the LFE channel.

### Linux: measuring through CamillaDSP

You may already run IIR filters or a crossover in CamillaDSP and want the measurement to include them. In that case, send the sweep through CamillaDSP the same way your music goes. A common Linux chain is a PipeWire virtual sink → ALSA Loopback → CamillaDSP → audio interface. Run `./run.sh --audio-diagnostics` first. It lists every device DecayCore can see, along with its host API and current sample rate.

1. **Output device:** the PipeWire sink that feeds CamillaDSP (PulseAudio host API, for example `CamillaSink`).
2. **Input device:** the interface's own ALSA device, for example `UMC204HD 192k: USB Audio (hw:1,0)`. CamillaDSP holds the interface's playback side, so the interface often shows inputs only and does not appear as a PulseAudio source. That is expected. Do not pick `Default Source` or a `.monitor` device. Those can record the digital signal instead of the microphone, and the result looks perfect and means nothing.
3. **Sample rate:** the rate CamillaDSP plays to the interface. A USB interface's input shares the output clock, so its ALSA input opens only at that rate. The diagnostics list shows it as the device's `default_samplerates`.
4. **Measured channel:** **Left** plays the sweep on sink channel 1 and **Right** on channel 2. For **Subwoofer (LFE)**, set **Subwoofer output channel** to the sink channel that your CamillaDSP mixer routes to the sub (default 4).

Read the `mixers` section of your CamillaDSP config before measuring. For example, a 4-in/4-out mixer that maps input 0 → output 0 (left), input 1 → output 2 (right) and input 3 → output 3 (sub) keeps all three separate, and the defaults above fit. If your mixer builds the sub feed from left and right (bass management), a Left sweep also plays through the sub, so you measure left + sub together. That shows how the crossover sums. To measure each speaker on its own, mute the sub output while you measure left and right, then measure the sub with the mains muted.

While you measure, keep the IIR filters you want included. Bypass any existing FIR convolution, such as an older DecayCore filter, so the new filter is not built on top of it. Keep the volume fixed, with no loudness or dynamic filters. If CamillaDSP captures from the Loopback with `enable_rate_adjust`, leave it on so CamillaDSP stays locked to the interface clock during the sweep.

On the first Left sweep, watch the CamillaDSP level meters or just listen: only the left speaker should play. For Left and Right, DecayCore opens a 2-channel stream on the sink. If PipeWire upmixes stereo to the sink's extra channels, part of the sweep can reach the sub. `pactl list sinks` shows the sink's channel map. One way to turn the upmix off is a file such as `~/.config/pipewire/pipewire-pulse.conf.d/no-upmix.conf` containing `stream.properties = { channelmix.upmix = false }`, followed by `systemctl --user restart pipewire-pulse`.

When you deploy, keep the same IIR filters in the CamillaDSP pipeline and place the new FIR after them. The filter was calculated with them already in the path. If you change or remove the IIR filters later, measure again.

## Measure with the filter

After a run, the **Measure with the filter** card on the Measure page measures the room again through the filter and compares the result with DecayCore's prediction. DecayCore plays the sweep through the filter itself, reference chirps included, so the timing stays anchored and nothing has to be loaded into a player.

- Keep the microphone where it was for the measurement the filter was made from, and load the same calibration file.
- Only 48 kHz filters, and only the left and right speakers. Set the Measure page to 48000 Hz.
- Left and right are measured one at a time. From version 1.5.4 on they can also be measured at once, each through its own filter, which shows how the two add up in the bass. The prediction for both needs left and right measured with DecayCore in the same session. A filter with CounterBass can be measured only this way.
- **Choose filter** picks the last run or a saved 48 kHz filter ZIP from the filters folder.
- The FIR is applied and, with Hybrid IIR, its peaking filters. Crossovers, subwoofer routing and player gains are not simulated.
- If the filtered sweep would peak above -1 dBFS, the whole sweep is lowered by one gain and the card says so.
- The measurement stays in the comparison: it is never saved, and a run never corrects from it.
- Where the prediction missed over a broad bass range, the card can suggest a small refinement of the filter. You measure the refined filter, and it can be saved, as a new filter, only when that measurement was better.

The [Results guide]({{ '/results/#measured-with-the-filter' | relative_url }}) shows a real room measured this way, and the [manual]({{ '/manual/#measure-with-the-filter' | relative_url }}) describes the card step by step.

## Importing existing measurements

Compatible imports remain useful when built-in measurement is unavailable or you want to work with an existing measurement set. A suitable imported impulse response can also supply RT60 through decay analysis. Ordinary frequency-response text exports do not include the recorded decay, and a normal linear impulse-response WAV does not include the separate harmonic curves saved by DecayCore's own session.

Without usable measured decay, any decay estimate reconstructed from magnitude is diagnostic only; it does not stand in for measured RT60 when driving decay correction. Missing harmonic data also means the extra harmonic-based boost-risk guidance is unavailable. Normal filter generation still works, but DecayCore's own measurement gives it a more complete starting point. When a loaded measurement was not made with DecayCore, the sidebar, the file window and the Measure page show a yellow warning; nothing is blocked. DecayCore recognises its own WAVs by the session files saved beside them, so load them from the measurement folder or by path rather than as a lone upload.

### REW text export

Export each channel separately and include frequency, magnitude, and phase. DecayCore accepts normal REW header and comment lines. Use consistent timing references for left and right.

### Impulse-response WAV

Use mono files with consistent sample rate, gain, and timing. For REW exports, use `float32`, normalization, and the same `t=0` placement for every channel. Do not normalize files from a shared DecayCore measurement session individually.

## Measurement checklist

Resist moving a speaker “just a little” halfway through. I know all too well how that evening ends. Finish a consistent set first, then measure the new position as a separate comparison.

- Use the same microphone position and procedure for corresponding channels.
- Avoid clipping and background noise.
- Keep speakers, crossovers, routing, and volume unchanged during a measurement set.
- Save the uncorrected measurements for comparison.

Continue with [Getting Started]({{ '/getting-started/' | relative_url }}). The [Results guide]({{ '/results/' | relative_url }}) explains listening tests, measuring with the filter, and measurements through your own convolver.
