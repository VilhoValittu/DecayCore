---
title: DecayCore Installation Guide
nav_title: Installation
description: Install a packaged DecayCore release on Windows, Linux, or macOS, or run the manual workflow from source.
permalink: /installation/
---

## Recommended installation

Download the latest packaged release, extract it, and run the launcher for a
currently released platform. Packaged releases include guided measurement and
the native Automatic mode engine.

[Download the latest release](https://github.com/VilhoValittu/DecayCore/releases/latest)

| Platform | Package and launcher | First-launch notes |
|---|---|---|
| Windows x64 | Extract `DecayCore_<version>_windows.7z`, then run `DecayCore_<version>.exe` from the extracted folder (keep its `_internal` folder beside it). | If SmartScreen appears, select **More info → Run anyway**. Allow private firewall access if asked. |
| Ubuntu / Debian (x86_64) | Extract `DecayCore_<version>_linux.7z`, run `./install.sh`, then start with `./run.sh`. | The installer adds the required host ALSA/Pulse client libraries. |
| Arch Linux (x86_64) | Extract `DecayCore_<version>_linux.7z`, run `./install.sh`, then start with `./run.sh`. | On an existing PipeWire audio system, the installer adds the matching ALSA/Pulse integration packages. |
| Raspberry Pi / Linux ARM64 | Extract `DecayCore_<version>_linux_arm64.7z`, run `./install.sh`, then start with `./run.sh`. | Intended for Raspberry Pi 4/5 and other 64-bit ARM Linux systems. It does not support 32-bit Raspberry Pi OS. |
| macOS Apple silicon (M1 and later) | Extract `DecayCore_<version>_macos_arm64.7z`, then open `Start_Decay.command`. | If blocked, use **System Settings → Privacy & Security → Open Anyway**. Allow microphone access if requested. |
| macOS Intel | Extract `DecayCore_<version>_macos_x86_64.7z`, then open `Start_Decay.command`. | Same first-launch steps as Apple silicon. |

Not sure which Mac you have? Open **Apple menu → About This Mac**. A **Chip**
line (Apple M1, M2, …) means Apple silicon; a **Processor** line naming Intel
means an Intel Mac. The two macOS packages are separate builds, so download the
one that matches.

### Packages with DecayCore's own window

From version 1.5.3 on, releases also have packages that open DecayCore in its own window
instead of a browser tab, and need no browser.
Closing the window shuts DecayCore down.

| Platform | How to install |
|---|---|
| Windows x64 | Extract `DecayCore_<version>_windows_native.7z` and run `DecayCore_<version>_windows_setup.exe` in it. It needs no administrator rights and adds DecayCore to the Start menu. Uninstall it from **Settings → Apps**. |
| Linux x86_64 | Make `DecayCore_<version>_linux_x86_64.AppImage` executable (`chmod +x`) and run it. If it says that libraries are missing, run it once in a terminal with `--install-dependencies` (Debian, Ubuntu, Arch). Needs a desktop session (X11 or Wayland). |
| macOS Apple silicon | Open `DecayCore_<version>_macos_arm64.dmg` and drag DecayCore to Applications. |
| macOS Intel | Open `DecayCore_<version>_macos_x86_64.dmg` and drag DecayCore to Applications. |

To update, close DecayCore and install the new version the same way; on Linux, use the new
file instead of the old one. The Windows installer shows which version is installed and removes it,
also when you choose another folder. Your settings, measurements and filters are kept in updates, and
also when you uninstall.

The first-launch notes above apply to these packages too. Up to 1.5.3_beta23 they
were archives with the program itself; if you have such an extracted folder, you can delete it
after installing. Linux ARM64 has the browser package only, since those computers usually run
without a display.

### Verify your download (optional)

Each release file is published with a matching `<package>.sha256` checksum
file. Verifying it confirms the download arrived complete and unaltered. Download
the `.sha256` file next to the package, keep both in the same folder, then:

- **Windows (PowerShell):** print the hash and compare it with the value in the
  `.sha256` file.
  ```powershell
  (Get-FileHash DecayCore_<version>_windows.7z -Algorithm SHA256).Hash.ToLower()
  ```
- **Linux:**
  ```bash
  sha256sum -c DecayCore_<version>_linux.7z.sha256
  ```
- **macOS:**
  ```bash
  shasum -a 256 -c DecayCore_<version>_macos_arm64.7z.sha256
  ```

A mismatch means the file is corrupted or has been tampered with — delete it and
download it again.

The Linux installer also adds `xdg-utils`, which opens the local interface in
your default browser. Run `./install.sh --check` to check the host audio libraries
and browser launcher. A desktop session and an installed browser are needed for
automatic browser opening; with `--lan`, you can use a browser on another computer.

For measurement audio on Linux releases, DecayCore packages a pinned PortAudio build with
ALSA and PulseAudio host APIs. `install.sh` supplies the host audio
libraries: `libasound2t64 libpulse0` on current Debian/Ubuntu releases (`libasound2` on older releases), or `alsa-lib libpulse pipewire-alsa pipewire-pulse wireplumber`
on an Arch PipeWire audio system.

To print the packaged process's PortAudio host APIs and raw device list without opening an audio stream, run `./run.sh --audio-diagnostics` (`./Start_Decay.command --audio-diagnostics` on macOS).

If measurement stops recording, run `./run.sh --audio-record-test` (`./Start_Decay.command --audio-record-test` on macOS). It records three seconds from the default input through two audio paths, prints the callback counts, and says which path stops. Add `--audio-input-device N`, with a device number from the diagnostics list, to test another input.

DecayCore normally opens its local browser interface automatically. If it does not, open `http://127.0.0.1:8080`. The interface runs on your computer; it is not a cloud service.

To use the interface from another computer on the same trusted network, start
DecayCore with `--lan` (for example, `./run.sh --lan` on Linux or
`./Start_Decay.command --lan` on macOS). Open one of the
`DecayCore LAN:` addresses printed in the console, such as
`http://192.168.1.20:8080/`. You can bookmark this address; no session code is
needed. Anyone who can reach the server on the network can open the interface.
LAN mode uses unencrypted HTTP and does not automatically open a local browser,
so do not enable it on an
untrusted or publicly exposed network. The host firewall may also need permission
for TCP port 8080 on the private network.

On macOS, `--lan` runs DecayCore inside the terminal window so that the addresses
are shown there. macOS then asks for microphone access for Terminal instead of
DecayCore, and closing the terminal window stops DecayCore.

See [Measurement]({{ '/measurement-workflow/' | relative_url }}) for current platform support and routing requirements.

## Run from source

Use the source workflow for development or the public manual filtering engine. A source checkout supports **Basic** and **Advanced** modes. Guided measurement and the native Automatic mode decision engine are available only in packaged releases.

The documented Python baseline is `3.12.3`. Current pinned dependencies are listed in `requirements.txt`.

### 1. Clone the repository

```bash
git clone https://github.com/VilhoValittu/DecayCore.git
cd DecayCore
```

### 2. Create an environment and install dependencies

#### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate the environment again.

#### Ubuntu / Debian Linux

```bash
sudo apt update
sudo apt install git python3 python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

#### macOS

Install Python 3 and Git first, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Optional Rust DSP acceleration

Packaged releases already include the public `decaycore-dsp` extension. Source runs can use the pure-Python fallback, but the Rust extension speeds up manual filtering.

Install a Rust toolchain from [rustup](https://rustup.rs/), activate the Python environment, and run:

```bash
python -m pip install ./decaycore-dsp
```

On Windows, Rust also needs the MSVC build tools offered by the `rustup-init.exe` installer. When the extension is unavailable, DecayCore logs a fallback warning and continues with Python DSP.

### 4. Start DecayCore

Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m decaycore
```

Linux and macOS:

```bash
PYTHONPATH=src python -m decaycore
```

## Output location

Filter ZIP files are saved by default under:

```text
Documents/DecayCore/filters/<version>/
```

If the directory is not writable, DecayCore chooses a writable application-data location and shows it on **START / Results**.

