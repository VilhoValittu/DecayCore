---
title: DecayCore Configuration and Data Paths
description: Locate DecayCore configuration, automatic-mode caches, measurement files, logs, and exports on each supported platform.
hide_page_heading: true
permalink: /manual/paths/
---

# DecayCore Configuration and Data Paths

## In brief

Use **About DecayCore → Maintenance** for normal cache or settings recovery. The paths below are for manual inspection, migration, and startup recovery when the application cannot open.

DecayCore keeps its settings and Automatic-mode caches in platform-specific user directories. Measurements, exported filters and logs go to `Documents/DecayCore`, where they are easier to find.

## Main configuration file

The main `config.json` contains UI preferences, DSP settings, and user-configurable parameters.

### Linux / Unix-like systems (XDG-compliant)
```
$XDG_CONFIG_HOME/DecayCore/config.json
```
- If `XDG_CONFIG_HOME` is not set, defaults to `~/.config/DecayCore/config.json`

**Example:** `/home/username/.config/DecayCore/config.json`

### macOS
```
~/Library/Application Support/DecayCore/config.json
```

**Example:** `/Users/username/Library/Application Support/DecayCore/config.json`

### Windows
```
%APPDATA%\DecayCore\config.json
```

**Example:** `C:\Users\username\AppData\Roaming\DecayCore\config.json`

## Data directory (caches, target presets, calibration files)

The data directory contains the Automatic-mode caches, your saved target presets (`target_presets/`) and microphone calibration files (`mic_calibration/`). Measurements and logs are saved here only when the Documents folder cannot be written. On Windows and macOS it is the same directory as the configuration directory.

### Linux / Unix-like systems (XDG-compliant)
```
$XDG_DATA_HOME/DecayCore/
```
- If `XDG_DATA_HOME` is not set, defaults to `~/.local/share/DecayCore/`

**Example:** `/home/username/.local/share/DecayCore/`

### macOS
```
~/Library/Application Support/DecayCore/
```

**Example:** `/Users/username/Library/Application Support/DecayCore/`

### Windows
```
%APPDATA%\DecayCore\
```

**Example:** `C:\Users\username\AppData\Roaming\DecayCore\`

## Automatic-mode caches

| File | Contents |
|---|---|
| `decaycore_auto_mode_cache_<compat>.json` | Results of completed automatic runs. `<compat>` is the compatibility version of the search, for example `am157`. |
| `auto_mode_filter_priors.json` | Filter priors saved from earlier winners. |

A run with the same measurements and settings as a completed one takes its result from the cache instead of searching again.

The search history itself stays in memory and is gone when the run ends. Files named `decaycore_optuna_...` are left over from older versions, which saved the history to disk. DecayCore no longer reads them, and you can delete them.

## Resetting caches and configuration (troubleshooting)

If DecayCore behaves strangely, for example automatic mode returns unexpected
results, reuses a stale result, or the app fails to start cleanly after
a settings change, start by deleting the automatic-mode disk caches and
`config.json`. DecayCore creates these files again when needed. Removing the
caches only forces a fresh search; removing `config.json` resets your settings to
defaults.

What to remove:

- **Auto-mode result cache:** `decaycore_auto_mode_cache_*.json`
- **Filter priors:** `auto_mode_filter_priors.json`
- **Main config:** `config.json`
- **Search history from older versions:** `decaycore*optuna*`

`config.json` is in the configuration directory and the others are in the data
directory. An old version may also have left a `~/.camillafir/` directory. Your target presets,
and the measurements and exported filters under `Documents/DecayCore/`, are not
affected.

### In-app reset

The quickest route is inside DecayCore itself: open **About DecayCore** in the
header and use the **Maintenance** section. The two actions are separate, so you
can clear the caches without losing your settings:

| Action | Removes | Keeps |
|---|---|---|
| Clear automatic-mode caches | Auto-mode result cache, filter priors, search history left by older versions | `config.json`, target presets |
| Reset settings to defaults | `config.json` (page reloads with factory defaults) | automatic-mode caches, target presets |

Both ask for confirmation and list what will be removed. Neither is available
while a filter generation is running. The in-app reset covers the current data
directory only. The helper scripts below also remove a leftover `~/.camillafir/`
directory.

### Helper scripts

The repository ships ready-made cleanup scripts under
[`config_delete/`](https://github.com/VilhoValittu/DecayCore/tree/main/config_delete)
that locate and remove these files for you. Run the one for your OS:

| OS      | Script                                |
|---------|---------------------------------------|
| Windows | `delete_decaycore_data_windows.bat`   |
| macOS   | `delete_decaycore_data_macos.sh`      |
| Linux   | `delete_decaycore_data_linux.sh`      |

Each script lists the files it will delete and asks for confirmation first. The
shell scripts also accept `--dry-run` to preview without deleting, and
`-y`/`--yes` to skip the prompt.

## Data from older versions

Caches written by older versions are not migrated; they are rebuilt on demand.
Settings that cannot be read fall back to defaults. The old `~/.camillafir/` directory is no longer
read; delete it manually, or with the helper scripts, once you no longer need it.

## Summary table

| Component | Linux | macOS | Windows |
|-----------|-------|-------|---------|
| **Config** | `~/.config/DecayCore/config.json` | `~/Library/Application Support/DecayCore/config.json` | `%APPDATA%\DecayCore\config.json` |
| **Caches, target presets** | `~/.local/share/DecayCore/` | `~/Library/Application Support/DecayCore/` | `%APPDATA%\DecayCore\` |
| **Old, unused** | `~/.camillafir/` | `~/.camillafir/` | `~/.camillafir/` |
| **Measurements** | `~/Documents/DecayCore/measurement/` | `~/Documents/DecayCore/measurement/` | `%USERPROFILE%\Documents\DecayCore\measurement\` |
| **Filters** | `~/Documents/DecayCore/filters/` | `~/Documents/DecayCore/filters/` | `%USERPROFILE%\Documents\DecayCore\filters\` |
| **Log files** | `~/Documents/DecayCore/logs/` | `~/Documents/DecayCore/logs/` | `%USERPROFILE%\Documents\DecayCore\logs\` |

Log files exist only after you tick **Save a log file** in **About DecayCore**. If the Documents folder cannot be written, DecayCore saves them in a `logs` folder inside the data directory instead.

## Opening paths from DecayCore

To locate these directories on your system:

### Linux
```bash
# Config
cat ~/.config/DecayCore/config.json

# Automatic-mode caches
ls ~/.local/share/DecayCore/

# Measurements
ls ~/Documents/DecayCore/measurement/
```

### macOS
```bash
# Config
cat ~/Library/Application\ Support/DecayCore/config.json

# Automatic-mode caches
ls ~/Library/Application\ Support/DecayCore/

# Measurements
ls ~/Documents/DecayCore/measurement/
```

### Windows (PowerShell)
```powershell
# Config
type "$env:APPDATA\DecayCore\config.json"

# Automatic-mode caches
dir "$env:APPDATA\DecayCore\"

# Measurements
dir "$env:USERPROFILE\Documents\DecayCore\measurement\"
```

Or open File Explorer and navigate to:
- **Config and caches:** `%APPDATA%\DecayCore\`
- **Measurements:** `%USERPROFILE%\Documents\DecayCore\measurement\`
