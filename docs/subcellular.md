# Subcellular

[**PML Utilities**](pml_utilities.md) |
[**The Studio**](usage/gui_guide.md) |
[**Command Line**](usage/cli.md) |
[**Environments**](environments.md) |
[**Issues**](https://gitlab.com/losonczylab/pml_utilities/-/issues)

Dendrite and spine recordings from the Femtonics AOD microscope: register a scan of a
`.mesc` file with masknmf, and annotate the Z-stack it was recorded in.

```text
session.mesc    scans, their pictures and Z-stacks, one unit each
    |
    +-->  mbo session.mesc                 ->  The Studio; the MESc tab lists every unit
    |       Registration                   ->  ..._MUnit_29_zplane01.registration.hdf5
    |       Registered                     ->  viewer, traces, pipelines, Save As read it
    |       Annotate in 3D                 ->  the stack annotator on a Z-stack
    |
    +-->  mbo stack-annotate session.mesc  ->  ..._MUnit_37.rois.zarr, .trace.zarr
```

## Install

```bash
# pml_utilities; the stack annotator's extra, annotate, is part of [all]
uv pip install "pml_utilities[all] @ git+https://github.com/FlynnOConnell/pml_utilities.git"

# masknmf, which Registration runs
uv pip install "masknmf @ git+https://github.com/masknmf/masknmf-toolbox.git@f11d491ba8fe772c10b179b0ef760445ac3c504a"   # main is now fastophys
```

The environment and the other packages: [PML Utilities](pml_utilities.md).

## MESc files

```bash
mbo session.mesc         # the first AOD scan; the MESc tab lists every unit
mbo info session.mesc    # every unit: modality, role, shape, comment
```

| Modality | Recording | Shape (T, C, Z, Y, X) |
|----------|-----------|-----------------------|
| `chessboard`, `ribbon` | the patches the operator drew, each a small movie | one patch per Z: `(26667, 2, 1, 68, 200)` |
| `multicube` | small volumes, slice by slice | depth on Z: `(30, 1, 20, 56, 56)` |
| `linescan` | one row of samples per line per cycle | one line per Z |
| `timeseries` | the whole field; one frame is the picture a scan was drawn on | `(1, 2, 1, 512, 512)` |
| `zstack` | one frame per depth | `(1, 2, 55, 512, 512)` |

Click a row of the **MESc** tab to show that unit. The tab's header names the unit on
screen and holds its buttons: **Registration**, **Dashboard**,
**Annotate in 3D**. Every column and the reference image:
[The Studio](usage/gui_guide.md).

## Registration

**Registration** estimates the rigid shifts of the recording on screen with masknmf
and writes them to a file. The recording is then read through the shifts; no
movie is written.

<video controls loop muted playsinline preload="metadata" width="100%" poster="_static/subcellular/registration.png">
<source src="_static/subcellular/registration.mp4" type="video/mp4">
</video>

- **Registration**, in the MESc tab's header, opens the window set to the unit and
  channel on screen. **Register** in a row's **registered** cell opens it on that
  row's unit, and **File > Registration** on any recording.
- **Channel** is the channel the shifts are estimated on. They move every channel.
- **reference frames** is the number of frames averaged before a shift is estimated:
  20 ms of frames, one frame below 75 Hz. Raise it for a dim movie.
- **max shift (px)** bounds the search on each axis.
- **Run** writes one file per z-plane; on a scan of several patches a z-plane is a
  patch. Progress is in the Process Console and in the row's **registered** cell.
- **Registered** reads the recording through its files. A recording that has files
  opens registered; clear the box to read it as recorded.

![The Registration window after a run, Registered ticked](_images/subcellular/registration_panel.png)

```text
<ROI folder>/
  session_MSession_0_MUnit_29_zplane01.registration.hdf5    # shifts of plane 1
```

The ROI folder is beside the `.mesc`, or the folder set in the ROI tool's **on disk**
row. 26,667 frames of 68 x 200 px took 8 s on an RTX 5090 and 13 s on the CPU, and
left a 280 kB file.

| With **Registered** ticked | Reads |
|----------------------------|-------|
| viewer | every channel of a plane moved by that plane's shifts, as float32; a plane with no file as recorded |
| **Traces** panel (**Widgets > Manual ROI Labeling**) | ROI traces and a scan's patch rows from the registered frames; **MC** plots the files' shifts in px, RTMC's in µm when cleared |
| **Process** tab | a pipeline started from it |
| **File > Save As** | the registered frames, written as float32 |
| **Dashboard** | the registered frames, when opened from the MESc tab |

A trace taken before the box changed carries `registered` or `as recorded` after its
name until it is traced again. MaskNMF and Suite2p register the movie they are given,
so with **Registered** ticked they register it a second time.

```bash
mbo vnoiser session.mesc --unit MUnit_29 --registered
mbo dashboard session.mesc --unit MUnit_29 --registered
mbo convert IN OUT -e .zarr --registered
```

```python
import mbo_utilities as mbo

# read through the files in the ROI folder
arr = mbo.imread("session.mesc", unit="MUnit_29", registration=True)
frame = arr[12000, 0, 0]                    # (Y, X), float32
t, y = arr.motion_correction.traces["Y"]    # seconds, px; "X" too
```

`registration=True` raises `FileNotFoundError` for a recording with no file; a list of
files reads through those.

<img src="_images/subcellular/registration_check.png" class="wide" alt="Mean image as recorded and registered, the shifts in the file, and the second channel's shift before and after">

`MUnit_29` of `TZ_SCE023_02`, an iGluSnFR ribbon scan at 444 Hz with RTMC on. The
shifts were estimated on Green (B) and applied to Red, which took no part in the
estimate: the SD of Red's own y shift, as 100 ms means, fell from 0.66 to 0.19 px (C).

## Stack annotation

`mbo stack-annotate` opens a Z-stack as XY, XZ, YZ and 3D views with The Studio's ROI
tool: paint and label structures through the stack, trace its neurites, and see where
a scan recorded.

```bash
mbo stack-annotate session.mesc                    # opens the only Z-stack, or lists them
mbo stack-annotate session.mesc --unit MUnit_37
mbo stack-annotate session.mesc --unit MUnit_37 --scan MUnit_29    # with the scan's ROIs
mbo stack-annotate stack.zarr --voxel 2 0.5 0.5    # dz dy dx in µm, for a file with none
```

**Annotate in 3D**, in the MESc tab's header, opens the same window from The Studio.
With a Z-stack on screen it opens that stack. With a scan on screen it opens a Z-stack
of the file, asking which when there are several, with the scan's ROIs drawn on it.

<video controls loop muted playsinline preload="metadata" width="100%" poster="_static/subcellular/annotate_in_3d.png">
<source src="_static/subcellular/annotate_in_3d.mp4" type="video/mp4">
</video>

![The top of the annotator's panel: the brush, the 3D switches, Scan and Trace](_images/subcellular/annotator_panel.png)

### Views

| Action | Input |
|--------|-------|
| Move through the stack | z slider, or click in XZ or YZ |
| Move the crosshair | click in XY, or the y and x sliders; ctrl + click with the brush on |
| Show or hide the crosshair | `g` or **crosshair**: the lines where XZ and YZ cut XY, and the slice's line in XZ and YZ |
| Show or hide the 3D slices | **slices**: the XY, XZ and YZ planes through the crosshair, inside the 3D view |
| Show, hide or fade the stack in 3D | **stack in 3D** and **opacity** |
| Show or hide the labelled surfaces in 3D | **surfaces** |

### Scan ROIs

`--scan MUnit_29` draws the scan's lines or patches on the stack: on XY on their
slice, where XZ and YZ cut them, and in 3D, in MESc's colours. `--scan-file` names the
`.mesc` that holds the scan when it is not the stack's.

- The scan is matched to the stack through the picture it was drawn on. The last line
  under **Scan** gives the match and whether the recording confirms it:
  `1 ROI, match 0.71, confirmed`.
- **ROIs** shows or hides them.
- The arrows move the crosshair and the slice from one ROI to the next.

<video controls loop muted playsinline preload="metadata" width="100%" poster="_static/subcellular/scan_rois.png">
<source src="_static/subcellular/scan_rois.mp4" type="video/mp4">
</video>

### ROIs and labels

| Action | Input |
|--------|-------|
| Draw a polygon | `a`, click points, click the first to close, `r` adds it |
| Paint | `b` or **Brush**, drag on XY: the stroke joins the selected ROI on this plane or starts a new one |
| Paint in depth | brush on, drag on XZ or YZ: every plane the stroke crosses gets it, in the selected ROI's class. A closed loop is filled |
| Erase | brush on, shift + drag |
| Label | add a label under LABELS; `1` to `9` or its button labels the selection |
| Group ROIs | ctrl + click toggles an ROI in the group, shift + click adds one |
| Merge | pick ROIs, **Merge**: the ones that share a plane become one ROI |
| Fill between planes | ctrl + click two ROIs on different planes, **Fill between planes** |
| Delete | pick ROIs, **Delete** |
| Undo | ctrl + z: one history for ROIs and trace |
| Show, hide or fade a class in 3D | its row under LABELS: checkbox and opacity slider |

The ROIs of one label are one surface in 3D.

<video controls loop muted playsinline preload="metadata" width="100%" poster="_static/subcellular/brush_label.png">
<source src="_static/subcellular/brush_label.mp4" type="video/mp4">
</video>

### Trace

- **Trace channel N** traces the channel on screen, in 11 s for a stack of 55 slices
  of 512 x 512 px: paths (cyan) that meet at junctions, and dashed link proposals
  (orange) across gaps. XY shows the paths through the plane on screen, 3D shows all.
- **paths** and **links** show or hide them. Click one in XY or 3D to pick it; shift +
  click picks more.
- **Delete paths** removes the picked paths. **Accept links** turns each picked link
  into a path joining its two ends; **Reject links** drops them.
- A new trace replaces the old one; ctrl + z brings it back.

<video controls loop muted playsinline preload="metadata" width="100%" poster="_static/subcellular/trace.png">
<source src="_static/subcellular/trace.mp4" type="video/mp4">
</video>

### Files

```text
<ROI folder>/
  session_MSession_0_MUnit_37.rois.zarr     # the ROIs: Save under SELECTION, or autosave
  session_MSession_0_MUnit_37.trace.zarr    # the paths and links: Save trace
```

The rois zarr is the file The Studio's ROI tool reads and writes for the same unit, so
ROIs drawn in either window open in the other. Both write the whole file: edit a
stack's ROIs in one window at a time.
