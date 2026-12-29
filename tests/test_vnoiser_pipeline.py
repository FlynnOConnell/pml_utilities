"""`mbo vnoiser` and the Run-tab widget: the spatial JEDI pipeline from a raw line-scan .mesc.

The parity tests need the archive experiment on X: (or the vnoiser data
folder) and skip without it; the end-to-end one is marked slow (about 15
minutes: eight wavelet transforms of a 120 s scan).
"""

import dataclasses
import json
import os
from logging.handlers import BufferingHandler
from pathlib import Path

import numpy as np
import pytest
from mbo_utilities import preferences

pytest.importorskip("vnoiser")

from mbo_utilities.vnoiser.params import VnoiserSettings  # noqa: E402
from mbo_utilities.vnoiser.pipeline import (  # noqa: E402
    DOMAINS_FILE,
    comment_groups,
    default_pf_dir,
    read_domains,
    run_vnoiser_pipeline,
    scan_traces_from_mesc,
    write_domains_template,
)

ARCHIVE = next(
    (
        Path(p)
        for p in (
            "X:/data/asako/stan112/stan112_expt12",
            "C:/Users/flynn/repos/vnoiser/data/stan112/stan112_expt12",
        )
        if Path(p, "PF", "denoised_trace_scans.pkl").exists()
    ),
    None,
)
archive = pytest.mark.skipif(ARCHIVE is None, reason="archive experiment not reachable")


def pkl_settings() -> VnoiserSettings:
    """The archive's PF folder of pickles; the default output is the results zarr."""
    settings = VnoiserSettings()
    settings.runtime.output_format = "pkl"
    return settings


MESC = ARCHIVE / "stan112_expt12" / "stan112_expt12.mesc" if ARCHIVE else None


class _Progress(list):
    """Records the runner's ``progress_callback(fraction, message)`` calls."""

    def __call__(self, fraction, message):
        self.append((float(fraction), str(message)))


def test_read_domains_json(tmp_path):
    path = tmp_path / DOMAINS_FILE
    path.write_text(
        json.dumps({"domains": {"soma1": [0, 1], "apical1": [2]}, "scans": [35, "38"]})
    )
    spec = read_domains(path)
    assert spec == {
        "domains": {"soma1": [0, 1], "apical1": [2]},
        "run": None,
        "scan_ids": ["35", "38"],
        "first_env": [],
        "labels": None,
        "scan_labels": {},
    }
    path.write_text(
        json.dumps(
            {
                "domains": {"soma1": [0]},
                "labels": ["Odor on"],
                "scan_labels": {35: ["Odor on"]},
            }
        )
    )
    spec = read_domains(path)
    assert spec["labels"] == ["Odor on"] and spec["scan_labels"] == {"35": ["Odor on"]}
    path.write_text(json.dumps({"domains": {}}))
    with pytest.raises(ValueError):
        read_domains(path)


def test_default_pf_dir_follows_the_archive_layout(tmp_path):
    nested = tmp_path / "stan1" / "stan1_expt1" / "stan1_expt1" / "stan1_expt1.mesc"
    assert default_pf_dir(nested) == tmp_path / "stan1" / "stan1_expt1" / "PF"
    flat = tmp_path / "scans" / "todd.mesc"
    assert default_pf_dir(flat) == tmp_path / "scans" / "PF"


def test_settings_roundtrip_and_defaults_are_the_archives():
    settings = VnoiserSettings()
    settings.denoiser.soft_levels = (0.7, 0.5, 0.2, 0.05)
    settings.events.detect = False
    back = VnoiserSettings.from_dict(json.loads(json.dumps(settings.to_dict())))
    assert back == settings
    assert isinstance(back.denoiser.soft_levels, tuple)
    assert (
        VnoiserSettings.from_dict(
            {"dfof": {"sigma_dfof": 10, "bogus": 1}}
        ).dfof.sigma_dfof
        == 10
    )
    fs = VnoiserSettings().runtime.reference_fs
    model = VnoiserSettings().denoiser.factory(fs)
    upstream = model.upstream(fs)
    assert model.describe() == upstream.describe()
    assert VnoiserSettings().events.config().distance_samples == 3


def test_settings_from_provenance_of_a_written_folder(tmp_path):
    from vnoiser import ScanTraces, read_pf, run_pipeline

    rng = np.random.default_rng(0)
    n = 4000
    traces = {0: 1700 + rng.normal(0, 20, n), 1: 1700 + rng.normal(0, 20, n)}
    scan = ScanTraces("7", 1000.0, traces, {0: 10.0, 1: 10.0})
    settings = VnoiserSettings()
    settings.denoiser.n_scales = 32
    settings.events.thres_bp_sd = 3.0
    run_pipeline(
        [scan],
        tmp_path / "PF",
        domains={"soma1": [0, 1]},
        dfof_cfg=settings.dfof.config(),
        denoiser_factory=settings.denoiser.factory,
        spike_cfg=settings.events.config(),
        provenance={"settings": settings.to_dict()},
    )
    files = read_pf(tmp_path / "PF")
    assert VnoiserSettings.from_provenance(files.provenance) == settings
    # a folder made without the settings block still maps back from the denoiser description
    prov = dict(files.provenance)
    del prov["settings"]
    again = VnoiserSettings.from_provenance(prov)
    assert again.denoiser.n_scales == 32 and again.events.thres_bp_sd == 3.0
    assert again.denoiser.thres_type == "soft" and again.denoiser.complex_bands is True


def test_settings_scale_to_the_frame_rate():
    """The sample-count parameters keep the archive's durations at another frame rate."""
    settings = VnoiserSettings()
    assert settings.at_fs(1000 / 4.8).dfof.sigma_baseline == settings.dfof.sigma_baseline
    settings.runtime.scale_to_fs = True
    assert settings.at_fs(1075.2688) == settings
    fast = settings.at_fs(1000 / 4.8)
    k = (1000 / 4.8) / 1075.2688
    assert fast.dfof.sigma_dfof == pytest.approx(1500 * k)
    assert fast.dfof.sigma_baseline == pytest.approx(5000 * k)
    assert fast.dfof.n_startup == round(1000 * k)
    assert fast.denoiser.scale_min == 1.0 and fast.denoiser.scale_max == pytest.approx(
        1000 * k
    )
    assert fast.events.distance_samples == 1
    assert fast.events.bp_high == pytest.approx(0.95 * (1000 / 4.8) / 2)
    assert fast.events.bp_low == 2.0
    assert fast.runtime.reference_fs == pytest.approx(1000 / 4.8)
    assert fast.at_fs(1000 / 4.8) == fast
    # what is not counted in samples stays: the wavelet count, the FIR window in ms, the thresholds
    assert fast.denoiser.n_scales == 100 and fast.denoiser.fir_window_ms == 2000.0
    assert (
        fast.events.thres_bp_sd == 3.5
        and fast.denoiser.soft_levels == settings.denoiser.soft_levels
    )
    # the band-pass is capped at any rate, even the reference one
    settings.events.bp_high = 600.0
    assert settings.at_fs(1075.2688).events.bp_high == pytest.approx(
        0.95 * 1075.2688 / 2
    )


def run_folder(tmp_path):
    """The vnoiser folder of the one recording under ``tmp_path`` that has an output folder."""
    return next(tmp_path.glob("*_processed")) / "vnoiser"


def _chessboard_mesc(path, *, n_frames=1200, step_ms=5.0, extra_unit=False):
    """A .mesc with one MethodType 8 unit: three 20 x 20 patches tiled along X, JEDI-like
    dips in patch 0 at frames 300 and 700; optionally a second unit at half the rate.
    """
    import h5py

    rng = np.random.default_rng(0)
    page = rng.normal(1200, 15, (n_frames, 20, 60))
    # two 30 ms-wide dips in patch 0, the shape a 200 Hz scan resolves (a 1 ms spike is sub-sample)
    t = np.arange(n_frames)[:, None, None]
    for centre in (300, 700):
        page[:, :, 0:20] -= 80 * np.exp(-0.5 * ((t - centre) / 2.5) ** 2)
    pattern = {
        "centerPoints": [[10.0, 40.0, 70.0], [5.0, 5.0, 5.0], [-100.0, -100.0, -100.0]],
        "pixelSizeX": 1.0,
        "pixelSizeY": 1.0,
        "edgeSize": 20,
        "rotation": {"e": [0.0, 0.0, 0.0]},
    }
    protocol = json.dumps(
        {
            "protocol": {"scanners": {"mainPatternIndex": 1}},
            "scanPatterns": {"patterns": [pattern]},
        }
    )
    with h5py.File(path, "w") as f:
        s = f.create_group("MSession_0")
        for munit, ms in (("MUnit_1", step_ms), ("MUnit_2", step_ms * 2)):
            if munit == "MUnit_2" and not extra_unit:
                continue
            u = s.create_group(munit)
            u.attrs.update(
                {
                    "MethodType": 8,
                    "VecChannelsSize": 2,
                    "TStepInMs": ms,
                    "MeasurementDatePosix": 1_700_000_000,
                    "Comment": "",
                    "ImageRoleDebugString": "measurement",
                }
            )
            u.attrs["MultiROIProtocolJSON"] = protocol
            for c in range(2):
                u.create_dataset(
                    f"Channel_{c}",
                    data=np.clip(page + 50 * c, 0, 65535).astype(np.uint16),
                )
    return page


@pytest.mark.slow
def test_chessboard_patches_run_as_scans(tmp_path):
    """A chessboard unit's patches are ROIs like a line scan's lines: read, grouped one per domain,
    denoised with the settings scaled to its frame rate, written as a PF folder.
    """
    from vnoiser import read_pf

    mesc = tmp_path / "chess.mesc"
    page = _chessboard_mesc(mesc, extra_unit=True)
    scan = scan_traces_from_mesc(mesc, "MUnit_1")
    assert scan.scan_id == "1" and scan.fs_hz == pytest.approx(200.0)
    assert sorted(scan.traces) == [0, 1, 2] and scan.weights == {
        0: 400.0,
        1: 400.0,
        2: 400.0,
    }
    raw = np.clip(page, 0, 65535).astype(np.uint16).astype(np.float64)
    assert np.allclose(scan.traces[1], raw[:, :, 20:40].mean(axis=(1, 2)))
    template = write_domains_template(mesc, tmp_path / DOMAINS_FILE)
    doc = json.loads(template.read_text())
    assert doc["scans"] == ["1", "2"] and doc["domains"] == {
        "roi0": [0],
        "roi1": [1],
        "roi2": [2],
    }
    with pytest.raises(ValueError, match="frame rate"):
        run_vnoiser_pipeline(
            mesc,
            domains=doc["domains"],
            units=["MUnit_1", "MUnit_2"],
            out=tmp_path / "PF_mixed",
            settings=pkl_settings(),
        )
    # the archive's sample counts are for 757 to 2777 Hz; at 200 Hz they keep their durations
    scaled = pkl_settings()
    scaled.runtime.scale_to_fs = True
    paths = run_vnoiser_pipeline(
        mesc,
        domains=doc["domains"],
        units=["MUnit_1"],
        out=tmp_path / "PF",
        settings=scaled,
    )
    assert "denoised_trace_scans.pkl" in paths and "detected_events_peaks.pkl" in paths
    files = read_pf(tmp_path / "PF")
    assert files.scan_ids == ["1"] and set(files.domains) >= {"roi0", "roi1", "roi2"}
    # no block ticks given: the first scan still starts a block
    assert files.rois["scanID_1st_env"] == ["1"]
    prov = files.provenance
    assert prov["source"]["units"] == {"1": "MSession_0/MUnit_1"}
    assert prov["fs_hz"]["1"] == pytest.approx(200.0)
    k = 200.0 / 1075.2688
    assert prov["dfof"]["sigma_dfof"] == pytest.approx(1500 * k)
    assert prov["events"]["bp"][1] == pytest.approx(95.0)
    assert prov["events"]["distance_samples"] == 1
    traces = tmp_path / "PF" / "traces"
    assert paths["traces/scan1_denoised.npy"] == traces / "scan1_denoised.npy"
    assert np.load(traces / "scan1_rois.npy").shape == (3, 1200)
    for name in ("dfof", "zscore", "denoised"):
        assert np.load(traces / f"scan1_{name}.npy").shape == (3, 1200)
    assert np.allclose(
        np.load(traces / "scan1_denoised.npy")[0], files.traces["1"]["roi0"], atol=1e-3
    )
    assert (traces / "domains.csv").read_text().splitlines() == [
        "row,domain,rois",
        "0,roi0,0",
        "1,roi1,1",
        "2,roi2,2",
    ]
    assert (
        (traces / "scans.csv")
        .read_text()
        .splitlines()[1]
        .startswith("1,MSession_0/MUnit_1,200.0")
    )
    assert (traces / "scan1_peaks.csv").read_text().splitlines()[
        0
    ] == "domain,frame,time_s"
    peaks = files.peaks["1"]["roi0"]
    # the two injected dips (sign-flipped to peaks) are found; the quiet patches stay near-empty
    assert any(abs(int(p) - 300) <= 3 for p in peaks) and any(
        abs(int(p) - 700) <= 3 for p in peaks
    )
    assert len(files.peaks["1"]["roi1"]) <= 5


@pytest.mark.slow
def test_the_viewer_opens_a_mesc_on_a_scan_its_pf_folder_holds(tmp_path):
    """`mbo scan.mesc` lands on the first unit the pipeline processed, not the file's first ROI unit."""
    from mbo_utilities.gui.run_gui import _first_linescan_unit

    mesc = tmp_path / "chess.mesc"
    _chessboard_mesc(mesc, extra_unit=True)
    assert _first_linescan_unit(mesc) == "MSession_0/MUnit_1"
    doc = json.loads(write_domains_template(mesc, tmp_path / DOMAINS_FILE).read_text())
    run_vnoiser_pipeline(
        mesc,
        domains=doc["domains"],
        units=["MUnit_2"],
        out=tmp_path / "PF",
        settings=pkl_settings(),
    )
    assert _first_linescan_unit(mesc) == "MSession_0/MUnit_2"


@pytest.mark.slow
def test_planes_pick_the_rois_and_cut_the_domains(tmp_path):
    """The input contract's 1-based ``planes`` are ROIs on an AOD unit (its Z axis): only they are
    read, every domain is cut down to them, an emptied domain is dropped.
    """
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.analysis.linescan import linescan_roi_read

    from vnoiser import read_pf

    mesc = tmp_path / "chess.mesc"
    _chessboard_mesc(mesc)
    arr = MescArray(mesc, unit="MUnit_1")
    assert arr.metadata["mesc_z_axis_meaning"] == "roi_index"
    full, _ = linescan_roi_read(arr, convert=False, dtype=np.float64)
    part, _ = linescan_roi_read(arr, convert=False, dtype=np.float64, rois=[2, 0])
    assert part.shape == (2, 1200) and np.array_equal(part, full[[2, 0]])
    with pytest.raises(ValueError, match="outside"):
        linescan_roi_read(arr, rois=[3])
    scan = scan_traces_from_mesc(mesc, "MUnit_1", rois=[0, 2])
    assert sorted(scan.traces) == [0, 2] and sorted(scan.weights) == [0, 2]
    assert np.array_equal(scan.traces[2], full[2])
    domains = {"roi0": [0], "roi1": [1], "roi2": [2], "pair": [1, 2]}
    with pytest.raises(ValueError, match="outside 1..3"):
        run_vnoiser_pipeline(
            mesc,
            domains=domains,
            units=["MUnit_1"],
            planes=[4],
            out=tmp_path / "PF_bad",
            settings=pkl_settings(),
        )
    with pytest.raises(ValueError, match="no domain"):
        run_vnoiser_pipeline(
            mesc,
            domains={"roi1": [1]},
            units=["MUnit_1"],
            planes=[1],
            out=tmp_path / "PF_none",
            settings=pkl_settings(),
        )
    paths = run_vnoiser_pipeline(
        mesc,
        domains=domains,
        units=["MUnit_1"],
        planes=[3, 1],
        out=tmp_path / "PF",
        settings=pkl_settings(),
    )
    files = read_pf(tmp_path / "PF")
    kept = {k: v for k, v in files.domains.items() if k != "All_domains"}
    assert kept == {"roi0": [0], "roi2": [2], "pair": [2]}
    assert files.rois["roi_list"] == {"1": [0, 2]}
    assert files.provenance["source"]["planes"] == [3, 1]
    assert set(files.traces["1"]) == {"roi0", "roi2", "pair"}
    assert np.load(tmp_path / "PF" / "traces" / "scan1_rois.npy").shape == (2, 1200)
    assert (tmp_path / "PF" / "traces" / "domains.csv").read_text().splitlines() == [
        "row,domain,rois",
        "0,roi0,0",
        "1,roi2,2",
        "2,pair,2",
    ]
    assert "traces/scan1_denoised.npy" in paths


@pytest.mark.slow
def test_one_roi_of_one_channel_runs_and_belongs_to_its_file(tmp_path):
    """What the MESc tab's button submits: one scan, one ROI (``planes``), one channel. The run reads
    that channel, records the domain table it was given, and belongs to its own file: another
    .mesc in the folder has no run, and the widget reopened on the file gets the whole table back.
    """
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace

    from mbo_utilities.gui.widgets.pipelines.vnoiser import VnoiserPipelineWidget
    from mbo_utilities.results import Results, newest_results
    from mbo_utilities.vnoiser import vnoiser_run_for_mesc, vnoiser_unit_for_mesc

    mesc, other = tmp_path / "a.mesc", tmp_path / "b.mesc"
    page = _chessboard_mesc(mesc)
    _chessboard_mesc(other)
    domains = {"roi0": [0], "roi1": [1], "roi2": [2]}
    paths = run_vnoiser_pipeline(
        mesc, domains=domains, units=["MSession_0/MUnit_1"], planes=[2], channel=1
    )
    run = next(p for name, p in paths.items() if name.endswith(".zarr"))
    results = Results.read(run)
    scan = results["scan1"]
    assert scan.roi_names == ["roi1"] and [m.tolist() for m in scan.members] == [[1]]
    # channel 1 is the page plus 50 counts
    raw = np.clip(page + 50, 0, 65535).astype(np.uint16)[:, :, 20:40]
    np.testing.assert_allclose(
        scan.member_traces["raw"][0], raw.mean(axis=(1, 2)), rtol=1e-6
    )
    assert results.source["channel"] == 1 and results.source["planes"] == [2]
    assert results.source["domains"] == domains
    assert vnoiser_run_for_mesc(mesc) == run
    assert vnoiser_unit_for_mesc(mesc, "MUnit_1").unit == "scan1"
    assert vnoiser_run_for_mesc(other) is None
    assert vnoiser_unit_for_mesc(other, "MUnit_1") is None
    assert newest_results(run_folder(tmp_path), "vnoiser") == run
    assert newest_results(run_folder(tmp_path), "vnoiser", source=other) is None

    widget = VnoiserPipelineWidget(
        SimpleNamespace(fpath=mesc, image_widget=None, invert_deflection=False)
    )
    widget._ensure_state()
    assert widget._last_status.startswith("Loaded the previous run")
    assert [(r.name, r.rois) for r in widget._domains] == [
        ("roi0", [0]),
        ("roi1", [1]),
        ("roi2", [2]),
    ]
    widget = VnoiserPipelineWidget(
        SimpleNamespace(fpath=other, image_widget=None, invert_deflection=False)
    )
    widget._ensure_state()
    assert widget._last_status == ""
    assert [(r.name, r.rois) for r in widget._domains] == [
        ("roi0", [0]),
        ("roi1", [1]),
        ("roi2", [2]),
    ]


@pytest.mark.slow
def test_zarr_is_the_default_output_and_holds_the_whole_run(tmp_path):
    """The default ``output_format="zarr"`` writes one
    ``<input>.<stamp>.vnoiser.zarr`` beside the input, no pickles and no PF
    folder, with everything else the run made in a ``vnoiser/`` folder inside
    it; ResultsArray, imread and the mesc lookups open it the same way.
    """
    from mbo_utilities import imread
    from mbo_utilities.results import (
        Results,
        ResultsArray,
        newest_results,
        pipeline_files,
        results_stamp,
    )
    from mbo_utilities.vnoiser import vnoiser_run_for_mesc, vnoiser_unit_for_mesc

    mesc = tmp_path / "chess_session1.mesc"
    _chessboard_mesc(mesc)
    doc = json.loads(write_domains_template(mesc, tmp_path / DOMAINS_FILE).read_text())
    settings = VnoiserSettings()
    assert settings.runtime.output_format == "zarr"
    # the archive's sample counts are for 757 to 2777 Hz; at 200 Hz they keep their durations
    settings.runtime.scale_to_fs = True
    paths = run_vnoiser_pipeline(
        mesc,
        domains=doc["domains"],
        units=["MUnit_1"],
        first_env=["1"],
        settings=settings,
        provenance={
            "settings": settings.to_dict(),
            "labels": ["New env"],
            "scan_labels": {"1": ["New env"]},
        },
    )
    zarr_path = newest_results(run_folder(tmp_path), "vnoiser")
    zarr_name = zarr_path.name
    # named after its input, stamped to the second, in the file's output folder and nowhere else
    assert zarr_name.startswith("chess_session1.") and zarr_name.endswith(
        ".vnoiser.zarr"
    )
    assert results_stamp(zarr_path) is not None and paths[zarr_name] == zarr_path
    assert not (tmp_path / "PF").exists() and not any(
        p.suffix == ".work" for p in tmp_path.iterdir()
    )
    assert not any(k.endswith(".pkl") for k in paths)
    own, traces = pipeline_files(zarr_path), zarr_path / "vnoiser" / "traces"
    assert own == zarr_path / "vnoiser"
    assert (own / "test.h5").is_file() and (own / "pipeline.json").is_file()
    assert (traces / "scan1_denoised.npy").is_file() and "vnoiser/test.h5" in paths
    results = Results.read(paths[zarr_name])
    assert (
        results.pipeline == "vnoiser"
        and list(results.units) == ["scan1"]
        and results.tags == ["session01"]
    )
    assert results.settings["runtime"]["output_format"] == "zarr"
    assert results.source["units"] == {
        "1": "MSession_0/MUnit_1"
    } and results.provenance["fs_hz"] == {"1": 200.0}
    scan = results["scan1"]
    assert scan.kind == "scan" and scan.index == 1 and scan.fs == pytest.approx(200.0)
    assert scan.roi_names == ["roi0", "roi1", "roi2"] and scan.member_kind == "line"
    assert [m.tolist() for m in scan.members] == [[0], [1], [2]] and scan.attrs[
        "member_ids"
    ] == [0, 1, 2]
    assert (
        scan.attrs["source_unit"] == "MSession_0/MUnit_1"
        and scan.attrs["first_env"] is True
        and scan.attrs["block"] == 0
        and scan.attrs["labels"] == ["New env"]
    )
    np.testing.assert_allclose(
        scan.traces["denoised"], np.load(traces / "scan1_denoised.npy"), rtol=1e-6
    )
    np.testing.assert_allclose(
        scan.traces["dff"], np.load(traces / "scan1_dfof.npy"), rtol=1e-6
    )
    np.testing.assert_allclose(
        scan.traces["zscore"], np.load(traces / "scan1_zscore.npy"), rtol=1e-6
    )
    np.testing.assert_allclose(
        scan.member_traces["raw"], np.load(traces / "scan1_rois.npy"), rtol=1e-6
    )
    assert any(abs(int(p) - 300) <= 3 for p in scan.events["roi0"])
    # the results file itself is what opens as a ResultsArray
    run = ResultsArray(zarr_path, source=False)
    assert (
        run.path == paths[zarr_name]
        and run.pipeline == "vnoiser"
        and run.unit == "scan1"
    )
    assert list(run.results.units) == ["scan1"] and run.results.units[
        "scan1"
    ].fs == pytest.approx(200.0)
    np.testing.assert_allclose(run.trace("roi0"), scan.traces["denoised"][0])
    assert (
        run.events("roi0").tolist() == scan.events["roi0"].tolist()
        and run.events("roi1").size <= 5
    )
    assert run.results.settings == results.settings
    assert isinstance(imread(zarr_path), ResultsArray) and isinstance(
        imread(run_folder(tmp_path)), ResultsArray
    )
    assert vnoiser_run_for_mesc(mesc) == zarr_path
    assert vnoiser_unit_for_mesc(mesc, "MSession_0/MUnit_1").unit == "scan1"
    assert vnoiser_unit_for_mesc(mesc, "MUnit_2") is None
    # a rerun writes its own file; the stamp orders them and the newest wins
    again = run_vnoiser_pipeline(
        mesc,
        domains=doc["domains"],
        units=["MUnit_1"],
        settings=settings,
        overwrite=True,
    )
    second = next(p for k, p in again.items() if k.endswith(".zarr"))
    assert results_stamp(second) >= results_stamp(zarr_path)
    assert newest_results(run_folder(tmp_path), "vnoiser") == second and list(
        Results.read(second).units
    ) == ["scan1"]


@pytest.mark.slow
def test_every_step_is_timed_and_logged(tmp_path):
    """Each ROI read, each scan's dF/F, each domain's denoising and each write is logged with its
    time and memory; the same record lands in pipeline.json (``timing``, ``processing_history``),
    in timings.json, in the results zarr's provenance and in ResultsArray.metadata; the progress
    callback runs from the first ROI to 1.0 in order.
    """
    from mbo_utilities import log
    from mbo_utilities.results import Results
    from mbo_utilities.vnoiser.pipeline import TIMINGS_FILE

    mesc = tmp_path / "chess_session2.mesc"
    _chessboard_mesc(mesc)
    doc = json.loads(write_domains_template(mesc, tmp_path / DOMAINS_FILE).read_text())
    settings = VnoiserSettings()
    settings.runtime.output_format = "zarr"
    logger = log.get("tests.vnoiser")
    records = BufferingHandler(10_000)
    logger.addHandler(records)
    progress = _Progress()
    try:
        paths = run_vnoiser_pipeline(
            mesc,
            domains=doc["domains"],
            units=["MUnit_1"],
            settings=settings,
            progress_callback=progress,
            logger=logger,
        )
    finally:
        logger.removeHandler(records)
    from mbo_utilities.results import ResultsArray, newest_results, pipeline_files

    zarr_path = newest_results(run_folder(tmp_path), "vnoiser")
    own = pipeline_files(zarr_path)
    messages = [r.getMessage() for r in records.buffer]
    assert any(
        m.startswith("vnoiser: 1 scan(s) x 3 domain(s)") and "cpus" in m
        for m in messages
    )
    assert any(m.startswith("scan 1: read ROI 3/3") for m in messages)
    assert any(
        m.startswith("scan 1: read 3 ROIs x 1200 frames in ")
        and "(cpu " in m
        and " GB" in m
        for m in messages
    )
    assert any(
        m.startswith("scan 1: dF/F and z-score of roi2 (3/3) in ") for m in messages
    )
    assert any(m == "scan 1: denoising roi1 (2/3)" for m in messages)
    assert any(
        m.startswith("scan 1: denoised roi0 (1/3), ")
        and " events [cwt " in m
        and ", peaks " in m
        for m in messages
    )
    assert any(m.startswith("wrote traces/ for 1 scan(s) in ") for m in messages)
    assert any(
        m.startswith("vnoiser done in ")
        and "peak process memory" in m
        and "timings.json" in m
        for m in messages
    )

    prov = json.loads((own / "pipeline.json").read_text())
    timing, history = prov["timing"], prov["processing_history"]
    assert list(timing["totals"]) == [
        "read",
        "dfof",
        "denoise",
        "write_pf",
        "traces",
        "figures",
        "results",
    ]
    assert all(seconds > 0 for seconds in timing["totals"].values())
    assert timing["wall_seconds"] >= sum(timing["totals"].values()) - 0.01
    assert (
        timing["cpu_seconds"] > 0
        and timing["peak_rss_gb"] > 0
        and timing["cpu_count"] == os.cpu_count()
    )
    assert timing["started"] <= timing["finished"]
    scan = timing["scans"]["1"]
    assert (
        scan["read"] > 0
        and scan["dfof"] > 0
        and list(scan["domains"]) == ["roi0", "roi1", "roi2"]
    )
    assert scan["denoise"] == pytest.approx(
        sum(d["denoise"] for d in scan["domains"].values()), abs=1e-2
    )
    assert scan["dfof"] == pytest.approx(
        sum(d["dfof"] for d in scan["domains"].values()), abs=1e-2
    )
    stages = ["cwt", "cluster", "reduce", "mask", "baseline", "baseline_100hz", "peaks"]
    assert (
        list(timing["denoise_stages"]) == stages and timing["denoise_stages"]["cwt"] > 0
    )
    assert timing["denoise_stages"]["cwt"] <= timing["totals"]["denoise"]
    assert [h["step"] for h in history[:2]] == [
        "vnoiser_read",
        "vnoiser_dfof",
    ] and history[-1]["step"] == "vnoiser_results"
    denoise = [h for h in history if h["step"] == "vnoiser_denoise"]
    assert [h["domain"] for h in denoise] == ["roi0", "roi1", "roi2"] and all(
        h["scan"] == "1" for h in denoise
    )
    assert all(
        {
            "timestamp",
            "duration_seconds",
            "cpu_seconds",
            "rss_gb",
            "peak_rss_gb",
            "n_events",
        }
        <= set(h)
        for h in denoise
    )
    assert all({f"{s}_s" for s in stages} <= set(h) for h in denoise)
    assert (
        history[0]["unit"] == "MSession_0/MUnit_1"
        and history[0]["n_rois"] == 3
        and history[0]["n_frames"] == 1200
    )

    assert paths[f"vnoiser/{TIMINGS_FILE}"] == own / TIMINGS_FILE
    timings = json.loads((own / TIMINGS_FILE).read_text())
    assert (
        timings["totals"] == timing["totals"]
        and timings["wall_seconds"] == timing["wall_seconds"]
    )
    assert [s["step"] for s in timings["steps"]] == [
        h["step"].removeprefix("vnoiser_") for h in history
    ]
    assert sum(
        s["seconds"] for s in timings["steps"] if s["step"] == "denoise"
    ) == pytest.approx(timing["totals"]["denoise"], abs=1e-2)

    results = Results.read(zarr_path)
    assert (
        results.provenance["timing"] == timing
        and results.provenance["processing_history"] == history
    )
    md = ResultsArray(zarr_path, source=False).metadata
    assert md["timing"] == timing and md["processing_history"] == history

    fractions = [f for f, _ in progress]
    assert (
        fractions == sorted(fractions) and 0 < fractions[0] < 1 and fractions[-1] == 1.0
    )
    assert progress[0][1] == "scan 1: read ROI 1/3"
    assert [m for _, m in progress if m.startswith("scan 1: dF/F")] == [
        f"scan 1: dF/F of roi{i} ({i + 1}/3)" for i in range(3)
    ]
    assert [m for _, m in progress if m.startswith("scan 1: denoising")] == [
        f"scan 1: denoising roi{i} ({i + 1}/3)" for i in range(3)
    ]
    assert any(m == "writing the results zarr" for _, m in progress)


def test_task_and_widget_are_registered():
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace

    from mbo_utilities.gui.tasks import TASKS
    from mbo_utilities.gui.widgets.pipelines.vnoiser import (
        VnoiserPipelineWidget,
        parse_roi_text,
    )

    assert "vnoiser" in TASKS
    import mbo_utilities.results  # noqa: F401  registers the vnoiser pipeline and its output
    from mbo_utilities.pipeline_registry import get_pipeline_info

    assert get_pipeline_info("vnoiser").marker_files == ["denoised_trace_scans.pkl"]
    # the domains say which ROIs (the unit's Z) are read, the Trace block which channel
    assert VnoiserPipelineWidget.axis_mode("Z") == "none"
    assert VnoiserPipelineWidget.axis_mode("C") == "none"
    assert VnoiserPipelineWidget.applies_to(
        SimpleNamespace(metadata={"mesc_layout": "packed"})
    )
    # chessboard patches and ribbon boxes are ROIs too
    assert VnoiserPipelineWidget.applies_to(
        SimpleNamespace(metadata={"mesc_layout": "tiled"})
    )
    assert VnoiserPipelineWidget.applies_to(
        SimpleNamespace(metadata={"mesc_layout": "boxes"}, filenames=["a.tif"])
    )
    assert not VnoiserPipelineWidget.applies_to(
        SimpleNamespace(metadata={"mesc_layout": "frames"}, filenames=["a.tif"])
    )
    assert not VnoiserPipelineWidget.applies_to(None)
    if ARCHIVE is not None:
        zstack = SimpleNamespace(
            metadata={"mesc_layout": "multicube"},
            filenames=[str(ARCHIVE / "stan112_expt12_zstack.mesc")],
        )
        assert not VnoiserPipelineWidget.applies_to(zstack)
        other_unit = SimpleNamespace(
            metadata={"mesc_layout": "multicube"}, filenames=[str(MESC)]
        )
        assert VnoiserPipelineWidget.applies_to(other_unit)
    assert parse_roi_text("0, 2:4, 1", 8) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        parse_roi_text("0, 9", 8)
    with pytest.raises(ValueError):
        parse_roi_text("", 8)


@archive
def test_domains_template_lists_the_scans_and_groups_lines(tmp_path):
    path = write_domains_template(MESC, tmp_path / DOMAINS_FILE)
    doc = json.loads(path.read_text())
    assert doc["scans"] == ["35", "38"]
    assert doc["first_env"] == ["35"]
    assert len(doc["domains"]) == 24 and doc["domains"]["roi0"] == [0]
    grouped = json.loads(
        write_domains_template(MESC, tmp_path / "threes.json", per_domain=3).read_text()
    )
    assert len(grouped["domains"]) == 8 and list(grouped["domains"].values())[0] == [
        0,
        1,
        2,
    ]
    spec = read_domains(path)
    assert spec["scan_ids"] == ["35", "38"]


@archive
def test_per_line_traces_match_the_archives_packaged_raw():
    from vnoiser import load_vi

    scan = scan_traces_from_mesc(MESC, "MUnit_35")
    assert scan.scan_id == "35"
    assert scan.fs_hz == pytest.approx(1075.2688, abs=1e-3)
    assert scan.weights[1] == 20.0 and scan.weights[0] == 10.0
    _animal, _experiment, theirs = load_vi(next(ARCHIVE.glob("VI_*.pkl")))
    for roi, trace in scan.traces.items():
        assert np.abs(trace - theirs["35"].traces[roi]).max() < 1e-9, roi
    assert scan.weights == theirs["35"].weights
    window = scan_traces_from_mesc(MESC, "MUnit_35", frames=(1000, 3000))
    assert window.n_frames == 2000
    assert np.array_equal(window.traces[0], scan.traces[0][1000:3000])
    with pytest.raises(ValueError):
        scan_traces_from_mesc(MESC, "MUnit_35", frames=(0, 10**9))


@archive
def test_archive_rois_pickle_reads_as_domains():
    spec = read_domains(ARCHIVE / "PF" / "scanIDs_ROIs.pkl")
    assert spec["scan_ids"] == ["35", "38"]
    assert spec["domains"]["soma1"] == [0, 1, 2]
    assert "All_domains" in spec["domains"]


@archive
@pytest.mark.slow
def test_scan_35_from_the_mesc_reproduces_the_archive_pf(tmp_path):
    """The acceptance test: the raw .mesc that made stan112_expt12's PF
    folder, through this pipeline, gives the same traces.
    """
    from vnoiser.dataset import _restricted_pickle_load

    from vnoiser import SpikeDetectConfig, read_pf

    spec = read_domains(ARCHIVE / "PF" / "scanIDs_ROIs.pkl")
    params = _restricted_pickle_load(ARCHIVE / "PF" / "param_spike_detect.pkl")
    out = tmp_path / "stan112" / "stan112_expt12" / "PF"
    paths = run_vnoiser_pipeline(
        MESC,
        domains=spec["domains"],
        units=["MUnit_35"],
        first_env=["35"],
        out=out,
        spike_cfg=SpikeDetectConfig.from_param_pickle(params),
        settings=pkl_settings(),
    )
    assert "denoised_trace_scans.pkl" in paths
    ours = read_pf(out)
    theirs = read_pf(ARCHIVE / "PF")
    assert ours.fs == {"35": theirs.fs["35"]}
    assert set(ours.traces["35"]) == set(theirs.traces["35"])
    for name, trace in ours.traces["35"].items():
        diff = np.abs(trace - theirs.traces["35"][name])
        assert np.median(diff) < 1e-6 and (diff < 1e-5).mean() > 0.999, name
    for name in ("basal1", "basal3", "apical1", "apical4", "soma"):
        assert np.array_equal(ours.peaks["35"][name], theirs.peaks["35"][name]), name
    assert ours.provenance["source"]["units"] == {"35": "MSession_0/MUnit_35"}
    assert ours.provenance["source"]["mesc"] == str(MESC)


@pytest.mark.parametrize("layout", ["beside", "pf", "legacy"])
def test_widget_seeds_from_a_previous_zarr_run(tmp_path, layout):
    """A run written as a results zarr seeds the scans, domains and settings
    whether it landed beside the file (the default) or inside a ``PF`` folder,
    with its own files in the results file's own folder or, as an older run
    left them, loose beside it; the output folder follows the format, so a zarr
    run never writes ``PF``.
    """
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace

    import h5py
    from mbo_utilities.gui.widgets.pipelines.settings import _MISSING_COLOR
    from mbo_utilities.gui.widgets.pipelines.vnoiser import VnoiserPipelineWidget
    from mbo_utilities.results import (
        Results,
        ResultUnit,
        pipeline_files,
        results_name,
    )

    mesc = tmp_path / "session1.mesc"
    with h5py.File(mesc, "w") as f:
        unit = f.create_group("MSession_0").create_group("MUnit_3")
        unit.attrs.update(
            {
                "MethodType": 6,
                "VecChannelsSize": 1,
                "TStepInMs": 1.0,
                "MeasurementDatePosix": 0,
            }
        )
        unit.attrs["CoordinateMapJSON"] = json.dumps(
            {
                "maps": [
                    {
                        "measurementROIs": [
                            {
                                "lowerLeftFramePix": [2 * i + 1, 1],
                                "upperRightFramePix": [2 * i + 2, 1],
                            }
                            for i in range(4)
                        ]
                    }
                ]
            }
        )
        unit.create_dataset("Channel_0", data=np.zeros((1, 20, 8), np.uint16))

    out = tmp_path if layout == "beside" else tmp_path / "PF"
    out.mkdir(exist_ok=True)
    scan = ResultUnit(
        name="scan3",
        kind="scan",
        index=3,
        fs=1000.0,
        roi_names=["soma", "basal"],
        traces={"denoised": np.zeros((2, 20))},
        member_kind="line",
        members=[np.array([0, 1]), np.array([2])],
        attrs={"scan_id": "3", "first_env": True},
    )
    results = Results(pipeline="vnoiser", units={scan.name: scan}).write(
        out / results_name(mesc, pipeline="vnoiser")
    )
    if layout == "legacy":
        own = out
    else:
        own = pipeline_files(results)
        own.mkdir()
    (own / "pipeline.json").write_text(
        json.dumps(
            {
                "domains": {"All_domains": [0, 1, 2], "soma": [0, 1], "basal": [2]},
                "scan_ids": ["3"],
                "first_env": ["3"],
                "labels": ["Odor on"],
                "scan_labels": {"3": ["Odor on", "Reward switch"]},
                "settings": {
                    "runtime": {"output_format": "zarr", "reference_fs": 1000.0}
                },
            }
        )
    )

    widget = VnoiserPipelineWidget(
        SimpleNamespace(fpath=mesc, image_widget=None, invert_deflection=False)
    )
    widget._ensure_state()
    assert widget._status_color is not _MISSING_COLOR, widget._last_status
    assert widget._last_status.startswith("Loaded the previous run")
    assert [(r.name, r.rois) for r in widget._domains] == [
        ("soma", [0, 1]),
        ("basal", [2]),
    ]
    assert widget._scans == {"MSession_0/MUnit_3": True}
    assert widget._first_env == {"MSession_0/MUnit_3": True}
    assert widget._labels == ["Odor on", "Reward switch"]
    assert widget._scan_labels == {"MSession_0/MUnit_3": ["Odor on", "Reward switch"]}
    assert widget.settings.runtime.reference_fs == 1000.0
    assert widget._outdir == str(tmp_path / "session1_processed" / "vnoiser")


def test_widget_ticks_the_unit_on_screen_and_follows_it(tmp_path):
    """The Scans table ticks only the unit on screen, even over a previous
    run's scans, and moves the tick when another unit of the file is shown.
    Block ticks stay: they mark the experiment, not what is on screen.
    """
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace

    import h5py
    from mbo_utilities.gui.widgets.pipelines.vnoiser import VnoiserPipelineWidget

    mesc = tmp_path / "session1.mesc"
    with h5py.File(mesc, "w") as f:
        session = f.create_group("MSession_0")
        for n in (3, 5):
            unit = session.create_group(f"MUnit_{n}")
            unit.attrs.update(
                {
                    "MethodType": 6,
                    "VecChannelsSize": 1,
                    "TStepInMs": 1.0,
                    "MeasurementDatePosix": 0,
                    "CoordinateMapJSON": json.dumps(
                        {
                            "maps": [
                                {
                                    "measurementROIs": [
                                        {
                                            "lowerLeftFramePix": [2 * i + 1, 1],
                                            "upperRightFramePix": [2 * i + 2, 1],
                                        }
                                        for i in range(4)
                                    ]
                                }
                            ]
                        }
                    ),
                }
            )
            unit.create_dataset("Channel_0", data=np.zeros((1, 20, 8), np.uint16))
    (tmp_path / DOMAINS_FILE).write_text(
        json.dumps({"scans": ["3", "5"], "first_env": ["3"], "domains": {"a": [0]}})
    )

    shown = SimpleNamespace(unit_key="MSession_0/MUnit_5")
    parent = SimpleNamespace(
        fpath=mesc, image_widget=SimpleNamespace(data=[shown]), invert_deflection=False
    )
    widget = VnoiserPipelineWidget(parent)
    widget._ensure_state()
    assert widget._scans == {"MSession_0/MUnit_3": False, "MSession_0/MUnit_5": True}
    blocks = {"MSession_0/MUnit_3": True, "MSession_0/MUnit_5": False}
    assert widget._first_env == blocks
    assert [(r.name, r.rois) for r in widget._domains] == [("a", [0])]

    parent.image_widget.data = [SimpleNamespace(unit_key="MSession_0/MUnit_3")]
    widget._ensure_state()
    assert widget._scans == {"MSession_0/MUnit_3": True, "MSession_0/MUnit_5": False}
    assert widget._first_env == blocks
    assert [(r.name, r.rois) for r in widget._domains] == [("a", [0])]


def test_a_runs_first_scan_always_starts_a_block():
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace

    from mbo_utilities.gui.widgets.pipelines.vnoiser import VnoiserPipelineWidget

    widget = VnoiserPipelineWidget(SimpleNamespace())
    widget._first_env = {"S/MUnit_32": True, "S/MUnit_38": True}
    scans = ["S/MUnit_28", "S/MUnit_30", "S/MUnit_32", "S/MUnit_38"]
    assert widget._block_args(scans)["first_env"] == ["28", "32", "38"]
    assert widget._block_args(scans[1:2])["first_env"] == ["30"]
    # a label on a scan that starts no block is not written
    widget._scan_labels = {"S/MUnit_30": ["New env"], "S/MUnit_32": ["Reward switch"]}
    assert widget._block_args(scans)["scan_labels"] == {"32": ["Reward switch"]}


def test_a_scan_label_ticks_the_block_and_the_list_is_the_experiments(monkeypatch):
    """A label names what changed at a block start, so picking one ticks it;
    removing a label from the list takes it off its scans.
    """
    imgui = pytest.importorskip("imgui_bundle").imgui
    from types import SimpleNamespace

    from mbo_utilities.gui.widgets.pipelines.vnoiser import VnoiserPipelineWidget

    widget = VnoiserPipelineWidget(SimpleNamespace())
    key = "S/MUnit_38"
    widget._scans = {key: True}
    clicks = []
    press = imgui.small_button
    monkeypatch.setattr(
        imgui,
        "small_button",
        lambda label: press(label) or label.split("##")[0] in clicks,
    )
    context = imgui.create_context()
    io = imgui.get_io()
    io.display_size = imgui.ImVec2(800, 600)
    io.backend_flags |= imgui.BackendFlags_.renderer_has_textures
    try:
        imgui.new_frame()
        imgui.begin("tab")
        clicks[:] = ["Reward switch"]
        widget._draw_scan_labels(key)
        assert widget._scan_labels == {key: ["Reward switch"]}
        assert widget._first_env == {key: True}
        clicks[:] = ["New env"]
        widget._draw_scan_labels(key)
        assert widget._scan_labels == {key: ["New env", "Reward switch"]}
        clicks[:] = ["Reward switch x"]
        widget._draw_label_list()
        assert widget._labels == ["New env"]
        assert widget._scan_labels == {key: ["New env"]}
        clicks[:] = ["New env x"]
        widget._draw_label_list()
        assert widget._labels == [] and widget._scan_labels == {}
        imgui.end()
        imgui.end_frame()
    finally:
        imgui.destroy_context(context)


def test_preview_names_the_domain_it_read(tmp_path):
    from mbo_utilities.vnoiser.pipeline import preview_domain

    mesc = tmp_path / "chess.mesc"
    _chessboard_mesc(mesc)
    found = preview_domain(mesc, "MUnit_1", {"soma": [0, 2], "api": [1]}, "soma")
    assert found["name"] == "soma" and found["rois"] == [0, 2]


@pytest.mark.slow
def test_a_trimmed_scan_is_read_from_its_trim_and_says_so(tmp_path, monkeypatch):
    """The domain file's trim starts the preview and the run there, on the
    recording's clock, and the run records each scan's window.
    """
    from mbo_utilities.annotation.domains import write_trim
    from mbo_utilities.results import Results, newest_results, unit_frames
    from mbo_utilities.vnoiser.pipeline import preview_domain

    monkeypatch.setenv("MBO_DIR", str(tmp_path / "mbo"))
    mesc = tmp_path / "chess.mesc"
    _chessboard_mesc(mesc)
    domains = {"soma": [0, 2], "api": [1]}
    write_trim(mesc, 0.5, "MUnit_1")
    found = preview_domain(mesc, "MUnit_1", domains, "soma")
    assert found["t"][0] == pytest.approx(0.5) and len(found["t"]) == 1100
    late = preview_domain(mesc, "MUnit_1", domains, "soma", frames=(400, 600))
    assert late["t"][0] == pytest.approx(2.0) and len(late["t"]) == 200

    run_vnoiser_pipeline(mesc, domains=domains, units=["MUnit_1"], first_env=["1"])
    results = Results.open(newest_results(run_folder(tmp_path), "vnoiser"))
    assert results.source["trim_s"] == {"1": 0.5}
    assert results.source["scan_frames"] == {"1": [100, 1200]}
    unit = next(iter(results.units.values()))
    assert unit_frames(results, unit) == (100, 1200) and unit.n_timepoints == 1100


def test_comment_groups_reads_the_rigs_maps_and_refuses_broken_ones():
    assert comment_groups("soma,bas1,api1,each2lines", 6) == {
        "soma": [0, 1],
        "bas1": [2, 3],
        "api1": [4, 5],
    }
    # text before the names is not part of the first one
    for prefixed in (
        "20:soma,bas1,api1,each2lines",
        "fam\nsoma, bas1, api1, each2lines",
    ):
        assert list(comment_groups(prefixed, 6)) == ["soma", "bas1", "api1"]
    assert comment_groups("20:ROI0,13,14:soma,1-12:bg,15-17:bas1;fam", 18) == {
        "soma": [0, 13, 14],
        "bg": list(range(1, 13)),
        "bas1": [15, 16, 17],
    }
    assert comment_groups("ROI0-2:soma,3-5:api5(otherCell)6-8:bg;fam", 9) == {
        "soma": [0, 1, 2],
        "api5": [3, 4, 5],
        "bg": [6, 7, 8],
    }
    assert comment_groups("ROI0-2:soma,3-5:api1,151620:api4", 9) is None
    assert comment_groups("ROI01:soma,23:bas1", 4) is None
    assert comment_groups("ROI0-3:soma,3-5:bas1", 6) is None
    assert comment_groups("soma,bas1,each2lines", 6) is None
    for free in ("", None, "rew switch", "ROIsame;nov1", "fam;rew1500", "soma,bas1"):
        assert comment_groups(free, 2) is None


def test_from_comment_finds_the_map_on_an_earlier_scan_of_the_layout():
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace

    from mbo_utilities.gui.widgets.pipelines.vnoiser import VnoiserPipelineWidget

    widget = VnoiserPipelineWidget(SimpleNamespace())
    widget._units = [
        {"key": "S/MUnit_1", "nrois": 4, "comment": "a,b,each2lines"},
        {"key": "S/MUnit_2", "nrois": 4, "comment": "rew2400"},
        {"key": "S/MUnit_3", "nrois": 6, "comment": ""},
    ]
    widget._scans = {"S/MUnit_2": True}
    assert widget._comment_map() == ("MUnit_1", {"a": [0, 1], "b": [2, 3]})
    widget._scans = {"S/MUnit_3": True}
    assert widget._comment_map() is None


def test_groups_of_n_keep_the_leftover_rois():
    pytest.importorskip("imgui_bundle")
    from mbo_utilities.gui.widgets.pipelines.vnoiser import groups_of

    assert [(r.name, r.rois) for r in groups_of(5, 2)] == [
        ("domain1", [0, 1]),
        ("domain2", [2, 3]),
        ("domain3", [4]),
    ]


def test_widget_saves_and_loads_its_domains_file(tmp_path, monkeypatch):
    """Save writes the table and ticks to the domain file, in the form ``mbo vnoiser``
    reads, and Load brings them back; a broken file leaves the table alone.
    """
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace

    from mbo_utilities.gui.widgets.pipelines import vnoiser as tab
    from mbo_utilities.gui.widgets.pipelines.vnoiser import (
        DomainRow,
        VnoiserPipelineWidget,
    )

    monkeypatch.setattr(preferences, "get_roi_folder", lambda: "")
    mesc = tmp_path / "chess.mesc"
    _chessboard_mesc(mesc, extra_unit=True)
    widget = VnoiserPipelineWidget(
        SimpleNamespace(fpath=mesc, image_widget=None, invert_deflection=False)
    )
    widget._ensure_state()
    first, second = (u["key"] for u in widget._units)
    widget._domains = [
        DomainRow("soma", [0, 2]),
        DomainRow("cell", [1], "correlated", 0.2, run=False),
    ]
    widget._scans = {first: True, second: True}
    widget._first_env = {first: True, second: True}
    widget._labels = ["Odor on"]
    widget._scan_labels = {second: ["Odor on"]}
    widget._save_domains_file()
    spec = read_domains(tmp_path / "chess_processed" / "chess.domains.json")
    assert spec["scan_ids"] == ["1", "2"] and spec["first_env"] == ["1", "2"]
    assert spec["domains"]["soma"] == [0, 2] and spec["run"] == ["soma"]
    assert spec["labels"] == ["Odor on"] and spec["scan_labels"] == {"2": ["Odor on"]}

    widget._domains, widget._scans, widget._first_env = [], {first: True}, {}
    widget._labels, widget._scan_labels = [], {}
    widget._load_domains_file()
    assert [(r.name, r.rois, r.pixels, r.run) for r in widget._domains] == [
        ("soma", [0, 2], "all", True),
        ("cell", [1], "correlated", False),
    ]
    assert widget._scans == {first: True, second: True}
    assert widget._first_env == {first: True, second: True}
    assert widget._labels == ["Odor on"]
    assert widget._scan_labels == {second: ["Odor on"]}
    # an emptied label list stays empty
    widget._labels, widget._scan_labels = [], {}
    widget._save_domains_file()
    widget._load_domains_file()
    assert widget._labels == []

    (tmp_path / "chess_processed" / "chess.domains.json").write_text("{")
    widget._load_domains_file()
    assert widget._last_status.startswith("chess.domains.json")
    assert [r.name for r in widget._domains] == ["soma", "cell"]


def test_widget_takes_the_names_another_window_wrote(tmp_path, monkeypatch):
    """The MESc tab names ROIs in the domain file; the tab's table follows on
    its next poll, and a trim written there leaves an edited table alone.
    """
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace

    from mbo_utilities.annotation.domains import write_roi_name, write_trim
    from mbo_utilities.gui.widgets.pipelines import vnoiser as tab
    from mbo_utilities.gui.widgets.pipelines.vnoiser import (
        DomainRow,
        VnoiserPipelineWidget,
    )

    monkeypatch.setattr(preferences, "get_roi_folder", lambda: "")
    mesc = tmp_path / "chess.mesc"
    _chessboard_mesc(mesc, extra_unit=True)
    widget = VnoiserPipelineWidget(
        SimpleNamespace(fpath=mesc, image_widget=None, invert_deflection=False)
    )
    widget._ensure_state()
    first, second = (u["key"] for u in widget._units)
    n_rois = widget._dims()[1]
    widget._scans = {first: True, second: False}
    write_trim(mesc, 0.5)
    widget._adopt_domain_file()
    assert [r.name for r in widget._domains] == [f"roi{i}" for i in range(n_rois)]

    write_roi_name(mesc, first, 0, "soma", n_rois, [first, second])
    write_roi_name(mesc, first, 1, "soma", n_rois, [first, second])
    widget._adopt_domain_file()
    assert (widget._domains[0].name, widget._domains[0].rois) == ("soma", [0, 1])
    assert len(widget._domains) == n_rois - 1

    widget._domains.append(DomainRow("unsaved", [0]))
    write_trim(mesc, 1.0)
    widget._adopt_domain_file()
    assert widget._domains[-1].name == "unsaved"


def test_widget_keeps_one_table_per_layout(tmp_path, monkeypatch):
    """Saving one scan's table leaves the other layout's alone, a layout's first
    scan is not made a block start of the file, and showing a scan of the other
    layout brings its table.
    """
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace

    from mbo_utilities.annotation.domains import DomainFile
    from mbo_utilities.gui.widgets.pipelines import vnoiser as tab
    from mbo_utilities.gui.widgets.pipelines.vnoiser import (
        DomainRow,
        VnoiserPipelineWidget,
    )

    monkeypatch.setattr(preferences, "get_roi_folder", lambda: "")
    mesc = tmp_path / "chess.mesc"
    _chessboard_mesc(mesc, extra_unit=True)
    parent = SimpleNamespace(
        fpath=mesc,
        image_widget=SimpleNamespace(
            data=[SimpleNamespace(unit_key="MSession_0/MUnit_1")]
        ),
        invert_deflection=False,
    )
    widget = VnoiserPipelineWidget(parent)
    widget._ensure_state()
    first, second = (u["key"] for u in widget._units)
    widget._domains = [DomainRow("soma", [0, 1])]
    widget._scans = {first: True, second: False}
    widget._save_domains_file()
    widget._domains = [DomainRow("dend", [2])]
    widget._scans = {first: False, second: True}
    widget._save_domains_file()

    book = DomainFile.read(tmp_path / "chess_processed" / "chess.domains.json")
    assert [(lay.scans, list(lay.domains)) for lay in book.layouts] == [
        (["1"], ["soma"]),
        (["2"], ["dend"]),
    ]
    assert book.first_env == ["1"]

    parent.image_widget.data = [SimpleNamespace(unit_key="MSession_0/MUnit_2")]
    widget._ensure_state()
    assert [r.name for r in widget._domains] == ["dend"]
    parent.image_widget.data = [SimpleNamespace(unit_key="MSession_0/MUnit_1")]
    widget._ensure_state()
    assert [r.name for r in widget._domains] == ["soma"]


def test_read_domains_picks_the_layout_of_the_scans(tmp_path):
    from mbo_utilities.annotation.domains import DomainFile, Layout

    path = DomainFile(
        [Layout(["1", "2"], {"soma": [0, 1]}), Layout(["3"], {"dend": [2]})],
        first_env=["1", "3"],
    ).write(tmp_path / "x.domains.json")
    assert read_domains(path, ["3"])["domains"] == {"dend": [2]}
    spec = read_domains(path, ["1", "2"])
    assert spec["scan_ids"] == ["1", "2"] and spec["first_env"] == ["1", "3"]
    with pytest.raises(ValueError, match="different tables"):
        read_domains(path, ["2", "3"])
    with pytest.raises(ValueError, match="2 layouts"):
        read_domains(path)


def test_widget_loads_its_own_run_when_the_worker_finishes(tmp_path, monkeypatch):
    """A run the tab started lands in the Traces tab by itself once its
    worker reports completion, whatever tab is showing and whether or not
    the ROI widget was on; a failed worker lands in the status row.
    """
    pytest.importorskip("imgui_bundle")
    from types import SimpleNamespace
    from unittest.mock import Mock

    import h5py
    import mbo_utilities.gui.widgets.process_manager as pm
    import mbo_utilities.gui.widgets.widget_toggles as toggles
    from mbo_utilities.gui.widgets.pipelines.settings import _MISSING_COLOR
    from mbo_utilities.gui.widgets.pipelines.vnoiser import VnoiserPipelineWidget
    from mbo_utilities.gui.widgets.process_manager import ProcessInfo
    from mbo_utilities.results import Results, ResultUnit, results_name

    mesc = tmp_path / "session1.mesc"
    with h5py.File(mesc, "w") as f:
        unit = f.create_group("MSession_0").create_group("MUnit_3")
        unit.attrs.update(
            {
                "MethodType": 6,
                "VecChannelsSize": 1,
                "TStepInMs": 1.0,
                "MeasurementDatePosix": 0,
                "CoordinateMapJSON": json.dumps(
                    {
                        "maps": [
                            {
                                "measurementROIs": [
                                    {
                                        "lowerLeftFramePix": [2 * i + 1, 1],
                                        "upperRightFramePix": [2 * i + 2, 1],
                                    }
                                    for i in range(4)
                                ]
                            }
                        ]
                    }
                ),
            }
        )
        unit.create_dataset("Channel_0", data=np.zeros((1, 20, 8), np.uint16))
    scan = ResultUnit(
        name="scan3",
        kind="scan",
        index=3,
        fs=1000.0,
        roi_names=["soma"],
        traces={"denoised": np.zeros((1, 20))},
        member_kind="line",
        members=[np.array([0, 1])],
        attrs={"scan_id": "3"},
    )
    results = Results(
        pipeline="vnoiser",
        units={scan.name: scan},
        source={"mesc": str(mesc), "units": {"3": "MSession_0/MUnit_3"}},
    ).write(tmp_path / results_name(mesc, pipeline="vnoiser"))

    roi = SimpleNamespace(load_run=Mock(return_value=True), _run_error="")
    parent = SimpleNamespace(
        fpath=mesc, image_widget=None, manual_roi=roi, sync_manual_roi=Mock()
    )
    monkeypatch.setattr(toggles, "set_widget_enabled", Mock())
    run = ProcessInfo(
        pid=4242,
        description="vnoiser",
        start_time=0.0,
        task_type="vnoiser",
        args={"output_dir": str(tmp_path)},
    )
    manager = SimpleNamespace(get_running=Mock(return_value=[run]))
    monkeypatch.setattr(pm, "get_process_manager", Mock(return_value=manager))

    widget = VnoiserPipelineWidget(parent)
    widget._spawned.add(4242)
    widget.poll()
    roi.load_run.assert_not_called()
    assert widget._spawned == {4242}

    run.status = "completed"
    widget._polled = 0.0
    widget.poll()
    roi.load_run.assert_called_once_with(results)
    parent.sync_manual_roi.assert_called_once_with(True)
    assert widget._spawned == set()
    assert widget._last_status == f"Loaded {results.name} into the Traces tab."

    failed = ProcessInfo(
        pid=4343,
        description="vnoiser",
        start_time=0.0,
        task_type="vnoiser",
        args={"output_dir": str(tmp_path)},
        status="error",
        status_message="boom",
    )
    manager.get_running.return_value = [failed]
    widget._spawned.add(4343)
    widget._polled = 0.0
    widget.poll()
    assert widget._spawned == set()
    assert "boom" in widget._last_status
    assert widget._status_color is _MISSING_COLOR


def test_every_setting_has_a_hint_and_a_place_in_the_parameters_popup():
    """A field added to the settings fails here until the popup shows it."""
    from mbo_utilities.gui.widgets.pipelines.vnoiser_hints import (
        COLUMNS,
        HIDDEN,
        HINTS,
        POLARITY,
        POLARITY_DEFAULT,
        RUNTIME,
    )
    from mbo_utilities.vnoiser.params import OUTPUT_FORMATS, POLARITIES, VnoiserSettings

    settings = VnoiserSettings()
    placed = [
        (group, name)
        for _stage, sections in COLUMNS
        for _title, group, names in sections
        for name in names
    ] + [("runtime", name) for name in RUNTIME]
    assert len(placed) == len(set(placed))
    assert set(placed) == {
        (group, name) for group, hints in HINTS.items() for name in hints
    }
    for group in ("traces", "dfof", "denoiser", "events"):
        fields = {(group, f.name) for f in dataclasses.fields(getattr(settings, group))}
        assert fields - HIDDEN == {p for p in placed if p[0] == group} - {POLARITY}
    assert POLARITY in placed and POLARITY_DEFAULT == POLARITIES[0] == settings.polarity
    assert set(HINTS["runtime"]["output_format"].choices) == set(OUTPUT_FORMATS)


def test_at_fs_scales_the_envelope_smoothing_and_reference_rate_keeps_samples():
    settings = VnoiserSettings()
    assert settings.at_fs(2777.78).denoiser.smooth_windows == (41, 21, 11)
    settings.runtime.scale_to_fs = True
    scaled = settings.at_fs(2777.78)
    assert scaled.denoiser.smooth_windows == (107, 55, 29)
    assert scaled.denoiser.factory(2777.78).cfg_reducer.smooth_windows_fs == 2777.78
    settings.runtime.reference_fs = 2777.78
    assert settings.at_fs(2777.78).denoiser.smooth_windows == (41, 21, 11)
