"""Exercise CLI signals and queue transitions without opening a visible window."""

import io
import queue
import signal
import sys
import tkinter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sdr2hdr import cli, gui
from sdr2hdr.app import ConversionRequest, ConversionResult, build_request_config


def test_cli_presets_and_graceful_interrupt(monkeypatch, capsys):
    old_handler = signal.getsignal(signal.SIGINT)

    def run(request, callbacks, token):
        assert build_request_config(request)[0].ai_strength == 0.42
        assert request.inference_precision == "fp16"
        assert request.nvenc_mode == "final"
        assert request.max_frames == 9
        assert request.peak_nits == 1200
        assert request.input_eotf == "srgb"
        callback = signal.getsignal(signal.SIGINT)
        callback(signal.SIGINT, None)
        assert token.cancel_requested
        return ConversionResult("saved.partial.mp4", 3, 9, cancelled=True, partial_saved=True)

    monkeypatch.setattr(cli, "run_conversion", run)
    assert cli.main(["input.mp4", "--model-path", "m.pt", "--preset", "high", "--input-eotf", "srgb",
                     "--encoder", "hevc_nvenc", "--nvenc-mode", "final",
                     "--inference-precision", "fp16", "--peak-nits", "1200", "--max-frames", "9"]) == 130
    assert "saved.partial.mp4" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGINT) == old_handler


def test_cli_error_and_legacy_console(tmp_path, monkeypatch, capsys):
    assert cli.main([str(tmp_path / "missing.mp4"), "--model-path", "m.pt"]) == 1
    error = capsys.readouterr().err
    assert "does not exist" in error and "Traceback" not in error
    data = io.BytesIO()
    with monkeypatch.context() as scope:
        scope.setattr(sys, "stdout", io.TextIOWrapper(data, encoding="cp932"))
        cli._print("完了 🌊")
        assert data.getvalue().decode("cp932").startswith("完了 ")


def _stub_gui():
    app = object.__new__(gui.SDR2HDRGUI)
    app.queue_jobs = []
    app._log = app._refresh_job_list = Mock()
    return app


def test_queue_rejects_overlapping_batch_without_adding_any(tmp_path):
    app = _stub_gui()
    src, other, dest = (tmp_path / name for name in ("a.mp4", "a_hdr.mp4", "b.mp4"))
    src.touch()
    other.touch()
    model = tmp_path / "m.pt"
    model.touch()
    req = ConversionRequest(str(src), str(other), model_path=str(model))
    conflict = replace(req, input_path=str(other), output_path=str(dest))
    with pytest.raises(ValueError, match="conflict"):
        app._enqueue_requests([req, conflict])
    assert not app.queue_jobs
    app._enqueue_requests([req])
    with pytest.raises(ValueError, match="conflict"):
        app._enqueue_requests([req])
    assert len(app.queue_jobs) == 1


@pytest.mark.parametrize("changed", ["video", "model", "audio", "created", "replaced"])
def test_queued_job_refuses_changed_files_before_opening_media(changed, tmp_path):
    app = _stub_gui()
    files = {kind: tmp_path / name for kind, name in
             (("video", "src.mp4"), ("model", "trusted.pt"), ("audio", "track.wav"), ("dest", "result.mp4"))}
    for name, path in files.items():
        if name != "dest" or changed == "replaced":
            path.write_bytes(b"original")
    req = ConversionRequest(str(files["video"]), str(files["dest"]), model_path=str(files["model"]),
                            audio_source_path=str(files["audio"]))
    app._enqueue_requests([req])
    req.model_path = str(tmp_path / "other.pt")
    assert app.queue_jobs[0].request.model_path == str(files["model"])
    target = files.get(changed, files["dest"])
    target.write_bytes(b"changed externally")
    app.progress = app.status_var = app.progress_var = Mock()
    app._set_state = Mock()
    app.event_queue = queue.Queue()
    app._start_job(0)
    app.worker.join(timeout=5)
    assert not app.worker.is_alive()
    event, message = app.event_queue.get_nowait()
    assert event == "failed" and "changed while queued" in message
    assert target.read_bytes() == b"changed externally"


def test_queue_protects_other_jobs_audio(tmp_path):
    app = _stub_gui()
    video, audio, model = (tmp_path / f for f in ("video.mp4", "other.mp4", "model.pt"))
    for file in (video, audio, model):
        file.touch()
    a = ConversionRequest(str(video), str(tmp_path / "result.mp4"), model_path=str(model),
                          audio_source_path=str(audio))
    b = replace(a, output_path=str(audio), audio_source_path=None)
    for batch in ([a, b], [b, a]):
        with pytest.raises(ValueError, match="conflict"):
            app._enqueue_requests(batch)
        assert not app.queue_jobs


@pytest.mark.parametrize("partial", [False, True])
def test_late_progress_does_not_resume_queue_or_report_missing_partial(partial):
    app = _stub_gui()
    req = ConversionRequest("src.mp4", "original.mp4")
    app.queue_jobs = [gui.QueueJob(req, "cancelling"), gui.QueueJob(req)]
    app.current_job_index = 0
    app._closing = False
    app.state = gui.AppState.CANCELLING
    app.last_output_path = None
    app.root = app.progress = app.status_var = Mock()
    app.progress_var = Mock()
    app._set_state = Mock()
    app._start_job = Mock()
    app.event_queue = queue.Queue()
    app.event_queue.put(("progress", (10, 99, 25.0)))
    app.event_queue.put(("complete", ConversionResult("safe.partial.mp4", 10, 99, True, partial)))
    app._drain_events()
    app._start_job.assert_not_called()
    app._set_state.assert_called_once_with(gui.AppState.CANCELLED)
    app.progress_var.set.assert_called_once()
    assert ("saved" in app.progress_var.set.call_args.args[0]) == partial
    assert app.last_output_path == ("safe.partial.mp4" if partial else None)


def _hidden_root():
    try:
        root = tkinter.Tk()
    except tkinter.TclError as exc:
        if "display" in str(exc).lower():
            pytest.skip("Tk display unavailable")
        raise
    root.withdraw()
    return root


def test_gui_peak_validation_before_queueing(tmp_path, monkeypatch):
    root = _hidden_root()
    try:
        app = gui.SDR2HDRGUI(root)
        src, model = tmp_path / "input.mp4", tmp_path / "model.pt"
        src.touch()
        model.touch()
        app.input_var.set(str(src))
        app.model_path_var.set(str(model))
        error = Mock()
        monkeypatch.setattr(gui.messagebox, "showerror", error)
        for tone, minimum in (("vivid", 1), ("reference", 203)):
            app.tone_var.set(tone)
            for value in ("invalid", "nan", "inf", str(minimum - 0.1), "10000.1"):
                app.peak_nits_var.set(value)
                app._enqueue_current()
                error.assert_called_once()
                assert "Peak" in error.call_args.args[1]
                assert not app.queue_jobs
                error.reset_mock()
            for value in (minimum, 10000):
                app.peak_nits_var.set(str(value))
                app._validate_request(app._build_request())
        app._enqueue_current()
        app.peak_nits_var.set("")
        assert app.queue_jobs[0].request.peak_nits == 10000
        assert app._build_request().peak_nits is None
    finally:
        root.destroy()


def test_real_tk_widgets_and_shared_batch_settings(monkeypatch):
    root = _hidden_root()
    try:
        errors = []
        root.report_callback_exception = lambda *e: errors.append(e)
        app = gui.SDR2HDRGUI(root)
        assert app.input_eotf_combo.get() == "auto"
        assert app.peak_nits_entry.get() == ""
        assert "800" in app.peak_nits_hint.cget("text")
        assert build_request_config(app._build_request())[0].peak_nits == 800
        app.input_var.set("clip.webm")
        assert app.output_var.get() == "clip_hdr.mkv"
        app.preset_var.set("high")
        assert "1000" in app.peak_nits_hint.cget("text")
        assert build_request_config(app._build_request())[0].peak_nits == 1000
        app.peak_nits_entry.insert(0, "1200.5")
        app.intel_sr_device_var.set("CPU")
        app.intel_sr_model_var.set("sr-1033")
        app.upscale_engine_var.set(gui.UPSCALE_ENGINE_LABELS["intel-vino"])
        app.output_scale_var.set("2x")
        if "hevc_nvenc" in app.encoder_options:
            app.encoder_var.set(app.encoder_options["hevc_nvenc"])
            app.x265_combo.set("final")
            assert app._build_request().nvenc_mode == "final"
            assert "90 Mbps" in app.mode_hint_var.get()
        app.encoder_var.set(app.encoder_options["libx265"])
        expected = app._build_request()
        assert expected.input_eotf == "auto" and expected.peak_nits == 1200.5
        assert build_request_config(expected)[0].peak_nits == 1200.5
        assert expected.x265_mode == "balanced" and expected.nvenc_mode == "balanced"
        assert expected.ai_strength == 0.42 and expected.intel_sr_model == "sr-1033"
        assert expected.intel_sr_device == "CPU" and expected.output_scale == 2
        assert app.scaler_combo.instate(["disabled"])
        assert app.intel_model_combo.instate(["readonly", "!disabled"])
        app._set_state(gui.AppState.RUNNING)
        assert app.peak_nits_entry.instate(["disabled"])
        assert app.intel_model_combo.instate(["disabled"]) and app.x265_combo.instate(["disabled"])
        assert all(button.instate(["disabled"]) for button in app._file_buttons)
        app._set_state(gui.AppState.CANCELLING)
        assert app.peak_nits_entry.instate(["disabled"])
        app._set_state(gui.AppState.IDLE)
        assert app.peak_nits_entry.instate(["!disabled"])
        monkeypatch.setattr(gui.filedialog, "askopenfilenames", lambda **kw: ["clip.webm", "b.mov"])
        batch = []
        app._enqueue_requests = batch.extend
        app._enqueue_files()
        app.preset_var.set("poc")
        assert app.peak_nits_entry.get() == "1200.5"
        app.peak_nits_entry.delete(0, "end")
        assert build_request_config(app._build_request())[0].peak_nits == 600
        assert batch == [expected, replace(expected, input_path="b.mov", output_path="b_hdr.mov")]
        assert not errors
    finally:
        root.destroy()


def test_close_requests_cancellation_before_destroy():
    app = _stub_gui()
    app.root = SimpleNamespace(destroy=Mock())
    app._stop = Mock()
    app.worker = object()
    app._close()
    app._stop.assert_called_once()
    assert app._closing
    app.root.destroy.assert_not_called()
