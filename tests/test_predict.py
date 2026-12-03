"""Regression tests for YOLOv8 rumble inference preprocessing and coordinate mapping."""

from types import SimpleNamespace

import pytest
import torch
import torchaudio

from forest_elephants_rumble_detection.model.yolo.predict import (
    chunk,
    from_yolov8_prediction,
    load_audio,
    to_dataframe,
)


def _make_prediction(xyxyn_rows: list[list[float]], confs: list[float]):
    boxes = SimpleNamespace(
        xyxyn=torch.tensor(xyxyn_rows, dtype=torch.float32),
        conf=torch.tensor(confs, dtype=torch.float32),
    )
    return SimpleNamespace(boxes=boxes)


def test_load_audio_resamples_to_4khz_mono(tmp_path):
    orig_sr = 48000
    duration_s = 2.0
    t = torch.linspace(0, duration_s, int(orig_sr * duration_s))
    stereo = torch.stack([torch.sin(2 * torch.pi * 30.0 * t)] * 2)
    wav_path = tmp_path / "stereo_48k.wav"
    torchaudio.save(str(wav_path), stereo, orig_sr)

    waveform, sr = load_audio(wav_path)

    assert sr == 4000
    assert waveform.shape[0] == 1
    assert waveform.shape[1] == pytest.approx(int(4000 * duration_s), abs=2)


def test_chunk_handles_short_clips_without_dropping():
    sr = 4000
    short_waveform = torch.ones((1, 30 * sr), dtype=torch.float32)

    chunks = chunk(short_waveform, sample_rate=sr, duration=164.0, overlap=10.0)

    assert len(chunks) == 1
    assert chunks[0].shape == (1, int(164.0 * sr))
    assert float(chunks[0][0, : 30 * sr].mean()) == pytest.approx(1.0)
    assert float(chunks[0][0, 30 * sr :].abs().max()) == 0.0


def test_chunk_covers_trailing_audio_of_long_recordings():
    sr = 4000
    total_s = 600.1
    waveform = torch.zeros((1, int(total_s * sr)), dtype=torch.float32)
    marker_s = 595.0
    waveform[:, int(marker_s * sr) : int((marker_s + 1.0) * sr)] = 1.0

    chunks = chunk(waveform, sample_rate=sr, duration=164.0, overlap=10.0)

    assert len(chunks) == 4
    assert all(c.shape == (1, int(164.0 * sr)) for c in chunks)
    # The trailing window [436.1, 600.1] must include the 595s marker.
    assert float(chunks[-1].max()) == pytest.approx(1.0)


def test_from_yolov8_prediction_inverts_y_axis_for_flipped_spectrogram():
    # torchaudio.spectrogram_tensor_to_np_image calls np.flipud, so y=1.0 is freq_min
    # and y=0.0 is freq_max. A box at y=[0.80, 0.92] on [0, 250] Hz is 20..50 Hz.
    pred = _make_prediction([[0.10, 0.80, 0.20, 0.92]], [0.75])

    rows = from_yolov8_prediction(
        pred,
        idx=0,
        duration=164.0,
        overlap=10.0,
        freq_min=0.0,
        freq_max=250.0,
    )

    assert len(rows) == 1
    assert rows[0]["freq_start"] == pytest.approx(20.0, abs=1e-4)
    assert rows[0]["freq_end"] == pytest.approx(50.0, abs=1e-4)
    assert rows[0]["t_start"] == pytest.approx(16.4, abs=1e-4)
    assert rows[0]["t_end"] == pytest.approx(32.8, abs=1e-4)


def test_from_yolov8_prediction_respects_nonzero_freq_min():
    pred = _make_prediction([[0.0, 0.5, 0.1, 1.0]], [0.6])

    rows = from_yolov8_prediction(
        pred,
        idx=0,
        duration=100.0,
        overlap=10.0,
        freq_min=10.0,
        freq_max=250.0,
    )

    assert rows[0]["freq_start"] == pytest.approx(10.0, abs=1e-4)
    assert rows[0]["freq_end"] == pytest.approx(130.0, abs=1e-4)


def test_to_dataframe_uses_explicit_offsets_for_trailing_window():
    preds = [
        _make_prediction([], []),
        _make_prediction([[0.5, 0.8, 0.6, 0.9]], [0.8]),
    ]
    offsets = [0.0, 436.1]

    df = to_dataframe(
        preds,
        duration=164.0,
        overlap=10.0,
        freq_min=0.0,
        freq_max=250.0,
        offsets=offsets,
    )

    assert len(df) == 1
    assert df.iloc[0]["t_start"] == pytest.approx(436.1 + 0.5 * 164.0, abs=1e-4)
    assert df.iloc[0]["t_end"] == pytest.approx(436.1 + 0.6 * 164.0, abs=1e-4)


def test_to_dataframe_preserves_columns_when_empty():
    df = to_dataframe(
        [_make_prediction([], [])],
        duration=164.0,
        overlap=10.0,
        freq_min=0.0,
        freq_max=250.0,
    )

    assert list(df.columns) == [
        "probability",
        "freq_start",
        "freq_end",
        "t_start",
        "t_end",
    ]
    assert len(df) == 0
