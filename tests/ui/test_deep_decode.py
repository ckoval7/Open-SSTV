"""Gallery *Deep Decode*: a live image's recording is decoded again."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from open_sstv.core.encoder import encode
from open_sstv.core.modes import Mode
from open_sstv.ui.image_gallery import ImageGalleryWidget
from open_sstv.ui.offline_workers import OfflineDecodeWorker

pytestmark = pytest.mark.gui


def test_the_kept_recording_decodes_again(qapp, qtbot) -> None:
    fs = 11_025
    picture = Image.new("RGB", (320, 256), (40, 160, 220))
    audio = encode(picture, Mode.ROBOT_36, fs).astype(np.float64)
    audio = audio / max(1e-9, float(np.max(np.abs(audio)))) * 0.8
    gallery = ImageGalleryWidget()
    qtbot.addWidget(gallery)
    key = gallery.add_image(picture, Mode.ROBOT_36)
    gallery.set_recording(key, np.concatenate([np.zeros(fs), audio, np.zeros(fs)]), fs)
    path = gallery.recording(key)
    assert path is not None and Path(path).exists()

    worker = OfflineDecodeWorker()
    got = []
    worker.image_complete.connect(lambda im, mode, vis: got.append(mode))
    worker.decode(path)
    assert Mode.ROBOT_36 in got
