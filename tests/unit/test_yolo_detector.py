"""Pruebas unitarias para YOLODetector (con mock del modelo Ultralytics)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.common.enums import ColorSpace, SourceType
from app.common.models.frame import FrameTiming, ProcessedFrame
from app.detection.detection_models import DetectorConfig
from app.detection.yolo_detector import YOLODetector


class _FakeTensor:
    def __init__(self, data: list) -> None:
        self._arr = np.asarray(data, dtype=np.float32)

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


def _make_fake_model(
    boxes_xyxy: list[list[float]],
    confs: list[float],
    clss: list[int],
    end2end: bool = False,
) -> MagicMock:
    fake_boxes = SimpleNamespace(
        xyxy=_FakeTensor(boxes_xyxy),
        conf=_FakeTensor(confs),
        cls=_FakeTensor(clss),
    )
    # __len__ real para boxes
    class _BoxesWrapper:
        def __init__(self, inner: SimpleNamespace) -> None:
            self.xyxy = inner.xyxy
            self.conf = inner.conf
            self.cls = inner.cls

        def __len__(self) -> int:
            return len(confs)

    fake_result = SimpleNamespace(boxes=_BoxesWrapper(fake_boxes))
    model = MagicMock()
    model.model = SimpleNamespace(end2end=end2end)
    model.names = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    model.predict.return_value = [fake_result]
    return model


def _make_frame(
    orig_res: tuple[int, int] = (1280, 720),
    proc_res: tuple[int, int] = (640, 360),
    color_space: ColorSpace = ColorSpace.BGR,
    frame_id: int = 0,
) -> ProcessedFrame:
    pw, ph = proc_res
    ow, oh = orig_res
    proc_img = (
        np.zeros((ph, pw), dtype=np.uint8)
        if color_space == ColorSpace.GRAY
        else np.zeros((ph, pw, 3), dtype=np.uint8)
    )
    orig_img = np.zeros((oh, ow, 3), dtype=np.uint8)
    return ProcessedFrame(
        camera_id="cam_01",
        source_name="test",
        source_type=SourceType.VIDEO_FILE,
        frame_id=frame_id,
        timestamp=1.5 + frame_id * 0.1,
        original_image=orig_img,
        processed_image=proc_img,
        original_resolution=orig_res,
        processed_resolution=proc_res,
        color_space=color_space,
        timing=FrameTiming(capture_ms=1.0, processing_ms=0.5),
    )


def test_rescale_clamp_and_filter_vehicle_classes() -> None:
    fake_model = _make_fake_model(
        boxes_xyxy=[
            [10.0, 20.0, 110.0, 120.0],   # car válido
            [-5.0, -5.0, 650.0, 370.0],   # truck fuera de borde -> clamped
            [0.0, 0.0, 50.0, 50.0],       # person (0) -> filtrado
        ],
        confs=[0.9, 0.7, 0.99],
        clss=[2, 7, 0],
        end2end=False,
    )
    cfg = DetectorConfig(device="cpu", iou_threshold=0.4)
    detector = YOLODetector(cfg, _model=fake_model)

    dets = detector.detect(_make_frame())
    assert len(dets) == 2

    car, truck = dets
    assert car.class_name == "car"
    assert car.bbox == pytest.approx((20.0, 40.0, 220.0, 240.0))
    assert car.frame_resolution == (1280, 720)
    assert car.bottom_center == pytest.approx((120.0, 240.0))

    assert truck.class_name == "truck"
    assert truck.bbox == pytest.approx((0.0, 0.0, 1280.0, 720.0))

    # end2end=False debe pasar `iou` explícitamente
    _, call_kwargs = fake_model.predict.call_args
    assert call_kwargs["iou"] == 0.4


def test_end2end_model_omits_iou_kwarg() -> None:
    fake_model = _make_fake_model(boxes_xyxy=[], confs=[], clss=[], end2end=True)
    detector = YOLODetector(DetectorConfig(device="cpu"), _model=fake_model)
    assert detector.is_end2end is True
    detector.detect(_make_frame())
    _, call_kwargs = fake_model.predict.call_args
    assert "iou" not in call_kwargs


@pytest.mark.parametrize("color_space", [ColorSpace.BGR, ColorSpace.RGB, ColorSpace.GRAY])
def test_color_space_adaptation_passes_3_channel_bgr(color_space: ColorSpace) -> None:
    fake_model = _make_fake_model(boxes_xyxy=[], confs=[], clss=[])
    detector = YOLODetector(DetectorConfig(device="cpu"), _model=fake_model)
    detector.detect(_make_frame(color_space=color_space))

    passed_image = fake_model.predict.call_args.args[0]
    assert passed_image.ndim == 3
    assert passed_image.shape[2] == 3


def test_inference_interval_skips_model_calls() -> None:
    fake_model = _make_fake_model(
        boxes_xyxy=[[10.0, 10.0, 50.0, 50.0]],
        confs=[0.8],
        clss=[2],
    )
    detector = YOLODetector(DetectorConfig(device="cpu", inference_interval=3), _model=fake_model)

    d0 = detector.detect(_make_frame(frame_id=0))
    assert detector.last_did_infer is True
    assert len(d0) == 1

    d1 = detector.detect(_make_frame(frame_id=1))
    assert detector.last_did_infer is False
    assert d1 == []

    d2 = detector.detect(_make_frame(frame_id=2))
    assert detector.last_did_infer is False
    assert d2 == []

    d3 = detector.detect(_make_frame(frame_id=3))
    assert detector.last_did_infer is True
    assert len(d3) == 1
    assert fake_model.predict.call_count == 2
