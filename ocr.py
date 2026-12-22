"""macOS 自带的文字识别（Vision 框架），不用额外装东西。不可用时返回空列表。"""
from __future__ import annotations

import cv2
import numpy as np

_cls: tuple | None = None


def _load() -> tuple:
    global _cls
    if _cls is None:
        try:
            import objc
            objc.loadBundle("Vision", {}, "/System/Library/Frameworks/Vision.framework", scan_classes=False)
            objc.registerMetaDataForSelector(b"VNImageRequestHandler", b"performRequests:error:",
                                             {"arguments": {3: {"type_modifier": b"o", "null_accepted": True}}})
            _cls = (objc.lookUpClass("VNImageRequestHandler"), objc.lookUpClass("VNRecognizeTextRequest"))
        except Exception:
            _cls = ()
    return _cls


def read(img: np.ndarray, scale: float = 2.0, languages=("zh-Hans", "en-US")) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """返回 [(文字, 置信度, (x0, y0, x1, y1))]，坐标是传进来的图里的像素。"""
    c = _load()
    if not c:
        return []
    from Foundation import NSData, NSDictionary
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", big)
    data = buf.tobytes()
    try:
        handler = c[0].alloc().initWithData_options_(NSData.dataWithBytes_length_(data, len(data)), NSDictionary.dictionary())
        req = c[1].alloc().init()
        req.setRecognitionLevel_(0)
        req.setRecognitionLanguages_(list(languages))
        req.setUsesLanguageCorrection_(False)
        handler.performRequests_error_([req], None)
        out = []
        h, w = img.shape[:2]
        for o in req.results() or []:
            t = o.topCandidates_(1)[0]
            (x, y), (bw, bh) = o.boundingBox()
            out.append((str(t.string()), float(t.confidence()), (round(x * w), round((1 - y - bh) * h), round((x + bw) * w), round((1 - y) * h))))
        return out
    except Exception:
        return []
