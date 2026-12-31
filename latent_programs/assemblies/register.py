"""Groupwise registration of four independent training crops, never test images."""

import cv2
import numpy as np


def align(block):
    # Fixed 2 iterations. All images move towards the same consensus.
    views = block.copy()
    g = np.stack(np.meshgrid(np.arange(24), np.arange(24)), -1).astype("f")
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    flow.setFinestScale(0)
    flow.setPatchSize(8)
    flow.setPatchStride(4)
    flow.setGradientDescentIterations(10)

    def gray(x):
        return cv2.resize(
            np.clip((x.mean(-1) - 15) * 9 + 128, 0, 255).astype("uint8"),
            (72, 72),
            interpolation=cv2.INTER_CUBIC,
        )

    source = list(map(gray, block))
    for _ in range(2):
        target = gray(views.mean(0))
        fields = np.stack(
            [
                cv2.resize(
                    flow.calc(target, x, None), (24, 24), interpolation=cv2.INTER_AREA
                )
                / 3
                for x in source
            ]
        )
        fields -= fields.mean(0)
        fields *= np.minimum(
            1, 3 / np.maximum(1e-5, np.linalg.norm(fields, axis=-1, keepdims=True))
        )
        views = np.stack(
            [
                cv2.remap(
                    im, g + d, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
                for im, d in zip(block, fields, strict=True)
            ]
        ).clip(0, 31)
    return views
