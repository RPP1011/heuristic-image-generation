"""Test for rectangular surfaces with consistent edge evidence on all four sides."""

import cv2
import numpy as np


def panels(image, visible):
    h, w = image.shape[:2]
    if min(h, w) < 38:
        return []
    gray = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0.75), cv2.COLOR_RGB2GRAY)
    proposals = set()
    for threshold in range(12, 251, 12):
        contours, _ = cv2.findContours(
            (gray >= threshold).astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        for path in contours:
            x, y, a, b = cv2.boundingRect(path)
            if min(a, b) < 18 or a * b > h * w * 0.24 or max(a, b) > 3.6 * min(a, b):
                continue
            if cv2.contourArea(path) < 0.73 * a * b:
                continue
            if min(x, y, w - x - a, h - y - b) < 7:
                continue
            proposals.add((x, y, a, b))
    ranked = []
    for x, y, a, b in sorted(proposals):
        pad = min(6, max(2, round(0.065 * min(a, b))))
        if not visible[y - pad : y + b + pad, x - pad : x + a + pad].all():
            continue
        # Each edge votes with a robust signed contrast, allowing both light
        # and dark panels. Opposing boundaries should have the same polarity.
        scores = []
        for field, i, j, u, v in [(gray, x, y, a, b), (gray.T, y, x, b, a)]:
            band = field[j + v // 8 : j + v - v // 8].astype("f")
            for k, d in [(i, 1), (i + u - 1, -1)]:
                delta = band[:, k + d * 3] - band[:, k - d * 3]
                scores.append(np.median(delta))
        if min(scores) < 13 and max(scores) > -13:
            continue
        contrast = np.abs(scores)
        score = np.sqrt(a * b) * (min(contrast) * 0.6 + np.median(contrast) * 0.4)
        if score > 720:
            ranked.append((score, (x, y, a, b, pad)))
    result = []
    for score, box in sorted(ranked, reverse=True):
        x, y, a, b, pad = box
        if any(
            x - pad < u + c + m
            and y - pad < v + d + m
            and x + a + pad > u - m
            and y + b + pad > v - m
            for u, v, c, d, m in result
        ):
            continue
        result.append(box)
        if len(result) >= 4:
            break
    return result
