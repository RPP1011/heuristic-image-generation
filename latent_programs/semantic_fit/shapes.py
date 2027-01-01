"""Factor affine-equivalent outlines across roles and subjects, before encoding."""

from copy import deepcopy

import numpy as np


def factor(model, tolerance=0.0006):
    """Use one learned polygon plus six affine coefficients per occurrence.

    Preserve vertex order. Reject matches whose worst vertex moves by over
    the tolerance in units of the subject's width or height.
    """
    result = deepcopy(model)
    templates = []
    members = []
    for family in result["graphs"].values():
        for s in family["surfaces"]:
            xy = np.asarray(s["outline"])
            for i, template in enumerate(templates):
                if template.shape[0] != len(xy):
                    continue
                mat = np.linalg.lstsq(template, xy, rcond=None)[0].round(5)
                if (
                    abs(np.linalg.det(mat[:2])) > 1.0e-7
                    and np.max(abs(template @ mat - xy)) <= tolerance
                ):
                    members[i].append((s, mat))
                    break
            else:
                u, sigma, _ = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
                if sigma[-1] < 1.0e-5:
                    continue
                # Remove translation and affine scale without looking at labels.
                template = np.column_stack([u.round(5), np.ones(len(xy))])
                mat = np.linalg.lstsq(template, xy, rcond=None)[0].round(5)
                templates.append(template)
                members.append([(s, mat)])
    result["shapes"] = []
    for template, occurrences in zip(templates, members, strict=True):
        if len(occurrences) < 2:
            continue
        index = len(result["shapes"])
        result["shapes"].append(template[:, :2].tolist())
        for s, mat in occurrences:
            del s["outline"]
            s["shape"] = index
            s["map"] = mat.ravel().tolist()
    return result


def expanded(model):
    """Resolve shared weights into the ordinary geometry understood by the encoder."""
    if "shapes" not in model:
        return model
    result = deepcopy(model)
    bank = [np.asarray(v) for v in result.pop("shapes")]
    for graph in result["graphs"].values():
        for spec in graph["surfaces"]:
            if "shape" in spec:
                a = bank[spec.pop("shape")]
                mat = np.array(spec.pop("map")).reshape(3, 2)
                spec["outline"] = (a @ mat[:2] + mat[2]).round(5).tolist()
    return result
