"""Strict scalar kernel-shape latency resolution."""

from __future__ import annotations

import math
from typing import Any


class KernelShapeResolutionError(ValueError):
    pass


def _shape_schema(shapes: Any) -> tuple[int, ...]:
    if not isinstance(shapes, list):
        raise KernelShapeResolutionError("ordered_input_shapes must be an array")
    schema: list[int] = []
    for shape in shapes:
        if not isinstance(shape, list) or any(
            not isinstance(value, int) or value < 0 for value in shape
        ):
            raise KernelShapeResolutionError(
                "ordered_input_shapes must contain non-negative integer arrays"
            )
        schema.append(len(shape))
    return tuple(schema)


def _flatten(shapes: list[list[int]]) -> tuple[int, ...]:
    _shape_schema(shapes)
    return tuple(value for shape in shapes for value in shape)


def _collinear_fraction(
    lower: tuple[int, ...], query: tuple[int, ...], upper: tuple[int, ...]
) -> float | None:
    if not (len(lower) == len(query) == len(upper)):
        return None
    fractions: list[float] = []
    for first, requested, second in zip(lower, query, upper, strict=True):
        if first == second:
            if requested != first:
                return None
            continue
        low, high = sorted((first, second))
        if not low < requested < high:
            return None
        fractions.append((requested - first) / (second - first))
    if not fractions:
        return None
    fraction = fractions[0]
    if any(not math.isclose(value, fraction, rel_tol=0.0, abs_tol=1e-9) for value in fractions[1:]):
        return None
    return fraction


def resolve_kernel_shape(
    manifest: dict[str, Any],
    signature: dict[str, Any],
    estimator: str,
    latency_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve one exact shape/context point or enabled shape interpolation."""
    if set(signature) != {"kernel_name", "ordered_input_shapes"}:
        raise KernelShapeResolutionError(
            "kernel signature must contain only kernel_name and ordered_input_shapes"
        )
    kernel_name = str(signature["kernel_name"])
    shapes = signature["ordered_input_shapes"]
    schema = _shape_schema(shapes)
    query = _flatten(shapes)
    groups = manifest.get("groups")
    if not isinstance(groups, list):
        raise KernelShapeResolutionError("kernel model groups must be an array")
    duration_field = f"{estimator}_duration_us"
    if latency_context is not None and (
        not isinstance(latency_context, dict) or not latency_context
    ):
        raise KernelShapeResolutionError(
            "kernel latency context must be a non-empty object"
        )
    candidates = [
        group
        for group in groups
        if isinstance(group, dict)
        and isinstance(group.get("signature"), dict)
        and group["signature"].get("kernel_name") == kernel_name
        and _shape_schema(group["signature"].get("ordered_input_shapes")) == schema
    ]
    exact = [
        group
        for group in candidates
        if group["signature"]["ordered_input_shapes"] == shapes
    ]
    if len(exact) > 1:
        raise KernelShapeResolutionError("duplicate exact kernel-shape group")
    if exact:
        group = exact[0]
        method = "exact_kernel_shape"
        conditioning = group.get("duration_conditioning")
        if latency_context is not None and conditioning is None:
            raise KernelShapeResolutionError(
                "kernel latency context requires conditioned model evidence"
            )
        if conditioning is not None:
            if (
                not isinstance(conditioning, dict)
                or conditioning.get("method") != "exact_adapter_latency_context_v1"
                or conditioning.get("selection") != "exact_only"
                or not isinstance(conditioning.get("points"), list)
            ):
                raise KernelShapeResolutionError("invalid kernel duration conditioning")
            if not isinstance(latency_context, dict) or not latency_context:
                raise KernelShapeResolutionError("kernel latency context is required")
            matches = [
                point
                for point in conditioning["points"]
                if isinstance(point, dict)
                and point.get("latency_context") == latency_context
            ]
            if len(matches) != 1:
                raise KernelShapeResolutionError("missing exact kernel latency context")
            group = matches[0]
            method = "exact_kernel_shape_and_latency_context"
        if duration_field not in group:
            raise KernelShapeResolutionError(
                f"kernel model group does not contain {duration_field}"
            )
        return {
            "method": method,
            "duration_us": float(group[duration_field]),
            "confidence": group.get("confidence"),
            "source_kernel_shape_keys": [str(group.get("kernel_shape_key", ""))],
            "fraction": None,
        }

    if latency_context is not None:
        raise KernelShapeResolutionError(
            "kernel latency context requires an exact conditioned kernel shape"
        )
    interpolation = manifest.get("shape_interpolation", {})
    allowed = interpolation.get("kernel_names", []) if isinstance(interpolation, dict) else []
    if (
        not isinstance(interpolation, dict)
        or interpolation.get("method") != "collinear_ordered_input_shapes_linear_v1"
        or kernel_name not in allowed
    ):
        raise KernelShapeResolutionError("missing exact kernel shape")

    brackets: list[tuple[int, float, dict[str, Any], dict[str, Any]]] = []
    for index, first in enumerate(candidates):
        if duration_field not in first:
            continue
        first_vector = _flatten(first["signature"]["ordered_input_shapes"])
        for second in candidates[index + 1 :]:
            if duration_field not in second:
                continue
            second_vector = _flatten(second["signature"]["ordered_input_shapes"])
            fraction = _collinear_fraction(first_vector, query, second_vector)
            if fraction is None:
                continue
            span = sum(abs(right - left) for left, right in zip(first_vector, second_vector, strict=True))
            brackets.append((span, fraction, first, second))
    if not brackets:
        raise KernelShapeResolutionError("kernel shape is not inside a measured collinear bracket")
    brackets.sort(key=lambda item: (item[0], str(item[2].get("kernel_shape_key")), str(item[3].get("kernel_shape_key"))))
    narrowest = brackets[0][0]
    selected = [item for item in brackets if item[0] == narrowest]
    if len(selected) != 1:
        raise KernelShapeResolutionError("ambiguous measured collinear shape bracket")
    _, fraction, first, second = selected[0]
    duration = float(first[duration_field]) + fraction * (
        float(second[duration_field]) - float(first[duration_field])
    )
    return {
        "method": "collinear_ordered_input_shapes_linear_v1",
        "duration_us": duration,
        "confidence": (
            "measured" if first.get("confidence") == second.get("confidence") == "measured" else "low_confidence"
        ),
        "source_kernel_shape_keys": [
            str(first.get("kernel_shape_key", "")),
            str(second.get("kernel_shape_key", "")),
        ],
        "fraction": fraction,
        "bounds": [
            first["signature"]["ordered_input_shapes"],
            second["signature"]["ordered_input_shapes"],
        ],
    }
