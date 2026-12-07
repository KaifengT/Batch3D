"""Parse source mesh materials and validate desktop RT overrides."""
from collections.abc import Mapping
import math

import numpy as np


_MATERIAL_RANGES = {
    "transmission": (0.0, 1.0), "ior": (1.0, 3.0),
    "roughness": (0.0, 1.0), "metallic": (0.0, 1.0), "glossiness": (0.0, 1.0),
    "emission_strength": (0.0, float(np.finfo(np.float32).max)),
}


def validate_material(value):
    """Validate RT-only overrides; both color fields use sRGB RGB in [0, 1]."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("rt_material must be a mapping or None")
    unknown = set(value) - (set(_MATERIAL_RANGES) | {"base_color", "emission_color"})
    if unknown:
        raise ValueError("Unknown rt_material fields: " + ", ".join(sorted(unknown)))
    result = {}
    for key, item in value.items():
        if key in ("base_color", "emission_color"):
            if isinstance(item, (str, bytes)):
                raise TypeError(f"rt_material.{key} must contain three numeric sRGB values")
            color = np.asarray(item, dtype=object)
            if color.ndim != 1 or len(color) != 3:
                raise ValueError(f"rt_material.{key} must contain three sRGB values")
            channels = []
            for channel in color:
                if isinstance(channel, (bool, np.bool_, str, bytes)) or not np.isscalar(channel):
                    raise TypeError(f"rt_material.{key} channels must be numbers")
                number = float(channel)
                if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                    raise ValueError(f"rt_material.{key} channels must be between 0 and 1")
                channels.append(number)
            result[key] = channels
            continue
        if isinstance(item, (bool, np.bool_, str, bytes)) or not np.isscalar(item):
            raise TypeError(f"rt_material.{key} must be a number")
        number = float(item)
        low, high = _MATERIAL_RANGES[key]
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"rt_material.{key} must be between {low:g} and {high:g}")
        result[key] = number
    return result


def srgb_to_linear(value):
    value = np.clip(np.asarray(value, dtype=np.float32), 0.0, 1.0)
    return np.where(value <= 0.04045, value / 12.92,
                    ((value + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _rgba(value, default=(1, 1, 1, 1)):
    if value is None:
        value = np.asarray(default, dtype=np.float32)
    original = np.asarray(value)
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if len(array) not in (3, 4) or not np.all(np.isfinite(array)):
        raise ValueError("Material color must contain three or four finite values")
    # Trimesh stores canonical glTF factors as uint8. Keep the factor in its
    # original linear space rather than using the raster display conversion.
    if np.issubdtype(original.dtype, np.integer) or np.max(array) > 1:
        array = array / 255.0
    if len(array) == 3:
        array = np.append(array, 1.0)
    return np.clip(array, 0.0, 1.0).astype(np.float32)


def _texture(image):
    if image is None:
        return None
    if hasattr(image, "convert"):
        data = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    else:
        data = np.asarray(image)
        if data.ndim == 2:
            data = np.repeat(data[..., None], 3, axis=2)
        if data.ndim != 3 or data.shape[-1] not in (1, 2, 3, 4):
            raise ValueError("Texture must be an H x W x 1/2/3/4 image")
        if data.dtype != np.uint8:
            data = np.clip(data * (255 if np.max(data, initial=0) <= 1 else 1),
                           0, 255).astype(np.uint8)
        if data.shape[-1] == 1:
            data = np.repeat(data, 3, axis=2)
        elif data.shape[-1] == 2:
            data = np.concatenate((np.repeat(data[..., :1], 3, axis=2),
                                   data[..., 1:2]), axis=2)
        if data.shape[-1] == 3:
            data = np.concatenate((data, np.full((*data.shape[:2], 1), 255,
                                                  dtype=np.uint8)), axis=2)
    # Texture views retain the source image row order.
    return data


def material_for_mesh(source, uv, colors):
    """Decode linear factors and texture images from a trimesh material."""
    is_pbr = source is not None and hasattr(source, "baseColorFactor")
    base = np.ones(4, dtype=np.float32)
    metallic, roughness = 0.0, 0.5
    base_texture = mr_texture = None
    emission_color = np.zeros(3, dtype=np.float32)
    emission_strength = 1.0
    emission_texture = None
    double_sided = False
    alpha_mode = None
    cutoff = 0.5
    if is_pbr:
        base = _rgba(getattr(source, "baseColorFactor", None))
        # glTF emissiveFactor is linear, unlike its sRGB emissiveTexture.
        # Keep strength separate so HDR emission is never clipped as a color.
        factor = getattr(source, "emissiveFactor", None)
        if factor is not None:
            emission_color = np.asarray(factor, dtype=np.float32).reshape(-1)
            if (len(emission_color) != 3 or not np.all(np.isfinite(emission_color))
                    or np.any(emission_color < 0) or np.any(emission_color > 1)):
                raise ValueError("emissiveFactor must contain three linear values between 0 and 1")
            emission_color = emission_color.copy()
        strength = getattr(source, "emissiveStrength", None)
        if strength is not None:
            emission_strength = validate_material({"emission_strength": strength})["emission_strength"]
        double_sided = bool(getattr(source, "doubleSided", False))
        metallic_value = getattr(source, "metallicFactor", None)
        roughness_value = getattr(source, "roughnessFactor", None)
        metallic = float(1.0 if metallic_value is None else metallic_value)
        roughness = float(1.0 if roughness_value is None else roughness_value)
        if uv is not None:
            base_texture = _texture(getattr(source, "baseColorTexture", None))
            mr_texture = _texture(getattr(source, "metallicRoughnessTexture", None))
            emission_texture = _texture(getattr(source, "emissiveTexture", None))
        alpha_mode = getattr(source, "alphaMode", None)
        cutoff_value = getattr(source, "alphaCutoff", None)
        cutoff = float(0.5 if cutoff_value is None else cutoff_value)
    elif source is not None:
        base = _rgba(getattr(source, "diffuse", None))
        base[:3] = srgb_to_linear(base[:3])
        if uv is not None:
            base_texture = _texture(getattr(source, "image", None))
        glossiness = getattr(source, "glossiness", None)
        if glossiness is not None:
            roughness = float(np.clip(math.sqrt(2.0 / (float(glossiness) + 2.0)),
                                      0.0, 1.0))
    result = {
        "base_color": base,
        "metallic": float(np.clip(metallic, 0.0, 1.0)),
        "roughness": float(np.clip(roughness, 0.0, 1.0)),
        "transmission": 0.0,
        "ior": 1.5,
        "cutoff": float(np.clip(cutoff, 0.0, 1.0)),
        "alpha_cutoff": float(np.clip(cutoff, 0.0, 1.0)),
        "base_color_texture": base_texture,
        "metallic_roughness_texture": mr_texture,
        "emission_color": emission_color,
        "emission_strength": emission_strength,
        "emission_texture": emission_texture,
        "double_sided": double_sided,
    }
    vertex_transparent = (colors is not None and np.asarray(colors).shape[-1] == 4
                          and np.any(np.asarray(colors)[..., 3] < 1.0))
    image_transparent = (base_texture is not None
                         and np.any(base_texture[..., 3] < 255))
    if alpha_mode is None:
        alpha_mode = "BLEND" if (base[3] < 1.0 or vertex_transparent
                                or image_transparent) else "OPAQUE"
    result["alpha_mode"] = str(alpha_mode).upper()
    if result["alpha_mode"] not in ("OPAQUE", "MASK", "BLEND"):
        raise ValueError("Unsupported alpha mode: " + result["alpha_mode"])
    return result
