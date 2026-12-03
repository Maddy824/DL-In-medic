import numpy as np
import pytest

from augmentation import LightingAugmentor, SurfaceNormalEstimator


def test_flat_surface_is_unchanged_under_frontal_light():
    image = np.full((32, 64, 3), (64, 128, 192), dtype=np.uint8)
    normals = SurfaceNormalEstimator.estimate(image)
    shaded = LightingAugmentor.apply(image, normals, np.array([0, 0, 1]))

    np.testing.assert_array_equal(shaded, image)


@pytest.mark.parametrize("axis", [0, 1])
def test_gentle_ramp_retains_brightness_under_frontal_light(axis):
    # One grayscale level per pixel, with an original mean of 111.5.
    gray = np.tile(np.arange(48, 176, dtype=np.uint8), (32, 1))
    if axis == 0:
        gray = gray.T
    image = np.repeat(gray[..., None], 3, axis=2)
    normals = SurfaceNormalEstimator.estimate(image)
    shaded = LightingAugmentor.apply(image, normals, np.array([0, 0, 1]))

    np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1)
    assert shaded.mean() > 0.9 * image.mean()


def test_edge_retains_relief_and_responds_to_light_direction():
    image = np.full((32, 64, 3), 64, dtype=np.uint8)
    image[:, 32:] = 192
    normals = SurfaceNormalEstimator.estimate(image)

    frontal = LightingAugmentor.apply(image, normals, np.array([0, 0, 1]))
    left = LightingAugmentor.apply(image, normals, np.array([-1, 0, 1]))
    right = LightingAugmentor.apply(image, normals, np.array([1, 0, 1]))

    # Flat regions retain their brightness; the bright side of the edge
    # has visible shading, and is brighter when lit from its normal's side.
    assert frontal[:, 48:].mean() == 192
    assert frontal[:, 32:34].mean() < 182
    assert left[:, 32:34].mean() > right[:, 32:34].mean() + 30
    np.testing.assert_array_equal(left[:, 48:], right[:, 48:])
