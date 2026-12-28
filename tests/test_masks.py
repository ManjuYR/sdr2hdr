import unittest

import numpy as np

from sdr2hdr.constants import LUMA_B, LUMA_G, LUMA_R
from sdr2hdr.masks import (
    apply_near_white_rolloff,
    build_ai_gate,
    compute_adaptive_highlight_boost,
    compute_chroma,
    compute_luma,
    estimate_clipped_white_mask,
    estimate_high_chroma_mask,
    estimate_memory_color_mask,
    estimate_noise_mask,
    estimate_skin_mask,
    estimate_sky_mask,
    estimate_specular_mask,
    estimate_subtitle_mask,
    estimate_subtitle_mask_fast,
    limit_ai_highlight_expansion,
)


class ConstantsTests(unittest.TestCase):
    def test_luma_coefficients_sum_to_one(self) -> None:
        self.assertAlmostEqual(LUMA_R + LUMA_G + LUMA_B, 1.0, places=4)

    def test_compute_luma_uses_constants(self) -> None:
        frame = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
        self.assertAlmostEqual(compute_luma(frame).item(), LUMA_R, places=4)

    def test_compute_chroma_neutral(self) -> None:
        frame = np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32)
        self.assertAlmostEqual(compute_chroma(frame).item(), 0.0, places=6)

    def test_compute_chroma_saturated(self) -> None:
        frame = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
        self.assertAlmostEqual(compute_chroma(frame).item(), 1.0, places=6)


class ProtectionTests(unittest.TestCase):
    def test_subtitle_threshold_uses_the_source_depth_and_lower_band(self):
        # Both 16-bit patches round to 209 in 8 bits. The brighter one
        # should cross the 0.82 threshold without also protecting the other.
        bgr = np.zeros((100, 192, 3), np.uint16)
        bgr[10:20, 20:50] = 65535
        bgr[82:92, 20:50] = round(0.8204 * 65535)
        bgr[82:92, 80:110] = round(0.8196 * 65535)
        bgr[82:92, 140:170] = (0, 65535, 65535)
        for detect in (estimate_subtitle_mask, estimate_subtitle_mask_fast):
            result = detect(bgr, np.zeros(bgr.shape[:2], np.float32))
            self.assertGreater(result[80:, :60].max(), 0.9)
            self.assertEqual(result[:65].max(), 0)
            self.assertEqual(result[:, 70:].max(), 0)

    def test_protection_selects_skin_foliage_sky_and_neutral_whites(self):
        colors = np.array([[.60, .36, .22], [.12, .55, .08], [.08, .30, .80], [1, 1, 1]], np.float32)
        rgb = np.tile(colors, (8, 1, 1))
        y = compute_luma(rgb)
        skin = estimate_skin_mask(rgb)
        self.assertEqual(skin[0, 0], 1)
        self.assertEqual(skin[0, 3], 0)
        memory = estimate_memory_color_mask(rgb, y)
        self.assertGreater(memory[0, 1], 0.8)
        sky = estimate_sky_mask(rgb)
        self.assertGreater(sky[0, 2], 0.9)
        self.assertEqual(sky[-1, 2], 0)
        vivid = estimate_high_chroma_mask(rgb, y)
        self.assertGreater(vivid[0, 2], vivid[0, 3])
        specular = estimate_specular_mask(rgb, y)
        self.assertGreater(specular[0, 3], 0.99)
        clipped = estimate_clipped_white_mask(rgb, y, detail_base=y)
        self.assertGreater(clipped[0, 3], 0.99)
        zero = np.zeros_like(y)
        gate = build_ai_gate(skin, zero, zero, clipped, vivid, memory, zero)
        self.assertLess(gate[0, 0], 0.1)
        self.assertLess(gate[0, 3], 0.1)
        limited = limit_ai_highlight_expansion(np.ones_like(y), y, clipped, np.ones_like(y))
        self.assertLess(limited[0, 3], limited[0, 0])

    def test_noise_mask_targets_dark_residuals_only(self):
        y = np.array([[0.05, 0.05, 0.8]], np.float32)
        noise = estimate_noise_mask(y, 0.2, blur=np.array([[0.05, 0.01, 0.76]], np.float32))
        self.assertEqual(noise[0, 0], 0)
        self.assertGreater(noise[0, 1], 0.5)
        self.assertEqual(noise[0, 2], 0)


class MaskImportTests(unittest.TestCase):
    """Verify masks are accessible from both masks and core modules."""

    def test_import_from_core_backward_compat(self) -> None:
        from sdr2hdr.core import estimate_skin_mask as skin_from_core
        from sdr2hdr.masks import estimate_skin_mask as skin_from_masks

        self.assertIs(skin_from_core, skin_from_masks)

    def test_import_build_ai_gate_from_core(self) -> None:
        from sdr2hdr.core import build_ai_gate as gate_from_core
        from sdr2hdr.masks import build_ai_gate as gate_from_masks

        self.assertIs(gate_from_core, gate_from_masks)


class NearWhiteRolloffTests(unittest.TestCase):
    def test_zero_strength_returns_ones(self) -> None:
        luma = np.array([0.5, 0.8, 0.95], dtype=np.float32)
        result = apply_near_white_rolloff(luma, 0.78, 0.0)
        np.testing.assert_array_equal(result, np.ones_like(luma))

    def test_rolloff_increases_with_luma(self) -> None:
        luma = np.array([0.7, 0.85, 0.95], dtype=np.float32)
        result = apply_near_white_rolloff(luma, 0.78, 0.6)
        self.assertGreater(result[0], result[1])
        self.assertGreater(result[1], result[2])


class AdaptiveHighlightTests(unittest.TestCase):
    def test_clipped_white_reduces_boost(self) -> None:
        base = compute_adaptive_highlight_boost(1.2, 0.0, 0.0, 0.0, 0.0, 0.5, 1.5)
        with_clip = compute_adaptive_highlight_boost(1.2, 0.5, 0.0, 0.0, 0.0, 0.5, 1.5)
        self.assertLess(with_clip, base)

    def test_specular_increases_boost(self) -> None:
        base = compute_adaptive_highlight_boost(1.2, 0.0, 0.0, 0.0, 0.0, 0.5, 1.5)
        with_spec = compute_adaptive_highlight_boost(1.2, 0.0, 0.0, 0.5, 0.0, 0.5, 1.5)
        self.assertGreater(with_spec, base)


if __name__ == "__main__":
    unittest.main()
