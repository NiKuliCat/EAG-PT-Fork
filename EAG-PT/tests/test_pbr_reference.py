import math
import pathlib
import sys
import unittest


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from libraries.pbr_reference import (  # noqa: E402
    build_emitter_cdf,
    cosine_hemisphere_pdf,
    disney_brdf_material_partials,
    disney_f0_kd,
    disney_mixture_pdf,
    eval_disney_brdf,
    ggx_reflection_pdf,
    power_heuristic,
    shadow_transmittance,
)


class PbrReferenceTests(unittest.TestCase):
    def test_metallic_endpoints(self):
        basecolor = (0.8, 0.3, 0.1)
        self.assertEqual(disney_f0_kd(basecolor, 0.0), ((0.04,) * 3, basecolor))
        self.assertEqual(disney_f0_kd(basecolor, 1.0), (basecolor, (0.0,) * 3))

    def test_roughness_boundaries_are_finite_and_nonnegative(self):
        for roughness in (0.0, 0.02, 1.0):
            value = eval_disney_brdf(
                (0.0, 0.0, 1.0),
                (0.3, 0.0, math.sqrt(0.91)),
                (0.0, 0.0, 1.0),
                (0.7, 0.5, 0.2),
                0.4,
                roughness,
            )
            self.assertTrue(all(math.isfinite(channel) for channel in value))
            self.assertTrue(all(channel >= 0.0 for channel in value))

    def test_fixed_singlebounce_material_partials_match_central_differences(self):
        normal = (0.0, 0.0, 1.0)
        wo = (-0.2, 0.3, math.sqrt(0.87))
        samples = (
            ((0.2, -0.35, math.sqrt(0.8375)), (1.4, 0.3, 0.6), 0.21),
            ((-0.45, 0.15, math.sqrt(0.775)), (0.2, 1.8, 0.4), 0.27),
        )

        def render(parameters):
            reflected = [0.0, 0.0, 0.0]
            for wi, incident, pdf in samples:
                brdf = eval_disney_brdf(normal, wi, wo, parameters[:3], *parameters[3:])
                for channel in range(3):
                    reflected[channel] += brdf[channel] * incident[channel] * wi[2] / pdf
            return reflected

        for metallic, roughness in ((0.1, 0.08), (0.55, 0.35), (0.91, 0.75)):
            parameters = (0.7, 0.22, 0.48, metallic, roughness)
            jacobian = [[0.0] * 3 for _ in parameters]
            for wi, incident, pdf in samples:
                color, rough, metal = disney_brdf_material_partials(
                    normal, wi, wo, parameters[:3], metallic, roughness
                )
                for channel in range(3):
                    weight = incident[channel] * wi[2] / pdf
                    jacobian[channel][channel] += color[channel] * weight
                    jacobian[3][channel] += metal[channel] * weight
                    jacobian[4][channel] += rough[channel] * weight

            step = 1.0e-6
            for axis, row in enumerate(jacobian):
                up, down = list(parameters), list(parameters)
                up[axis] += step
                down[axis] -= step
                for channel, (upper, lower) in enumerate(zip(render(up), render(down))):
                    with self.subTest(metallic=metallic, roughness=roughness, axis=axis, channel=channel):
                        self.assertAlmostEqual(row[channel], (upper - lower) / (2 * step), delta=1.0e-7)

    def test_roughness_partial_with_clamped_ggx_denominator(self):
        normal = (0.0, 0.0, 1.0)
        basecolor = (0.7, 0.22, 0.48)
        roughness = 0.025
        step = 1.0e-6
        _, analytic, _ = disney_brdf_material_partials(normal, normal, normal, basecolor, 0.4, roughness)
        upper = eval_disney_brdf(normal, normal, normal, basecolor, 0.4, roughness + step)
        lower = eval_disney_brdf(normal, normal, normal, basecolor, 0.4, roughness - step)
        for derivative, up, down in zip(analytic, upper, lower):
            self.assertTrue(math.isclose(derivative, (up - down) / (2 * step), rel_tol=1.0e-7))

    def test_material_partials_are_finite_at_material_boundaries(self):
        normal = (0.0, 0.0, 1.0)
        basecolor = (0.7, 0.22, 0.48)
        zero = (0.0, 0.0, 0.0)
        for metallic in (0.0, 1.0):
            for roughness in (0.0, 0.02, 1.0):
                with self.subTest(metallic=metallic, roughness=roughness):
                    color, rough, metal = disney_brdf_material_partials(
                        normal, normal, normal, basecolor, metallic, roughness
                    )
                    self.assertTrue(all(math.isfinite(value) for value in color))
                    self.assertEqual(rough, zero)
                    self.assertEqual(metal, zero)
        self.assertEqual(
            disney_brdf_material_partials(normal, (0.0, 0.0, -1.0), normal, basecolor, 0.5, 0.5),
            (zero, zero, zero),
        )

    def test_pdf_integrals(self):
        normal = (0.0, 0.0, 1.0)
        wo = normal
        basecolor = (0.6, 0.4, 0.2)
        # NDF sampling can reflect a tail below the surface. At low roughness
        # that rejected probability is small, so the valid-hemisphere integral
        # is the useful normalization regression for this sampler.
        roughness = 0.2
        steps_theta = 180
        steps_phi = 360
        integrals = [0.0, 0.0, 0.0]
        for theta_i in range(steps_theta):
            theta = (theta_i + 0.5) * (0.5 * math.pi / steps_theta)
            sin_theta = math.sin(theta)
            cos_theta = math.cos(theta)
            domega = sin_theta * (0.5 * math.pi / steps_theta) * (
                2.0 * math.pi / steps_phi
            )
            for phi_i in range(steps_phi):
                phi = (phi_i + 0.5) * (2.0 * math.pi / steps_phi)
                wi = (sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta)
                integrals[0] += cosine_hemisphere_pdf(normal, wi) * domega
                integrals[1] += ggx_reflection_pdf(normal, wi, wo, roughness) * domega
                integrals[2] += disney_mixture_pdf(
                    normal, wi, wo, basecolor, 0.2, roughness
                ) * domega
        self.assertAlmostEqual(integrals[0], 1.0, delta=2.0e-3)
        self.assertAlmostEqual(integrals[1], 1.0, delta=5.0e-3)
        self.assertAlmostEqual(integrals[2], 1.0, delta=5.0e-3)

    def test_power_heuristic_range(self):
        for a, b in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.2, 0.7)):
            value = power_heuristic(a, b)
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_hemisphere_energy_bound(self):
        normal = (0.0, 0.0, 1.0)
        wo = normal
        steps_theta = 160
        steps_phi = 320
        energy = [0.0, 0.0, 0.0]
        for theta_i in range(steps_theta):
            theta = (theta_i + 0.5) * (0.5 * math.pi / steps_theta)
            sin_theta = math.sin(theta)
            cos_theta = math.cos(theta)
            domega = sin_theta * (0.5 * math.pi / steps_theta) * (
                2.0 * math.pi / steps_phi
            )
            for phi_i in range(steps_phi):
                phi = (phi_i + 0.5) * (2.0 * math.pi / steps_phi)
                wi = (sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta)
                brdf = eval_disney_brdf(
                    normal, wi, wo, (0.8, 0.7, 0.6), 0.0, 0.4
                )
                for channel in range(3):
                    energy[channel] += brdf[channel] * cos_theta * domega
        self.assertLessEqual(max(energy), 1.05)

    def test_emitter_cdf_and_empty_distribution(self):
        pdf, cdf = build_emitter_cdf([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(pdf), 1.0)
        self.assertTrue(all(a <= b for a, b in zip(cdf, cdf[1:])))
        self.assertEqual(cdf[-1], 1.0)
        self.assertEqual(build_emitter_cdf([0.0, -1.0]), ([], []))

    def test_shadow_endpoint_exclusion_preserves_other_occluders(self):
        intersections = [(10, 0.2), (20, 0.3), (30, 0.4)]
        self.assertAlmostEqual(shadow_transmittance(intersections), 0.336)
        self.assertAlmostEqual(
            shadow_transmittance(intersections, source_surfel_id=10), 0.42
        )
        self.assertAlmostEqual(
            shadow_transmittance(
                intersections, source_surfel_id=10, target_surfel_id=30
            ),
            0.7,
        )


if __name__ == "__main__":
    unittest.main()
