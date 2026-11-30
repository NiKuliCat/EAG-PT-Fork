// VS Code include fix: https://discuss.pytorch.org/t/how-to-include-torch-extension-h-correctly/182882/3
#include <torch/extension.h>

#include "header/SampleRenderer.h"

// https://docs.pytorch.org/tutorials/advanced/cpp_extension.html
// The torch extension build will define `TORCH_EXTENSION_NAME` as the name you
// give your extension in the `setup.py` script.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
  using pybind11::arg;
  pybind11::class_<osc::SampleRenderer>(m, "SampleRenderer")
      .def(pybind11::init<>())
      .def("buildAccel", &osc::SampleRenderer::buildAccel)
      .def("setPbrLambertShading", &osc::SampleRenderer::setPbrLambertShading)
      .def("setKitchenWindowClip", &osc::SampleRenderer::setKitchenWindowClip)
      .def("setPrimaryHitRecorder", &osc::SampleRenderer::setPrimaryHitRecorder)
      .def("nobounce", &osc::SampleRenderer::nobounce)
      .def("materialpass", &osc::SampleRenderer::materialpass)
      .def("materialpass_backward", &osc::SampleRenderer::materialpass_backward)
      .def("singlebounce", &osc::SampleRenderer::singlebounce,
           arg("height"), arg("width"), arg("spp"),
           arg("ptr_surfels_positions"), arg("ptr_surfels_scales"),
           arg("ptr_surfels_quaternions"), arg("ptr_surfels_opacities"),
           arg("ptr_surfels_radiances"), arg("ptr_surfels_emissives"),
           arg("ptr_surfels_albedos"), arg("ptr_surfels_roughnesses"),
           arg("ptr_surfels_metallics"), arg("ptr_rays_origins"),
           arg("ptr_rays_directions"), arg("ptr_pixels_albedos"),
           arg("ptr_pixels_rendering_radiances"),
           arg("ptr_d_pixels_rendering_radiances_d_P"), arg("fixed_proposal") = false)
      .def("pathtracing", &osc::SampleRenderer::pathtracing)
      .def("nobounce_backward", &osc::SampleRenderer::nobounce_backward)
      .def("singlebounce_backward", &osc::SampleRenderer::singlebounce_backward,
           arg("height"), arg("width"), arg("ptr_surfels_positions"),
           arg("ptr_surfels_scales"), arg("ptr_surfels_quaternions"),
           arg("ptr_surfels_opacities"), arg("ptr_surfels_radiances"),
           arg("ptr_surfels_emissives"), arg("ptr_surfels_albedos"),
           arg("ptr_rays_origins"), arg("ptr_rays_directions"),
           arg("ptr_pixels_albedos"), arg("ptr_pixels_rendering_radiances"),
           arg("ptr_d_pixels_rendering_radiances_d_P"),
           arg("ptr_d_L_d_pixels_rendering_radiances"), arg("ptr_d_L_d_surfels_albedos"),
           arg("fixed_proposal") = false, arg("ptr_d_L_d_surfels_roughnesses") = uintptr_t{0},
           arg("ptr_d_L_d_surfels_metallics") = uintptr_t{0});
}
