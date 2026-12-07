# Optional Batch3D OptiX backend dependencies

The renderer source in this directory is Batch3D code. The following external tools and SDKs are used to build or run the optional backend. Their license terms remain applicable to their respective components.

- **NVIDIA OptiX SDK 9.0**. External headers are required to build the backend. The NVIDIA display driver supplies the OptiX runtime. See the [OptiX SDK](https://developer.nvidia.com/designworks/optix/download) and its license.
- **NVIDIA CUDA Toolkit**. The backend uses the CUDA compiler, headers and Driver API import library. The baseline is CUDA 12.8.1. Batch3D ships the generated PTX and loads the CUDA Driver API from the installed NVIDIA display driver. See the [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/).
- **Microsoft Visual C++**. The Windows backend uses the MSVC runtime. Microsoft’s redistribution terms apply to the runtime DLLs supplied in the portable build.
