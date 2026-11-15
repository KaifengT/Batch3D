# Optional Batch3D OptiX backend dependencies

The renderer source in this directory is Batch3D code. The following external tools and SDKs are used to build or run the optional backend. Their license terms remain applicable to their respective components.

- **NVIDIA OptiX SDK 9.0**: downloaded separately from NVIDIA and used via external headers during compilation. NVIDIA SDK headers, samples, documentation, and SDK libraries are not vendored or copied into this repository's renderer source or optional deployment folder. The NVIDIA display driver supplies the OptiX runtime. Consult the OptiX SDK license included in your NVIDIA SDK installation and https://developer.nvidia.com/designworks/optix/download.
- **NVIDIA CUDA Toolkit**: external compiler, headers, and the CUDA Driver API import library are build dependencies. The baseline is CUDA 12.8.1; the implementation was also built and tested with CUDA 12.9.86. The generated Batch3D PTX is shipped with the Batch3D extension. The extension uses the CUDA Driver API and does not redistribute or link to the CUDA runtime library (cudart). The installed NVIDIA display driver provides nvcuda.dll. Consult https://docs.nvidia.com/cuda/eula/.
- **pybind11 2.13.6**: a header-only C++/Python binding library, licensed under the BSD 3-Clause license below. Its bindings are compiled into the optional extension.
- **CPython 3.10**: the extension targets the existing Batch3D Python 3.10 x64 runtime and uses its C API. CPython is distributed under the Python Software Foundation License; see https://docs.python.org/3.10/license.html. Packaging the Python interpreter is handled by the existing application distribution.
- **Microsoft Visual C++**: the extension is built with the existing MSVC toolchain and uses its standard runtime. Any redistributable runtime is governed by Microsoft's distribution terms; it is not bundled by this directory's build script.

## pybind11 BSD 3-Clause license

Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Please also refer to the file .github/CONTRIBUTING.md, which clarifies licensing of
external contributions to this project including patches, pull requests, etc.
