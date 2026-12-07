[简体中文](README_zh.md)

![image](assets/ui.png)

# Batch3D

Batch3D is a desktop viewer for local and remote 3D data. The desktop interface and OpenGL viewport are built in Rust, with optional OptiX path tracing on Windows with a supported NVIDIA GPU.

On Windows, run `run.bat` from this directory. The portable build includes Python for file loading, SFTP, script panels, and the interactive console. For a source build, follow the [desktop build and packaging instructions](desktop/README.md).

- [Python script panel example](example/example_15_rust_script_ui.py)
- [Viewport measurement example](example/example_16_rust_measure.py)
- [OptiX lighting and materials example](example/example_13_raytracing.py)

Batch3D is distributed under the [project license](LICENSE).
