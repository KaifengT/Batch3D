@echo off
setlocal
if exist "%~dp0dist\Batch3D\batch3d-desktop.exe" (
    "%~dp0dist\Batch3D\batch3d-desktop.exe" %*
    exit /b
)
if not defined BATCH3D_PYTHON if exist "%~dp0desktop\.venv\Scripts\python.exe" set "BATCH3D_PYTHON=%~dp0desktop\.venv\Scripts\python.exe"
cargo run --locked --manifest-path "%~dp0desktop\Cargo.toml" -- %*
