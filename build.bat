@echo off
setlocal

where cargo.exe >nul 2>&1
if errorlevel 1 (
    if not exist "%~dp0..\.build-tools\cargo\bin\cargo.exe" (
        echo Cargo was not found. Install the Rust MSVC toolchain or add Cargo to PATH.
        exit /b 1
    )
    if not defined CARGO_HOME set "CARGO_HOME=%~dp0..\.build-tools\cargo"
    if not defined RUSTUP_HOME set "RUSTUP_HOME=%~dp0..\.build-tools\rustup"
    set "PATH=%~dp0..\.build-tools\cargo\bin;%PATH%"
)

set "DESKTOP=%~dp0desktop"
set "PYTHON=%DESKTOP%\.venv\Scripts\python.exe"
set "OUTPUT=%~dp0dist\Batch3D"
if not exist "%PYTHON%" (
    echo Python environment was not found: "%PYTHON%"
    exit /b 1
)

cargo build --locked --release --package batch3d-desktop --manifest-path "%DESKTOP%\Cargo.toml" --target-dir "%DESKTOP%\target"
if not "%errorlevel%"=="0" exit /b %errorlevel%

set "OPTIX="
set "OPTIX_BUILD=%~dp0native\optix\build\rust-only"
if not exist "%OUTPUT%" if exist "%OPTIX_BUILD%\pathtracer.ptx" (
    if exist "%OPTIX_BUILD%\Release\batch3d_optix.dll" set "OPTIX=--with-optix"
    if exist "%OPTIX_BUILD%\batch3d_optix.dll" set "OPTIX=--with-optix"
)
"%PYTHON%" "%DESKTOP%\package.py" --update --output "%OUTPUT%" --executable "%DESKTOP%\target\release\batch3d-desktop.exe" %OPTIX%
if not "%errorlevel%"=="0" exit /b %errorlevel%

echo Built: "%OUTPUT%\batch3d-desktop.exe"
exit /b 0
