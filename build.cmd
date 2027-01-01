@echo off
rem Build everything and run the offline tests. Needs Rust with the MSVC toolchain.
setlocal
cd /d "%~dp0"
where cargo >nul 2>nul
if errorlevel 1 (
    echo Rust is required: https://rustup.rs
    exit /b 1
)
cargo build --release || exit /b 1
cargo test --release --quiet || exit /b 1

rem The Vulkan loader finds the driver through this file.
> target\release\hsw_vulkan.json echo { "file_format_version": "1.0.0", "ICD": { "library_path": ".\\hsw_vulkan.dll", "api_version": "1.0.0" } }

target\release\compiler_test.exe 2000 || exit /b 1

powershell -NoProfile -ExecutionPolicy Bypass -File tools\build-shaders.ps1
if errorlevel 3 exit /b 0
if errorlevel 1 exit /b 1
target\release\spirv_test.exe || exit /b 1
target\release\fuzz_test.exe 20000 || exit /b 1
