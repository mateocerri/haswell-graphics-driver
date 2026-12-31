@echo off
rem Build a third-party Vulkan compute program, unmodified, to run on the driver:
rem github.com/Erkaman/vulkan_minimal_compute (MIT). Needs tools\build-loader.cmd.
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR exit /b 1
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0..\third_party" || exit /b 1

if not exist vulkan_minimal_compute git -c advice.detachedHead=false clone -q https://github.com/Erkaman/vulkan_minimal_compute.git || exit /b 1
git -C vulkan_minimal_compute -c advice.detachedHead=false checkout -q e82aa8e || exit /b 1
cd vulkan_minimal_compute || exit /b 1
cl /nologo /EHsc /O2 /DNDEBUG /I ..\Vulkan-Headers\include src\main.cpp src\lodepng.cpp ..\build-loader\loader\vulkan-1.lib /Fe:mandelbrot.exe || exit /b 1
del *.obj
