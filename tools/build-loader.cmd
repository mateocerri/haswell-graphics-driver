@echo off
rem Build the Khronos Vulkan loader into third_party\, to test the driver the way
rem an application reaches it. Nothing is installed outside this folder.
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR exit /b 1
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0..\third_party" || exit /b 1

if not exist Vulkan-Loader git -c advice.detachedHead=false clone -q --depth 1 --branch vulkan-sdk-1.4.370.0 https://github.com/KhronosGroup/Vulkan-Loader.git || exit /b 1
cmake -S Vulkan-Headers -B build-headers -G Ninja -DCMAKE_INSTALL_PREFIX="%CD%\prefix" >nul || exit /b 1
cmake --install build-headers >nul || exit /b 1
cmake -S Vulkan-Loader -B build-loader -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="%CD%\prefix" -DBUILD_TESTS=OFF || exit /b 1
cmake --build build-loader || exit /b 1
