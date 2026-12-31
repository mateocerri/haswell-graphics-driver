@echo off
rem Build the two research tools that observe Intel's driver, into build\.
rem They are not part of the driver.
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo Visual Studio 2022 or its Build Tools with C++ is required.
    exit /b 1
)
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist "%~dp0..\..\build" mkdir "%~dp0..\..\build"
cd /d "%~dp0..\..\build" || exit /b 1
cl /nologo /W3 /O2 /D_CRT_SECURE_NO_WARNINGS ..\tools\research\probe.c gdi32.lib || exit /b 1
cl /nologo /W3 /O2 /EHsc /D_CRT_SECURE_NO_WARNINGS ..\tools\research\capture.cpp d3d12.lib d3dcompiler.lib || exit /b 1
