@echo off
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" echo Visual Studio 2022 or its Build Tools with C++ is required. & exit /b 1
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR echo No Visual C++ x64 toolset found. & exit /b 1
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
if not exist build mkdir build
set "CFLAGS=/nologo /W3 /O2 /D_CRT_SECURE_NO_WARNINGS /Fo:build\\"
cl %CFLAGS% /Fe:build\probe.exe src\kmt\probe.c gdi32.lib || exit /b 1
cl %CFLAGS% /EHsc /Fe:build\capture.exe tools\capture.cpp d3d12.lib d3dcompiler.lib || exit /b 1
set "HAL=src\kmt\hsw_kmt.c src\kmt\snapshot.c"
cl %CFLAGS% /Fe:build\replay.exe src\kmt\replay.c %HAL% gdi32.lib || exit /b 1
cl %CFLAGS% /Fe:build\draw.exe src\kmt\draw.c src\kmt\hsw_kmt.c src\hw\gen75\render.c gdi32.lib || exit /b 1
cl %CFLAGS% /Fe:build\compute.exe src\kmt\compute_test.c src\kmt\hsw_kmt.c src\hw\gen75\compute.c src\hw\gen75\codegen.c gdi32.lib || exit /b 1
cl %CFLAGS% /Fe:build\eu_test.exe tests\eu_test.c || exit /b 1
build\eu_test.exe || exit /b 1
cl %CFLAGS% /Fe:build\compiler_test.exe tests\compiler_test.c src\kmt\hsw_kmt.c src\hw\gen75\compute.c src\hw\gen75\codegen.c gdi32.lib || exit /b 1
build\compiler_test.exe 2000 || exit /b 1
