@echo off
rem Build Sascha Willems' headless Vulkan examples (MIT) into build\examples, to
rem run programs this project did not write on the driver. Needs the loader from
rem tools\build-loader.cmd. Nothing is installed outside this folder.
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR exit /b 1
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0.." || exit /b 1

set "SRC=third_party\sascha-examples"
if not exist %SRC% (
    git clone -q --filter=blob:none --no-checkout https://github.com/SaschaWillems/Vulkan.git %SRC% || exit /b 1
    git -C %SRC% sparse-checkout set --no-cone /examples/renderheadless/ /examples/computeheadless/ /base/ /shaders/glsl/renderheadless/ /shaders/glsl/computeheadless/ /LICENSE.md || exit /b 1
    git -C %SRC% -c advice.detachedHead=false checkout -q f225e45 || exit /b 1
)
if not exist third_party\glm git -c advice.detachedHead=false clone -q --depth 1 --branch 1.0.1 https://github.com/g-truc/glm.git third_party\glm || exit /b 1

if not exist build\examples mkdir build\examples
for %%e in (renderheadless computeheadless) do (
    cl /nologo /std:c++20 /O2 /EHsc /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS ^
       /DVK_EXAMPLE_SHADERS_DIR=\"third_party/sascha-examples/shaders/\" ^
       /Ithird_party\Vulkan-Headers\include /Ithird_party\glm /I%SRC%\base ^
       %SRC%\examples\%%e\%%e.cpp %SRC%\base\VulkanTools.cpp ^
       /Fobuild\examples\ /Febuild\examples\%%e.exe ^
       /link third_party\build-loader\loader\vulkan-1.lib user32.lib || exit /b 1
)
