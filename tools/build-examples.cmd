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
    git -C %SRC% sparse-checkout set --no-cone /examples/renderheadless/ /examples/computeheadless/ /examples/triangle/ /base/ /external/imgui/ /external/ktx/include/ /shaders/glsl/renderheadless/ /shaders/glsl/computeheadless/ /shaders/glsl/triangle/ /LICENSE.md || exit /b 1
    git -C %SRC% -c advice.detachedHead=false checkout -q f225e45 || exit /b 1
)
rem the triangle example only checks that this folder is there
if not exist %SRC%\assets mkdir %SRC%\assets || exit /b 1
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
rem Windowed triangle: base framework plus Dear ImGui (overlay) and KTX headers. Not run here: it needs the GPU.
cl /nologo /std:c++20 /O2 /EHsc /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /DVK_USE_PLATFORM_WIN32_KHR ^
   /DVK_EXAMPLE_SHADERS_DIR=\"third_party/sascha-examples/shaders/\" ^
   /Ithird_party\Vulkan-Headers\include /Ithird_party\glm /I%SRC%\base /I%SRC%\external\ktx\include ^
   %SRC%\examples\triangle\triangle.cpp ^
   %SRC%\base\vulkanexamplebase.cpp %SRC%\base\VulkanBuffer.cpp %SRC%\base\VulkanDebug.cpp ^
   %SRC%\base\VulkanDevice.cpp %SRC%\base\VulkanSwapChain.cpp %SRC%\base\VulkanTools.cpp ^
   %SRC%\base\VulkanUIOverlay.cpp ^
   %SRC%\external\imgui\imgui.cpp %SRC%\external\imgui\imgui_draw.cpp %SRC%\external\imgui\imgui_widgets.cpp ^
   /Fobuild\examples\ /Febuild\examples\triangle.exe ^
   /link third_party\build-loader\loader\vulkan-1.lib user32.lib gdi32.lib shcore.lib || exit /b 1
