# Download the build dependencies into third_party\. Nothing is installed.
$ErrorActionPreference = 'Stop'
$dir = Join-Path (Split-Path $PSScriptRoot) 'third_party'
New-Item -ItemType Directory -Force $dir | Out-Null

$sdk = 'vulkan-sdk-1.4.370.0'
foreach ($repo in 'SPIRV-Headers', 'Vulkan-Headers') {
    if (-not (Test-Path "$dir\$repo")) {
        git -c advice.detachedHead=false clone -q --depth 1 --branch $sdk "https://github.com/KhronosGroup/$repo.git" "$dir\$repo"
        if ($LASTEXITCODE) { throw "clone of $repo failed" }
    }
}

# glslang turns the test shaders into SPIR-V.
if (-not (Test-Path "$dir\glslang\bin\glslang.exe")) {
    $zip = "$dir\glslang.zip"
    Invoke-WebRequest 'https://github.com/KhronosGroup/glslang/releases/download/16.7.0/glslang-16.7.0-windows-x86_64-release.zip' -OutFile $zip
    $sha = '33AC52645145FE2F31F4D7BD451D9B5B8843A38D43EFB8945AAB49CC9FE28AE1'
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sha) { Remove-Item $zip; throw 'glslang checksum mismatch' }
    Expand-Archive $zip "$dir\glslang"
    Remove-Item $zip
}
'dependencies ready'
