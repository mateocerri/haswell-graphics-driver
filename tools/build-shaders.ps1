# Compile the test shaders to SPIR-V in build\shaders, with the glslang that
# tools\fetch-deps.ps1 downloads. Does nothing, and says so, without it.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$glslang = Join-Path $root 'third_party\glslang\bin\glslang.exe'
if (-not (Test-Path $glslang)) {
    Write-Host 'shaders skipped: run tools\fetch-deps.ps1 to test the SPIR-V front end'
    exit 3
}
$source = Join-Path $root 'tests\shaders'
$out = Join-Path $root 'build\shaders'
New-Item -ItemType Directory -Force $out | Out-Null

function Invoke-Glslang($name, $output, $defines, $kind = 'comp') {
    $target = Join-Path $out "$output.spv"
    & $glslang -V --quiet @defines (Join-Path $source "$name.$kind") -o $target
    if ($LASTEXITCODE) { throw "glslang failed on $output" }
}

foreach ($name in 'arithmetic', 'collatz', 'primes', 'grid', 'full', 'math', 'buffers', 'divide',
                  'shared', 'atomics', 'vectors', 'calls', 'matrices', 'switch', 'bits', 'functions', 'specialized', 'merged', 'constdiv') {
    Invoke-Glslang $name $name @()
}
Invoke-Glslang 'pixel' 'pixel' @() 'frag'
Invoke-Glslang 'screen' 'screen' @() 'vert'
Invoke-Glslang 'sample' 'sample' @() 'frag'
Invoke-Glslang 'shade' 'shade' @() 'frag'
Invoke-Glslang 'vertex' 'vertex' @() 'vert'
Invoke-Glslang 'triangle' 'triangle_vert' @() 'vert'
Invoke-Glslang 'triangle' 'triangle_frag' @() 'frag'
Invoke-Glslang 'triangle_flat' 'triangle_flat' @() 'frag'
Invoke-Glslang 'attribute' 'attribute_float' @() 'vert'
Invoke-Glslang 'attribute' 'attribute_uint' @('-DKIND=uvec4') 'vert'
Invoke-Glslang 'attribute' 'attribute_sint' @('-DKIND=ivec4') 'vert'
Invoke-Glslang 'attribute' 'attribute_frag' @() 'frag'
Invoke-Glslang 'attributes' 'attributes_vert' @() 'vert'
Invoke-Glslang 'lines' 'lines_vert' @() 'vert'
Invoke-Glslang 'lines' 'lines_frag' @() 'frag'
Invoke-Glslang 'quad' 'quad_vert' @() 'vert'
Invoke-Glslang 'quad' 'quad_near_vert' @('-DDEPTH=0.3') 'vert'
Invoke-Glslang 'quad' 'half_vert' @('-DHALF') 'vert'
Invoke-Glslang 'discard' 'discard_frag' @() 'frag'
Invoke-Glslang 'green' 'green_frag' @() 'frag'
Invoke-Glslang 'push' 'push_frag' @() 'frag'
Invoke-Glslang 'constants' 'constants_vert' @() 'vert'
Invoke-Glslang 'constants' 'constants_half_vert' @('-DHALF') 'vert'
Invoke-Glslang 'constants' 'constants_frag' @() 'frag'
Invoke-Glslang 'constants' 'constants_both_frag' @('-DPUSH') 'frag'
Invoke-Glslang 'targets' 'targets_frag' @() 'frag'
Invoke-Glslang 'targets' 'targets_cut_frag' @('-DCUT') 'frag'
Invoke-Glslang 'targets' 'targets_two_frag' @('-DTWO') 'frag'
Invoke-Glslang 'quad' 'back_vert' @('-DBACK') 'vert'
Invoke-Glslang 'quad' 'half_near_vert' @('-DHALF', '-DDEPTH=0.3') 'vert'
Invoke-Glslang 'solid' 'blue_frag' @('-DCOLOR=vec4(0.0, 0.0, 1.0, 0.0)') 'frag'
Invoke-Glslang 'solid' 'alpha_frag' @('-DCOLOR=vec4(0.0, 0.0, 0.0, 1.0)') 'frag'
foreach ($bit in 0..7) {
    Invoke-Glslang 'solid' "bit${bit}_frag" @("-DCOLOR=vec4($(1 -shl $bit).0, 0.0, 0.0, 0.0)") 'frag'
}
Invoke-Glslang 'derivative' 'derivative_frag' @() 'frag'
Invoke-Glslang 'textured' 'textured_vert' @() 'vert'
Invoke-Glslang 'textured' 'textured_frag' @() 'frag'
Invoke-Glslang 'textured' 'textured_bias_frag' @('-DBIAS=2.0') 'frag'
# the same shaders with workgroups large enough to need SIMD16
foreach ($name in 'bits', 'functions', 'switch', 'matrices', 'calls', 'vectors', 'shared', 'atomics', 'divide', 'math', 'collatz', 'merged', 'constdiv') {
    Invoke-Glslang $name "${name}_wide" @('-DSIZE=1024')
}
Invoke-Glslang 'shared' 'shared_one' @('-DSIZE=8')
Invoke-Glslang 'grid' 'grid_wide' @('-DLX=13u', '-DLY=9u', '-DLZ=7u')
