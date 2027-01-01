param(
    [string]$Config = "Release",
    [string]$BuildDir = "build",
    [switch]$RunTests,
    [switch]$Clean,
    [switch]$CheckLoc,
    [switch]$ConfigureOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    if ($Clean -and (Test-Path $BuildDir)) {
        Remove-Item -Recurse -Force $BuildDir
    }

    # Resolve MSVC + Windows SDK directly (avoids vcvars64/setvars batch bugs on VS 18)
    $VsRoot   = "C:\Program Files\Microsoft Visual Studio\18\Community"
    $MsvcVer  = (Get-ChildItem "$VsRoot\VC\Tools\MSVC" | Sort-Object Name -Descending | Select-Object -First 1).Name
    $MsvcRoot = "$VsRoot\VC\Tools\MSVC\$MsvcVer"
    $SdkRoot  = "C:\Program Files (x86)\Windows Kits\10"
    $SdkVer   = (Get-ChildItem "$SdkRoot\Include" | Where-Object { $_.Name -match '^10\.' } | Sort-Object Name -Descending | Select-Object -First 1).Name

    $env:INCLUDE = @(
        "$MsvcRoot\include",
        "$SdkRoot\Include\$SdkVer\ucrt",
        "$SdkRoot\Include\$SdkVer\um",
        "$SdkRoot\Include\$SdkVer\shared",
        "$SdkRoot\Include\$SdkVer\winrt",
        "$SdkRoot\Include\$SdkVer\cppwinrt"
    ) -join ';'

    $env:LIB = @(
        "$MsvcRoot\lib\x64",
        "$SdkRoot\Lib\$SdkVer\ucrt\x64",
        "$SdkRoot\Lib\$SdkVer\um\x64"
    ) -join ';'

    $OneApi = "C:\Program Files (x86)\Intel\oneAPI"
    $env:CMPLR_ROOT = "$OneApi\compiler\latest"
    $env:MKLROOT    = "$OneApi\mkl\latest"
    $env:DNNLROOT   = "$OneApi\dnnl\latest"
    $env:CMAKE_PREFIX_PATH = "$env:DNNLROOT\lib\cmake\dnnl;$env:MKLROOT\lib\cmake\mkl;$env:CMAKE_PREFIX_PATH"
    $env:LIB = "$env:CMPLR_ROOT\lib;$env:MKLROOT\lib;$env:DNNLROOT\lib;$env:LIB"
    $env:INCLUDE = "$env:CMPLR_ROOT\include;$env:MKLROOT\include;$env:DNNLROOT\include;$env:INCLUDE"

    $ExtraPaths = @(
        "$OneApi\2026.1\bin",
        "$OneApi\compiler\latest\bin",
        "$OneApi\mkl\latest\bin",
        "$OneApi\dnnl\latest\bin",
        "$OneApi\tbb\latest\bin",
        "$OneApi\umf\latest\bin",
        "$MsvcRoot\bin\Hostx64\x64",
        "$SdkRoot\bin\$SdkVer\x64",
        "$VsRoot\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin",
        "$VsRoot\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
    )
    $env:PATH = ($ExtraPaths -join ';') + ';' + $env:PATH

    if ($CheckLoc) {
        $files = Get-ChildItem -Recurse -File "$RepoRoot\src", "$RepoRoot\include" |
            Where-Object { $_.Extension -match '\.(cpp|h|hpp|c)$' }
        $total = ($files | ForEach-Object { (Get-Content $_.FullName).Count } | Measure-Object -Sum).Sum
        Write-Host "[LOC] Production files: $($files.Count), total lines: $total"
        if ($total -gt 1968) {
            Write-Host "[LOC] WARNING: exceeds 50% target (1968 lines)"
        }
    }

    Write-Host "[BUILD] Configuring ($Config) -> $BuildDir"
    cmake -S . -B $BuildDir -G Ninja "-DCMAKE_BUILD_TYPE=$Config" "-DCMAKE_CXX_COMPILER=icx" "-DCMAKE_C_COMPILER=icx"
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

    if ($ConfigureOnly) { return }

    Write-Host "[BUILD] Building..."
    cmake --build $BuildDir
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }

    if ($RunTests) {
        Write-Host "[TEST] Running CTest..."
        ctest --test-dir $BuildDir --output-on-failure
        if ($LASTEXITCODE -ne 0) { throw "CTest failed ($LASTEXITCODE)" }
    }
}
finally {
    Pop-Location
}
