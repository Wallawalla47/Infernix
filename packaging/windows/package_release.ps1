# Packages a Windows release of Infernix: the chosen executables, every DLL beside them, the
# maintained chat templates, the Infernix licence, THIRD_PARTY_NOTICES.md and the licence of every
# component they contain or load, plus the
# corresponding source of the FFmpeg DLLs (LGPL) as a second zip. A DLL the notices do not cover
# stops the packaging.
#
#   powershell -ExecutionPolicy Bypass -File packaging\windows\package_release.ps1
#   powershell -ExecutionPolicy Bypass -File packaging\windows\package_release.ps1 -Executables "infernix-serve.exe,infernix.exe"
#
# The first packages the server and the launcher. -Executables takes one quoted, comma-separated string
# (`-File` passes no arrays); from a PowerShell prompt an array works too.
#
# Output in -OutDir (default dist): infernix-<version>-windows-x64.zip and ffmpeg-<version>[-r<port revision>]-source.zip,
# published together only after the build id, the PDFium and vcpkg DLLs, the imports of every shipped
# binary and the FFmpeg port and source archive have been checked. If either archive cannot be put in
# place, the earlier release is restored.
# No positional parameters: an unquoted list typed at a PowerShell prompt reaches `-File` as separate arguments,
# and its second name must not become -BuildDir.
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$BuildDir    = '',
    [string]$OutDir      = '',
    [string]$VcpkgRoot   = '',
    [string]$Triplet     = 'x64-windows',
    [string[]]$Executables = @('infernix-serve.exe', 'infernix-launcher.exe')
)
$ErrorActionPreference = 'Stop'
# Every path below is used literally (a directory may be named `a[b]`): cmdlet -Path arguments treat [ ] * ? as
# wildcards, so files are handled through -LiteralPath or .NET, which also need absolute paths.
function Resolve-Absolute([string]$path) { $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($path) }
$repo = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..").ProviderPath
if (-not $BuildDir) { $BuildDir = "$repo\build-windows\apps\Release" }
if (-not $OutDir) { $OutDir = "$repo\dist" }
if (-not $VcpkgRoot) { $VcpkgRoot = if ($env:VCPKG_ROOT) { $env:VCPKG_ROOT } else { 'C:\vcpkg' } }
$BuildDir = Resolve-Absolute $BuildDir
$OutDir = Resolve-Absolute $OutDir
$VcpkgRoot = Resolve-Absolute $VcpkgRoot
$installed = "$VcpkgRoot\installed\$Triplet"
function Get-Sha256([string]$path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash }
function New-Dir([string]$path) { [void][System.IO.Directory]::CreateDirectory($path) }
# Copies a file into a directory (under its own name, or `$leaf`), replacing a file of that name.
function Copy-To([string]$source, [string]$dir, [string]$leaf = '') {
    if (-not $leaf) { $leaf = [System.IO.Path]::GetFileName($source) }
    [System.IO.File]::Copy($source, "$dir\$leaf", $true)
}
# Zips a directory (its own name as the top folder). Compress-Archive reads a directory named `a[b]` as a wildcard.
Add-Type -AssemblyName System.IO.Compression.FileSystem
function Compress-Directory([string]$directory, [string]$archivePath) {
    [System.IO.Compression.ZipFile]::CreateFromDirectory($directory, $archivePath, [System.IO.Compression.CompressionLevel]::Optimal, $true)
}
function Remove-Tree([string]$path) { if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Recurse -Force } }

# The machine a PE image is built for (its COFF header's Machine field): 0x8664 is x64.
function Get-PeMachine([string]$path) {
    $b = [System.IO.File]::ReadAllBytes($path)
    if ($b.Length -lt 0x40 -or $b[0] -ne 0x4D -or $b[1] -ne 0x5A) { throw "$path is not a PE image" }
    $pe = [BitConverter]::ToInt32($b, 0x3C)
    if ($pe -lt 0 -or $pe + 24 -gt $b.Length -or [BitConverter]::ToUInt32($b, $pe) -ne 0x4550) { throw "$path is not a PE image" }
    return [BitConverter]::ToUInt16($b, $pe + 4)
}

# The DLLs a PE image imports (its import directory), by name.
function Get-PeImports([string]$path) {
    $b = [System.IO.File]::ReadAllBytes($path)
    if ($b.Length -lt 0x40 -or $b[0] -ne 0x4D -or $b[1] -ne 0x5A) { throw "$path is not a PE image" }
    $pe = [BitConverter]::ToInt32($b, 0x3C)
    if ($pe -lt 0 -or $pe + 24 -gt $b.Length -or [BitConverter]::ToUInt32($b, $pe) -ne 0x4550) { throw "$path is not a PE image" }
    $sections = [BitConverter]::ToUInt16($b, $pe + 6)
    $optionalSize = [BitConverter]::ToUInt16($b, $pe + 20)
    $optional = $pe + 24
    $magic = [BitConverter]::ToUInt16($b, $optional)
    if ($magic -eq 0x20B) { $directories = $optional + 112 } elseif ($magic -eq 0x10B) { $directories = $optional + 96 }
    else { throw "$path has an unknown optional header" }
    $table = $optional + $optionalSize
    if ($directories -gt $table -or $table + 40 * $sections -gt $b.Length) { throw "$path has truncated PE headers" }
    $count = [BitConverter]::ToUInt32($b, $directories - 4)
    if ($count -gt ($table - $directories) / 8) { throw "$path has truncated data directories" }
    $ranges = for ($i = 0; $i -lt $sections; $i++) {
        $s = $table + 40 * $i
        $virtual = [long][BitConverter]::ToUInt32($b, $s + 12)
        $rawSize = [long][BitConverter]::ToUInt32($b, $s + 16)
        $raw = [long][BitConverter]::ToUInt32($b, $s + 20)
        if ($rawSize -gt 0 -and ($raw -lt $table + 40 * $sections -or $raw + $rawSize -gt $b.Length)) {
            throw "$path has an invalid section extent"
        }
        [pscustomobject]@{ virtual = $virtual; size = $rawSize; offset = $raw }
    }
    if ($count -lt 2) { return @() }
    $importRva = [BitConverter]::ToUInt32($b, $directories + 8)
    $length = [BitConverter]::ToUInt32($b, $directories + 12)
    if ($importRva -eq 0 -and $length -eq 0) { return @() }
    if ($importRva -eq 0 -or $length -lt 20) { throw "$path has an invalid import directory" }
    $map = {
        param([long]$rva, [long]$needed)
        foreach ($range in $ranges) {
            $delta = $rva - $range.virtual
            if ($delta -ge 0 -and $delta + $needed -le $range.size) {
                return @([int]($range.offset + $delta), [int]($range.size - $delta))
            }
        }
        throw "$path has an import outside its file-backed sections"
    }
    $names = @()
    $at, $room = & $map $importRva $length
    $limit = $at + $length
    while ($true) {
        if ($at + 20 -gt $limit) { throw "$path has an unterminated import directory" }
        $nameRva = [BitConverter]::ToUInt32($b, $at + 12)
        if ($nameRva -eq 0) {
            if ([BitConverter]::ToUInt64($b, $at) -or [BitConverter]::ToUInt64($b, $at + 8) -or
                [BitConverter]::ToUInt32($b, $at + 16)) { throw "$path has an invalid import descriptor" }
            break
        }
        $n, $room = & $map $nameRva 1
        $end = [Array]::IndexOf($b, [byte]0, $n, $room)
        if ($end -le $n) { throw "$path has an empty or unterminated DLL name" }
        $names += [System.Text.Encoding]::ASCII.GetString($b, $n, $end - $n)
        $at += 20
    }
    return $names
}

# Every shipped DLL must belong to one of these vcpkg packages (their copyright files are the licences).
$dllPackages = [ordered]@{
    '^(avcodec|avformat|avutil|swresample|swscale)-\d+\.dll$' = 'ffmpeg'
    '^libcurl\.dll$'                                          = 'curl'
    '^(lib)?z\.dll$'                                          = 'zlib'
    '^jpeg62\.dll$'                                           = 'libjpeg-turbo'
    '^(lib)?dav1d(-\d+)?\.dll$'                              = 'dav1d'
}
$packageLicence = @{ ffmpeg = 'FFmpeg-LICENSE.txt'; curl = 'curl-LICENSE.txt'; zlib = 'zlib-LICENSE.txt'; 'libjpeg-turbo' = 'libjpeg-turbo-LICENSE.txt'; dav1d = 'dav1d-LICENSE.txt' }

# Licences of the code compiled into the executables (see THIRD_PARTY_NOTICES.md).
$compiled = [ordered]@{
    'LICENSE'                                                     = 'Infernix-LICENSE.txt'
    'third_party\xgrammar\LICENSE'                                = 'xgrammar-LICENSE.txt'
    'third_party\xgrammar\NOTICE'                                 = 'xgrammar-NOTICE.txt'
    'third_party\xgrammar\3rdparty\dlpack\LICENSE'                = 'dlpack-LICENSE.txt'
    'third_party\xgrammar\3rdparty\picojson\LICENSE'              = 'picojson-LICENSE.txt'
    'third_party\llama-jinja\LICENSE'                             = 'llama-jinja-LICENSE.txt'
    'third_party\llama-jinja\UNICODE-LICENSE'                     = 'llama-jinja-UNICODE-LICENSE.txt'
    'third_party\cpp-httplib\LICENSE'                             = 'cpp-httplib-LICENSE.txt'
    'third_party\nlohmann\LICENSE.MIT'                            = 'nlohmann-json-LICENSE.txt'
    'third_party\tomlplusplus\LICENSE'                            = 'tomlplusplus-LICENSE.txt'
    'third_party\spdlog\LICENSE'                                  = 'spdlog-LICENSE.txt'
    'third_party\spdlog\include\spdlog\fmt\bundled\fmt.license.rst' = 'fmt-LICENSE.txt'
    'third_party\utf8proc\LICENSE.md'                             = 'utf8proc-LICENSE.txt'
    # The launcher's web UI bundles these npm packages (generated by apps/launcher/web's build).
    'apps\launcher\assets\THIRD_PARTY_LICENSES.txt'               = 'launcher-web-ui-LICENSES.txt'
}

# `powershell -File` hands an array parameter one string, so names are also split at commas.
$Executables = @($Executables | ForEach-Object { "$_" -split ',' } | ForEach-Object { $_.Trim() })
# A release ships runnable programs: an empty list (or a blank name) would publish the DLLs alone (RX-887).
if (@($Executables).Count -eq 0 -or @($Executables | Where-Object { -not $_ -or $_ -notlike '*.exe' }).Count -gt 0) {
    throw "-Executables must name one or more .exe files (given: '$($Executables -join "', '")')"
}
# The archive is named windows-x64: everything in it must be built for x64 (RX-885).
if ($Triplet -notlike 'x64-*') { throw "triplet $Triplet does not build x64 DLLs, which a windows-x64 release ships" }
foreach ($exe in $Executables) {
    if (-not (Test-Path -LiteralPath "$BuildDir\$exe")) { throw "$BuildDir\$exe not found: build the Release apps first" }
}
# The build id this tree last stamped (infernix-serve prints it only once a model starts), which
# every packaged executable must carry: one linked before the stamp would hold an older id.
$stamp = "$BuildDir\..\..\generated\infernix_build_id.h"
if (-not (Test-Path -LiteralPath $stamp)) { throw "no stamped build id at ${stamp}: build the Release apps first" }
if ((Get-Content -Raw -LiteralPath $stamp) -notmatch '#define INFERNIX_BUILD_ID "([^"]+)"') { throw "no build id in $stamp" }
$build = $Matches[1]
if ($build -like '*-dirty') { throw "build $build has uncommitted changes: commit and rebuild before packaging" }
# `unknown` is cmake\GenerateBuildId.cmake's fallback for a tree it cannot attribute to a commit.
if ($build -eq 'unknown' -or $build -notmatch '^[0-9A-Za-z][0-9A-Za-z._+-]*$') {
    throw "build '$build' does not identify a revision: build from a git checkout, or set INFERNIX_BUILD_ID, and rebuild"
}
# The licences, notices, chat templates and the ablation tool come from this checkout, not the build: it must be the
# revision the executables were built from, with those files unchanged, or the release mixes revisions (DR-718).
$built = (& git -C $repo rev-parse --verify --quiet "$build^{commit}" 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $built) {
    throw "build '$build' names no commit of the checkout at ${repo}: package from the checkout the executables were built from"
}
$head = (& git -C $repo rev-parse HEAD)
if ($head -ne $built) {
    throw "the checkout is at $head but the executables were built from $built ($build): check out $build to package them"
}
$shippedInputs = @('LICENSE', 'packaging/windows/THIRD_PARTY_NOTICES.md', 'tools/chat_templates', 'tools/ablate') +
                 @($compiled.Keys | ForEach-Object { $_ -replace '\\', '/' })
$changed = & git -C $repo status --porcelain --untracked-files=all -- @shippedInputs
if ($LASTEXITCODE -ne 0) { throw "git status failed in $repo" }
if ($changed) {
    throw "files the release ships from the checkout differ from ${build}:`n$($changed -join "`n")`ncommit or restore them first"
}
# Each executable must hold the whole id, not just a prefix of a longer one (a later revision after the tag,
# `windows-2026.12.11-178-gabc`, begins with the tag): an occurrence counts only when no identifier character
# (the ones an id is made of) touches either end.
function Test-Identity([string]$path, [string]$id) {
    $image = [System.Text.Encoding]::GetEncoding(28591).GetString([System.IO.File]::ReadAllBytes($path))
    $part = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz._+-'
    for ($at = $image.IndexOf($id, [System.StringComparison]::Ordinal); $at -ge 0;
         $at = $image.IndexOf($id, $at + 1, [System.StringComparison]::Ordinal)) {
        $end = $at + $id.Length
        if (($at -eq 0 -or $part.IndexOf($image[$at - 1]) -lt 0) -and ($end -ge $image.Length -or $part.IndexOf($image[$end]) -lt 0)) { return $true }
    }
    return $false
}

$name  = "infernix-$($build -replace '^windows-', '')-windows-x64"
# Everything is assembled under $work and only moved into $OutDir once both archives are complete.
$work  = "$OutDir\.publishing-$PID"
$keepWork = $false
$stage = "$work\$name"
Remove-Tree $work
New-Dir "$stage\licenses"
try {

# The executables are copied into the staging directory first and checked there, so a rebuild between the check
# and the copy cannot put an unchecked file into the release.
foreach ($exe in $Executables) {
    Copy-To "$BuildDir\$exe" $stage
    if (-not (Test-Identity "$stage\$exe" $build)) { throw "$exe does not carry build ${build}: rebuild it" }
}
# pdfium.dll (PDF documents) comes from the tree the build was configured with (PDFIUM_ROOT,
# tools\deps\fetch_pdfium.py), with that tree's licences; a release must read PDFs.
$cache = "$BuildDir\..\..\CMakeCache.txt"
$pdfiumEntry = Select-String -LiteralPath $cache -Pattern '^PDFIUM_ROOT:PATH=(.+)$' | Select-Object -First 1
$pdfiumRoot = if ($pdfiumEntry) { $pdfiumEntry.Matches[0].Groups[1].Value } else { '' }
if (-not (Test-Path -LiteralPath "$BuildDir\pdfium.dll") -or -not $pdfiumRoot -or -not (Test-Path -LiteralPath "$pdfiumRoot\licenses")) {
    throw "no PDFium in this build: run tools\deps\fetch_pdfium.py, configure with PDFIUM_ROOT and rebuild"
}
# The DLL staged beside the executables is the one in the tree whose licences are copied: a DLL left from an
# earlier PDFIUM_ROOT would otherwise ship with the wrong notices.
Copy-To "$BuildDir\pdfium.dll" $stage
if (-not (Test-Path -LiteralPath "$pdfiumRoot\bin\pdfium.dll") -or (Get-Sha256 "$stage\pdfium.dll") -ne (Get-Sha256 "$pdfiumRoot\bin\pdfium.dll")) {
    throw "$BuildDir\pdfium.dll is not $pdfiumRoot\bin\pdfium.dll: rebuild so the apps stage the configured PDFium"
}
New-Dir "$stage\licenses\pdfium"
Copy-To "$pdfiumRoot\LICENSE" "$stage\licenses\pdfium" 'pdfium-binaries-LICENSE.txt'
foreach ($licence in Get-ChildItem -LiteralPath "$pdfiumRoot\licenses" -File) { Copy-To $licence.FullName "$stage\licenses\pdfium" }
$needed = @{}
$ffmpegDlls = @()
foreach ($dll in Get-ChildItem -LiteralPath $BuildDir -Filter '*.dll' -File | Where-Object { $_.Name -ne 'pdfium.dll' }) {
    $package = $null
    foreach ($pattern in $dllPackages.Keys) { if ($dll.Name -match $pattern) { $package = $dllPackages[$pattern] } }
    if (-not $package) { throw "$($dll.Name) is not covered by THIRD_PARTY_NOTICES.md: add it before shipping" }
    # The licence and source come from the installed vcpkg package: the DLL must be that package's own file.
    Copy-To $dll.FullName $stage
    if (-not (Test-Path -LiteralPath "$installed\bin\$($dll.Name)") -or (Get-Sha256 "$stage\$($dll.Name)") -ne (Get-Sha256 "$installed\bin\$($dll.Name)")) {
        throw "$($dll.Name) is not the one installed in $installed\bin: rebuild so the apps stage the installed vcpkg tree"
    }
    $needed[$package] = $true
    if ($package -eq 'ffmpeg') { $ffmpegDlls += $dll.Name }
}
# The Visual C++ runtime goes beside the programs, where Windows looks first. Windows may hold none, or an older one that a
# game or a tool left: before 14.40 its first lock ends a program of this toolset without a word (IC-D341). The files are the
# redistributable ones of the Visual Studio that built the release, of its toolset's version or later.
$runtimeDll = '^(msvcp140|vcruntime140|concrt140)[\w]*\.dll$'
$runtimeDir = ''
$runtimeDlls = @()
for (;;) {
    $missing = @(Get-ChildItem -LiteralPath $stage -File | Where-Object { $_.Extension -in '.exe', '.dll' } |
                 ForEach-Object { Get-PeImports $_.FullName } |
                 Where-Object { $_ -match $runtimeDll -and -not (Test-Path -LiteralPath "$stage\$_") } | Sort-Object -Unique)
    if ($missing.Count -eq 0) { break }
    if (-not $runtimeDir) {
        $record = Get-ChildItem -LiteralPath "$BuildDir\..\..\CMakeFiles" -Directory -ErrorAction SilentlyContinue |
                  ForEach-Object { "$($_.FullName)\CMakeCXXCompiler.cmake" } | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        $compiler = if ($record -and (Get-Content -Raw -LiteralPath $record) -match 'set\(CMAKE_CXX_COMPILER "([^"]+)"\)') { $Matches[1] -replace '/', '\' } else { '' }
        if ($compiler -notmatch '^(.+)\\Tools\\MSVC\\(\d+\.\d+\.\d+)\\') { throw "cannot tell which Visual C++ built this tree ($compiler): its runtime belongs in the release" }
        $toolset = [Version]$Matches[2]
        $runtimeDir = Get-ChildItem -LiteralPath "$($Matches[1])\Redist\MSVC" -Directory -ErrorAction SilentlyContinue |
                      Where-Object { $_.Name -match '^\d+\.\d+\.\d+$' -and [Version]$_.Name -ge $toolset } | Sort-Object { [Version]$_.Name } |
                      ForEach-Object { Get-ChildItem -LiteralPath "$($_.FullName)\x64" -Directory -Filter 'Microsoft.VC*.CRT' -ErrorAction SilentlyContinue } |
                      Select-Object -First 1 -ExpandProperty FullName
        if (-not $runtimeDir) { throw "Visual Studio's redistributable runtime for toolset $toolset (or a later one) is not installed" }
    }
    foreach ($dll in $missing) {
        if (-not (Test-Path -LiteralPath "$runtimeDir\$dll")) { throw "$dll is not in $runtimeDir" }
        Copy-To "$runtimeDir\$dll" $stage
        $runtimeDlls += $dll
    }
}
if ($runtimeDlls) { Write-Host "Visual C++ runtime: $($runtimeDlls -join ', ') from $runtimeDir" }
# Every DLL a shipped binary imports must ship beside it or belong to Windows: a library the build did not stage
# (the launcher's libcurl, say) would otherwise leave a release that does not start.
$system = "$env:SystemRoot\System32"
foreach ($binary in Get-ChildItem -LiteralPath $stage -File | Where-Object { $_.Extension -in '.exe', '.dll' }) {
    $machine = Get-PeMachine $binary.FullName
    if ($machine -ne 0x8664) {
        throw "$($binary.Name) is built for machine 0x$('{0:X4}' -f $machine), not x64 (0x8664): a windows-x64 release cannot load it"
    }
    foreach ($import in Get-PeImports $binary.FullName) {
        if ((Test-Path -LiteralPath "$stage\$import") -or $import -like 'api-ms-win-*' -or $import -like 'ext-ms-*' -or
            (Test-Path -LiteralPath "$system\$import")) { continue }
        throw "$($binary.Name) imports $import, which is neither staged beside it nor a Windows library: rebuild so the apps stage it"
    }
}
foreach ($package in $needed.Keys) {
    $copyright = "$installed\share\$package\copyright"
    if (-not (Test-Path -LiteralPath $copyright)) { throw "no licence for $package at $copyright" }
    Copy-To $copyright "$stage\licenses" $packageLicence[$package]
}
foreach ($source in $compiled.Keys) { Copy-To "$repo\$source" "$stage\licenses" $compiled[$source] }
Copy-To "$repo\LICENSE" $stage 'LICENSE.txt'
Copy-To "$PSScriptRoot\THIRD_PARTY_NOTICES.md" $stage
# The maintained chat templates, for --chat-template with artifacts that store a checkpoint's own.
New-Dir "$stage\chat_templates"
foreach ($template in 'qwen3_6.jinja', 'qwen3_8.jinja', 'LICENSE') {
    Copy-To "$repo\tools\chat_templates\$template" "$stage\chat_templates"
}
# Standalone command-line fitting and gate export tools.
New-Dir "$stage\ablate\ablatelib"
New-Dir "$stage\ablate\prompts"
foreach ($file in 'ablate.py', 'README.md', 'requirements.txt', 'requirements-eval.txt') {
    Copy-To "$repo\tools\ablate\$file" "$stage\ablate"
}
foreach ($file in Get-ChildItem -LiteralPath "$repo\tools\ablate\ablatelib" -Filter '*.py' -File) { Copy-To $file.FullName "$stage\ablate\ablatelib" }
# The prompt list and the gate's agent contexts the tool ships (their sha256s are pinned in datasets.py and
# gatedata.py: copied byte for byte).
foreach ($file in Get-ChildItem -LiteralPath "$repo\tools\ablate\prompts" -File | Where-Object { $_.Extension -in '.txt', '.json' }) {
    Copy-To $file.FullName "$stage\ablate\prompts"
}

$zip = "$work\$name.zip"
$outputs = @($zip)

# FFmpeg's corresponding source: the source release vcpkg built and the port that built it, checked against
# the dependency build the DLLs came from before anything is published.
if ($needed['ffmpeg']) {
    $list = Get-ChildItem -LiteralPath "$VcpkgRoot\installed\vcpkg\info" -Filter "ffmpeg_*_$Triplet.list" -File -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $list -or $list.Name -notmatch '^ffmpeg_([^_]+)_') { throw 'cannot find the installed FFmpeg version' }
    $versionParts = $Matches[1] -split '#'
    $version = $versionParts[0]  # the upstream version; a port revision follows '#'
    # The source archive's name carries the port revision too: two builds of one upstream version differ in the port
    # and must not replace each other's published source.
    $sourceName = if ($versionParts.Count -gt 1 -and $versionParts[1]) { "ffmpeg-$version-r$($versionParts[1])-source" } else { "ffmpeg-$version-source" }
    $recorded = Get-Content -LiteralPath $list.FullName
    foreach ($dllName in $ffmpegDlls) {
        if ($recorded -notcontains "$Triplet/bin/$dllName") { throw "$dllName is not in the installed FFmpeg package ($($list.Name))" }
    }
    $portDir = "$VcpkgRoot\ports\ffmpeg"
    # The port, its build record and the source archive are copied into the source stage first and checked there:
    # a dependency repair between a check and the copy cannot put unchecked bytes into the archive (RX-800).
    $sourceStage = "$work\$sourceName"
    $stagedPort = "$sourceStage\vcpkg-port"
    New-Dir $stagedPort
    $portFiles = @(Get-ChildItem -LiteralPath $portDir -File | ForEach-Object { $_.Name })
    foreach ($file in $portFiles) { Copy-To "$portDir\$file" $stagedPort }
    if ($portFiles -notcontains 'vcpkg.json') { throw "the vcpkg ffmpeg port lacks vcpkg.json, which built the installed FFmpeg" }
    $portVersion = (Get-Content -Raw -LiteralPath "$stagedPort\vcpkg.json" | ConvertFrom-Json).version
    if ($portVersion -ne $version) { throw "the vcpkg ffmpeg port is $portVersion but $version is installed" }
    # vcpkg recorded the SHA-256 of every port file when it built the package: the port to publish must be that one.
    $abiFile = "$installed\share\ffmpeg\vcpkg_abi_info.txt"
    if (-not (Test-Path -LiteralPath $abiFile)) { throw "no vcpkg build record at ${abiFile}: reinstall ffmpeg" }
    if ($portFiles -contains 'vcpkg_abi_info.txt') { throw "the vcpkg ffmpeg port holds a vcpkg_abi_info.txt of its own" }
    Copy-To $abiFile $stagedPort 'vcpkg_abi_info.txt'
    $abi = @{}
    foreach ($line in Get-Content -LiteralPath "$stagedPort\vcpkg_abi_info.txt") {
        $field = $line.Trim() -split ' ', 2
        if ($field.Count -eq 2) { $abi[$field[0]] = $field[1].Trim() }
    }
    # The files the port is made of: the build recipe and manifest, every patch the build recorded, and whatever else
    # the port directory holds (each of those must match its recorded hash).
    foreach ($required in 'portfile.cmake', 'vcpkg.json') {
        if ($portFiles -notcontains $required) { throw "the vcpkg ffmpeg port lacks $required, which built the installed FFmpeg" }
        if (-not $abi.ContainsKey($required)) { throw "the vcpkg build record lacks ${required}: reinstall ffmpeg" }
    }
    foreach ($file in $portFiles) {
        if ($abi[$file] -ne (Get-Sha256 "$stagedPort\$file").ToLower()) {
            throw "the vcpkg ffmpeg port file $file is not the one that built the installed FFmpeg: reinstall ffmpeg"
        }
    }
    foreach ($patch in $abi.Keys | Where-Object { $_ -like '*.patch' }) {
        if ($portFiles -notcontains $patch) { throw "the vcpkg ffmpeg port lacks $patch, which built the installed FFmpeg" }
    }
    # The source release the port downloads: its portfile names the SHA-512 of that archive, which the staged copy
    # must have (a partial or replaced download can still carry the right name).
    if ((Get-Content -Raw -LiteralPath "$stagedPort\portfile.cmake") -notmatch '(?m)^\s*SHA512\s+([0-9a-fA-F]{128})\s*$') {
        throw 'the vcpkg ffmpeg portfile records no source SHA512'
    }
    $sourceSha = $Matches[1].ToLower()
    $tarball = $null
    foreach ($candidate in Get-ChildItem -LiteralPath "$VcpkgRoot\downloads" -Filter "ffmpeg-ffmpeg-n$version.tar.*" -File -ErrorAction SilentlyContinue) {
        Copy-To $candidate.FullName $sourceStage
        $staged = "$sourceStage\$($candidate.Name)"
        if ((Get-FileHash -Algorithm SHA512 -LiteralPath $staged).Hash.ToLower() -eq $sourceSha) { $tarball = $staged; break }
        Remove-Item -LiteralPath $staged -Force
    }
    if (-not $tarball) { throw "no FFmpeg $version source with the port's SHA512 in $VcpkgRoot\downloads: run vcpkg install ffmpeg again" }
    Copy-To "$installed\share\ffmpeg\copyright" $sourceStage 'LICENSE.txt'
    $sourceZip = "$work\$sourceName.zip"
    Compress-Directory $sourceStage $sourceZip
    $outputs += $sourceZip
}

Compress-Directory $stage $zip
# The archive must hold every file staged.
$archive = [System.IO.Compression.ZipFile]::OpenRead($zip)
try { $entries = @($archive.Entries | ForEach-Object { $_.FullName.Replace('\', '/') }) } finally { $archive.Dispose() }
foreach ($file in Get-ChildItem -LiteralPath $stage -Recurse -File) {
    $entry = "$name/" + $file.FullName.Substring($stage.Length + 1).Replace('\', '/')
    if ($entries -notcontains $entry) { throw "$zip lacks $entry" }
}

# Publish: both archives are complete, so replace the earlier release's. Each earlier file is set aside first and
# put back if any archive cannot be placed, so the binaries and their source are never left from different releases.
# One packager publishes into a directory at a time (RX-763): two runs interleaving their replacements could leave one
# run's binaries beside the other's source. The lock file goes when its handle closes.
try {
    $lock = [System.IO.FileStream]::new("$OutDir\.publishing.lock", [System.IO.FileMode]::OpenOrCreate,
        [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None, 1, [System.IO.FileOptions]::DeleteOnClose)
}
catch [System.IO.IOException], [System.UnauthorizedAccessException] {
    throw "another packager is publishing into ${OutDir}: package again once it has finished"
}
try {
    # Only a file is set aside: a directory of that name is not an earlier release (RX-886).
    foreach ($output in $outputs) {
        $destination = "$OutDir\$(Split-Path -Leaf $output)"
        if ((Test-Path -LiteralPath $destination) -and -not (Test-Path -LiteralPath $destination -PathType Leaf)) {
            throw "$destination is not a file: move it away, then package again"
        }
    }
    $replaced = @()
    try {
        foreach ($output in $outputs) {
            $destination = "$OutDir\$(Split-Path -Leaf $output)"
            $backup = $null
            if (Test-Path -LiteralPath $destination) {
                $backup = "$work\replaced-$(Split-Path -Leaf $output)"
                Move-Item -LiteralPath $destination -Destination $backup
            }
            $replaced += ,@($destination, $backup)
            Move-Item -LiteralPath $output -Destination $destination
        }
    }
    catch {
        $failure = $_
        # Every entry is restored on its own: one that cannot be does not stop the others, and an earlier file not
        # put back stays where it was set aside, which the cleanup below then keeps (RX-712).
        $unrecovered = @()
        for ($i = $replaced.Count - 1; $i -ge 0; $i--) {
            $destination, $backup = $replaced[$i]
            try {
                if (Test-Path -LiteralPath $destination) { Remove-Item -LiteralPath $destination -Force }
                if ($backup -and (Test-Path -LiteralPath $backup)) { Move-Item -LiteralPath $backup -Destination $destination }
            }
            catch {
                $entry = if ($backup -and (Test-Path -LiteralPath $backup)) { "$destination (its earlier file is $backup)" }
                         else { "$destination (holds this run's archive)" }
                $unrecovered += $entry
            }
        }
        if ($unrecovered.Count -gt 0) {
            $keepWork = $true
            throw "publishing failed ($failure), and the earlier release could not be fully restored: $($unrecovered -join '; ')"
        }
        throw $failure
    }
}
finally {
    $lock.Dispose()
}
if ($sourceZip) { "FFmpeg source: $OutDir\$(Split-Path -Leaf $sourceZip)" }
"Release: $OutDir\$name.zip"
}
finally {
    if (-not $keepWork) { Remove-Tree $work }
}
