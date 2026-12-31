@echo off
setlocal
set "result="
REM Native MSVC (VS18) + CUDA 13.4 native Windows build driver for Infernix.
REM Based on PR #13 (docs/windows.md) with one local adaptation: dependencies come
REM from the prebuilt global vcpkg tree at C:\vcpkg (ffmpeg 9.0.1 + curl 8.21
REM + libjpeg-turbo, x64-windows) instead of manifest-mode rebuilding (ffmpeg 8.1.1 source build
REM fails here). No vcpkg toolchain file: deps are found via CMAKE_PREFIX_PATH
REM plus the local FindFFMPEG module.
REM The generator is Ninja Multi-Config (Release only), from Visual Studio's command-line tools: the
REM Visual Studio generator's layout (build-windows\apps\Release) with Ninja's scheduling, a full
REM build in 12.6 against 17.9 minutes (2026-10-28). A tree configured with another generator is
REM refused until it is moved aside.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
REM vcvars64 exports its own VCPKG_ROOT (the VS-bundled tree); re-assert ours.
set "VCPKG_ROOT=C:\vcpkg"
set "VCPKG_TARGET_TRIPLET=x64-windows"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
REM PDFium reads PDF documents: tools\deps\fetch_pdfium.py unpacks the pinned release here (set PDFIUM_ROOT for
REM another tree). Without it the build succeeds and PDF documents are refused; release packaging requires it.
if not defined PDFIUM_ROOT if exist "%~dp0build-deps\pdfium\chromium-8152\win-x64\PDFiumConfig.cmake" (
  set "PDFIUM_ROOT=%~dp0build-deps\pdfium\chromium-8152\win-x64"
)
REM pushd, not cd /d: cd cannot enter a UNC path (the tree on a network share), and every relative path below
REM would then name the caller's directory. A failed entry stops here (pushd reports it).
pushd "%~dp0"
if errorlevel 1 exit /b 1
if "%1"=="targets" (
  call :ensure_configured
  if errorlevel 1 (
    set "result=1"
  ) else (
    cmake --build build-windows --config Release --parallel --target %INFERNIX_TARGETS%
  )
) else if "%1"=="configure" (
  call :configure
) else if "%1"=="build" (
  call :ensure_configured
  if errorlevel 1 (
    set "result=1"
  ) else (
    cmake --build build-windows --config Release
  )
) else (
  echo usage: build_native.bat [configure^|build]
  popd
  exit /b 2
)
if not defined result set "result=%errorlevel%"
popd
exit /b %result%

REM Configures when the tree was configured with another generator, or with another PDFium than the one named
REM now (PDFIUM_ROOT reaches CMake only through configure, so an incremental build would keep the cached one).
:ensure_configured
call :generator
REM A bare "exit /b" keeps the configure's status: %errorlevel% in a parenthesized block is read when the block is
REM parsed, before the call runs, and would report the status of an earlier command.
if not "%generator%"=="Ninja Multi-Config" (
  call :configure
  exit /b
)
call :cached_pdfium
set "wanted=%PDFIUM_ROOT%"
if defined wanted set "wanted=%wanted:\=/%"
if /i not "%wanted%"=="%cached_pdfium%" (
  echo build-windows was configured with PDFIUM_ROOT "%cached_pdfium%", not "%wanted%": configuring again
  call :configure
  exit /b
)
exit /b 0

REM The PDFIUM_ROOT build-windows was configured with (CMake writes the path with forward slashes; empty when none).
:cached_pdfium
set "cached_pdfium="
if exist build-windows\CMakeCache.txt (
  for /f "tokens=1,* delims==" %%a in ('findstr /b /c:"PDFIUM_ROOT:" build-windows\CMakeCache.txt') do set "cached_pdfium=%%b"
)
exit /b 0

REM The generator build-windows was configured with, from its cache (empty when there is none). build.ninja
REM does not tell: plain Ninja writes it too, with a single-configuration layout.
:generator
set "generator="
if exist build-windows\CMakeCache.txt (
  for /f "tokens=1,* delims==" %%a in ('findstr /b /c:"CMAKE_GENERATOR:INTERNAL=" build-windows\CMakeCache.txt') do set "generator=%%b"
)
exit /b 0

:configure
call :generator
if exist build-windows\CMakeCache.txt if not "%generator%"=="Ninja Multi-Config" (
  echo build-windows uses another generator [%generator%]. Move it aside and configure again.
  if exist build-windows exit /b 1
)
cmake -S . -B build-windows -G "Ninja Multi-Config" -DCMAKE_CONFIGURATION_TYPES=Release ^
  -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" ^
  -DCMAKE_PREFIX_PATH="C:\vcpkg\installed\x64-windows" ^
  -DPDFIUM_ROOT="%PDFIUM_ROOT%" ^
  -DCMAKE_CUDA_ARCHITECTURES=120a-real ^
  -DINFERNIX_BUILD_APPS=ON ^
  -DBUILD_TESTING=ON
exit /b %errorlevel%
