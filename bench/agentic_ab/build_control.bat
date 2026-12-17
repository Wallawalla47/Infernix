@echo off
setlocal
REM Control-arm build driver for the agentic A/B suite: NInfer + Windows port.
REM
REM The control checkout should be NInfer master at the same NInfer commit
REM Infernix has merged, plus only the Windows-port commit, so the A/B does not credit
REM Infernix with NInfer's own newer work. Example (from the Infernix checkout):
REM   git worktree add -b ab/ninfer-windows-port <dir>\src origin/master
REM   git -C <dir>\src cherry-pick <windows-port-commit>
REM
REM Usage: build_control.bat configure|build
REM   AB_CONTROL_SRC    control source checkout   (default: .\control\src)
REM   AB_CONTROL_BUILD  control build directory   (default: .\control\build)
REM Builds only infernix-serve (apps on, tests/benchmarks off). Adjust the VS, vcpkg and
REM CUDA paths below for your machine.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "VCPKG_ROOT=C:\vcpkg"
set "VCPKG_TARGET_TRIPLET=x64-windows"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
if "%AB_CONTROL_SRC%"=="" set "AB_CONTROL_SRC=%~dp0control\src"
if "%AB_CONTROL_BUILD%"=="" set "AB_CONTROL_BUILD=%~dp0control\build"
REM Ninja Multi-Config, as Infernix's build_native.bat (the same build\apps\Release layout). A tree configured with
REM another generator is never deleted here (AB_CONTROL_BUILD may be a directory of yours): remove it yourself or
REM set AB_CONTROL_BUILD to a fresh path.
if "%~1"=="configure" if exist "%AB_CONTROL_BUILD%\CMakeCache.txt" if not exist "%AB_CONTROL_BUILD%\build.ninja" (
  echo %AB_CONTROL_BUILD% was configured with another generator than Ninja Multi-Config; not deleting it. Remove it or set AB_CONTROL_BUILD to a new directory.
  exit /b 3
)
if "%~1"=="configure" (
  cmake -S "%AB_CONTROL_SRC%" -B "%AB_CONTROL_BUILD%" -G "Ninja Multi-Config" -DCMAKE_CONFIGURATION_TYPES=Release -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" -DVCPKG_TARGET_TRIPLET=x64-windows -DCMAKE_PREFIX_PATH="C:\vcpkg\installed\x64-windows" -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=OFF -DNINFER_BUILD_BENCHMARKS=OFF
) else if "%~1"=="build" (
  cmake --build "%AB_CONTROL_BUILD%" --config Release --target ninfer-serve
) else (
  echo usage: build_control.bat configure^|build
  exit /b 2
)
exit /b %errorlevel%
