@echo off
setlocal
if "%~1"=="" exit /b 2
set "INFERNIX_TARGETS=%*"
call "%~dp0build_native.bat" targets
exit /b %errorlevel%
