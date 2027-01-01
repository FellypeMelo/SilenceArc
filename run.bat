@echo off
setlocal
cd /d "%~dp0"
set "ONEAPI=C:\Program Files (x86)\Intel\oneAPI"
if not exist "%ONEAPI%" goto :launch
set "PATH=%ONEAPI%\2026.1\bin;%ONEAPI%\compiler\latest\bin;%ONEAPI%\mkl\latest\bin;%ONEAPI%\dnnl\latest\bin;%ONEAPI%\tbb\latest\bin;%ONEAPI%\umf\latest\bin;%PATH%"
:launch
if exist "silence_arc.exe" goto :run_local
if exist "build\silence_arc.exe" goto :run_build
echo [ERRO] Executavel nao encontrado! Baixe a release v0.1 ou rode scripts\build.ps1.
pause
exit /b 1
:run_local
echo =======================================
echo         Iniciando SilenceArc
echo =======================================
"silence_arc.exe" %*
exit /b %ERRORLEVEL%
:run_build
echo =======================================
echo         Iniciando SilenceArc
echo =======================================
"build\silence_arc.exe" %*
exit /b %ERRORLEVEL%
