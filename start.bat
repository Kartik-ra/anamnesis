@echo off
rem Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
title Anamnesis
cd /d "%~dp0live"
where node >nul 2>nul
if errorlevel 1 (
  echo Node.js is needed. Install it from https://nodejs.org, then start this file again.
  pause
  exit /b 1
)
if not exist node_modules (
  echo First start: getting the libraries, about a minute...
  call npm ci
  if errorlevel 1 (
    echo The libraries could not be downloaded. Check the internet connection.
    pause
    exit /b 1
  )
)
echo Opening http://localhost:5173 ... Close this window to stop.
call npm run dev -- --open
pause
