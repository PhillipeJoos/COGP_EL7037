@echo off
cd /d "%~dp0"
title Cola COGP Bruhn
powershell -NoExit -ExecutionPolicy Bypass -File "%~dp0scripts\cola_bruhn.ps1"
