@echo off
chcp 65001 >nul
cd /d "%~dp0"
title BiletScan
"%~dp0python\python.exe" "%~dp0app.py"
