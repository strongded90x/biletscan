# Builds a self-contained, portable Windows package of BiletScan.
# Output: dist\BiletScan\  (a folder anyone can copy and run via BiletScan.bat)
#         dist\BiletScan-Windows.zip  (the same, zipped for sharing)
#
# Bundles: embedded Python 3.14 + all pip deps + Tesseract OCR (+ rus data) + the app.
# No Python, pip or Tesseract install needed on the target machine.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Root      = "c:\Users\unmax\OneDrive\Desktop\biletscan"
$PyVersion = "3.14.0"
$EmbedUrl  = "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-embed-amd64.zip"
# Ship the LOCAL Tesseract (it carries the upgraded best `eng` model), not the
# stock Program Files install which still has the lower-accuracy standard model.
$TessSrc   = Join-Path $Root "Tesseract-OCR"
$VenvSp    = Join-Path $Root ".venv\Lib\site-packages"

# Build OUTSIDE OneDrive: while syncing, OneDrive locks files and breaks zipping.
$OutBase = Join-Path $env:USERPROFILE "BiletScan-portable"
$Dist = Join-Path $OutBase "BiletScan"
$PyDir = Join-Path $Dist "python"

Write-Host "[1/7] Clean output folder"
if (Test-Path $Dist) { Remove-Item $Dist -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Dist | Out-Null

Write-Host "[2/7] Embedded Python $PyVersion"
$EmbedZip = Join-Path $env:TEMP "python-$PyVersion-embed.zip"
if (-not (Test-Path $EmbedZip)) { Invoke-WebRequest $EmbedUrl -OutFile $EmbedZip }
Expand-Archive $EmbedZip -DestinationPath $PyDir -Force

Write-Host "[3/7] Configure sys.path (._pth)"
# Put the app dir (..) and our site-packages on the path; enable site.
$pth = Get-ChildItem $PyDir -Filter "python*._pth" | Select-Object -First 1
@"
python314.zip
.
..
Lib\site-packages

import site
"@ | Set-Content -Encoding ASCII $pth.FullName

Write-Host "[4/7] Copy dependencies from venv site-packages (this is the big one)"
$DstSp = Join-Path $PyDir "Lib\site-packages"
New-Item -ItemType Directory -Force -Path $DstSp | Out-Null
robocopy $VenvSp $DstSp /E /NFL /NDL /NJH /NJS /NP /XD "__pycache__" "pip" "_distutils_hack" "setuptools" "wheel" | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed copying site-packages (code $LASTEXITCODE)" }

Write-Host "[5/7] Copy the app + Tesseract engine"
Copy-Item (Join-Path $Root "app.py")       $Dist
Copy-Item (Join-Path $Root "extract.py")   $Dist
Copy-Item (Join-Path $Root "report.py")    $Dist          # Excel report generator
Copy-Item (Join-Path $Root "Shablon.xlsx") $Dist          # official report template
Copy-Item (Join-Path $Root "static")       $Dist -Recurse
New-Item -ItemType Directory -Force -Path (Join-Path $Dist "input")  | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Dist "output") | Out-Null
if (-not (Test-Path $TessSrc)) { throw "Tesseract not found at $TessSrc" }
# /XF: don't ship the standard-eng backup or staging leftovers
robocopy $TessSrc (Join-Path $Dist "Tesseract-OCR") /E /XF "eng.standard.bak" /XD "_staging" /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed copying Tesseract (code $LASTEXITCODE)" }

Write-Host "[6/7] Launchers (icon .exe + .bat) + readme"
@"
@echo off
chcp 65001 >nul
cd /d "%~dp0"
title BiletScan
"%~dp0python\python.exe" "%~dp0app.py"
"@ | Set-Content -Encoding ASCII (Join-Path $Dist "BiletScan.bat")

# Readme is kept as a separate UTF-8 file (PowerShell 5.1 mangles Cyrillic
# string literals in BOM-less scripts). Copy only the .txt — no literal needed.
Copy-Item (Join-Path $Root "packaging\*.txt") $Dist -Force

# Compile a tiny native launcher that carries the custom icon. csc.exe ships with
# the .NET Framework, so no toolchain is required. The .bat remains as a fallback.
$csc = @("$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
         "$env:WINDIR\Microsoft.NET\Framework\v4.0.30319\csc.exe") |
       Where-Object { Test-Path $_ } | Select-Object -First 1
if ($csc) {
    & $csc /nologo /target:winexe /win32icon:"$Root\packaging\biletscan.ico" `
           /out:"$Dist\BiletScan.exe" "$Root\packaging\launcher.cs"
    if ($LASTEXITCODE -ne 0) { Write-Warning "icon launcher failed to compile; .bat will be used" }
} else {
    Write-Warning "csc.exe not found; shipping the .bat launcher only"
}

Write-Host "[7/7] Zip for sharing"
$Zip = Join-Path $OutBase "BiletScan-Windows.zip"
if (Test-Path $Zip) { Remove-Item $Zip -Force }
Compress-Archive -Path $Dist -DestinationPath $Zip

$sizeMB = [math]::Round((Get-ChildItem $Dist -Recurse | Measure-Object Length -Sum).Sum/1MB, 0)
$zipMB  = [math]::Round((Get-Item $Zip).Length/1MB, 0)
Write-Host "DONE. Folder: $Dist  (~$sizeMB MB)"
Write-Host "      Zip:    $Zip  (~$zipMB MB)"
