# Compila Mining Dispatch para Windows (PyInstaller + Inno Setup opcional).
# Uso:  .\build_windows.ps1
#       .\build_windows.ps1 -Clean -Version 1.0.0
#       .\build_windows.ps1 -SkipInstaller
[CmdletBinding()]
param(
    [string]$Python = "",
    [switch]$Clean,
    [switch]$SkipInstaller,
    [string]$Version = "1.0.0"
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

if (-not $Python) {
    $venvPy = Join-Path $Root ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) { $Python = $venvPy } else { $Python = "python" }
}

Write-Step "Python: $Python"
& $Python --version
if ($LASTEXITCODE -ne 0) { throw "No se encontro Python. Crea el .venv o pasa -Python ruta\python.exe" }

# --- PyInstaller -----------------------------------------------------------
$ErrorActionPreference = "Continue"
& $Python -m PyInstaller --version *> $null
$hasPyInstaller = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"

if (-not $hasPyInstaller) {
    Write-Step "Instalando PyInstaller..."
    & $Python -m pip install --upgrade "pyinstaller>=6.10.0"
    if ($LASTEXITCODE -ne 0) { throw "No se pudo instalar PyInstaller." }
}

# --- Archivos requeridos ---------------------------------------------------
$required = @("models\best_2.pt", "models\best_2.onnx")
$missing = @()
foreach ($f in $required) {
    if (-not (Test-Path (Join-Path $Root $f))) { $missing += $f }
}
if ($missing.Count -gt 0) {
    throw ("Faltan archivos requeridos: " + ($missing -join ", ") +
        ". Copia los modelos en models\ o descargalos desde el release de modelos.")
}

if ($Clean) {
    Write-Step "Limpiando build/ y dist/..."
    Remove-Item -Recurse -Force (Join-Path $Root "build") -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force (Join-Path $Root "dist") -ErrorAction SilentlyContinue
}

# --- PyInstaller -----------------------------------------------------------
Write-Step "Compilando con PyInstaller (puede tardar varios minutos)..."
& $Python -m PyInstaller --noconfirm --clean (Join-Path $Root "MiningDispatch.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller fallo." }

$Dist = Join-Path $Root "dist\MiningDispatch"
if (-not (Test-Path $Dist)) { throw "No se genero la carpeta $Dist" }

# --- Recursos junto al .exe ------------------------------------------------
Write-Step "Copiando modelos, cfg y configuracion..."
$dirs = @("models", "weights", "cfg", "data\videos", "data\output", "data\reports")
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path (Join-Path $Dist $d) | Out-Null }

Copy-Item (Join-Path $Root "models\best_2.pt") (Join-Path $Dist "models") -Force
Copy-Item (Join-Path $Root "models\best_2.onnx") (Join-Path $Dist "models") -Force
Get-ChildItem (Join-Path $Root "weights") -Filter "*.pt" -ErrorAction SilentlyContinue |
    Copy-Item -Destination (Join-Path $Dist "weights") -Force
Copy-Item (Join-Path $Root "cfg\botsort_mining.yaml") (Join-Path $Dist "cfg") -Force
Copy-Item (Join-Path $Root "logo.ico") $Dist -Force
Copy-Item (Join-Path $Root "logo.png") $Dist -Force
Copy-Item (Join-Path $Root "README.md") $Dist -Force

$envDest = Join-Path $Dist ".env"
if (-not (Test-Path $envDest)) {
    Copy-Item (Join-Path $Root "packaging\default.env") $envDest -Force
}

# Limpieza de caches
Get-ChildItem -Recurse -Force $Dist -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Recurse -Force $Dist -Include "*.pyc", "*.pyo" -File -ErrorAction SilentlyContinue |
    Remove-Item -Force -ErrorAction SilentlyContinue

# --- ZIP portable ----------------------------------------------------------
Write-Step "Creando ZIP portable..."
$Zip = Join-Path $Root "dist\MiningDispatch-Windows.zip"
if (Test-Path $Zip) { Remove-Item $Zip -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $Dist,
    $Zip,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $true
)
Write-Host "ZIP: $Zip"

# --- Instalador Inno Setup -------------------------------------------------
if (-not $SkipInstaller) {
    $Iscc = $null
    foreach ($c in @(
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )) {
        if (Test-Path $c) { $Iscc = $c; break }
    }
    if (-not $Iscc) {
        $cmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
        if ($cmd) { $Iscc = $cmd.Source }
    }

    if ($Iscc) {
        Write-Step "Generando instalador con Inno Setup..."
        & $Iscc "/DMyAppVersion=$Version" (Join-Path $Root "installer\MiningDispatch.iss")
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup fallo." }
        Write-Host "Instalador: $(Join-Path $Root 'dist\MiningDispatch-Setup.exe')"
    } else {
        Write-Warning "Inno Setup no esta instalado; se omite el instalador. Instala Inno Setup 6 o usa el ZIP."
    }
}

Write-Step "Listo."
Write-Host "Carpeta: $Dist"
Get-ChildItem (Join-Path $Root "dist") |
    Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } } |
    Format-Table -AutoSize
