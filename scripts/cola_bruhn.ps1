# Cola de corridas para el PC de Bruhn (16 nucleos fisicos), antes de la presentacion final.
# Lanzar con doble clic en lanzar_cola_bruhn.bat (raiz del repo), o desde la raiz:
#   powershell -ExecutionPolicy Bypass -File scripts\cola_bruhn.ps1
# Es reanudable: run.py salta las corridas con metrics.json y retoma desde checkpoint.
# Para agregar trabajo sin cortar esta cola, crear scripts\cola_extra.ps1 (se ejecuta al final).

Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs_cola | Out-Null
Start-Transcript -Path ("logs_cola\cola_bruhn_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm")) -Append

# Evita que Windows suspenda el PC MIENTRAS corre esta ventana (no cambia la configuracion de energia).
Add-Type -Namespace Cola -Name Energia -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Cola.Energia]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

# Un hilo BLAS por worker: con 16 workers, si cada uno abre varios hilos el PC se ahoga.
$env:OMP_NUM_THREADS = 1; $env:MKL_NUM_THREADS = 1; $env:OPENBLAS_NUM_THREADS = 1
$py = ".\.venv\Scripts\python.exe"
$W = 16

function Paso($titulo, [string[]]$argumentos) {
    Write-Host ""
    Write-Host ("==== [{0}] {1}" -f (Get-Date -Format "dd HH:mm"), $titulo) -ForegroundColor Cyan
    & $py @argumentos
}

# JAFFE_SI lo manda Phillipe (carpeta data\JAFFE_SI completa, con los *_groups.npy).
# No se genera aqui para asegurar el mismo split. Si no esta, esos pasos se saltan.
function HayJaffeSI {
    $ok = (Test-Path "data\JAFFE_SI\jaffe_si_train_data.npy") -and (Test-Path "data\JAFFE_SI\jaffe_si_train_groups.npy")
    if (-not $ok) { Write-Host "==== JAFFE_SI no esta en data\JAFFE_SI: salto estos pasos" -ForegroundColor Yellow }
    return $ok
}

function BloqueJaffeSI {
    if (HayJaffeSI) {
        Paso "A_mo y A_nsga en JAFFE_SI, semillas 1-3" @("run.py", "-s", "A_mo", "A_nsga", "-d", "JAFFE_SI", "--seeds", "1-3", "--workers", "$W")
        Paso "A_mo y A_nsga en JAFFE_SI, semillas 4-5" @("run.py", "-s", "A_mo", "A_nsga", "-d", "JAFFE_SI", "--seeds", "4-5", "--workers", "$W")
        Paso "A B C D en JAFFE_SI, semillas 4-5"       @("run.py", "-s", "A", "B", "C", "D", "-d", "JAFFE_SI", "--seeds", "4-5", "--workers", "$W")
    }
}

# 1. E, H y Dw en caras a 5 semillas (no depende de nadie)
Paso "E H Dw en FEI_1 y JAFFE, semillas 4-5" @("run.py", "-s", "E", "H", "Dw", "-d", "FEI_1", "JAFFE", "--seeds", "4-5", "--workers", "$W")

# 2. JAFFE_SI: multiobjetivo (sobreajuste a las personas) y A-D a 5 semillas
BloqueJaffeSI

# 3. KTH: B y C a 5 semillas (A seeds 4-5 las corre Phillipe)
Paso "B y C en KTH, semillas 4-5" @("run.py", "-s", "B", "C", "-d", "KTH", "--seeds", "4-5", "--svm-primal", "--workers", "$W")

# 4. Segundo intento de JAFFE_SI, por si llego mientras corria lo anterior (salta lo ya hecho)
BloqueJaffeSI

# 5. Trabajo agregado despues (por ejemplo, la estrategia con personas reservadas)
if (Test-Path "scripts\cola_extra.ps1") {
    Write-Host "==== cola_extra.ps1" -ForegroundColor Cyan
    . .\scripts\cola_extra.ps1
}

Write-Host ("==== [{0}] COLA TERMINADA" -f (Get-Date -Format "dd HH:mm")) -ForegroundColor Green
[Cola.Energia]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
Stop-Transcript
