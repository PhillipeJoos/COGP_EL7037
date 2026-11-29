"""Lanza scripts/cola_jaffe_si.ps1 en una ventana de PowerShell propia.

Pensado para ejecutarse con el boton Run de VS Code: la cola queda en su propia
consola, independiente de VS Code, asi que cerrar VS Code no la corta.
"""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PS1 = os.path.join(ROOT, "scripts", "cola_jaffe_si.ps1")
CMD = ["powershell", "-NoExit", "-ExecutionPolicy", "Bypass", "-File", PS1]

BREAKAWAY = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB: que no muera junto con la terminal de VS Code
try:
    p = subprocess.Popen(CMD, cwd=ROOT,
                         creationflags=subprocess.CREATE_NEW_CONSOLE | BREAKAWAY)
except OSError:
    p = subprocess.Popen(CMD, cwd=ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE)
print(f"Cola lanzada en una ventana nueva de PowerShell (PID {p.pid}).")
