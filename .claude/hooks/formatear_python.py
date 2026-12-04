"""Hook PostToolUse: formatea con ruff el archivo .py que Claude acaba de escribir o editar.

Claude Code pasa por stdin un JSON con `tool_input.file_path`. Si el archivo es Python
y ruff está instalado, lo formatea y aplica los arreglos automáticos seguros.
Nunca bloquea: si algo falla, sale con código 0 sin decir nada.
"""

import json
import shutil
import subprocess
import sys


def main() -> None:
    try:
        datos = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return

    ruta = (datos.get("tool_input") or {}).get("file_path", "")
    if not ruta.endswith(".py"):
        return

    ruff = shutil.which("ruff")
    if ruff is None:
        return

    subprocess.run([ruff, "format", "--quiet", ruta], check=False)
    subprocess.run([ruff, "check", "--fix", "--quiet", ruta], check=False)


if __name__ == "__main__":
    main()
    sys.exit(0)
