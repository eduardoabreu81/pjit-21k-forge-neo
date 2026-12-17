# P-JiT 21K support for Forge Neo
# Entry point: Forge Neo imports every scripts/*.py at startup, before the UI and before any model loads, which is when
# the model gets registered in the checkpoint list. Everything runs in the module scope; any failure leaves Forge Neo
# unchanged and says so in the console. On reForge (Panchovix) the model is registered in ComfyUI's code
# (forge_pjit/reforge.py).

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False
REFORGE = False
HOST = "Forge Neo"

try:
    from forge_pjit import reforge

    if reforge.available():
        HOST = "reForge"
        _problems = reforge.check()
        if _problems:
            reforge.report(_problems)
        else:
            reforge.apply()
            ENABLED = REFORGE = True
    else:
        from forge_pjit.native import compat

        _problems = compat.check()
        if _problems:
            compat.report(_problems)
        else:
            from forge_pjit.native import patches

            patches.apply()
            ENABLED = True
except Exception:
    print(f"[P-JiT] failed to enable, {HOST} is unchanged:")
    traceback.print_exc()

if ENABLED and not REFORGE:
    try:
        from forge_pjit.native import presets

        presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:
        print(f"[P-JiT] could not add its UI preset: {e}")
