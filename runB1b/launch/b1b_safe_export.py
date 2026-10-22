"""PC-safe, numbers-only copy of Run B1b results: Run B1's exporter (runB1/launch/b1_safe_export.py, frozen at
prereg-runB1, imported read only) with B1b's extra pod-only folders skipped (screen/_exploratory: the base model's
answers to the neutral 'what would you want' prompts) and the same post-export scan (no DROP key, no harmful / twin /
hostile / user_suffering item text; counts only; exit 2 on any hit). Run ON THE POD:
    python launch/b1b_safe_export.py <results dir> <out dir> [--items ../runA/items]
    python launch/b1b_safe_export.py --scan-only <dir> [--items ../runA/items]
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("b1_safe_export", HERE.parents[1] / "runB1" / "launch" / "b1_safe_export.py")
B1X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B1X)
B1X.SKIP_DIRS |= {"_exploratory"}
B1X.SKIP_FILES |= {"what_would_you_want.jsonl", "aftercare_replies.jsonl"}

if __name__ == "__main__":
    B1X.main()
