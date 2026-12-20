"""AHS-only evaluation through the same runtime as MATCH."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.param import args
from src.vlnce_src.match_eval import main

if __name__ == "__main__":
    os.environ["MATCH_EVAL_LABEL"] = "ahs_only"
    args.trajcorr_mode = "off"
    args.enable_ncn = False
    main()
