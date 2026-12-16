"""Align the official RSLM1 table to C16-4D and the RSLM2 table to C16-2D."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from c16.align import align
from c16.codebooks import RSLM1, RSLM2, c16, c16_2d
from experiments.common import write


def main():
    for name, B, C in (("rslm1", RSLM1, c16()), ("rslm2", RSLM2, c16_2d())):
        res = align(B, C, starts=1024, seed=20261106)
        print(name, {k: v for k, v in res.items() if k not in ("Q", "perm")})
        write(f"population/alignment_{name}.json", {"experiment": f"alignment_{name}", "result": res})


if __name__ == "__main__":
    main()
