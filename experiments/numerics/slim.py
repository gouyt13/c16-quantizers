"""Drop per-outcome codebooks from results/numerics/numerics_search_<tag>.json (in place) to keep the
committed files small. Cluster representatives, polished configurations and final minima keep
their codebooks; every outcome is reproducible from the recorded seeds and arguments."""

import json
import sys

from experiments.numerics.common import ROOT


def main():
    for tag in sys.argv[1:]:
        p = ROOT / "results" / "numerics" / ("numerics_search_%s.json" % tag)
        s = json.load(open(p))
        n = 0
        for o in s["outcomes"]:
            if o.pop("C", None) is not None:
                n += 1
        s["outcome_codebooks"] = ("omitted from %d outcomes to save space; rerun the recorded command "
                                  "(same seeds) to regenerate" % n) if n else s.get("outcome_codebooks")
        with open(p, "w") as f:
            json.dump(s, f, indent=1)
        print(p, "removed", n)


if __name__ == "__main__":
    main()
