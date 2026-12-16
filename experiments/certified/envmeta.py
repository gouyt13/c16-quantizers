"""Environment metadata for result files."""
import datetime
import os
import platform
import subprocess
import sys
import numpy
import scipy


def _git(*args):
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run(['git', *args], cwd=here, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:      # pragma: no cover
        return f'unavailable: {e}'


def float_mode():
    """Checks of the floating-point environment assumed by the validated computations."""
    a = numpy.float64(2.2250738585072014e-308)                 # smallest normal double
    subnormal = bool(a / 2 > 0 and numpy.nextafter(numpy.float64(0), 1) > 0)
    eps = numpy.float64(2.0) ** -53
    nearest = bool(numpy.float64(1) + eps == 1 and numpy.float64(1) + 3 * eps == 1 + 4 * eps
                   and numpy.float64(-1) - eps == -1)
    return dict(subnormals_preserved=subnormal, round_to_nearest_even=nearest)


def environment():
    return dict(
        float_mode=float_mode(),
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        platform=platform.platform(),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        loadavg=os.getloadavg(),
        python=sys.version.split()[0],
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        git_revision=_git('rev-parse', 'HEAD'),
        git_dirty=bool(_git('status', '--porcelain', '--', '.')),
        argv=sys.argv,
    )
