"""The Python environment MetalRouter runs in (numpy + PyObjC Metal), separate from KiCad's Python.

Search order: $METALROUTER_PYTHON, then the plugin's own environment in
~/Library/Application Support/MetalRouter/venv. install() creates that environment with a system Python 3.9+
and installs the router's requirements from PyPI (asked for in the dialog first).
"""

import os
import subprocess
from pathlib import Path

HOME = Path.home() / 'Library' / 'Application Support' / 'MetalRouter'
VENV = HOME / 'venv'
CHECK = 'import numpy, Metal; d = Metal.MTLCreateSystemDefaultDevice(); assert d is not None; print(d.name())'
BASES = ['/opt/homebrew/bin/python3', '/usr/local/bin/python3', '/usr/bin/python3']
REQUIREMENTS = ['numpy', 'pyobjc-framework-Metal']


def clean_env():
    """Environment for child processes. Inside KiCad, PYTHONHOME/PYTHONPATH point at KiCad's own Python and
    DYLD_* at its libraries; a different Python started with them crashes at once."""
    return {k: v for k, v in os.environ.items()
            if not (k.startswith(('PYTHON', 'DYLD_')) or k == '__PYVENV_LAUNCHER__')}


def works(py):
    try:
        r = subprocess.run([py, '-c', CHECK], capture_output=True, text=True, timeout=60, env=clean_env())
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def find_python():
    cands = [os.environ.get('METALROUTER_PYTHON'), str(VENV / 'bin' / 'python3')]
    for py in cands:
        if py and Path(py).is_file() and works(py):
            return py
    return None


def base_python():
    for py in BASES:
        if not Path(py).is_file():
            continue
        try:
            r = subprocess.run([py, '-c', 'import sys, venv; print(sys.version_info >= (3, 9))'],
                               capture_output=True, text=True, timeout=60, env=clean_env())
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0 and r.stdout.strip() == 'True':
            return py
    return None


def install(on_line=print):
    """Create the venv and install the requirements. Returns the venv's python or None."""
    base = base_python()
    if not base:
        on_line('No Python 3.9+ found. Install the Xcode command line tools (xcode-select --install) '
                'or Python from python.org / Homebrew, then try again.')
        return None
    HOME.mkdir(parents=True, exist_ok=True)
    steps = [[base, '-m', 'venv', str(VENV)],
             [str(VENV / 'bin' / 'python3'), '-m', 'pip', 'install', '--upgrade', 'pip'],
             [str(VENV / 'bin' / 'python3'), '-m', 'pip', 'install'] + REQUIREMENTS]
    for cmd in steps:
        on_line('$ ' + ' '.join(cmd))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             env=clean_env())
        for line in p.stdout:
            on_line(line.rstrip())
        if p.wait() != 0:
            on_line('failed')
            return None
    py = str(VENV / 'bin' / 'python3')
    return py if works(py) else None
