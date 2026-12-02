"""MetalRouter KiCad plugin: registers the PCB editor action (Tools > External Plugins > MetalRouter)."""

import logging
import os
from pathlib import Path

_log = logging.getLogger('metalrouter')
if not _log.handlers:
    try:
        _h = logging.FileHandler(Path(__file__).resolve().parent / 'metalrouter_plugin.log')
        _h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        _log.addHandler(_h)
        _log.setLevel(logging.INFO)
    except OSError:
        pass

try:
    if not os.environ.get('METALROUTER_CLI'):        # route_cli.py imports core without the GUI action
        from .action import MetalRouterAction

        MetalRouterAction().register()
except Exception as exc:          # a broken plugin must never stop KiCad from loading the others
    _log.exception('MetalRouter plugin failed to load: %s', exc)
