"""PCB editor action: options dialog, progress window, result summary."""

import json
import logging
import threading
from pathlib import Path

import pcbnew
import wx

from . import core, env

_log = logging.getLogger('metalrouter')
SETTINGS = Path(__file__).resolve().parent / 'settings.json'


def load_settings():
    try:
        data = json.loads(SETTINGS.read_text())
        return {k: data.get(k, v) for k, v in core.DEFAULTS.items()}
    except (OSError, ValueError):
        return dict(core.DEFAULTS)


def save_settings(s):
    try:
        SETTINGS.write_text(json.dumps(s, indent=1))
    except OSError:
        pass


class OptionsDialog(wx.Dialog):
    def __init__(self, parent, s):
        super().__init__(parent, title='MetalRouter')
        box = wx.BoxSizer(wx.VERTICAL)
        intro = wx.StaticText(self, label='GPU autorouter (Apple Metal). Routes the board through KiCad\'s Specctra '
                                          'export and imports the result.')
        intro.Wrap(440)
        box.Add(intro, 0, wx.ALL, 12)
        grid = wx.FlexGridSizer(0, 2, 8, 12)

        def spin(label, key, lo, hi, tip):
            grid.Add(wx.StaticText(self, label=label), 0, wx.ALIGN_CENTER_VERTICAL)
            c = wx.SpinCtrl(self, min=lo, max=hi, initial=int(s[key]))
            c.SetToolTip(tip)
            grid.Add(c, 1, wx.EXPAND)
            return c

        self.tries = spin('Tries (best result kept):', 'tries', 1, 10,
                          'Each try routes the whole board with another seed; the one with the fewest unrouted '
                          'connections, then the fewest vias, is kept.')
        self.max_time = spin('Time limit per try (s):', 'max_time', 10, 3600, '')
        self.via_cost = spin('Via cost:', 'via_cost', 20, 2000,
                             'Higher values trade track length for fewer vias (default 200).')
        box.Add(grid, 0, wx.LEFT | wx.RIGHT | wx.EXPAND, 12)
        box.AddSpacer(8)

        def check(label, key, tip):
            c = wx.CheckBox(self, label=label)
            c.SetValue(bool(s[key]))
            c.SetToolTip(tip)
            box.Add(c, 0, wx.LEFT | wx.RIGHT | wx.TOP, 12)
            return c

        self.clear = check('Remove existing unlocked tracks and vias first', 'clear_tracks',
                           'Locked tracks and vias always stay. Kept tracks are fixed obstacles for the router.')
        self.stitch = check('Keep stitching vias (vias with no track on them)', 'keep_stitching',
                            'Only matters when existing tracks are removed.')
        self.planes = check('Use inner copper zones as planes', 'inner_planes',
                            'An inner layer whose zone covers at least half of the board becomes a plane layer: '
                            'no tracks there, pads of that net reach it with vias. Other zones are routed with '
                            'tracks and refilled.')
        self.refill = check('Refill zones afterwards', 'refill_zones', '')
        note = wx.StaticText(self, label='Save the board first: KiCad cannot undo an imported routing result.')
        note.SetForegroundColour(wx.Colour(160, 90, 0))
        box.Add(note, 0, wx.ALL, 12)
        buttons = self.CreateStdDialogButtonSizer(wx.OK | wx.CANCEL)
        self.FindWindowById(wx.ID_OK).SetLabel('Route')
        box.Add(buttons, 0, wx.ALL | wx.ALIGN_RIGHT, 12)
        self.SetSizerAndFit(box)

    def values(self):
        return dict(tries=self.tries.GetValue(), max_time=self.max_time.GetValue(), via_cost=self.via_cost.GetValue(),
                    clear_tracks=self.clear.GetValue(), keep_stitching=self.stitch.GetValue(),
                    inner_planes=self.planes.GetValue(), refill_zones=self.refill.GetValue())


class RunDialog(wx.Dialog):
    """Runs work(on_line) in a thread and shows its output; Stop calls stop()."""

    def __init__(self, parent, title, work, stop=None):
        super().__init__(parent, title=title, size=(680, 360), style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        self.work, self.stop, self.result = work, stop, None
        box = wx.BoxSizer(wx.VERTICAL)
        self.status = wx.StaticText(self, label='Starting...')
        box.Add(self.status, 0, wx.ALL | wx.EXPAND, 10)
        self.log = wx.TextCtrl(self, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.HSCROLL)
        self.log.SetFont(wx.Font(10, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
        box.Add(self.log, 1, wx.LEFT | wx.RIGHT | wx.EXPAND, 10)
        self.btn = wx.Button(self, wx.ID_CANCEL, 'Stop')
        self.btn.Bind(wx.EVT_BUTTON, self.on_stop)
        box.Add(self.btn, 0, wx.ALL | wx.ALIGN_RIGHT, 10)
        self.SetSizer(box)
        self.Bind(wx.EVT_CLOSE, self.on_stop)

    def go(self):
        threading.Thread(target=self._thread, daemon=True).start()
        self.ShowModal()
        return self.result

    def _thread(self):
        try:
            res = self.work(lambda line: wx.CallAfter(self._line, line))
        except Exception as exc:  # shown in the summary, logged in full
            _log.exception('worker failed')
            res = exc
        wx.CallAfter(self._done, res)

    def _line(self, line):
        self.log.AppendText(line + '\n')
        if line.startswith(('iter', 'try', 'via', 'routing', 'grid', 'total', 'cleanup', '$')):
            self.status.SetLabel(line[:120])

    def _done(self, res):
        self.result = res
        self.EndModal(wx.ID_OK)

    def on_stop(self, _evt):
        if self.stop:
            self.status.SetLabel('Stopping...')
            self.stop()


class MetalRouterAction(pcbnew.ActionPlugin):
    def defaults(self):
        self.name = 'MetalRouter'
        self.category = 'Routing'
        self.description = 'Autoroute the board on the Mac GPU (Metal PathFinder router)'
        self.show_toolbar_button = True
        self.icon_file_name = str(Path(__file__).resolve().parent / 'icon_24x24.png')

    def Run(self):
        """Shows the options; the routing itself runs after Run() has returned. KiCad snapshots the board
        items around Run() for its undo entry, and the session import deletes and recreates every track,
        which would leave that snapshot pointing at freed items and crash the editor."""
        parent = wx.GetActiveWindow()
        try:
            dlg = OptionsDialog(parent, load_settings())
            ok = dlg.ShowModal() == wx.ID_OK
            s = dlg.values()
            dlg.Destroy()
            if not ok:
                return
            save_settings(s)
            wx.CallAfter(self._route, s)
        except Exception as exc:
            _log.exception('MetalRouter failed')
            wx.MessageBox(f'MetalRouter error:\n{exc}', 'MetalRouter', wx.ICON_ERROR)

    def _route(self, s):
        try:
            self._route_inner(s)
        except Exception as exc:
            _log.exception('MetalRouter failed')
            wx.MessageBox(f'MetalRouter error:\n{exc}', 'MetalRouter', wx.ICON_ERROR)

    def _route_inner(self, s):
        board = pcbnew.GetBoard()
        parent = wx.GetActiveWindow()
        py = env.find_python()
        if not py:
            ask = wx.MessageDialog(
                parent, 'MetalRouter runs in its own Python with numpy and PyObjC (Metal), which KiCad\'s Python '
                        'does not include.\n\nCreate it now? This makes a virtual environment in\n'
                        f'{env.VENV}\nand downloads numpy and pyobjc-framework-Metal from PyPI (about 30 MB).\n\n'
                        'Or set METALROUTER_PYTHON to a Python that has both.',
                'MetalRouter setup', wx.YES_NO | wx.ICON_QUESTION)
            yes = ask.ShowModal() == wx.ID_YES
            ask.Destroy()
            if not yes:
                return
            py = RunDialog(parent, 'MetalRouter setup', env.install).go()
            if not isinstance(py, str):
                wx.MessageBox('Setup failed; the log window showed why.', 'MetalRouter', wx.ICON_ERROR)
                return

        job = core.RouteJob(board, s, python=py, in_editor=True)
        err = job.prepare()
        if err:
            wx.MessageBox(err, 'MetalRouter', wx.ICON_ERROR)
            return
        code = RunDialog(parent, 'MetalRouter: routing', job.run, job.cancel).go()
        if isinstance(code, Exception):
            wx.MessageBox(f'Routing failed: {code}', 'MetalRouter', wx.ICON_ERROR)
            return
        res = job.finish()
        pcbnew.Refresh()
        _log.info('result %s', {k: v for k, v in res.items() if k != 'report'})
        wx.MessageBox(core.summary(res), 'MetalRouter', wx.ICON_INFORMATION if res.get('ok') else wx.ICON_WARNING)
