import os

import mumot
from mumot.models import parseModel

MODEL = os.linesep.join([
    "U -> A : g_A",
    "U -> B : g_B",
    "A -> U : a_A",
    "B -> U : a_B",
    "A + U -> A + A : r_A",
    "B + U -> B + B : r_B",
    "A + B -> A + U : s",
    "A + B -> B + U : s"])


def test_multicontroller_bookmark_keeps_params_of_constituent_views():
    r"""Parameters given to a constituent view (rather than to the multicontroller) must be in the bookmark,
    otherwise the bookmark is incomplete and the pasted command has a widget for them instead."""
    model = parseModel(MODEL).substitute('U = N - A - B')
    model = model.substitute(r'a_A = 1, a_B = 1, g_A = \Delta, g_B = \Delta, r_A = 1, r_B = 1')
    stream1 = model.stream('A', 'B', silent=True, params=[(r'\Delta', 0)])
    stream2 = model.stream('A', 'B', silent=True, params=[(r'\Delta', 1)])
    mc = mumot.MuMoTmultiController([stream1, stream2], silent=True)
    bookmark = mc._view._print_standalone_view_cmd(True)
    assert r"params = [('\\Delta', 0)]" in bookmark, bookmark
    assert r"params = [('\\Delta', 1)]" in bookmark, bookmark


def test_multicontroller_bookmark_keeps_constituent_value_that_overrides_mc_param():
    r"""A constituent view fixing a parameter the multicontroller also fixes, to a different value,
    keeps its own value in effect, so the bookmark must carry it."""
    model = parseModel(MODEL).substitute('U = N - A - B')
    model = model.substitute(r'a_A = 1, a_B = 1, g_A = \Delta, g_B = \Delta, r_A = 1, r_B = 1')
    stream1 = model.stream('A', 'B', silent=True, params=[(r'\Delta', 1)])
    stream2 = model.stream('A', 'B', silent=True, params=[(r'\Delta', 2)])
    mc = mumot.MuMoTmultiController([stream1, stream2], params=[(r'\Delta', 2)], silent=True)
    bookmark = mc._view._print_standalone_view_cmd(True)
    assert r"params = [('\\Delta', 1)]" in bookmark, bookmark
