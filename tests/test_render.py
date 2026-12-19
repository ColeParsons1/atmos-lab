import base64
import contextlib
import csv
import io
import json
import os
import re
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

from atmoslab import scenarios
from atmoslab.cli import main, run
from atmoslab.render import (Recorder, build_report, energy_chart, mass_chart, pv_chart,
                             pv_range_kept)


def payload(html):
    return json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1))


class RenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.rec = run("blob", steps=40, frames=4, nx=32, ny=16)

    def test_recorder_frames_and_sizes(self):
        enc = self.rec.encode()
        self.assertEqual(enc["count"], 5)  # initial state + 4 snapshots
        self.assertEqual(len(base64.b64decode(enc["heights"])), 5 * 32 * 16)
        self.assertEqual(len(base64.b64decode(enc["vorts"])), 5 * 16 * 8)
        self.assertEqual(len(base64.b64decode(enc["quivers"])), 5 * enc["qnx"] * enc["qny"] * 2)
        self.assertEqual(len(enc["hmin"]), 5)

    def test_charts_are_valid_svg(self):
        for svg in (energy_chart(self.rec.stats), mass_chart(self.rec.stats),
                    pv_chart(self.rec.stats)):
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertTrue(any(el.tag.endswith("polyline") for el in root.iter()))

    def test_report_is_self_contained(self):
        html = build_report(self.rec, {"scenario": "blob", "description": "d", "steps": 40,
                                       "dt": 300.0, "dx": 1e5, "f": 1e-4, "g": 9.81})
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        self.assertNotIn("<!--ENERGY-->", html)
        self.assertNotIn("<!--PV-->", html)
        self.assertIn("PV conservation", html)
        self.assertIn("PV range kept", html)
        self.assertNotIn("src=\"http", html)
        d = payload(html)
        self.assertEqual(d["count"], 5)
        self.assertEqual(len(d["stats"]), 5)

    def test_viscous_loss_is_integrated_and_bounded(self):
        st = self.rec.stats
        self.assertEqual(st[0]["visc_loss"], 0.0)
        self.assertTrue(all(b["visc_loss"] <= a["visc_loss"] for a, b in zip(st, st[1:])))
        total = st[-1]["energy"] - st[0]["energy"]
        self.assertLess(total, st[-1]["visc_loss"])   # viscosity is only part of the loss
        self.assertLess(st[-1]["visc_loss"], 0.0)

    def test_front_report_carries_tracer_and_chart(self):
        model, rec = run("front", steps=40, frames=4, nx=32, ny=16)
        enc = rec.encode()
        self.assertEqual(len(base64.b64decode(enc["tracers"])), 5 * 32 * 16)
        self.assertLess(enc["tmin"], 0.0)
        self.assertGreater(enc["tmax"], 0.0)
        self.assertEqual(rec.stats[0]["grad_ratio"], 1.0)
        html = build_report(rec, {"scenario": "front", "description": "d", "steps": 40,
                                  "dt": 150.0, "dx": 5e4, "f": 1e-4, "g": 9.81})
        self.assertIn("Fronts: tracer gradient sharpening", html)
        self.assertIn("final frontal area", html)
        self.assertNotIn("<!--FRONT-->", html)
        # runs without a tracer have neither
        self.assertNotIn("tracers", self.rec.encode())
        plain = build_report(self.rec, {"scenario": "blob", "description": "d", "steps": 40,
                                        "dt": 300.0, "dx": 1e5, "f": 1e-4, "g": 9.81})
        self.assertNotIn("Fronts:", plain)

    def test_pv_range_kept(self):
        st = [{"q_min": 1.0, "q_max": 3.0}, {"q_min": 1.5, "q_max": 2.5}]
        self.assertEqual(pv_range_kept(st), 0.5)
        self.assertEqual(pv_range_kept(st[:1] * 2), 1.0)
        kept = pv_range_kept(self.rec.stats)
        self.assertTrue(0.0 < kept <= 1.0, kept)

    def test_cli_end_to_end(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "r", "report.html")
            with contextlib.redirect_stdout(io.StringIO()) as log:
                self.assertEqual(main(["--scenario", "mountain", "--steps", "30", "--frames", "3",
                                       "--nx", "32", "--ny", "16", "--out", out, "--quiet"]), 0)
            self.assertEqual(log.getvalue(), "")   # --quiet silences the run entirely
            with open(out, encoding="utf-8") as fh:
                d = payload(fh.read())
            self.assertEqual(d["scenario"], "mountain")
            self.assertEqual(d["count"], 4)
            self.assertLess(max(abs(s["drift"]) for s in d["stats"]), 1e-8)
        finally:
            shutil.rmtree(tmp)

    def test_frame_count_never_exceeds_request(self):
        # 10 steps into 4 frames used to record every 2nd step: 5 snapshots
        for steps, frames in ((10, 4), (7, 3), (100, 80), (5, 5), (3, 10)):
            rec = run("blob", steps=steps, frames=frames, nx=16, ny=8)[1]
            self.assertLessEqual(len(rec.stats) - 1, frames, (steps, frames))
            self.assertEqual(rec.stats[-1]["t"], steps * 300.0)

    def test_cli_advection_flag_reaches_model_and_report(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "vl.html")
            with contextlib.redirect_stdout(io.StringIO()) as log:
                main(["--scenario", "blob", "--steps", "20", "--frames", "2", "--nx", "16",
                      "--ny", "8", "--advection", "vanleer", "--out", out])
            self.assertIn("advection: vanleer", log.getvalue())
            with open(out, encoding="utf-8") as fh:
                html = fh.read()
            self.assertEqual(payload(html)["advection"], "vanleer")
            self.assertIn('<td class="v">vanleer</td>', html)
        finally:
            shutil.rmtree(tmp)
        self.assertEqual(run("blob", steps=2, frames=1, nx=16, ny=8,
                             advection="vanleer")[0].advection, "vanleer")

    def test_stats_csv_export(self):
        tmp = tempfile.mkdtemp()
        try:
            for scen, extra in (("blob", False), ("front", True)):
                path = os.path.join(tmp, "sub", scen + ".csv")
                with contextlib.redirect_stdout(io.StringIO()):
                    main(["--scenario", scen, "--steps", "12", "--frames", "3", "--nx", "32",
                          "--ny", "16", "--out", os.path.join(tmp, scen + ".html"),
                          "--stats-csv", path, "--quiet"])
                with open(path, newline="", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                self.assertEqual([r["step"] for r in rows], ["0", "4", "8", "12"])
                self.assertEqual(float(rows[0]["mass_drift"]), 0.0)
                self.assertLess(abs(float(rows[-1]["mass_drift"])), 1e-12)
                self.assertEqual(float(rows[-1]["time_s"]), 12 * (150.0 if extra else 300.0))
                self.assertEqual("front_area" in rows[0], extra)
        finally:
            shutil.rmtree(tmp)

    def test_cli_beta_flag(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "m.html")
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--scenario", "mountain", "--steps", "5", "--frames", "1", "--nx", "16",
                      "--ny", "8", "--beta", "1.6e-11", "--out", out, "--quiet"])
            with open(out, encoding="utf-8") as fh:
                html = fh.read()
            self.assertEqual(payload(html)["beta"], 1.6e-11)
            self.assertIn("beta = 1.6e-11", html)
        finally:
            shutil.rmtree(tmp)
        self.assertEqual(run("rossby", steps=1, frames=1, nx=16, ny=8)[0].beta, 1.6e-11)
        self.assertEqual(run("rossby", steps=1, frames=1, nx=16, ny=8, beta=0.0)[0].beta, 0.0)
        self.assertEqual(run("blob", steps=1, frames=1, nx=16, ny=8)[0].beta, 0.0)

    def test_cli_rejects_bad_arguments(self):
        for bad in (["--steps", "0"], ["--steps", "-5"], ["--frames", "0"],
                    ["--nx", "4"], ["--ny", "0"], ["--nx", "abc"],
                    ["--dt", "0"], ["--dt", "-10"], ["--dt", "nan"],
                    ["--advection", "spectral"]):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                main(["--scenario", "blob", "--out", os.devnull] + bad)
            self.assertEqual(cm.exception.code, 2, bad)
            self.assertIn(bad[0], err.getvalue())

    def test_unstable_time_step_is_refused_up_front(self):
        with self.assertRaises(ValueError) as cm:
            run("blob", steps=5, frames=1, nx=16, ny=8, dt=3000.0)
        self.assertIn("Courant number", str(cm.exception))
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = main(["--scenario", "blob", "--dt", "3000", "--nx", "16", "--ny", "8",
                         "--out", os.devnull])
        self.assertEqual(code, 1)
        self.assertIn("try --dt", err.getvalue())

    def test_report_deterministic(self):
        meta = {"scenario": "jet", "description": "d", "steps": 20, "dt": 150.0,
                "dx": 5e4, "f": 1e-4, "g": 9.81}
        a = build_report(run("jet", steps=20, frames=2, nx=32, ny=16, seed=4)[1], meta)
        b = build_report(run("jet", steps=20, frames=2, nx=32, ny=16, seed=4)[1], meta)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
