"""Frame recording and the self-contained report.html writer."""

from __future__ import annotations

import base64
import json
import math

from . import diagnostics


class Recorder:
    """Collects compact snapshots of a running model.

    Per frame: depth (full grid, quantised later to uint8), vorticity
    (2x2-averaged), a sub-sampled velocity field for quiver arrows, and the
    integral diagnostics.
    """

    def __init__(self, model, quiver_stride=8):
        self.nx, self.ny = model.nx, model.ny
        self.stride = quiver_stride
        self.heights = []
        self.vorts = []
        self.quivers = []
        self.stats = []
        self.mass0 = diagnostics.total_mass(model)
        # running time integral of the Laplacian-viscosity energy loss
        # (trapezoid rule between snapshots)
        self.visc_loss = 0.0
        self._visc_rate = None
        # tracer runs (e.g. the front scenario): fronts are zones whose
        # gradient beats the starting peak, unless the scenario says otherwise
        self.tracers = [] if model.tracer is not None else None
        if model.tracer is not None:
            self.front_threshold = (getattr(model, "front_threshold", None)
                                    or max(diagnostics.tracer_gradient(model)) or 1.0)
        self.capture(model)

    def capture(self, m):
        nx, ny = self.nx, self.ny
        self.heights.append(m.surface())
        z = diagnostics.vorticity(m)
        hx, hy = nx // 2, ny // 2
        zz = []
        for j in range(hy):
            r0, r1 = 2 * j * nx, (2 * j + 1) * nx
            for i in range(hx):
                zz.append(0.25 * (z[r0 + 2 * i] + z[r0 + 2 * i + 1]
                                  + z[r1 + 2 * i] + z[r1 + 2 * i + 1]))
        self.vorts.append(zz)
        uc, vc = diagnostics.cell_velocity(m)
        s = self.stride
        q = []
        for j in range(s // 2, ny, s):
            for i in range(s // 2, nx, s):
                c = j * nx + i
                q.append((uc[c], vc[c]))
        self.quivers.append(q)
        st = diagnostics.summary(m)
        st["mass_drift"] = (st["mass"] - self.mass0) / self.mass0
        st["step"] = m.steps
        rate = diagnostics.laplacian_dissipation(m)
        if self._visc_rate is not None:
            self.visc_loss += 0.5 * (rate + self._visc_rate[0]) * (m.time - self._visc_rate[1])
        self._visc_rate = (rate, m.time)
        st["visc_loss"] = self.visc_loss
        if self.tracers is not None:
            self.tracers.append(list(m.tracer))
            fs = diagnostics.front_stats(m, self.front_threshold)
            st["grad_ratio"] = fs["grad_max"] / self.front_threshold
            st["front_area"] = fs["front_area"]
            st["frontogenesis"] = fs["frontogenesis"]
        self.stats.append(st)

    # ---------------------------------------------------------- encoding
    def encode(self):
        # depth is scaled per frame so late, low-amplitude structure (gravity
        # waves after a collapse) stays visible; the legend follows the frame
        hb = bytearray()
        hmins, hmaxs = [], []
        for f in self.heights:
            lo, hi = min(f), max(f)
            span = (hi - lo) or 1.0
            hmins.append(round(lo, 2))
            hmaxs.append(round(hi, 2))
            hb.extend(int(round(255 * (x - lo) / span)) for x in f)
        allz = sorted(abs(x) for f in self.vorts for x in f)
        zmax = allz[int(0.995 * (len(allz) - 1))] or 1e-12
        zb = bytearray()
        for f in self.vorts:
            zb.extend(max(0, min(255, int(round(127.5 + 127.5 * x / zmax)))) for x in f)
        smax = max(math.hypot(a, b) for f in self.quivers for a, b in f) or 1.0
        qb = bytearray()
        for f in self.quivers:
            for a, b in f:
                qb.append(int(round(127 * a / smax)) & 0xFF)
                qb.append(int(round(127 * b / smax)) & 0xFF)
        extra = {}
        if self.tracers:
            tmin = min(min(f) for f in self.tracers)
            tmax = max(max(f) for f in self.tracers)
            span = (tmax - tmin) or 1.0
            tb = bytearray()
            for f in self.tracers:
                tb.extend(max(0, min(255, int(round(255 * (x - tmin) / span)))) for x in f)
            extra = {"tracers": base64.b64encode(bytes(tb)).decode("ascii"),
                     "tmin": round(tmin, 3), "tmax": round(tmax, 3)}
        return {
            **extra,
            "count": len(self.heights),
            "hmin": hmins, "hmax": hmaxs, "zmax": zmax, "smax": smax,
            "heights": base64.b64encode(bytes(hb)).decode("ascii"),
            "vorts": base64.b64encode(bytes(zb)).decode("ascii"),
            "quivers": base64.b64encode(bytes(qb)).decode("ascii"),
            "qnx": len(range(self.stride // 2, self.nx, self.stride)),
            "qny": len(range(self.stride // 2, self.ny, self.stride)),
            "stride": self.stride,
        }


# ------------------------------------------------------------------ charts
def _fmt(x):
    if x == 0:
        return "0"
    if abs(x) >= 1e4 or abs(x) < 1e-2:
        return "%.1e" % x
    return "%.3g" % x


def svg_line_chart(series, xs, title, x_label, width=640, height=220,
                   y_fmt=_fmt, zero_line=False):
    """Render ``series`` (list of (label, colour, values)) as an SVG string."""
    ml, mr, mt, mb = 64, 16, 28, 36
    pw, ph = width - ml - mr, height - mt - mb
    allv = [v for _, _, vals in series for v in vals]
    lo, hi = min(allv), max(allv)
    if zero_line:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi - lo < 1e-300:
        pad = abs(hi) * 0.05 or 1e-15   # e.g. a mass drift that is exactly zero
        lo, hi = lo - pad, hi + pad
    else:
        pad = 0.06 * (hi - lo)
        lo, hi = lo - pad, hi + pad
    x0, x1 = xs[0], xs[-1] if xs[-1] != xs[0] else xs[0] + 1

    def X(x):
        return ml + pw * (x - x0) / (x1 - x0)

    def Y(y):
        return mt + ph * (1 - (y - lo) / (hi - lo))

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" class="chart">'
           % (width, height),
           '<text x="%d" y="18" class="ct">%s</text>' % (ml, title)]
    for k in range(5):
        yv = lo + (hi - lo) * k / 4
        y = Y(yv)
        out.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" class="grid"/>'
                   % (ml, ml + pw, y, y))
        out.append('<text x="%d" y="%.1f" class="tick" text-anchor="end">%s</text>'
                   % (ml - 6, y + 4, y_fmt(yv)))
    for k in range(6):
        xv = x0 + (x1 - x0) * k / 5
        x = X(xv)
        out.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%.1f</text>'
                   % (x, mt + ph + 16, xv))
    out.append('<text x="%d" y="%d" class="tick" text-anchor="middle">%s</text>'
               % (ml + pw // 2, height - 4, x_label))
    if zero_line and lo < 0 < hi:
        out.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" class="zero"/>'
                   % (ml, ml + pw, Y(0), Y(0)))
    for label, colour, vals in reversed(series):
        pts = " ".join("%.1f,%.1f" % (X(x), Y(y)) for x, y in zip(xs, vals))
        out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.8"/>'
                   % (pts, colour))
    lx = ml + 8
    for label, colour, vals in series:
        out.append('<rect x="%d" y="%d" width="10" height="10" fill="%s"/>'
                   % (lx, mt + 6, colour))
        out.append('<text x="%d" y="%d" class="lg">%s</text>'
                   % (lx + 14, mt + 15, label))
        lx += 14 + 6 * len(label) + 18   # ~6 px per 11 px glyph, then a gap
    out.append("</svg>")
    return "\n".join(out)


def energy_chart(stats):
    days = [s["t"] / 86400.0 for s in stats]
    e0 = stats[0]["energy"] or 1.0
    return svg_line_chart(
        [("kinetic", "#4fc3f7", [s["ke"] / e0 for s in stats]),
         ("potential", "#ffb74d", [s["pe"] / e0 for s in stats]),
         ("total", "#e6e9ef", [s["energy"] / e0 for s in stats]),
         ("lost to viscosity", "#e57373", [s["visc_loss"] / e0 for s in stats])],
        days, "Energy (fraction of initial total)", "time (days)",
        y_fmt=lambda v: "%.2f" % v, zero_line=True)


def mass_chart(stats):
    days = [s["t"] / 86400.0 for s in stats]
    return svg_line_chart(
        [("relative mass drift", "#81c784", [s["mass_drift"] for s in stats])],
        days, "Mass conservation: (M - M0) / M0", "time (days)", zero_line=True)


def pv_chart(stats):
    """Potential-vorticity conservation: potential enstrophy and the PV range
    (max q - min q), each as a fraction of its starting value. Both stay at
    1 in the inviscid equations; numerical diffusion pulls them down."""
    days = [s["t"] / 86400.0 for s in stats]
    z0 = stats[0]["penstrophy"] or 1.0
    r0 = (stats[0]["q_max"] - stats[0]["q_min"]) or 1.0
    return svg_line_chart(
        [("PV range", "#ce93d8", [(s["q_max"] - s["q_min"]) / r0 for s in stats]),
         ("potential enstrophy", "#4db6ac", [s["penstrophy"] / z0 for s in stats])],
        days, "PV conservation (fraction of starting value)", "time (days)",
        y_fmt=lambda v: "%.3f" % v)


def front_chart(stats):
    """Front strength over time: peak tracer gradient relative to the
    starting peak, and the share of the domain that counts as frontal."""
    days = [s["t"] / 86400.0 for s in stats]
    return svg_line_chart(
        [("peak gradient / starting peak", "#ff8a65", [s["grad_ratio"] for s in stats]),
         ("frontal area (fraction)", "#90caf9", [s["front_area"] for s in stats])],
        days, "Fronts: tracer gradient sharpening", "time (days)",
        y_fmt=lambda v: "%.2f" % v, zero_line=True)


def pv_range_kept(stats):
    r0 = stats[0]["q_max"] - stats[0]["q_min"]
    return (stats[-1]["q_max"] - stats[-1]["q_min"]) / r0 if r0 else 1.0


# ------------------------------------------------------------------ html
def build_report(recorder, meta):
    payload = dict(meta)
    payload.update(recorder.encode())
    payload["nx"], payload["ny"] = recorder.nx, recorder.ny
    payload["stats"] = [{"t": round(s["t"] / 3600.0, 3),
                         "ke": float("%.4g" % s["ke"]),
                         "pe": float("%.4g" % s["pe"]),
                         "drift": float("%.3g" % s["mass_drift"]),
                         "spd": round(s["max_speed"], 2),
                         "zeta": float("%.3g" % s["zeta_max"])} for s in recorder.stats]
    st = recorder.stats
    summary_rows = [
        ("simulated time", "%.2f days" % (st[-1]["t"] / 86400.0)),
        ("steps / dt", "%d / %g s" % (meta["steps"], meta["dt"])),
        ("advection", meta.get("advection", "upwind")),
        ("Coriolis", "f = %g 1/s" % meta["f"] + (", beta = %g 1/(m s)" % meta["beta"]
                                                 if meta.get("beta") else " (f-plane)")),
        ("max |mass drift|", "%.2e" % max(abs(s["mass_drift"]) for s in st)),
        ("energy change", "%+.2f %%" % (100 * (st[-1]["energy"] / st[0]["energy"] - 1))),
        ("of which viscosity", "%+.2f %%" % (100 * st[-1]["visc_loss"] / st[0]["energy"])),
        ("of which advection, stepping", "%+.2f %%"
         % (100 * (st[-1]["energy"] - st[0]["energy"] - st[-1]["visc_loss"]) / st[0]["energy"])),
        ("PV range kept", "%.1f %%" % (100 * pv_range_kept(st))),
        ("potential enstrophy change", "%+.2f %%"
         % (100 * (st[-1]["penstrophy"] / st[0]["penstrophy"] - 1))),
        ("peak wind", "%.1f m/s" % max(s["max_speed"] for s in st)),
    ]
    if "grad_ratio" in st[0]:
        summary_rows += [
            ("peak front gradient", "%.2fx starting" % max(s["grad_ratio"] for s in st)),
            ("final frontal area", "%.1f %%" % (100 * st[-1]["front_area"])),
        ]
    summary_rows += [
        ("peak |vorticity|", "%.2e 1/s" % max(s["zeta_max"] for s in st)),
        ("depth range", "%.0f to %.0f m" % (min(s["h_min"] for s in st),
                                           max(s["h_max"] for s in st))),
        ("wall time", "%.1f s" % meta.get("wall", 0.0)),
    ]
    rows = "\n".join('<tr><td class="k">%s</td><td class="v">%s</td></tr>' % r
                     for r in summary_rows)
    html = HTML.replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))
    html = html.replace("<!--ENERGY-->", energy_chart(st))
    html = html.replace("<!--MASS-->", mass_chart(st))
    html = html.replace("<!--PV-->", pv_chart(st))
    html = html.replace("<!--FRONT-->", '<div class="panel">%s</div>' % front_chart(st)
                        if "grad_ratio" in st[0] else "")
    html = html.replace("<!--SUMMARY-->", rows)
    return html


def write_report(path, recorder, meta):
    html = build_report(recorder, meta)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return len(html.encode("utf-8"))


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>atmos-lab report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#0d1117; --panel:#161b22; --ink:#e6e9ef; --dim:#8b949e; --acc:#4fc3f7; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:14px/1.45 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  header { padding:18px 24px 6px; }
  h1 { margin:0; font-size:20px; } h1 span { color:var(--acc); }
  .sub { color:var(--dim); }
  main { padding:12px 24px 28px; display:grid; gap:18px;
         grid-template-columns:minmax(0, 800px) minmax(260px, 340px); align-items:start; }
  @media (max-width: 1100px) { main { grid-template-columns:1fr; } }
  .panel { background:var(--panel); border-radius:10px; padding:14px 16px; }
  canvas#map { width:100%; aspect-ratio:2 / 1; display:block; border-radius:4px; background:#000; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin:8px 0; }
  button, select { background:#21262d; color:var(--ink); border:1px solid #30363d;
                   border-radius:6px; padding:6px 10px; font:inherit; cursor:pointer; }
  button:hover { border-color:var(--acc); }
  input[type=range] { flex:1; accent-color:var(--acc); }
  label { color:var(--dim); }
  table { width:100%; border-collapse:collapse; }
  td { padding:3px 0; } td.v { text-align:right; font-variant-numeric:tabular-nums; }
  .k { color:var(--dim); }
  h3 { margin:12px 0 6px; font-size:12px; color:var(--dim); text-transform:uppercase; letter-spacing:.6px; }
  canvas#bar { width:100%; height:14px; display:block; border-radius:3px; }
  .legend { display:flex; justify-content:space-between; color:var(--dim); font-size:12px; }
  .charts { grid-column:1 / -1; display:grid; gap:18px; grid-template-columns:repeat(auto-fit, minmax(380px, 1fr)); }
  svg.chart { width:100%; height:auto; display:block; }
  svg .ct { fill:var(--ink); font-size:13px; font-weight:600; }
  svg .tick { fill:var(--dim); font-size:11px; }
  svg .lg { fill:var(--ink); font-size:11px; }
  svg .grid { stroke:#30363d; stroke-width:1; }
  svg .zero { stroke:#8b949e; stroke-dasharray:4 3; }
</style>
</head>
<body>
<header>
  <h1><span>atmos-lab</span> &middot; shallow-water diagnostics</h1>
  <div class="sub" id="sub"></div>
</header>
<main>
  <div class="panel">
    <canvas id="map" width="1024" height="512"></canvas>
    <div class="row">
      <button id="play">&#10074;&#10074; Pause</button>
      <button id="prev">&#9664;</button><button id="next">&#9654;</button>
      <input type="range" id="seek" min="0" value="0">
      <select id="speed"><option value="4">slow</option><option value="10" selected>normal</option><option value="24">fast</option></select>
    </div>
    <div class="row">
      <label>Field <select id="field"><option value="h">surface height</option><option value="z">relative vorticity</option></select></label>
      <label><input type="checkbox" id="quiver" checked> wind arrows</label>
      <label><input type="checkbox" id="smooth" checked> smooth</label>
    </div>
  </div>
  <div class="panel">
    <h3>Legend</h3>
    <canvas id="bar" width="256" height="14"></canvas>
    <div class="legend"><span id="lmin"></span><span id="lname"></span><span id="lmax"></span></div>
    <div class="k" style="margin-top:6px;font-size:12px">Arrows: wind at cell centres, longest = <span id="smax"></span> m/s.
      Domain is periodic west&ndash;east with walls to the north and south.</div>
    <h3>Frame</h3>
    <table>
      <tr><td class="k">frame</td><td class="v" id="ff"></td></tr>
      <tr><td class="k">time</td><td class="v" id="ft"></td></tr>
      <tr><td class="k">max wind</td><td class="v" id="fs"></td></tr>
      <tr><td class="k">max |&zeta;|</td><td class="v" id="fz"></td></tr>
      <tr><td class="k">mass drift</td><td class="v" id="fm"></td></tr>
    </table>
    <h3>Run summary</h3>
    <table>
<!--SUMMARY-->
    </table>
  </div>
  <div class="charts">
    <div class="panel"><!--ENERGY--></div>
    <div class="panel"><!--MASS--></div>
    <div class="panel"><!--PV--></div>
    <!--FRONT-->
  </div>
</main>
<script>
const D = /*__DATA__*/null;
const NX = D.nx, NY = D.ny, HX = NX >> 1, HY = NY >> 1;
function bytesOf(b64) { const s = atob(b64), a = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; }
const H = bytesOf(D.heights), Z = bytesOf(D.vorts), Q = new Int8Array(bytesOf(D.quivers).buffer);
const T = D.tracers ? bytesOf(D.tracers) : null;
if (T) { const o = document.createElement('option'); o.value = 't'; o.textContent = 'tracer (temperature)';
  document.getElementById('field').appendChild(o); }
document.getElementById('sub').textContent = D.scenario + ' \u2014 ' + D.description + ' \u00b7 ' +
  NX + '\u00d7' + NY + ' cells of ' + (D.dx / 1000) + ' km \u00b7 f = ' + D.f + ' s\u207b\u00b9';

function ramp(stops) {
  const lut = new Uint8Array(768);
  for (let i = 0; i < 256; i++) {
    const x = i / 255; let k = 0;
    while (k < stops.length - 2 && x > stops[k + 1][0]) k++;
    const a = stops[k], b = stops[k + 1], t = Math.min(1, Math.max(0, (x - a[0]) / (b[0] - a[0])));
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = Math.round(a[1][c] + (b[1][c] - a[1][c]) * t);
  }
  return lut;
}
const LUT = {
  h: ramp([[0,[20,30,90]],[0.25,[30,110,170]],[0.5,[90,180,160]],[0.75,[230,200,90]],[1,[200,60,40]]]),
  z: ramp([[0,[40,80,200]],[0.45,[180,210,240]],[0.5,[245,245,245]],[0.55,[245,200,190]],[1,[200,40,40]]]),
  t: ramp([[0,[49,54,149]],[0.25,[116,173,209]],[0.5,[240,240,220]],[0.75,[244,109,67]],[1,[165,0,38]]]),
};
const map = document.getElementById('map'), ctx = map.getContext('2d');
const offH = document.createElement('canvas'); offH.width = NX; offH.height = NY;
const offZ = document.createElement('canvas'); offZ.width = HX; offZ.height = HY;
const imgH = offH.getContext('2d').createImageData(NX, NY), imgZ = offZ.getContext('2d').createImageData(HX, HY);

function paint(img, off, src, base, w, h, lut) {
  const px = img.data;
  for (let j = 0; j < h; j++) {
    const row = (h - 1 - j) * w;  // north at the top
    for (let i = 0; i < w; i++) {
      const g = src[base + j * w + i], o = (row + i) * 4;
      px[o] = lut[g*3]; px[o+1] = lut[g*3+1]; px[o+2] = lut[g*3+2]; px[o+3] = 255;
    }
  }
  off.getContext('2d').putImageData(img, 0, 0);
}

function draw(f) {
  const field = document.getElementById('field').value;
  ctx.imageSmoothingEnabled = document.getElementById('smooth').checked;
  if (field === 'h') { paint(imgH, offH, H, f * NX * NY, NX, NY, LUT.h); ctx.drawImage(offH, 0, 0, map.width, map.height); }
  else if (field === 't') { paint(imgH, offH, T, f * NX * NY, NX, NY, LUT.t); ctx.drawImage(offH, 0, 0, map.width, map.height); }
  else { paint(imgZ, offZ, Z, f * HX * HY, HX, HY, LUT.z); ctx.drawImage(offZ, 0, 0, map.width, map.height); }
  if (document.getElementById('quiver').checked) {
    const sx = map.width / NX, sy = map.height / NY, n = D.qnx * D.qny, base = f * n * 2;
    const len = D.stride * sx * 0.9;
    ctx.strokeStyle = 'rgba(10,10,10,.85)'; ctx.fillStyle = 'rgba(10,10,10,.85)'; ctx.lineWidth = 1.6;
    for (let q = 0; q < n; q++) {
      const qi = q % D.qnx, qj = Math.floor(q / D.qnx);
      const i = D.stride / 2 + qi * D.stride, j = D.stride / 2 + qj * D.stride;
      const x = (i + 0.5) * sx, y = map.height - (j + 0.5) * sy;
      const u = Q[base + 2*q] / 127, v = Q[base + 2*q + 1] / 127;
      const dx = u * len, dy = -v * len, m = Math.hypot(dx, dy);
      if (m < 1.5) { ctx.fillRect(x - 1, y - 1, 2, 2); continue; }
      ctx.beginPath(); ctx.moveTo(x - dx/2, y - dy/2); ctx.lineTo(x + dx/2, y + dy/2); ctx.stroke();
      const a = Math.atan2(dy, dx), hx = x + dx/2, hy = y + dy/2, hl = Math.min(7, 0.4 * m);
      ctx.beginPath(); ctx.moveTo(hx, hy);
      ctx.lineTo(hx - hl * Math.cos(a - 0.45), hy - hl * Math.sin(a - 0.45));
      ctx.lineTo(hx - hl * Math.cos(a + 0.45), hy - hl * Math.sin(a + 0.45)); ctx.fill();
    }
  }
  const s = D.stats[f];
  document.getElementById('ff').textContent = (f + 1) + ' / ' + D.count;
  document.getElementById('ft').textContent = (s.t / 24).toFixed(2) + ' d (' + s.t.toFixed(1) + ' h)';
  document.getElementById('fs').textContent = s.spd.toFixed(1) + ' m/s';
  document.getElementById('fz').textContent = s.zeta.toExponential(2) + ' s\u207b\u00b9';
  document.getElementById('fm').textContent = s.drift.toExponential(1);
  document.getElementById('seek').value = f;
  if (document.getElementById('field').value === 'h') {
    document.getElementById('lmin').textContent = D.hmin[f].toFixed(0) + ' m';
    document.getElementById('lmax').textContent = D.hmax[f].toFixed(0) + ' m';
  }
}
function legend() {
  const field = document.getElementById('field').value, lut = LUT[field];
  const b = document.getElementById('bar').getContext('2d');
  for (let i = 0; i < 256; i++) { b.fillStyle = 'rgb(' + lut[i*3] + ',' + lut[i*3+1] + ',' + lut[i*3+2] + ')'; b.fillRect(i, 0, 1, 14); }
  if (field === 'h') {
    document.getElementById('lmin').textContent = D.hmin[frame].toFixed(0) + ' m';
    document.getElementById('lmax').textContent = D.hmax[frame].toFixed(0) + ' m';
    document.getElementById('lname').textContent = 'surface height (per-frame range)';
  } else if (field === 't') {
    document.getElementById('lmin').textContent = D.tmin.toFixed(1) + ' K';
    document.getElementById('lmax').textContent = D.tmax.toFixed(1) + ' K';
    document.getElementById('lname').textContent = 'tracer (cold \u2192 warm)';
  } else {
    document.getElementById('lmin').textContent = '\u2212' + D.zmax.toExponential(1);
    document.getElementById('lmax').textContent = '+' + D.zmax.toExponential(1);
    document.getElementById('lname').textContent = 'vorticity (1/s), red = cyclonic';
  }
  document.getElementById('smax').textContent = D.smax.toFixed(1);
}
let frame = 0, playing = true, last = 0, acc = 0;
const seek = document.getElementById('seek'); seek.max = D.count - 1;
const btn = document.getElementById('play');
function setPlaying(p) { playing = p; btn.innerHTML = p ? '&#10074;&#10074; Pause' : '&#9654; Play'; }
btn.onclick = () => setPlaying(!playing);
document.getElementById('prev').onclick = () => { setPlaying(false); frame = (frame - 1 + D.count) % D.count; draw(frame); };
document.getElementById('next').onclick = () => { setPlaying(false); frame = (frame + 1) % D.count; draw(frame); };
seek.oninput = () => { frame = +seek.value; draw(frame); };
for (const id of ['field', 'quiver', 'smooth']) document.getElementById(id).onchange = () => { legend(); draw(frame); };
document.addEventListener('keydown', e => { if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); } });
function tick(ts) {
  if (playing) {
    acc += (ts - last) * (+document.getElementById('speed').value) / 1000;
    if (acc >= 1) { frame = (frame + Math.floor(acc)) % D.count; acc %= 1; draw(frame); }
  }
  last = ts; requestAnimationFrame(tick);
}
legend(); draw(0); requestAnimationFrame(tick);
</script>
</body>
</html>
"""
