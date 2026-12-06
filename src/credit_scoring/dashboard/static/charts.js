/* ==========================================================================
   Small chart library for the dashboard: DOM helpers, a tooltip, an SVG line
   chart (legend, recessive axes, crosshair or per-point hover) and data tables.
   Nothing here knows about credit scoring: app.js passes the data in.
   ========================================================================== */
"use strict";

/* --------------------------------------------------------------------------
   1. DOM helpers
   -------------------------------------------------------------------------- */
const $ = id => document.getElementById(id);

/** CSS custom property of the page, e.g. css("--grid") */
const css = name => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();

/** el("div", {class: "x"}, child, "text"): text always goes through text nodes */
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "style") Object.assign(node.style, value);
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child != null) node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

/** svgEl("line", {x1: 0, ...}, optional text) */
function svgEl(tag, attrs = {}, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text != null) node.textContent = text;
  return node;
}

/** A plain table: dataTable(["Trees", "AUC"], [["100", "0.78"], ...]) */
function dataTable(columns, rows) {
  return el("table", {},
    el("thead", {}, el("tr", {}, ...columns.map(c => el("th", {}, c)))),
    el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map(v => el("td", {}, v))))));
}

/* --------------------------------------------------------------------------
   2. Tooltip
   -------------------------------------------------------------------------- */
/** rows: [{color, value, name}] */
function showTooltip(clientX, clientY, head, rows) {
  const tooltip = $("tooltip");
  tooltip.replaceChildren(
    el("div", { class: "head" }, head),
    ...rows.map(r => el("div", { class: "row" },
      el("span", { class: "key", style: { background: r.color } }),
      el("strong", {}, r.value),
      el("span", {}, r.name))));
  tooltip.hidden = false;
  const box = tooltip.getBoundingClientRect();
  const fitsRight = clientX + 14 + box.width <= window.innerWidth;
  tooltip.style.left = `${fitsRight ? clientX + 14 : clientX - box.width - 14}px`;
  tooltip.style.top = `${Math.max(8, clientY - box.height - 10)}px`;
}

function hideTooltip() {
  $("tooltip").hidden = true;
}

/* --------------------------------------------------------------------------
   3. Line chart
   -------------------------------------------------------------------------- */
/** About `count` round tick values covering [lo, hi] */
function niceTicks(lo, hi, count) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const raw = (hi - lo) / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const r = raw / magnitude;
  const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * magnitude;
  const ticks = [];
  for (let v = Math.floor(lo / step) * step; ; v += step) {
    ticks.push(+v.toPrecision(12));
    if (v >= hi - step * 1e-9) break;
  }
  return ticks;
}

/**
 * Draw a line chart into `box`.
 * opts: {
 *   series: [{ name, color, points: [[x, y], ...], mark: [x, y] (optional highlighted point) }],
 *   fmtX, fmtY, fmtTip (tooltip format, default fmtY), label (for screen readers), empty (text),
 *   xTitle, height, xDomain, yDomain, diagonal (y = x reference), markers (every point),
 *   area (10% wash under the line), endLabels (name + value at the right edge),
 *   hover: "crosshair" (default) | "points", headX(x), pointHead(s, p, i), pointRows(s, p, i)
 * }
 */
function lineChart(box, opts) {
  const series = opts.series.filter(s => s.points.length);
  box.replaceChildren();
  if (!series.length) {
    box.append(el("div", { class: "empty" }, opts.empty || "No data yet"));
    return;
  }
  // Legend for two or more series: identity is never shown by colour alone
  if (series.length > 1) {
    box.append(el("div", { class: "legend" },
      ...series.map(s => el("span", {}, el("span", { class: "key", style: { background: s.color } }), s.name))));
  }

  // Scales
  const W = Math.max(300, box.clientWidth);
  const H = opts.height || 240;
  const m = { l: 52, r: opts.endLabels ? 110 : 18, t: 14, b: opts.xTitle ? 42 : 26 };
  const all = series.flatMap(s => s.points);
  const [x0, x1] = opts.xDomain || [Math.min(...all.map(p => p[0])), Math.max(...all.map(p => p[0]))];
  let [y0, y1] = opts.yDomain || [Math.min(...all.map(p => p[1])), Math.max(...all.map(p => p[1]))];
  if (!opts.yDomain) {
    const pad = (y1 - y0) * 0.08 || Math.abs(y1) * 0.05 || 1;
    y0 -= pad;
    y1 += pad;
  }
  const yTicks = niceTicks(y0, y1, 4);
  y0 = Math.min(y0, yTicks[0]);
  y1 = Math.max(y1, yTicks[yTicks.length - 1]);
  const xTicks = niceTicks(x0, x1, Math.max(2, Math.floor((W - m.l - m.r) / 90)))
    .filter(v => v >= x0 - 1e-9 && v <= x1 + 1e-9);
  const X = v => m.l + (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "" });

  // Grid and axes: recessive
  for (const v of yTicks) {
    svg.append(
      svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: css("--grid") }),
      svgEl("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, opts.fmtY(v)));
  }
  svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: css("--axis") }));
  for (const v of xTicks) svg.append(svgEl("text", { x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, opts.fmtX(v)));
  if (opts.xTitle) svg.append(svgEl("text", { x: m.l + (W - m.l - m.r) / 2, y: H - 6, "text-anchor": "middle" }, opts.xTitle));
  if (opts.diagonal) {
    const lo = Math.max(x0, y0), hi = Math.min(x1, y1);
    svg.append(
      svgEl("line", { x1: X(lo), y1: Y(lo), x2: X(hi), y2: Y(hi), stroke: css("--axis") }),
      svgEl("text", { x: X(hi) - 4, y: Y(hi) + 14, "text-anchor": "end" }, "perfect calibration"));
  }

  // Series: 2px lines, optional wash, a marker with a surface ring at `mark` (or the last point)
  for (const s of series) {
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    if (opts.area) {
      const first = s.points[0], last = s.points[s.points.length - 1];
      svg.append(svgEl("path", { d: `${d}L${X(last[0])},${Y(y0)}L${X(first[0])},${Y(y0)}Z`, fill: s.color, opacity: 0.1 }));
    }
    svg.append(svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    const markers = opts.markers ? s.points : [s.mark || s.points[s.points.length - 1]];
    for (const p of markers) {
      svg.append(svgEl("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, stroke: css("--surface-1"), "stroke-width": 2 }));
    }
  }

  // Direct labels at the right edge: only series reaching it, and only if they do not collide
  if (opts.endLabels) {
    const ends = series.map(s => ({ s, p: s.points[s.points.length - 1] })).filter(e => X(e.p[0]) > W - m.r - 30);
    const ys = ends.map(e => Y(e.p[1]));
    const collide = ys.some((a, i) => ys.some((b, j) => i < j && Math.abs(a - b) < 14));
    if (!collide) {
      ends.forEach((e, i) => svg.append(svgEl("text", { x: X(e.p[0]) + 9, y: ys[i] + 4 }, `${e.s.name} ${opts.fmtY(e.p[1])}`)));
    }
  }

  box.append(svg);
  const attachHover = opts.hover === "points" ? attachPointHover : attachCrosshair;
  attachHover(svg, series, X, Y, m, H, opts);
}

/** Crosshair: a vertical line follows the pointer (or the arrow keys) with every series' value */
function attachCrosshair(svg, series, X, Y, m, H, opts) {
  const xs = [...new Set(series.flatMap(s => s.points.map(p => p[0])))].sort((a, b) => a - b);
  const line = svgEl("line", { y1: m.t, y2: H - m.b, stroke: css("--context"), visibility: "hidden" });
  const dots = series.map(s => svgEl("circle", { r: 4, fill: s.color, stroke: css("--surface-1"), "stroke-width": 2, visibility: "hidden" }));
  svg.append(line, ...dots);
  svg.setAttribute("tabindex", "0");
  let index = xs.length - 1;

  function show(i, clientX, clientY) {
    index = Math.max(0, Math.min(xs.length - 1, i));
    const x = xs[index];
    const rows = [];
    line.setAttribute("x1", X(x));
    line.setAttribute("x2", X(x));
    line.setAttribute("visibility", "visible");
    series.forEach((s, k) => {
      const covers = x >= s.points[0][0] && x <= s.points[s.points.length - 1][0];  // no value past a series' end
      dots[k].setAttribute("visibility", covers ? "visible" : "hidden");
      if (!covers) return;
      const p = s.points.reduce((best, q) => (Math.abs(q[0] - x) < Math.abs(best[0] - x) ? q : best));
      dots[k].setAttribute("cx", X(p[0]));
      dots[k].setAttribute("cy", Y(p[1]));
      rows.push({ color: s.color, value: (opts.fmtTip || opts.fmtY)(p[1]), name: s.name });
    });
    const b = svg.getBoundingClientRect();
    showTooltip(clientX ?? b.left + X(x), clientY ?? b.top + m.t + 20, opts.headX ? opts.headX(x) : opts.fmtX(x), rows);
  }

  function hide() {
    line.setAttribute("visibility", "hidden");
    dots.forEach(d => d.setAttribute("visibility", "hidden"));
    hideTooltip();
  }

  svg.addEventListener("pointermove", e => {
    const px = e.clientX - svg.getBoundingClientRect().left;
    let nearest = 0;
    xs.forEach((x, i) => { if (Math.abs(X(x) - px) < Math.abs(X(xs[nearest]) - px)) nearest = i; });
    show(nearest, e.clientX, e.clientY);
  });
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", () => show(index));
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", e => {
    if (e.key === "ArrowLeft") { show(index - 1); e.preventDefault(); }
    if (e.key === "ArrowRight") { show(index + 1); e.preventDefault(); }
  });
}

/** Per-point hover: an invisible hit target, bigger than the mark, on every point */
function attachPointHover(svg, series, X, Y, m, H, opts) {
  for (const s of series) {
    s.points.forEach((p, i) => {
      const hit = svgEl("circle", { cx: X(p[0]), cy: Y(p[1]), r: 12, fill: "transparent", tabindex: "0" });
      const show = (clientX, clientY) => showTooltip(clientX, clientY, opts.pointHead(s, p, i), opts.pointRows(s, p, i));
      hit.addEventListener("pointermove", e => show(e.clientX, e.clientY));
      hit.addEventListener("pointerleave", hideTooltip);
      hit.addEventListener("focus", () => { const b = hit.getBoundingClientRect(); show(b.right, b.top); });
      hit.addEventListener("blur", hideTooltip);
      svg.append(hit);
    });
  }
}
