"""Live radar point-cloud dashboard for the TI 3D People Tracking UART stream.

Requires the unmodified dog_radar_point_logger_v2.py in the SAME directory.
Dependencies: pyserial (for radar mode). No GUI framework or web service required.
Runs on Raspberry Pi OS or Windows, and can be viewed on another computer's browser.

Sample radar usage:
  python radar_live_dashboard.py --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
      --cfg config_used.cfg --out sessions/live_01

Sample Windows usage:
  python radar_live_dashboard.py --cli COM4 --data COM5 \
      --cfg sessions/test_04/config_used.cfg --out sessions/live_win_01

No-hardware smoke test:
  python radar_live_dashboard.py --demo
"""
import argparse
import csv
import json
import math
import shutil
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import serial
except ImportError:
    serial = None

HTML = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Live radar point cloud</title>
  <style>
    :root {
      color-scheme: light dark;
      --page: #f5f6f8;
      --surface: #ffffff;
      --ink: #202630;
      --muted: #495667;
      --line: #ccd3dc;
      --grid: #dce2e9;
      --axis: #727e8b;
      --focus: #1758aa;
      --negative: #205d9e;
      --positive: #a63b31;
      --zero: #687584;
      --ok: #216449;
      --warn: #82530d;
      --bad: #a12d34;
      --button-hover: #edf0f4;
      font-family: system-ui, sans-serif;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --page: #12151a;
        --surface: #1a1f26;
        --ink: #edf0f5;
        --muted: #b7c1ce;
        --line: #424d5a;
        --grid: #303a46;
        --axis: #8a97a7;
        --focus: #8ab9fb;
        --negative: #83b9f5;
        --positive: #fa9a8d;
        --zero: #b0bac9;
        --ok: #7cd5af;
        --warn: #f3c77c;
        --bad: #ff9ca2;
        --button-hover: #292f38;
      }
    }
    @media (forced-colors: active) {
      :root {
        --surface: Canvas;
        --ink: CanvasText;
        --muted: CanvasText;
        --grid: GrayText;
        --axis: CanvasText;
        --focus: Highlight;
        --negative: CanvasText;
        --positive: CanvasText;
        --zero: CanvasText;
      }
    }
    * { box-sizing: border-box; }
    [hidden] { display: none !important; }
    body { margin: 0; background: var(--page); color: var(--ink); }
    main { max-width: 80rem; margin-inline: auto; padding: 1.5rem clamp(.75rem, 3vw, 2rem) 2rem; }
    h1, h2, h3, p, dl, dd, figure { margin: 0; }
    h1 { font-size: 1.625rem; line-height: 1.22; letter-spacing: -.02em; }
    h2, h3 { font-size: 1rem; line-height: 1.35; }
    p, footer { color: var(--muted); font-size: .875rem; line-height: 1.5; }
    button, input { font: inherit; color: inherit; }
    button, input[type="number"] {
      min-height: 2.75rem;
      border: 1px solid var(--line);
      border-radius: .25rem;
      background: var(--surface);
    }
    button { padding-inline: .8rem; font-weight: 600; cursor: pointer; }
    button:hover:enabled { background: var(--button-hover); }
    button:disabled, input:disabled { color: var(--muted); opacity: .6; cursor: default; }
    :focus-visible { outline: 2px solid var(--focus); outline-offset: 3px; }
    .visually-hidden {
      position: absolute;
      width: 1px;
      height: 1px;
      padding: 0;
      overflow: hidden;
      clip-path: inset(50%);
      white-space: nowrap;
    }
    .page-header, .view-controls, .inspector-header, .picker {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: .625rem 1rem;
    }
    .page-header, .inspector-header { justify-content: space-between; }
    .page-header p { margin-block-start: .3rem; }
    .connection {
      display: inline-flex;
      align-items: center;
      gap: .45rem;
      color: var(--muted);
      font-size: .875rem;
      font-weight: 600;
    }
    .connection::before {
      content: "";
      flex: none;
      width: .5rem;
      height: .5rem;
      border: 1px solid currentColor;
      border-radius: 50%;
      background: currentColor;
    }
    .connection[data-state="ready"] { color: var(--ok); }
    .connection[data-state="stale"] { color: var(--warn); }
    .connection[data-state="error"] { color: var(--bad); }
    .feed-detail { margin-block-start: .5rem; overflow-wrap: anywhere; }
    .metrics {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      margin-block: 1.25rem 1rem;
      border-block: 1px solid var(--line);
      background: var(--surface);
    }
    .metrics > div { padding: .6rem .85rem; border-inline-end: 1px solid var(--line); }
    .metrics > div:last-child { border-inline-end: 0; }
    dt { color: var(--muted); font-size: .8125rem; line-height: 1.35; }
    dd { font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
    .metrics dd { margin-block-start: .2rem; font-size: 1.125rem; font-weight: 600; }
    .metric-warning { color: var(--warn); }
    .legend {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: .25rem .9rem;
      margin-block-end: .65rem;
      color: var(--muted);
      font-size: .8125rem;
      line-height: 1.4;
    }
    .legend strong { color: var(--ink); }
    .key { display: inline-flex; align-items: center; gap: .35rem; }
    .key::before { content: ""; flex: none; width: .625rem; height: .625rem; }
    .key-negative::before { background: var(--negative); clip-path: polygon(0 12%, 100% 12%, 50% 100%); }
    .key-zero::before { background: var(--zero); border-radius: 50%; }
    .key-positive::before { background: var(--positive); clip-path: polygon(50% 0, 100% 88%, 0 88%); }
    .plots { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .875rem; }
    .panel { min-width: 0; border: 1px solid var(--line); border-radius: .375rem; background: var(--surface); }
    .panel > h2, .panel > h3 { padding: .7rem .85rem; border-block-end: 1px solid var(--grid); }
    .plot { position: relative; }
    canvas { display: block; width: 100%; height: auto; }
    .plot canvas {
      height: clamp(15rem, 31vw, 23rem);
      border-radius: 0 0 .3125rem .3125rem;
    }
    .plot canvas[data-has-points="true"] { cursor: crosshair; }
    .plot-message {
      position: absolute;
      inset-block-start: 17%;
      inset-inline: 1.75rem;
      text-align: center;
      pointer-events: none;
    }
    .plot-message span { padding: .2rem .4rem; background: var(--surface); }
    .inspector { margin-block-start: .875rem; padding: .75rem .85rem; }
    .picker { gap: .5rem; font-size: .875rem; }
    .picker input { width: 5rem; padding-inline: .5rem; font-variant-numeric: tabular-nums; }
    #point-count { color: var(--muted); white-space: nowrap; }
    .point-values {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: .625rem;
      margin-block-start: .65rem;
      padding-block-start: .65rem;
      border-block-start: 1px solid var(--grid);
    }
    .point-values dd { margin-block-start: .15rem; font-weight: 600; }
    footer { margin-block-start: .65rem; }
    @media (max-width: 46rem) {
      .plots { grid-template-columns: 1fr; }
      .plot canvas { height: clamp(15rem, 63vw, 21rem); }
      .metrics { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .metrics > div:nth-child(3n) { border-inline-end: 0; }
      .metrics > div:nth-child(n+4) { border-block-start: 1px solid var(--line); }
      .point-values { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    }
    @media (max-width: 23rem) {
      .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .metrics > div:nth-child(3n) { border-inline-end: 1px solid var(--line); }
      .metrics > div:nth-child(2n) { border-inline-end: 0; }
      .metrics > div:nth-child(n+3) { border-block-start: 1px solid var(--line); }
    }
  </style>
</head>
<body>
  <main>
    <header class="page-header">
      <div>
        <h1>Radar point cloud</h1>
        <p>Raw returns in radar coordinates</p>
      </div>
      <div class="view-controls">
        <span id="status" class="connection" role="status">Connecting</span>
        <button id="pause" type="button" disabled>Pause view</button>
      </div>
    </header>
    <p id="feed-detail" class="feed-detail" role="status" hidden></p>

    <dl class="metrics" aria-label="Radar frame and capture counts">
      <div><dt>Frame shown</dt><dd id="frame">–</dd></div>
      <div><dt>Points in frame</dt><dd id="num">–</dd></div>
      <div><dt>Received frames</dt><dd id="total-frames">–</dd></div>
      <div><dt>Received points</dt><dd id="total-points">–</dd></div>
      <div><dt>Malformed frames</dt><dd id="invalid">–</dd></div>
      <div><dt>Missing frames</dt><dd id="missing">–</dd></div>
    </dl>

    <div class="legend" role="group" aria-label="Radial Doppler legend">
      <strong>Radial Doppler</strong>
      <span class="key key-negative">Negative</span>
      <span class="key key-zero">Zero</span>
      <span class="key key-positive">Positive</span>
      <span>Marker size scales up to 3 m/s.</span>
    </div>
    <div class="plots">
      <figure class="panel">
        <h2 id="xy-heading">Top view · X/Y</h2>
        <div class="plot">
          <canvas id="xy" role="img" aria-labelledby="xy-heading" aria-describedby="xy-description point-help">
            Top view of the radar returns. Use the point inspector for exact values.
          </canvas>
          <p id="xy-message" class="plot-message"><span>Waiting for a frame</span></p>
        </div>
        <span id="xy-description" class="visually-hidden">Lateral X is horizontal, forward Y is vertical. Both axes are in meters.</span>
      </figure>
      <figure class="panel">
        <h2 id="yz-heading">Side view · Y/Z</h2>
        <div class="plot">
          <canvas id="yz" role="img" aria-labelledby="yz-heading" aria-describedby="yz-description point-help">
            Side view of the radar returns. Use the point inspector for exact values.
          </canvas>
          <p id="yz-message" class="plot-message"><span>Waiting for a frame</span></p>
        </div>
        <span id="yz-description" class="visually-hidden">Forward Y is horizontal, height Z is vertical. Both axes are in meters.</span>
      </figure>
    </div>

    <section class="panel inspector" aria-labelledby="inspector-heading">
      <div class="inspector-header">
        <div>
          <h2 id="inspector-heading">Point inspector</h2>
          <p id="point-help">Hover to preview. Select on a plot or enter a point number to hold the frame.</p>
        </div>
        <form id="point-picker" class="picker">
          <label for="point-number">Point</label>
          <input id="point-number" type="number" min="1" step="1" inputmode="numeric"
            aria-describedby="point-count" required disabled>
          <span id="point-count">of –</span>
          <button id="point-submit" type="submit" disabled>Inspect</button>
        </form>
      </div>
      <dl class="point-values" aria-label="Point measurements">
        <div><dt>X (m)</dt><dd id="point-x">–</dd></div>
        <div><dt>Y (m)</dt><dd id="point-y">–</dd></div>
        <div><dt>Z (m)</dt><dd id="point-z">–</dd></div>
        <div><dt>Doppler (m/s)</dt><dd id="point-doppler">–</dd></div>
        <div><dt>SNR (TI units)</dt><dd id="point-snr">–</dd></div>
      </dl>
      <p id="point-announcement" class="visually-hidden" role="status"></p>
    </section>

    <footer>Display updates about 5 times per second. Hardware capture runs at radar frame rate.</footer>
    <noscript><p>Enable JavaScript to view the radar feed.</p></noscript>
  </main>

  <script>
  (() => {
    const byId = id => document.getElementById(id);
    const status = byId('status');
    const detail = byId('feed-detail');
    const pauseButton = byId('pause');
    const pointNumber = byId('point-number');
    const pointCount = byId('point-count');
    const pointSubmit = byId('point-submit');
    const pointFields = ['x', 'y', 'z', 'doppler', 'snr'].map(name => byId('point-' + name));
    const countFormat = new Intl.NumberFormat();
    const pollInterval = 200;
    const staleAfterMs = 1000;
    const plots = [
      {id: 'xy', a: 0, b: 1, xMin: -5, xMax: 5, yMin: 0, yMax: 8,
        xLabel: 'Lateral X (m)', yLabel: 'Forward Y (m)'},
      {id: 'yz', a: 1, b: 2, xMin: 0, xMax: 8, yMin: -3, yMax: 3,
        xLabel: 'Forward Y (m)', yLabel: 'Height Z (m)'}
    ];
    for (const plot of plots) {
      plot.canvas = byId(plot.id);
      plot.context = plot.canvas.getContext('2d');
      plot.message = byId(plot.id + '-message');
      plot.markers = [];
    }

    let latest = null;
    let shown = null;
    let lastFrameAt = 0;
    let paused = false;
    let selected = null;
    let pointer = null;
    let preview = null;
    let palette;

    function updateText(element, text) {
      if (element.textContent !== text) element.textContent = text;
    }

    function readPalette() {
      const styles = getComputedStyle(document.documentElement);
      return Object.fromEntries(
        ['surface', 'ink', 'muted', 'grid', 'axis', 'negative', 'zero', 'positive']
          .map(name => [name, styles.getPropertyValue('--' + name).trim()])
      );
    }

    function nearestPoint(plot, x, y, radius) {
      let index = null;
      let best = radius ** 2;
      for (const marker of plot.markers) {
        const distance = (marker.x - x) ** 2 + (marker.y - y) ** 2;
        if (distance <= best) {
          index = marker.index;
          best = distance;
        }
      }
      return index;
    }

    function drawMarker(ctx, {x, y, doppler}) {
      const radius = 3 + Math.min(Math.abs(doppler), 3);
      ctx.beginPath();
      if (doppler === 0) {
        ctx.fillStyle = palette.zero;
        ctx.arc(x, y, radius, 0, Math.PI * 2);
      } else {
        const direction = doppler < 0 ? 1 : -1;
        ctx.fillStyle = doppler < 0 ? palette.negative : palette.positive;
        ctx.moveTo(x, y + direction * radius);
        ctx.lineTo(x - radius, y - direction * radius * .65);
        ctx.lineTo(x + radius, y - direction * radius * .65);
        ctx.closePath();
      }
      ctx.fill();
    }

    function axisTicks(min, max, step) {
      const ticks = [min];
      for (let value = Math.ceil((min + 1) / step) * step; value < max; value += step) {
        ticks.push(value);
      }
      ticks.push(max);
      return ticks;
    }

    function drawPlot(plot) {
      const {canvas, context: ctx, xMin, xMax, yMin, yMax} = plot;
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (!ctx || width === 0 || height === 0) return;

      const pixelRatio = window.devicePixelRatio || 1;
      const pixelWidth = Math.round(width * pixelRatio);
      const pixelHeight = Math.round(height * pixelRatio);
      if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
      if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
      ctx.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0);

      const xSpan = xMax - xMin;
      const ySpan = yMax - yMin;
      const scale = Math.min((width - 54) / xSpan, (height - 66) / ySpan);
      if (scale <= 0) return;

      const left = 36 + (width - 54 - xSpan * scale) / 2;
      const right = left + xSpan * scale;
      const top = 25 + (height - 66 - ySpan * scale) / 2;
      const bottom = top + ySpan * scale;
      const px = x => left + (x - xMin) * scale;
      const py = y => bottom - (y - yMin) * scale;
      const xStep = xSpan > 8 || scale < 29 ? 2 : 1;
      const yStep = scale < 26 ? 2 : 1;

      ctx.fillStyle = palette.surface;
      ctx.fillRect(0, 0, width, height);
      ctx.font = '12px system-ui, sans-serif';
      ctx.lineWidth = 1;
      ctx.strokeStyle = palette.grid;
      ctx.fillStyle = palette.muted;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'center';

      ctx.beginPath();
      for (const x of axisTicks(xMin, xMax, xStep)) {
        ctx.moveTo(px(x), top);
        ctx.lineTo(px(x), bottom);
        ctx.fillText(String(x), px(x), bottom + 13);
      }
      ctx.textAlign = 'right';
      for (const y of axisTicks(yMin, yMax, yStep)) {
        ctx.moveTo(left, py(y));
        ctx.lineTo(right, py(y));
        ctx.fillText(String(y), left - 8, py(y));
      }
      ctx.stroke();
      ctx.strokeStyle = palette.axis;
      ctx.strokeRect(left, top, right - left, bottom - top);

      ctx.textAlign = 'left';
      ctx.fillText(plot.yLabel, left, top - 13);
      ctx.textAlign = 'center';
      ctx.fillText(plot.xLabel, (left + right) / 2, bottom + 31);
      if (plot.id === 'xy') {
        ctx.fillStyle = palette.ink;
        ctx.fillRect(px(0) - 2.5, bottom - 2.5, 5, 5);
      }

      plot.markers = [];
      const points = shown?.points ?? [];
      for (let index = 0; index < points.length; index += 1) {
        const point = points[index];
        const a = point[plot.a];
        const b = point[plot.b];
        if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(point[3])) continue;
        if (a < xMin || a > xMax || b < yMin || b > yMax) continue;
        const marker = {index, x: px(a), y: py(b), doppler: point[3]};
        plot.markers.push(marker);
        drawMarker(ctx, marker);
      }

      canvas.dataset.hasPoints = String(plot.markers.length > 0);
      plot.message.hidden = plot.markers.length > 0;
      updateText(plot.message.firstElementChild, !shown ? 'Waiting for a frame'
        : points.length === 0 ? 'No returns in this frame' : 'No plottable returns in this view');

      if (pointer?.plot === plot) preview = nearestPoint(plot, pointer.x, pointer.y, 12);
      const active = selected ?? (pointer?.plot === plot ? preview : null);
      const marker = plot.markers.find(candidate => candidate.index === active);
      if (marker) {
        drawMarker(ctx, marker);
        ctx.strokeStyle = palette.ink;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(marker.x, marker.y, 8, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    function showInspector() {
      const point = shown?.points[selected ?? preview];
      for (const [index, field] of pointFields.entries()) {
        const value = point?.[index];
        const prefix = index === 3 && value > 0 ? '+' : '';
        updateText(field, Number.isFinite(value) ? prefix + value.toFixed(2) : '–');
      }
    }

    function renderPlots() {
      plots.forEach(drawPlot);
      showInspector();
    }

    function formatCount(value) {
      return Number.isFinite(value) ? countFormat.format(value) : '–';
    }

    function showFrame(data) {
      shown = data?.frame_num != null ? data : null;
      const count = shown?.points.length;
      updateText(byId('frame'), formatCount(shown?.frame_num));
      updateText(byId('num'), formatCount(count));
      pauseButton.disabled = !shown;
      pointNumber.disabled = pointSubmit.disabled = !count;
      pointNumber.max = count ?? 0;
      updateText(pointCount, 'of ' + formatCount(count));
      renderPlots();
    }

    function setPaused(next) {
      paused = next;
      pauseButton.textContent = paused ? 'Resume live view' : 'Pause view';
      updateText(byId('point-help'), paused
        ? 'View held. The feed keeps receiving frames when available.'
        : 'Hover to preview. Select on a plot or enter a point number to hold the frame.');
      if (!paused) {
        selected = null;
        preview = null;
        pointer = null;
        pointNumber.value = '';
        showFrame(latest);
      }
    }

    function inspectPoint(index) {
      if (!shown || index == null || index < 0 || index >= shown.points.length) return;
      setPaused(true);
      selected = index;
      pointNumber.value = String(index + 1);
      renderPlots();
      byId('point-announcement').textContent =
        'Point ' + (index + 1) + ' in frame ' + shown.frame_num + '. View paused. ' +
        pointFields.map(field => field.previousElementSibling.textContent + ' ' + field.textContent).join(', ');
    }

    function coordinates(event, plot) {
      const bounds = plot.canvas.getBoundingClientRect();
      return {x: event.clientX - bounds.left, y: event.clientY - bounds.top};
    }

    for (const plot of plots) {
      plot.canvas.addEventListener('pointermove', event => {
        if (event.pointerType === 'touch' || selected != null) return;
        const {x, y} = coordinates(event, plot);
        const index = nearestPoint(plot, x, y, 12);
        const changed = pointer?.plot !== plot || index !== preview;
        pointer = {plot, x, y};
        if (changed) renderPlots();
      });
      plot.canvas.addEventListener('pointerleave', () => {
        if (pointer?.plot !== plot) return;
        pointer = null;
        preview = null;
        if (selected == null) renderPlots();
      });
      plot.canvas.addEventListener('click', event => {
        const {x, y} = coordinates(event, plot);
        inspectPoint(nearestPoint(plot, x, y, event.pointerType === 'touch' ? 22 : 12));
      });
    }

    byId('point-picker').addEventListener('submit', event => {
      event.preventDefault();
      const index = pointNumber.valueAsNumber - 1;
      if (Number.isInteger(index)) inspectPoint(index);
    });
    pauseButton.addEventListener('click', () => {
      setPaused(!paused);
      byId('point-announcement').textContent = paused ? 'View paused.' : 'Live view resumed.';
    });

    function showStatus(state, label, message = '') {
      status.dataset.state = state;
      updateText(status, label);
      detail.hidden = !message;
      updateText(detail, message);
    }

    function showFeedState(data, frameAge) {
      const source = data.data_source === 'synthetic' ? 'Demo' : 'Radar';
      const staleMessage = 'The plot retains its current frame.';
      if (data.error) {
        showStatus('error', source + ' error', data.error);
      } else if (data.frame_num == null) {
        showStatus('waiting', 'Waiting for ' + source.toLowerCase() + ' frames');
      } else if (!data.running) {
        showStatus('stale', source + ' stopped', staleMessage);
      } else if (frameAge >= staleAfterMs) {
        showStatus('stale', source + ' frame stream stalled', staleMessage);
      } else {
        showStatus('ready', source === 'Demo' ? 'Demo · synthetic data' : 'Receiving radar data');
      }
    }

    function updateFeed(data) {
      const newFrame = !latest || data.total_frames !== latest.total_frames ||
        data.updated_monotonic_ns !== latest.updated_monotonic_ns || data.frame_num !== latest.frame_num;
      if (newFrame) lastFrameAt = performance.now();
      latest = data;
      const frameAge = data.frame_age_ms ?? performance.now() - lastFrameAt;
      showFeedState(data, frameAge);
      updateText(byId('total-frames'), formatCount(data.total_frames));
      updateText(byId('total-points'), formatCount(data.total_points));
      for (const [id, count] of [['invalid', data.invalid_frames], ['missing', data.missing_frames]]) {
        const counter = byId(id);
        updateText(counter, formatCount(count));
        counter.classList.toggle('metric-warning', count > 0);
      }
      if (!paused && newFrame) showFrame(data);
    }

    async function poll() {
      const started = performance.now();
      let delay = pollInterval;
      if (!document.hidden) {
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 4000);
        try {
          const response = await fetch('/api/latest', {cache: 'no-store', signal: controller.signal});
          if (!response.ok) throw new Error('HTTP ' + response.status);
          updateFeed(await response.json());
        } catch (error) {
          const reason = error.name === 'AbortError' ? 'Request timed out' : error.message;
          showStatus('error', 'Dashboard disconnected', reason + '. Retrying automatically.');
          delay = 1000;
        } finally {
          clearTimeout(timeout);
        }
      }
      setTimeout(poll, Math.max(0, delay - (performance.now() - started)));
    }

    function updatePalette() {
      palette = readPalette();
      renderPlots();
    }

    updatePalette();
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', updatePalette);
    matchMedia('(forced-colors: active)').addEventListener('change', updatePalette);
    const resize = new ResizeObserver(renderPlots);
    plots.forEach(plot => resize.observe(plot.canvas));
    window.addEventListener('resize', renderPlots);
    poll();
  })();
  </script>
</body>
</html>'''


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = dict(running=False, error=None, frame_num=None, points=[],
                          total_frames=0, total_points=0, invalid_frames=0,
                          missing_frames=0, updated_monotonic_ns=None)
    def update(self, **kwargs):
        with self.lock:
            self.state.update(kwargs)
    def frame(self, frame_num, points, invalid, missing):
        with self.lock:
            s=self.state
            s['running']=True
            s['frame_num']=frame_num
            s['points']=[[round(x,4) for x in p[:5]] for p in points]
            s['total_frames']+=1
            s['total_points']+=len(points)
            s['invalid_frames']=invalid
            s['missing_frames']=missing
            s['updated_monotonic_ns']=time.monotonic_ns()
    def snapshot(self):
        with self.lock:
            return dict(self.state)

def make_handler(shared):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':
                content=HTML.encode('utf-8'); kind='text/html; charset=utf-8'
            elif self.path=='/api/latest':
                snapshot = shared.snapshot()
                received_ns = snapshot['updated_monotonic_ns']
                snapshot['frame_age_ms'] = (
                    max(0, time.monotonic_ns() - received_ns) // 1_000_000
                    if received_ns is not None else None
                )
                # Preserve the point index even if a measurement cannot be plotted.
                snapshot['points'] = [
                    [value if math.isfinite(value) else None for value in point]
                    for point in snapshot['points']
                ]
                content = json.dumps(snapshot, allow_nan=False).encode('utf-8')
                kind = 'application/json'
            else:
                self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(content)));self.send_header('Cache-Control','no-store');self.end_headers()
            self.wfile.write(content)
        def log_message(self,*args):
            pass
    return Handler

def run_radar(args,shared):
    from dog_radar_point_logger_v2 import decode_frame, packets_from_serial, send_configuration
    if serial is None:
        raise RuntimeError('Install pyserial: python -m pip install pyserial')
    cfg=Path(args.cfg).expanduser().resolve()
    if not cfg.is_file():raise FileNotFoundError(f'Configuration missing: {cfg}')
    folder=Path(args.out).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copy2(cfg,folder/'config_used.cfg')
    (folder/'metadata.json').write_text(json.dumps(dict(start_utc=datetime.now(timezone.utc).isoformat(),
        cli=args.cli,data=args.data,point_coordinates='radar frame',
        timestamps='Host receive times, not true acquisition times',
        tool='radar_live_dashboard.py'),indent=2))
    print(f'Recording to {folder}',flush=True)
    with serial.Serial(args.data,921600,timeout=0.15) as data, \
         serial.Serial(args.cli,115200,timeout=0.1) as cli, \
         (folder/'frames.bin').open('wb') as raw, \
         (folder/'points.csv').open('w',newline='') as pfile, \
         (folder/'frames.csv').open('w',newline='') as ffile:
        pointwriter=csv.writer(pfile);framewriter=csv.writer(ffile)
        pointwriter.writerow(['host_time_utc','host_monotonic_ns','frame_num','point_index',
             'x_m','y_m','z_m','doppler_m_s','snr_ti_units','range_m','azimuth_rad','elevation_rad','session_label'])
        framewriter.writerow(['host_time_utc','frame_num','num_points','reported_points','num_tlvs','has_tlv_1020','packet_bytes'])
        data.reset_input_buffer()
        send_configuration(cli,cfg)
        prev=None; invalid=0; missing=0; num_frames=0
        for packet in packets_from_serial(data):
            raw.write(packet)
            try:
                frame_num, reported, ntlv, has_cloud, points=decode_frame(packet)
            except ValueError as exc:
                invalid+=1
                if invalid<6:print('Malformed packet:',exc,flush=True)
                shared.update(invalid_frames=invalid)
                continue
            stamp=datetime.now(timezone.utc).isoformat()
            mono=time.monotonic_ns()
            if prev is not None and frame_num>prev+1:missing+=frame_num-prev-1
            prev=frame_num;num_frames+=1
            framewriter.writerow([stamp,frame_num,len(points),reported,ntlv,int(has_cloud),len(packet)])
            for index,point in enumerate(points):
                pointwriter.writerow([stamp,mono,frame_num,index,*point,'live'])
            shared.frame(frame_num,points,invalid,missing)
            if num_frames%100==0:
                pfile.flush();ffile.flush();raw.flush()
                print(f'Frames {num_frames}, current frame {frame_num}, points {shared.snapshot()["total_points"]}, bad {invalid}',flush=True)

def run_demo(shared):
    k=0
    while True:
        k+=1
        points=[]
        for i in range(22):
            a=0.25*i
            points.append((-1.4+.13*math.cos(a),1.7+.14*math.sin(a),.2+.1*math.cos(a*.7),.35*math.sin(k/8),12))
            points.append((1.0+.16*math.cos(a),2.5+.14*math.sin(a),-.2+.12*math.sin(a*.4),-.4*math.sin(k/10),10))
        shared.frame(k,points,0,0)
        time.sleep(.055)

def main():
    parser=argparse.ArgumentParser(description='Live top-down and side-view radar with full binary/CSV recording')
    parser.add_argument('--cli',help='Radar CLI USB-serial port')
    parser.add_argument('--data',help='Radar data USB-serial port')
    parser.add_argument('--cfg',help='Existing TI configuration file')
    parser.add_argument('--out',help='NEW output directory; never overwrites older sessions')
    parser.add_argument('--host',default='0.0.0.0',help='Network interface (default: local network accessible)')
    parser.add_argument('--port',type=int,default=5000,help='Dashboard HTTP port')
    parser.add_argument('--demo',action='store_true',help='Synthetic demo, no radar needed')
    a=parser.parse_args()
    if not a.demo and not all([a.cli,a.data,a.cfg,a.out]):parser.error('Radar mode requires --cli --data --cfg --out')
    shared=SharedState()
    shared.update(data_source='synthetic' if a.demo else 'radar')
    def background():
        try:
            if a.demo:run_demo(shared)
            else:run_radar(a,shared)
        except Exception as exc:
            print('Radar worker error:',repr(exc),flush=True)
            shared.update(error=str(exc),running=False)
    threading.Thread(target=background,daemon=True).start()
    print(f'Dashboard: http://127.0.0.1:{a.port}/ (on Pi: http://<pi-ip>:{a.port}/)',flush=True)
    try:
        ThreadingHTTPServer((a.host,a.port),make_handler(shared)).serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.',flush=True)

if __name__=='__main__':main()
