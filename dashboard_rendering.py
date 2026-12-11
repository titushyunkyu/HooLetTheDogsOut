"""Assets embedded by both self-contained radar dashboard renderers."""

import json
import os
import sys
import webbrowser
from pathlib import Path


RANGE_GUIDES_JS = r"""
function alertZoneCaption(zone) {
  const extra = [];
  if (zone.max_lateral < zone.max_range) extra.push('±' + zone.max_lateral + ' m lateral');
  if (zone.min_forward > 0) extra.push('at least ' + zone.min_forward + ' m forward');
  const bounds = extra.length ? ' · ' + extra.join(' and ') : '';
  return 'Shaded alert zone at radar height · ' + zone.min_range + '–' + zone.max_range +
    ' m forward radius' + bounds + '.';
}

function drawAlertZone(chart, zone, palette, plotTop = 10) {
  if (!zone) return;
  const {ctx, x, y} = chart;
  const {min_range: near, max_range: far, min_forward: forward, max_lateral: lateral} = zone;
  if (!(far > 0 && near >= 0 && near <= far)) return;
  function arc(radius) {
    ctx.moveTo(x(-radius), y(0));
    ctx.ellipse(x(0), y(0), x(radius) - x(0), y(0) - y(radius), 0, Math.PI, 2 * Math.PI);
  }

  // Shade the forward annulus, clipped only if tighter bounds are configured.
  ctx.save();
  ctx.beginPath();
  ctx.rect(x(-lateral), y(plotTop), x(lateral) - x(-lateral), y(forward) - y(plotTop));
  ctx.clip();
  ctx.beginPath();
  arc(far);
  ctx.closePath();
  if (near > 0) {
    arc(near);
    ctx.closePath();
  }
  ctx.globalAlpha = .16;
  ctx.fillStyle = palette.confirmed;
  ctx.fill('evenodd');
  ctx.restore();

  // Show the full range arcs as references, including outside the corridor.
  ctx.save();
  ctx.lineWidth = 1;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  arc(far);
  ctx.strokeStyle = palette.seed;
  ctx.stroke();
  ctx.font = '12px system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = palette.seed;
  ctx.fillText(far + ' m alert range', x(0) + 8, y(far) - 17);
  if (near > 0) {
    ctx.beginPath();
    arc(near);
    ctx.closePath();
    ctx.globalAlpha = .10;
    ctx.fillStyle = palette.neutral;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.beginPath();
    arc(near);
    ctx.strokeStyle = palette.axis;
    ctx.stroke();
    ctx.fillStyle = palette.muted;
    ctx.textAlign = 'center';
    ctx.fillText('Ignore < ' + near + ' m', x(0), y(near) + 10);
  }
  ctx.restore();
}
"""


def embed_dashboard_assets(template, replay_data=None):
    template = template.replace('/* ALERT_ZONE_GUIDES */', RANGE_GUIDES_JS)
    if replay_data is None:
        return template
    if '<!--REPLAY_DATA-->' not in template:
        raise ValueError('Missing replay data insertion point')
    payload = json.dumps(replay_data, separators=(',', ':'), allow_nan=False, ensure_ascii=False)
    payload = payload.replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    return template.replace('<!--REPLAY_DATA-->', payload)


def open_dashboard(path):
    """Open a local replay in Chrome when available, honoring BROWSER."""
    url = path.resolve().as_uri()
    if not os.environ.get('BROWSER'):
        for name in ('chrome', 'google-chrome'):
            try:
                browser = webbrowser.get(name)
            except webbrowser.Error:
                continue
            if browser.open(url):
                return
        if sys.platform == 'win32':
            for root in ('PROGRAMFILES', 'PROGRAMFILES(X86)', 'LOCALAPPDATA'):
                directory = os.environ.get(root)
                if directory:
                    chrome = Path(directory) / 'Google' / 'Chrome' / 'Application' / 'chrome.exe'
                    if chrome.is_file() and webbrowser.BackgroundBrowser(str(chrome)).open(url):
                        return
    webbrowser.open(url)
