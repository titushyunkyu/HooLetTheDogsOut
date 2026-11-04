"""Live Doppler graphs for the Pi dashboard: raw radar Doppler and ego-compensated Doppler.

This is a LIVE (causal) version of test_compensate/compensate.py. It reuses that file's
per-frame radar fit (robust_fit) and its settings (mounting rotation, still detection,
thresholds), but only looks at frames that have already arrived:

  * IMU says still for STILL_MIN_S  -> radar velocity v = 0                 ("still")
  * otherwise, a good RANSAC fit    -> v = this frame's radar fit           ("radar")
  * no good fit, last fit recent    -> reuse the last good fit (MAX_GAP_S)  ("held")
  * otherwise                       -> v = 0, left uncompensated            ("none")

  compensated Doppler = Doppler + u . v      (u = unit vector to the point)

So static things should sit near 0 m/s on the compensated graph and real movers keep
their own speed. compensate.py's offline extras (two-sided smoothing, pass-2 guide from
future frames, accelerometer fusion, auto time offset) are NOT used here, so the live
result is noisier than the offline plots. Use the offline script for reported results.

The fit runs in its own thread, so it never slows down radar or IMU logging. If numpy,
scipy or pandas is missing, the raw Doppler graph still works and the compensated graph
shows why it is off. Every processed frame is logged to live_ego.csv in the session.
"""
import csv
import math
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent


class LiveDoppler:
    def __init__(self, output: Path, history_frames=400):
        self.output = output
        self.lock = threading.Lock()
        self.entries = deque(maxlen=history_frames)   # ~20 s at 18 frames/s
        self.seq = 0
        self.q = queue.Queue(maxsize=40)
        self.dropped = 0
        self.status = 'starting'
        self.C = None                                 # compensate.py, once imported
        self.imu = None                               # latest IMU sample
        self.still_since = None
        self.prev = None                              # previous frame (for pooling)
        self.last_good = None                         # (t, v) of the last good radar fit

    # ---------------------------------------------------------------- inputs ----
    def imu_sample(self, mono_ns, quat, gyro, accel):
        """Called from the IMU thread for every sample."""
        with self.lock:
            self.imu = (mono_ns / 1e9, tuple(quat), tuple(gyro), tuple(accel))

    def radar_frame(self, mono_ns, frame_num, points):
        """Called from the radar thread for every decoded frame. Never blocks."""
        try:
            self.q.put_nowait((mono_ns / 1e9, frame_num, [p[:5] for p in points]))
        except queue.Full:
            self.dropped += 1

    # ---------------------------------------------------------------- worker ----
    def run(self, stop: threading.Event):
        try:
            sys.path.insert(0, str(HERE / 'test_compensate'))
            import numpy as np
            from scipy.spatial.transform import Rotation
            import compensate as C
            self.np, self.Rot, self.C = np, Rotation, C
            self.R_ir = Rotation.from_matrix(C.R_IMU_FROM_RADAR)
            self.static_thr = max(C.STATIC_MIN, C.STATIC_K * math.hypot(C.SIGMA_D, C.MODEL_SIGMA))
            self.status = 'running'
        except Exception as exc:
            self.status = (f'compensation off ({type(exc).__name__}: {exc}). '
                           'Install with: ./.venv/bin/pip install numpy scipy pandas')
            print('LIVE DOPPLER:', self.status, flush=True)
        log = None
        try:
            log_file = (self.output / 'live_ego.csv').open('w', newline='', encoding='utf-8')
            log = csv.writer(log_file)
            log.writerow(['host_monotonic_s', 'frame_num', 'source', 'imu_still',
                          'vx_m_s', 'vy_m_s', 'vz_m_s', 'n_points', 'inlier_frac', 'fit_ms'])
            n = 0
            while not stop.is_set():
                try:
                    t, fnum, pts = self.q.get(timeout=0.2)
                except queue.Empty:
                    continue
                row = self.process(t, fnum, pts)
                if row:
                    log.writerow(row)
                    n += 1
                    if n % 50 == 0:
                        log_file.flush()
            log_file.close()
        except Exception as exc:
            self.status = f'FAILED: {type(exc).__name__}: {exc}'
            print('LIVE DOPPLER FAILED:', repr(exc), flush=True)

    def _still(self, t):
        """IMU still detection, same rule as compensate.load_imu (causal)."""
        C, np = self.C, self.np
        with self.lock:
            imu = self.imu
        if imu is None or t - imu[0] > 0.5:           # no IMU, or IMU data is stale
            return None, None
        q = np.array(imu[1], float)
        if abs(np.linalg.norm(q) - 1.0) > 0.1:        # BNO08x sends zeros at startup
            return None, None
        rot = self.Rot.from_quat(q)                   # (i, j, k, real) = scipy order
        a_lin = rot.apply(np.array(imu[3], float)) - np.array([0.0, 0.0, C.G])
        quiet = (np.linalg.norm(imu[2]) < C.ZUPT_GYRO and
                 np.linalg.norm(a_lin) < C.ZUPT_ACC)
        if not quiet:
            self.still_since = None
            return False, rot
        if self.still_since is None:
            self.still_since = imu[0]
        return imu[0] - self.still_since >= C.STILL_MIN_S, rot

    def process(self, t, fnum, pts):
        raw = [round(p[3], 3) for p in pts]
        if self.C is None:                            # raw graph only
            self._add(t, raw, [], None, 'off', 0.0)
            return None
        C, np = self.C, self.np
        start = time.perf_counter()
        P = np.array(pts, float).reshape(-1, 5)
        rng = np.linalg.norm(P[:, :3], axis=1)
        keep = rng > 0.1
        P, rng = P[keep], rng[keep]
        U = P[:, :3] / rng[:, None] if len(P) else np.zeros((0, 3))
        d = P[:, 3]
        snr = P[:, 4]
        med = np.median(snr) if len(snr) and np.median(snr) > 0 else 1.0
        w = np.clip(np.where(snr > 0, snr / med, 1.0), 0.25, 4.0) if len(snr) else snr

        still, rot = self._still(t)
        if rot is not None:                           # turn into gravity-levelled axes
            U = (rot * self.R_ir).apply(U) if len(U) else U

        # sparse frame: borrow the previous frame's points (same rule as compensate.py)
        Uf, df, wf = U, d, w
        if (len(d) < C.POOL_MIN_PTS and self.prev is not None
                and t - self.prev[0] <= C.POOL_MAX_DT_S):
            Uf = np.vstack([U, self.prev[1]]) if len(U) else self.prev[1]
            df = np.concatenate([d, self.prev[2]])
            wf = np.concatenate([w, self.prev[3]])
        self.prev = (t, U, d, w)

        recent = self.last_good is not None and t - self.last_good[0] <= C.MAX_GAP_S
        frac = float('nan')
        if still:
            v, src = np.zeros(3), 'still'
        else:
            res = None
            if len(df) >= C.FIT_MIN_PTS:
                res = C.robust_fit(Uf, df, wf, self.last_good[1] if recent else None)
            if (res is not None and res['frac'] >= C.RANSAC_MIN_INLIER
                    and np.linalg.norm(res['v']) <= C.MAX_SPEED):
                v, src, frac = res['v'], 'radar', res['frac']
                self.last_good = (t, v)
            elif recent:
                v, src = self.last_good[1], 'held'
            else:
                v, src = np.zeros(3), 'none'

        dc = C.wrap_doppler(d + U @ v) if len(d) else d
        comp = [[round(float(x), 3), int(abs(x) < self.static_thr)] for x in dc]
        ms = (time.perf_counter() - start) * 1000
        self._add(t, raw, comp, [round(float(x), 3) for x in v], src, ms)
        return [f'{t:.6f}', fnum, src, still, *[f'{x:.4f}' for x in v],
                len(d), f'{frac:.3f}', f'{ms:.2f}']

    def _add(self, t, raw, comp, v, src, ms):
        with self.lock:
            self.seq += 1
            self.entries.append(dict(seq=self.seq, t=round(t, 4), raw=raw, comp=comp,
                                     v=v, src=src, ms=round(ms, 1)))

    # ----------------------------------------------------------------- output ---
    def since(self, seq):
        with self.lock:
            new = [e for e in self.entries if e['seq'] > seq]
        return dict(status=self.status, dropped=self.dropped, entries=new,
                    static_thr=getattr(self, 'static_thr', None))


def handle_api(path, live):
    """Returns the JSON-able reply for /api/doppler?since=N (live may be None)."""
    from urllib.parse import urlparse, parse_qs
    try:
        since = int(parse_qs(urlparse(path).query).get('since', ['0'])[0])
    except ValueError:
        since = 0
    if live is None:
        return dict(status='disabled (--no-live-doppler)', dropped=0, entries=[])
    return live.since(since)


PANEL_HTML = r'''
<h2 style="margin:22px 0 4px;font-size:20px">Live Doppler · algorithm</h2>
<p style="margin:0 0 10px">Last 10 s. Static objects should sit on 0 in the compensated graph;
movers keep their own speed. <span id="dopStatus">Waiting...</span></p>
<div class="plots">
<div class="panel"><h3>Raw radar Doppler</h3><canvas id="dopRaw" width="560" height="380"></canvas></div>
<div class="panel"><h3>Ego-compensated Doppler</h3><canvas id="dopComp" width="560" height="380"></canvas></div>
</div>
<footer style="margin-top:8px">Compensated colours: grey = static (within ±<span id="dopThr">—</span> m/s),
blue/red = moving toward/away. Strip under the right graph = where the radar velocity came from:
<b style="color:#5fd38d">still</b> (IMU) · <b style="color:#5aa9ff">radar</b> fit ·
<b style="color:#f2b84b">held</b> last fit · <b style="color:#ef6b6b">none</b>.</footer>
'''

PANEL_JS = r'''<script>
(function(){
const WIN=10, VMAX=4, SRC={still:'#5fd38d',radar:'#5aa9ff',held:'#f2b84b',none:'#ef6b6b',off:'#55606b'};
let seq=0, buf=[];
function col(v){v=Math.max(-3,Math.min(3,v));
 if(v<0){let t=(v+3)/3;return `rgb(${Math.round(60+180*t)},${Math.round(141+100*t)},${Math.round(255-15*t)})`;}
 let t=v/3;return `rgb(${Math.round(240-4*t)},${Math.round(241-131*t)},${Math.round(240-143*t)})`;}
function axes(c,strip){const ctx=c.getContext('2d'),w=c.width,h=c.height,L=50,R=14,T=14,B=strip?52:36;
 ctx.fillStyle='#19232e';ctx.fillRect(0,0,w,h);ctx.font='12px system-ui';
 const px=s=>L+(s+WIN)/WIN*(w-L-R), py=v=>T+(VMAX-v)/(2*VMAX)*(h-T-B);
 for(let s=-WIN;s<=0;s+=2){ctx.strokeStyle='#2e3a46';ctx.beginPath();ctx.moveTo(px(s),T);ctx.lineTo(px(s),h-B);ctx.stroke();
  ctx.fillStyle='#c5d0dd';ctx.fillText(s+'s',px(s)-10,h-B+16);}
 for(let v=-VMAX;v<=VMAX;v+=2){ctx.strokeStyle=v===0?'#7d8b99':'#2e3a46';ctx.beginPath();ctx.moveTo(L,py(v));ctx.lineTo(w-R,py(v));ctx.stroke();
  ctx.fillStyle='#c5d0dd';ctx.fillText(v.toFixed(0),L-24,py(v)+4);}
 ctx.save();ctx.translate(13,h/2+30);ctx.rotate(-Math.PI/2);ctx.fillText('Doppler (m/s)',0,0);ctx.restore();
 return {ctx,px,py,w,h,L,R,B};}
function dot(g,x,y,c){if(y<-VMAX||y>VMAX)return;g.ctx.fillStyle=c;g.ctx.fillRect(g.px(x)-1.6,g.py(y)-1.6,3.2,3.2);}
function draw(){if(!buf.length){axes(document.getElementById('dopRaw'));axes(document.getElementById('dopComp'),true);return;}
 const now=buf[buf.length-1].t, a=axes(document.getElementById('dopRaw')), b=axes(document.getElementById('dopComp'),true);
 for(const e of buf){const s=e.t-now;if(s<-WIN)continue;
  for(const d of e.raw)dot(a,s,d,col(d));
  for(const [d,st] of e.comp)dot(b,s,d,st?'#7f8a95':col(d));
  b.ctx.fillStyle=SRC[e.src]||'#55606b';b.ctx.fillRect(b.px(s)-2,b.h-b.B+24,4,10);}}
async function poll(){try{
 const r=await fetch('/api/doppler?since='+seq,{cache:'no-store'});const d=await r.json();
 if(d.entries.length){seq=d.entries[d.entries.length-1].seq;buf=buf.concat(d.entries);
  const now=buf[buf.length-1].t;buf=buf.filter(e=>e.t>now-WIN-0.5);}
 if(d.static_thr)document.getElementById('dopThr').textContent=d.static_thr.toFixed(2);
 const e=buf[buf.length-1];let txt='Algorithm: '+d.status;
 if(e&&e.v){txt+=` · radar speed ${Math.hypot(e.v[0],e.v[1]).toFixed(2)} m/s (${e.src}) · fit ${e.ms} ms`;}
 if(d.dropped)txt+=` · skipped ${d.dropped} frames (fit too slow)`;
 document.getElementById('dopStatus').textContent=txt;draw();
}catch(err){document.getElementById('dopStatus').textContent='Doppler display error: '+err.message;}}
draw();poll();setInterval(poll,200);
})();
</script>'''


def add_to_html(html):
    """Insert the two Doppler graphs at the end of the dashboard page."""
    return html.replace('</main>', PANEL_HTML + '</main>', 1).replace(
        '</body>', PANEL_JS + '</body>', 1)