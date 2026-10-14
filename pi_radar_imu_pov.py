"""Single forward-facing point-cloud dashboard for the existing Pi radar+IMU app.

This is ONLY a dashboard replacement. It imports and runs pi_radar_imu_live.py,
with its existing radar/IMU acquisition, raw recording, and API unchanged.
There is NO ego-motion correction or object classification here.

Usage is identical to pi_radar_imu_live.py, for example:
  ./.venv/bin/python pi_radar_imu_pov.py \\
    --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \\
    --cfg configs/04_AOP_range40_tx3dB_cfar4p5.cfg \\
    --out sessions/pov_01 --duration 0 --imu --imu-hz 25

If pi_radar_imu_live.py is not in the same project directory, copy it there.
"""

import pi_radar_imu_live as app

POV_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HooLetTheDogsOut | Radar POV</title>
<style>
:root{color-scheme:dark;font-family:system-ui,-apple-system,Segoe UI,Arial,sans-serif}
*{box-sizing:border-box}body{margin:0;background:#0b111a;color:#f1f6fc;padding:22px}
main{max-width:1050px;margin:0 auto}h1{font-size:25px;line-height:1.2;margin:0 0 6px}
.subtitle{color:#9aabbd;font-size:14px;margin:0 0 16px}
.metrics{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px}
.metric{padding:8px 12px;border-radius:8px;background:#192634;font-size:13px;color:#dae5ee}
.stage{background:#0e1b2b;border:1px solid #24384d;border-radius:12px;overflow:hidden}
.stage-top{display:flex;justify-content:space-between;gap:12px;padding:12px 16px 6px;color:#a9bfd3;font-size:12px;letter-spacing:.02em}
canvas{display:block;width:100%;height:auto;aspect-ratio:16 / 9;touch-action:pan-y}
.controls{display:flex;align-items:center;gap:16px;flex-wrap:wrap;background:#16222e;padding:11px 14px;border-radius:10px;margin:12px 0}
.controls label{font-size:13px;color:#c3d2e0;display:flex;align-items:center;gap:8px;white-space:nowrap}
input[type=range]{width:110px;accent-color:#67c3df}select{color:#e7eff8;border:1px solid #41586f;border-radius:6px;background:#243548;padding:5px}
.info{background:#17222e;border-radius:10px;padding:13px 15px;margin-top:12px}
.info h2{font-size:15px;font-weight:600;margin:0 0 7px}
.info p{font-size:13px;color:#a8b9ca;margin:4px 0;overflow-wrap:anywhere}
.legend{display:flex;gap:15px;flex-wrap:wrap;margin:7px 0 0;color:#bbcbdc;font-size:12px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.foot{font-size:12px;color:#9db0c4;margin-top:14px;line-height:1.5}
@media(max-width:600px){body{padding:11px}.controls{gap:8px}.controls label{width:100%;justify-content:space-between}}
</style></head>
<body><main>
<h1>Radar POV</h1>
<p class="subtitle">One forward-facing view from the radar's current position and orientation. Individual detections, not recognized objects.</p>
<div class="metrics">
 <span class="metric" id="status">Radar: connecting</span>
 <span class="metric" id="frame">Frame: —</span>
 <span class="metric" id="num">Points: —</span>
 <span class="metric" id="drops">Missing: —</span>
</div>
<div class="stage">
 <div class="stage-top"><span>FORWARD · +Y</span><span>X RIGHT / Z UP · DISTANCE BY DOT SIZE</span></div>
 <canvas id="radar" width="960" height="540" aria-label="Front facing angular radar point-cloud view"></canvas>
</div>
<div class="legend">
 <span><i class="dot" style="background:#57b5ff"></i>Negative radial Doppler</span>
 <span><i class="dot" style="background:#f4a467"></i>Positive radial Doppler</span>
 <span><i class="dot" style="background:#c9d4df"></i>Near-zero Doppler</span>
</div>
<div class="controls">
 <label>Max range <input id="maxRange" type="range" min="3" max="12" value="10" step="1"><strong id="rangeVal">10 m</strong></label>
 <label>Min SNR <input id="minSnr" type="range" min="0" max="25" value="0" step="1"><strong id="snrVal">0</strong></label>
 <label>Point history <select id="trail"><option value="1">Latest frame</option><option value="3">3 frames</option><option value="5">5 frames</option></select></label>
</div>
<div class="info">
 <h2>BNO085 IMU · acquisition status</h2>
 <p id="imuStatus">Waiting for IMU data...</p>
 <p id="imuQuat">Quaternion (i, j, k, w): —</p>
</div>
<p class="foot"><strong>Important:</strong> This view stays in the radar's reference frame. IMU readings are recorded independently; the display is <strong>not</strong> motion-stabilized. Sliders change only which points are displayed, never the recorded CSV or radar firmware. Positions are projected using azimuth and elevation, with apparent dot size varying by distance. This is not a camera image.</p>
</main>
<script>
'use strict';
const cv=document.getElementById('radar');
const ctx=cv.getContext('2d');
const maxRange=document.getElementById('maxRange');
const minSnr=document.getElementById('minSnr');
const trail=document.getElementById('trail');
const DEG=180/Math.PI;
const HFOV=60, VFOV=40; // Visualization limits in degrees, NOT measured antenna FOV.
let history=[], lastFrame=null, connected=false;
const W=cv.width, H=cv.height, cx=W/2, cy=H/2;
function axes(){
 ctx.clearRect(0,0,W,H);
 const grad=ctx.createLinearGradient(0,0,0,H);grad.addColorStop(0,'#10263b');grad.addColorStop(1,'#0a1422');
 ctx.fillStyle=grad;ctx.fillRect(0,0,W,H);
 ctx.lineWidth=1;ctx.font='14px system-ui';ctx.textBaseline='middle';
 for(let a=-60;a<=60;a+=20){
   const x=cx+a/HFOV*(W*0.46);
   ctx.strokeStyle=(a===0)?'#42627e':'#20354c';ctx.beginPath();ctx.moveTo(x,22);ctx.lineTo(x,H-28);ctx.stroke();
   ctx.fillStyle='#819bb3';ctx.fillText((a>0?'+':'')+a+'°',x+5,H-15);
 }
 for(let e=-40;e<=40;e+=20){
   const y=cy-e/VFOV*(H*0.46);
   ctx.strokeStyle=(e===0)?'#42627e':'#20354c';ctx.beginPath();ctx.moveTo(23,y);ctx.lineTo(W-25,y);ctx.stroke();
   ctx.fillStyle='#819bb3';ctx.fillText((e>0?'+':'')+e+'°',10,y-7);
 }
 // Center sight line and minimal reference reticle
 ctx.strokeStyle='#91b9cf';ctx.lineWidth=1.4;ctx.beginPath();
 ctx.moveTo(cx-18,cy);ctx.lineTo(cx-6,cy);ctx.moveTo(cx+6,cy);ctx.lineTo(cx+18,cy);
 ctx.moveTo(cx,cy-18);ctx.lineTo(cx,cy-6);ctx.moveTo(cx,cy+6);ctx.lineTo(cx,cy+18);ctx.stroke();
 ctx.fillStyle='#a3b8c8';ctx.textAlign='right';ctx.fillText('0° = sensor forward',W-20,20);ctx.textAlign='left';
}
function radialColor(d){
 // Use velocity SIGN only, not object class or stationary-vs-moving classification.
 if(d < -0.15) return '#57b5ff';
 if(d >  0.15) return '#f4a467';
 return '#c9d4df';
}
function render(){
 axes();
 const maxR=Number(maxRange.value), minS=Number(minSnr.value), keep=Number(trail.value);
 const frames=history.slice(-keep);
 let visible=0;
 frames.forEach((frame,i)=>{
   const alpha=(i+1)/frames.length;
   const points=frame.points || [];
   for(const p of points){
     if(!Array.isArray(p)||p.length<5) continue;
     const [x,y,z,dop,snr]=p;
     if(![x,y,z,dop,snr].every(Number.isFinite) || y<=0.05 || snr<minS) continue;
     const dist=Math.hypot(x,y,z);
     if(dist>maxR||dist<0.15)continue;
     const az=Math.atan2(x,y)*DEG;
     const elev=Math.atan2(z,Math.hypot(x,y))*DEG;
     if(Math.abs(az)>HFOV||Math.abs(elev)>VFOV)continue;
     const sx=cx+az/HFOV*W*0.46;
     const sy=cy-elev/VFOV*H*0.46;
     const radius=Math.max(2.2,Math.min(8.0,8.5/(0.8+dist*0.22)));
     ctx.globalAlpha=0.32+0.68*alpha;
     ctx.fillStyle=radialColor(dop);ctx.beginPath();ctx.arc(sx,sy,radius,0,2*Math.PI);ctx.fill();
     visible++;
   }
 });
 ctx.globalAlpha=1;
 ctx.fillStyle='#a0b8ca';ctx.font='13px system-ui';
 ctx.fillText(`${visible} visible points (display only)`,22,46);
 if(!history.length){ctx.font='18px system-ui';ctx.fillStyle='#aec3d8';ctx.textAlign='center';ctx.fillText('Waiting for radar points...',cx,H*.75);ctx.textAlign='left';}
}
for(const id of ['maxRange','minSnr','trail']){
 document.getElementById(id).addEventListener('input',()=>{
  document.getElementById('rangeVal').textContent=maxRange.value+' m';
  document.getElementById('snrVal').textContent=minSnr.value;
  render();
 });
}
async function refresh(){
 try{
  const resp=await fetch('/api/latest',{cache:'no-store'});
  if(!resp.ok)throw new Error('HTTP '+resp.status);
  const d=await resp.json();connected=true;
  document.getElementById('status').textContent=d.error?'Radar error: '+d.error:d.running?'Radar: streaming':'Radar: stopped / waiting';
  document.getElementById('frame').textContent='Frame: '+(d.frame_num??'—');
  document.getElementById('num').textContent='Latest frame: '+(d.points?.length??0)+' points';
  document.getElementById('drops').textContent='Missing: '+(d.missing_frames??0)+' · malformed: '+(d.invalid_frames??0);
  document.getElementById('imuStatus').textContent='Status: '+(d.imu_status||'disabled')+' · received samples: '+(d.imu_samples??0);
  document.getElementById('imuQuat').textContent='Quaternion (i, j, k, w): '+(d.last_imu_quat ? d.last_imu_quat.join(', ') : '—');
  if(d.frame_num!==null && d.frame_num!==undefined && d.frame_num!==lastFrame){
    lastFrame=d.frame_num;history.push({frame:d.frame_num,points:d.points||[]});
    if(history.length>5)history.shift();render();
  }
 }catch(err){
  document.getElementById('status').textContent='Connection error: '+err.message;
 }
}
render();refresh();setInterval(refresh,200);
</script></body></html>'''

# The existing program's HTTP handler looks up this variable when each page is requested.
# Its serial reading, IMU thread, CSV recording, and JSON API stay unchanged.
app.HTML_PLUS_IMU = POV_HTML

if __name__ == '__main__':
    app.main()
