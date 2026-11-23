"""Clean, live-only before/after dashboard for the leash radar prototype.

Before: exact raw point cloud from the tracker-processed frame.
After: ONLY points matched to fresh confirmed tracks, after compensation,
       is_mover filtering, DBSCAN, and Hungarian/Kalman tracking.
Visible range: 0-10 m. Alert zone remains 0-8 m in alert_logic.py.
"""

LIVE_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HooLetTheDogsOut · Live Object Detection</title>
<style>
:root{color-scheme:dark;font-family:Inter,system-ui,-apple-system,Segoe UI,Arial,sans-serif}
*{box-sizing:border-box}
body{background:#0d141e;color:#f1f5fa;margin:0;padding:20px}
main{max-width:1400px;margin:0 auto}
h1{font-size:24px;margin:0 0 5px;letter-spacing:-.025em}
h2{font-size:16px;margin:0 0 5px}
p{margin:0;color:#a7b8cb;font-size:13px;line-height:1.5}
.heading{display:flex;gap:16px;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;margin-bottom:14px}
.pill{border-radius:999px;padding:6px 11px;background:#203040;border:1px solid #3b5066;font-size:12px;white-space:nowrap}
.pill b{color:#b4f3da}
.alert{border:1px solid #54657a;background:#1b2b3a;padding:12px 15px;border-radius:12px;
 display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:12px}
.alert strong{font-size:23px;letter-spacing:.01em}
.alert.on{border-color:#fb897b;background:#522522}
.alert.off{border-color:#418f80;background:#173b35}
.alert.waiting{border-color:#7c899b;background:#29323f}
.alert p{flex:1;min-width:240px;color:inherit;opacity:.87}
.stats{display:flex;flex-wrap:wrap;gap:9px;margin-bottom:14px}
.stat{padding:9px 13px;border-radius:9px;background:#1a2a39;border:1px solid #293f54;font-size:12px}
.stat b{font-size:16px;display:block;margin-top:1px}
.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.panel{padding:14px;border:1px solid #33475b;background:#172332;border-radius:13px;min-width:0}
.panel>p{margin-bottom:9px;min-height:36px}
.canvas-wrap{position:relative}
canvas{width:100%;height:auto;display:block;background:#101b28;border:1px solid #293d51;border-radius:8px}
.legend{display:flex;align-items:center;flex-wrap:wrap;gap:12px;color:#b3c5d6;font-size:11px;margin-top:10px}
.swatch{display:inline-block;width:9px;height:9px;margin-right:4px;border-radius:50%;vertical-align:middle}
.notes{margin-top:12px;display:grid;gap:6px;color:#a7b8cb;font-size:12px}
.note{background:#182737;border:1px solid #263c51;padding:10px 12px;border-radius:8px}
.note strong{color:#e9f3ff}
#objects{margin-top:10px;display:flex;flex-wrap:wrap;gap:8px;font-size:12px}
.track{border:1px solid #355668;background:#203746;padding:6px 10px;border-radius:7px}
@media(max-width:850px){.plots{grid-template-columns:1fr}}
</style></head><body><main>
<div class="heading">
 <div><h1>Live radar object detection</h1><p>Before / after · raw points versus fresh supported or weak confirmed tracks</p></div>
 <span class="pill">Recording: <b>OFF by default</b></span>
</div>
<div class="alert waiting" id="alert" role="status" aria-live="polite">
 <strong id="alertLabel">ALERT —</strong><p id="alertReason">Waiting for a processed radar frame</p>
</div>
<div class="stats">
 <span class="stat">Processed frame<b id="frame">—</b></span>
 <span class="stat">Raw radar points<b id="rawCount">—</b></span>
 <span class="stat">Post-comp moving points<b id="moverCount">—</b></span>
 <span class="stat">Fresh tracked points<b id="finalCount">—</b></span>
 <span class="stat">Confirmed objects shown<b id="objectCount">—</b></span>
 <span class="stat">Motion compensation<b id="quality">—</b></span>
 <span class="stat">Ignore closer than<b id="nearRange">—</b></span>
</div>
<div class="plots">
 <section class="panel">
  <h2>BEFORE · Raw radar</h2>
  <p>All received XYZ point detections in the same radar frame, before compensation or clustering.</p>
  <div class="canvas-wrap"><canvas id="before" width="620" height="665" aria-label="Raw radar point cloud, top down"></canvas></div>
  <div class="legend"><span><i class="swatch" style="background:#79a8f9"></i>Raw points</span>
   <span>Dashed line: 8 m alert boundary</span></div>
 </section>
 <section class="panel">
  <h2>AFTER · Tracked objects (confidence shown)</h2>
  <p>Current associated radar points: teal = supported, yellow = weak/recovered, orange = motion verified. Dashed ring = prediction only.</p>
  <div class="canvas-wrap"><canvas id="after" width="620" height="665" aria-label="Tracked object points only, top down"></canvas></div>
  <div class="legend"><span><i class="swatch" style="background:#55ddcf"></i>Confirmed object</span>
   <span><i class="swatch" style="background:#ffb565"></i>Verified moving</span>
   <span><i class="swatch" style="background:#e9c36c"></i>Fresh weak / recovered points (not alert)</span>
   <span><i class="swatch" style="background:#90a8e9"></i>Tentative matched points (not confirmed / no alert)</span>
   <span>Dashed ring: predicted/coasting ID (NOT a fresh detection)</span>
   <span>Dashed line: 8 m alert boundary</span></div>
  <div id="objects" aria-label="Confirmed object list"></div>
 </section>
</div>
<div class="notes">
 <div class="note"><strong>Range:</strong> Both graphs show 0–10 m ahead. The dashed line marks the 8 m alert boundary. Detections beyond 8 m are for preview only; the radar configuration must produce those points for them to appear.</div>
 <div class="note"><strong>IMU:</strong> <span id="imu">Waiting for IMU</span> · <strong>Radar:</strong> <span id="radar">Connecting</span> · <strong>Mode:</strong> <span id="mode">No session saved</span></div>
 <div class="note" id="details">An empty AFTER plot means no confirmed track has associated points in this frame; dashed predictions can remain visible.</div>
</div>
</main>
<script>
(()=>{'use strict';
const el=(id)=>document.getElementById(id);
const W=620,H=665,L=60,R=27,T=27,B=50;
const XM=5,YM=10;
function xpx(x){return L+(x+XM)/(2*XM)*(W-L-R)}
function ypx(y){return H-B-y/YM*(H-T-B)}
function base(ctx,minObjectRange){
 ctx.clearRect(0,0,W,H);
 ctx.fillStyle='#101b28';ctx.fillRect(0,0,W,H);
 // Subtle distinction between the alert zone and the 8-10 m preview zone.
 ctx.fillStyle='rgba(55,117,105,.07)';ctx.fillRect(L,ypx(8),W-L-R,ypx(0)-ypx(8));
 ctx.lineWidth=1;ctx.strokeStyle='#304559';ctx.fillStyle='#b0c2d4';ctx.font='13px system-ui';
 for(let y=0;y<=10;y+=2){ctx.beginPath();ctx.moveTo(L,ypx(y));ctx.lineTo(W-R,ypx(y));ctx.stroke();
   ctx.fillText(y+' m',13,ypx(y)+4)}
 for(let x=-4;x<=4;x+=2){ctx.beginPath();ctx.moveTo(xpx(x),T);ctx.lineTo(xpx(x),H-B);ctx.stroke();
   ctx.fillText(x+' m',xpx(x)-13,H-B+20)}
 ctx.strokeStyle='#c99a53';ctx.lineWidth=2;ctx.setLineDash([9,6]);
 ctx.beginPath();ctx.moveTo(L,ypx(8));ctx.lineTo(W-R,ypx(8));ctx.stroke();ctx.setLineDash([]);
 ctx.fillStyle='#f5c17c';ctx.font='bold 13px system-ui';ctx.fillText('8 m ALERT',W-125,ypx(8)-9);
 // The curved boundary is the z=0 projection of the 3D radar-distance gate.
 // Actual filtering also includes height; points inside it remain in RAW.
 if(Number.isFinite(minObjectRange)&&minObjectRange>0.7){
   const rx=minObjectRange*(W-L-R)/(2*XM),ry=minObjectRange*(H-T-B)/YM;
   ctx.beginPath();ctx.moveTo(xpx(0),ypx(0));
   ctx.ellipse(xpx(0),ypx(0),rx,ry,0,Math.PI,Math.PI*2);
   ctx.closePath();ctx.fillStyle='rgba(120,130,146,.11)';ctx.fill();
   ctx.strokeStyle='#8893a4';ctx.lineWidth=1.5;ctx.setLineDash([4,6]);
   ctx.beginPath();ctx.ellipse(xpx(0),ypx(0),rx,ry,0,Math.PI,Math.PI*2);ctx.stroke();ctx.setLineDash([]);
   ctx.fillStyle='#a8b7c6';ctx.font='11px system-ui';
   ctx.fillText('IGNORE < '+minObjectRange.toFixed(1)+'m',xpx(0)+12,ypx(minObjectRange)-9);
 }

 ctx.fillStyle='#d2e1ed';ctx.font='13px system-ui';ctx.fillText('Left / right X (m)',W/2-53,H-9);
 ctx.fillText('Forward Y (m)',L+8,15);
 ctx.fillStyle='#fff';ctx.beginPath();ctx.moveTo(xpx(0),ypx(0)-13);
 ctx.lineTo(xpx(0)-9,ypx(0)+3);ctx.lineTo(xpx(0)+9,ypx(0)+3);ctx.fill();
}
function dot(ctx,x,y,color,r){if(!Number.isFinite(x)||!Number.isFinite(y)||Math.abs(x)>5||y<0||y>10)return;
 ctx.fillStyle=color;ctx.beginPath();ctx.arc(xpx(x),ypx(y),r,0,Math.PI*2);ctx.fill();}
function render(raw,finalPoints,coastingTracks,minObjectRange,tentativePoints=[]){
 const b=el('before').getContext('2d'),a=el('after').getContext('2d');base(b,minObjectRange);base(a,minObjectRange);
 for(const p of raw||[])if(p.length>=2)dot(b,p[0],p[1],'#79a8f9',3.2);
 for(const p of finalPoints||[])if(p.xyz&&p.xyz.length>=2)
   dot(a,p.xyz[0],p.xyz[1],p.display_state==='fresh_weak'?'#e9c36c':p.status==='moving'?'#ffb565':'#55ddcf',4.4);
 // Fresh candidate points are visually separate and NEVER contribute to alerts.
 for(const p of tentativePoints||[])if(p.xyz&&p.xyz.length>=2)
   dot(a,p.xyz[0],p.xyz[1],'#90a8e9',3.3);
 // Old v12 age>0.25 cutoff is replaced by the configurable v14 display_state.
 // Predict ONLY recent confirmed IDs as a dashed ring; never invent radar
 // returns or count prediction as a fresh object or moving alert.
 for(const tr of coastingTracks||[]){
   const x=Number(tr.lateral_m),y=Number(tr.forward_m),age=Number(tr.measurement_age_s);
   if(!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(age)||tr.display_state!=='predicted_only'||Math.abs(x)>5||y<0||y>10||Number(tr.distance_m)<minObjectRange)continue;
   a.strokeStyle='#8aa8bf';a.lineWidth=2;a.setLineDash([4,5]);
   a.beginPath();a.arc(xpx(x),ypx(y),12,0,Math.PI*2);a.stroke();a.setLineDash([]);
   a.fillStyle='#8aa8bf';a.font='11px system-ui';a.fillText('#'+tr.id+' predicted',xpx(x)+15,ypx(y)-9);
 }
 // Labels only for objects with at least one fresh associated point.
 const owners=new Map();
 for(const p of finalPoints||[])if(!owners.has(p.track_id))owners.set(p.track_id,[]);
 for(const p of finalPoints||[])owners.get(p.track_id).push(p.xyz);
 a.fillStyle='#fff';a.font='bold 14px system-ui';
 for(const [id,pts] of owners){let xx=pts.reduce((v,p)=>v+p[0],0)/pts.length;
  let yy=pts.reduce((v,p)=>v+p[1],0)/pts.length;
  if(Math.abs(xx)<=5&&yy>=0&&yy<=10)a.fillText('#'+id,xpx(xx)+10,ypx(yy)-10);}
}
async function update(){try{
 const resp=await fetch('/api/latest',{cache:'no-store'});if(!resp.ok)throw Error('HTTP '+resp.status);
 const d=await resp.json(), o=d.object_tracking, decision=d.alert_decision;
 el('radar').textContent=d.error?('ERROR '+d.error):d.running?'Connected':'Waiting';
 el('imu').textContent=(d.imu_status||'Disabled')+' ('+(d.imu_samples||0)+' samples)';
 el('mode').textContent=d.recording_enabled?'Recording to disk':'No session saved';
 const active=!!decision?.alert_active;
 el('alert').className='alert '+(!decision?'waiting':active?'on':'off');
 el('alertLabel').textContent=decision?'ALERT '+(active?'ON':'OFF'):'ALERT —';
 el('alertReason').textContent=decision?(decision.reason||decision.state):'Waiting for processed radar frame';
 // Exactly matched frame: before and after must share o.frame_num.
 const raw=o?o.frame_points:(d.points||[]),finalPoints=o?(o.object_points||[]):[],tentativePoints=o?(o.tentative_points||[]):[];
 el('frame').textContent=o?o.frame_num:(d.frame_num??'—');
 el('rawCount').textContent=raw.length;
 el('moverCount').textContent=o?(o.mover_points??0):'—';
 el('finalCount').textContent=finalPoints.length;
 el('objectCount').textContent=o?(o.displayed_object_count??0):'—';
 el('quality').textContent=o?(o.compensation_trusted?'trusted · '+o.quality:'unverified · '+o.quality):'waiting';
 el('nearRange').textContent=o?(Number(o.min_object_range_m??0.45).toFixed(2)+' m'):'—';
 el('objects').replaceChildren();
 if(o){const tracks=(o.tracks||[]).filter(t=>t.confirmed&&
    finalPoints.some(p=>p.track_id===t.id));
   for(const tr of tracks){const chip=document.createElement('span');chip.className='track';
    chip.textContent='#'+tr.id+' · '+(tr.display_state==='fresh_weak'?'weak/recovered':tr.status)+' · '+tr.distance_m.toFixed(1)+' m';el('objects').appendChild(chip);}}
 el('details').textContent=(!o)?'Waiting for first processed frame.':
  !o.compensation_trusted?'Compensation is unverified ('+(o.compensation_reason||'no fit')+'); no new moving objects are accepted.':
  !finalPoints.length?('No fresh confirmed-object points this frame. '+(tentativePoints.length?'Blue points are TENTATIVE current-frame associations, not confirmed objects or alert evidence. ':'')+'Dashed rings (if present) are short-lived predictions, NOT detections or alerts.'):
  'Displaying current-frame associated points for confirmed IDs; yellow means weak spatial support, NOT verified motion. Dashed predicted-only IDs never count as detections or alerts.';
 const freshIds=new Set(finalPoints.map(p=>p.track_id));
 const predicted=o?(o.tracks||[]).filter(tr=>tr.confirmed&&!freshIds.has(tr.id)):[];
 render(raw,finalPoints,predicted,Number(o?.min_object_range_m??0.45),tentativePoints);
 }catch(err){el('radar').textContent='Dashboard disconnected: '+err.message;}
}
render([],[]);update();setInterval(update,200);
})();
</script></body></html>'''


def build_live_dashboard():
    """Return one complete page, without the original duplicate graphs."""
    return LIVE_HTML


def add_to_html(_old_html):
    """Compatibility with earlier tests/callers; v8 replaces the old page."""
    return build_live_dashboard()
