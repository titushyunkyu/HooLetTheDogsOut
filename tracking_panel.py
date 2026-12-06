"""Clean, live-only before/after dashboard for the leash radar prototype.

Before: exact raw point cloud from the tracker-processed frame.
After: ONLY points matched to fresh confirmed tracks, after compensation,
       is_mover filtering, DBSCAN, and Hungarian/Kalman tracking.
Visible range: 0–10 m. The range guides use the active alert settings.
"""

from dashboard_rendering import embed_dashboard_assets


LIVE_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HooLetTheDogsOut · Live Object Detection</title>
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
  --hover: #edf0f4;
  --negative: #205d9e;
  --positive: #a63b31;
  --neutral: #687584;
  --seed: #95500d;
  --weak: #795d13;
  --confirmed: #216449;
  --tentative: #5054a0;
  font: 100%/1.45 system-ui, sans-serif;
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
    --hover: #292f38;
    --negative: #83b9f5;
    --positive: #fa9a8d;
    --neutral: #b0bac9;
    --seed: #f7b77a;
    --weak: #f3cd77;
    --confirmed: #7cd5af;
    --tentative: #b4b2ff;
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
    --neutral: CanvasText;
    --seed: CanvasText;
    --weak: CanvasText;
    --confirmed: CanvasText;
    --tentative: CanvasText;
  }
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body { margin: 0; background: var(--page); color: var(--ink); }
main { max-width: 96rem; margin: auto; padding: 1.5rem clamp(.75rem, 3vw, 2rem) 2rem; }
h1, h2, p, figure, dl, dd { margin: 0; }
h1 { font-size: 1.625rem; line-height: 1.22; letter-spacing: -.02em; }
h2 { font-size: 1rem; line-height: 1.35; }
p, dt, figcaption, .status, label { font-size: .875rem; color: var(--muted); }
header p { margin-block-start: .35rem; }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 3px; }
.panel { min-width: 0; border: 1px solid var(--line); border-radius: .375rem; background: var(--surface); }
.alert {
  display: flex; align-items: baseline; flex-wrap: wrap; gap: .25rem .8rem;
  margin-block: 1.1rem .875rem; padding: .65rem .75rem; border-inline-start: .25rem solid var(--neutral);
}
.alert strong { color: var(--muted); font-size: 1rem; }
.alert.on { border-inline-start-color: var(--positive); }
.alert.on strong { color: var(--positive); }
.alert.off { border-inline-start-color: var(--confirmed); }
.alert.off strong { color: var(--confirmed); }
.frame-metrics {
  display: grid; grid-template-columns: repeat(7, minmax(0, 1fr));
  margin-block-end: .875rem; border-block: 1px solid var(--line); background: var(--surface);
}
.frame-metrics > div { padding: .55rem .7rem; min-width: 0; }
.frame-metrics > div + div { border-inline-start: 1px solid var(--line); }
dd { font-size: .9375rem; font-weight: 600; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.plots { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .875rem; }
.plot-heading {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
  gap: .2rem .6rem; padding: .65rem .75rem; border-block-end: 1px solid var(--grid);
}
canvas { width: 100%; height: auto; max-width: 32rem; margin: auto; display: block; }
figcaption { padding: .55rem .75rem .65rem; border-block-start: 1px solid var(--grid); }
.legend { display: flex; align-items: center; flex-wrap: wrap; gap: .3rem .75rem; margin-block-start: .3rem; }
.swatch {
  display: inline-block; width: .625rem; height: .625rem;
  margin-inline-end: .3rem; border-radius: 50%; background: currentColor;
}
.raw { color: var(--negative); }
.confirmed { color: var(--confirmed); }
.moving { color: var(--seed); }
.weak { color: var(--weak); }
.tentative { color: var(--tentative); }
.notes { display: grid; gap: .4rem; padding: .8rem .9rem; margin-block-start: .875rem; }
.note strong { color: var(--ink); }
#objects { display: flex; flex-wrap: wrap; gap: .3rem; font-size: .875rem; }
#objects:not(:empty) { margin-block-start: .45rem; }
.track { padding: .2rem .4rem; border: 1px solid var(--line); border-radius: .25rem; color: var(--ink); }
.playback { margin-block: .875rem; padding: .8rem .9rem; }
.control-row, .control-group, .timeline { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; }
.control-row { justify-content: space-between; }
.control-group { min-width: 0; }
button, select, input { font: inherit; color: inherit; }
button, select {
  min-height: 2.75rem; padding: .35rem .65rem; border: 1px solid var(--line);
  border-radius: .25rem; background: var(--surface); font-size: .875rem;
}
button { font-weight: 600; cursor: pointer; }
button:hover:enabled, select:hover:enabled { background: var(--hover); }
button:disabled, input:disabled, select:disabled { opacity: .58; cursor: default; }
.primary { border-color: var(--focus); color: var(--focus); min-width: 4.5rem; }
.timeline { margin-block-start: .5rem; gap: .3rem .75rem; }
.timeline input { flex: 1 1 13rem; min-width: 0; height: 2.75rem; margin: 0; accent-color: var(--focus); }
#frame-readout { font-variant-numeric: tabular-nums; font-size: .875rem; font-weight: 600; }
@media (max-width: 68rem) {
  .frame-metrics { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .frame-metrics > div:nth-child(5) { border-inline-start: 0; }
  .frame-metrics > div:nth-child(n+5) { border-block-start: 1px solid var(--line); }
}
@media (max-width: 43rem) {
  .plots { grid-template-columns: 1fr; }
  .frame-metrics { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .frame-metrics > div:nth-child(n) { border-inline-start: 1px solid var(--line); }
  .frame-metrics > div:nth-child(3n+1) { border-inline-start: 0; }
  .frame-metrics > div:nth-child(n+4) { border-block-start: 1px solid var(--line); }
  .frame-navigation { width: 100%; gap: .35rem; }
  .frame-navigation button { flex: 1; min-width: 2.75rem; padding-inline: .3rem; }
}
</style></head><body data-view="live"><main>
<header>
 <h1>Live radar object detection</h1>
 <p id="subtitle">Before / after · raw points versus fresh supported or weak confirmed tracks</p>
</header>
<div class="panel alert waiting" id="alert" role="status" aria-live="polite">
 <strong id="alertLabel">ALERT —</strong><p id="alertReason">Waiting for a processed radar frame</p>
</div>
<section class="panel playback" id="replay-controls" aria-label="Replay controls" hidden>
 <div class="control-row">
  <div class="control-group frame-navigation" role="group" aria-label="Frame navigation">
   <button id="first" type="button" disabled>First</button>
   <button id="prev" type="button" aria-label="Previous frame" disabled>Prev</button>
   <button id="play" class="primary" type="button" disabled>Play</button>
   <button id="next" type="button" disabled>Next</button>
   <button id="last" type="button" disabled>Last</button>
  </div>
  <div class="control-group">
   <label for="speed">Speed</label>
   <select id="speed" disabled>
    <option value="0.25">0.25×</option><option value="0.5">0.5×</option>
    <option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option>
   </select>
  </div>
 </div>
 <div class="timeline">
  <label for="slider">Frame</label>
  <input id="slider" type="range" min="0" max="0" step="1" value="0" disabled>
  <span id="frame-readout">Preparing replay…</span>
 </div>
 <p class="status">Use Space to play or pause and the arrow keys to step.</p>
 <p class="status" id="replay-error" role="status" hidden></p>
</section>
<dl class="frame-metrics" aria-label="Current frame metrics">
 <div><dt>Processed frame</dt><dd id="frame">—</dd></div>
 <div><dt>Raw radar points</dt><dd id="rawCount">—</dd></div>
 <div><dt>Post-comp moving points</dt><dd id="moverCount">—</dd></div>
 <div><dt>Fresh tracked points</dt><dd id="finalCount">—</dd></div>
 <div><dt>Confirmed objects shown</dt><dd id="objectCount">—</dd></div>
 <div><dt>Motion compensation</dt><dd id="quality">—</dd></div>
 <div><dt>Ignore closer than</dt><dd id="nearRange">—</dd></div>
</dl>
<section class="plots" aria-label="Before and after tracking">
 <figure class="panel">
  <div class="plot-heading"><h2>Before · Raw radar</h2></div>
  <canvas id="before" width="620" height="347" role="img" aria-label="Raw radar point cloud, top down"></canvas>
  <figcaption>
   <p>All received XYZ point detections in the same radar frame, before compensation or clustering.</p>
   <div class="legend"><span><i class="swatch raw"></i>Raw points</span><span>Dashed arcs · Alert and ignore ranges</span></div>
  </figcaption>
 </figure>
 <figure class="panel">
  <div class="plot-heading"><h2>After · Tracked objects</h2></div>
  <canvas id="after" width="620" height="347" role="img" aria-label="Tracked object points only, top down"></canvas>
  <figcaption>
   <p>Current associated radar points and short-lived track predictions.</p>
   <div class="legend"><span><i class="swatch confirmed"></i>Confirmed object</span>
    <span><i class="swatch moving"></i>Verified moving</span>
    <span><i class="swatch weak"></i>Fresh weak / recovered points</span>
    <span><i class="swatch tentative"></i>Tentative matched points</span>
    <span>Dashed ring · predicted/coasting ID (NOT a fresh detection)</span>
    <span>Dashed arcs · Alert and ignore ranges</span></div>
   <div id="objects" aria-label="Confirmed object list"></div>
  </figcaption>
 </figure>
</section>
<div class="panel notes">
 <p class="note"><strong>Range</strong> · <span id="alert-corridor">Waiting for alert settings.</span></p>
 <p class="note"><strong>IMU</strong> · <span id="imu">Waiting for IMU</span> · <strong>Radar</strong> · <span id="radar">Connecting</span> · <strong>Mode</strong> · <span id="mode">No session saved</span></p>
 <p class="note" id="details">Waiting for first processed frame.</p>
</div>
</main>
<script id="replay-data" type="application/json"><!--REPLAY_DATA--></script>
<script>
(()=>{'use strict';
const el=(id)=>document.getElementById(id);
const W=620,H=347,L=54,R=26,T=27,B=50;
const XM=10,YM=10;
let palette, displayed;
const replay = document.body.dataset.view === 'replay';
let zone;
/* ALERT_ZONE_GUIDES */
function refreshPalette(){
 const css=getComputedStyle(document.documentElement);
 const colors=['surface','ink','muted','grid','axis','negative','seed','weak','confirmed','tentative','neutral'];
 palette=Object.fromEntries(colors.map(name=>[name,css.getPropertyValue('--'+name).trim()]));
 if(displayed) show(displayed); else render([],[]);
}
function xpx(x){return L+(x+XM)/(2*XM)*(W-L-R)}
function ypx(y){return H-B-y/YM*(H-T-B)}
function base(ctx){
 ctx.clearRect(0,0,W,H);
 ctx.fillStyle=palette.surface;ctx.fillRect(0,0,W,H);
 ctx.lineWidth=1;ctx.strokeStyle=palette.grid;ctx.fillStyle=palette.muted;ctx.font='13px system-ui';
 for(let y=0;y<=10;y+=2){ctx.beginPath();ctx.moveTo(L,ypx(y));ctx.lineTo(W-R,ypx(y));ctx.stroke();
   ctx.fillText(y+' m',13,ypx(y)+4)}
 for(let x=-XM;x<=XM;x+=2){ctx.beginPath();ctx.moveTo(xpx(x),T);ctx.lineTo(xpx(x),H-B);ctx.stroke();
   ctx.fillText(x+' m',xpx(x)-13,H-B+20)}
 ctx.save();
 ctx.beginPath();ctx.rect(L,T,W-L-R,H-T-B);ctx.clip();
 drawAlertZone({ctx,x:xpx,y:ypx},zone,palette,YM);
 ctx.restore();
 ctx.fillStyle=palette.ink;ctx.font='13px system-ui';ctx.fillText('Left / right X (m)',W/2-53,H-9);
 ctx.fillText('Forward Y (m)',L+8,15);
 ctx.fillStyle=palette.ink;ctx.beginPath();ctx.moveTo(xpx(0),ypx(0)-13);
 ctx.lineTo(xpx(0)-9,ypx(0)+3);ctx.lineTo(xpx(0)+9,ypx(0)+3);ctx.fill();
}
function dot(ctx,x,y,color,r){if(!Number.isFinite(x)||!Number.isFinite(y)||Math.abs(x)>XM||y<0||y>YM)return;
 ctx.fillStyle=color;ctx.beginPath();ctx.arc(xpx(x),ypx(y),r,0,Math.PI*2);ctx.fill();}
function render(raw,finalPoints,coastingTracks,minObjectRange,tentativePoints=[]){
 const b=el('before').getContext('2d'),a=el('after').getContext('2d');base(b);base(a);
 for(const p of raw||[])if(p.length>=2)dot(b,p[0],p[1],palette.negative,3.2);
 for(const p of finalPoints||[])if(p.xyz&&p.xyz.length>=2)
   dot(a,p.xyz[0],p.xyz[1],p.display_state==='fresh_weak'?palette.weak:p.status==='moving'?palette.seed:palette.confirmed,4.4);
 // Fresh candidate points are visually separate and NEVER contribute to alerts.
 for(const p of tentativePoints||[])if(p.xyz&&p.xyz.length>=2)
   dot(a,p.xyz[0],p.xyz[1],palette.tentative,3.3);
 // Old v12 age>0.25 cutoff is replaced by the configurable v14 display_state.
 // Predict ONLY recent confirmed IDs as a dashed ring; never invent radar
 // returns or count prediction as a fresh object or moving alert.
 for(const tr of coastingTracks||[]){
   const x=Number(tr.lateral_m),y=Number(tr.forward_m),age=Number(tr.measurement_age_s);
   if(!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(age)||tr.display_state!=='predicted_only'||Math.abs(x)>XM||y<0||y>YM||Number(tr.distance_m)<minObjectRange)continue;
   a.strokeStyle=palette.axis;a.lineWidth=2;a.setLineDash([4,5]);
   a.beginPath();a.arc(xpx(x),ypx(y),12,0,Math.PI*2);a.stroke();a.setLineDash([]);
   a.fillStyle=palette.axis;a.font='11px system-ui';a.fillText('#'+tr.id+' predicted',xpx(x)+15,ypx(y)-9);
 }
 // Labels only for objects with at least one fresh associated point.
 const owners=new Map();
 for(const p of finalPoints||[])if(!owners.has(p.track_id))owners.set(p.track_id,[]);
 for(const p of finalPoints||[])owners.get(p.track_id).push(p.xyz);
 a.fillStyle=palette.ink;a.font='bold 14px system-ui';
 for(const [id,pts] of owners){let xx=pts.reduce((v,p)=>v+p[0],0)/pts.length;
  let yy=pts.reduce((v,p)=>v+p[1],0)/pts.length;
  if(Math.abs(xx)<=XM&&yy>=0&&yy<=YM)a.fillText('#'+id,xpx(xx)+10,ypx(yy)-10);}
}
function show(d){
 displayed=d;
 if(d.alert_zone) zone=d.alert_zone;
 if(zone) el('alert-corridor').textContent=alertZoneCaption(zone);
 const o=d.object_tracking, decision=d.alert_decision;
 el('radar').textContent=d.error?('ERROR '+d.error):d.running?'Connected':'Waiting';
 el('imu').textContent=(d.imu_status||'Disabled')+' ('+(d.imu_samples||0)+' samples)';
 el('mode').textContent=replay?'Recorded session':d.recording_enabled?'Recording to disk':'No session saved';
 const active=!!decision?.alert_active;
 el('alert').className='panel alert '+(!decision?'waiting':active?'on':'off');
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
 el('nearRange').textContent=zone?(zone.min_range.toFixed(2)+' m'):'—';
 el('objects').replaceChildren();
 if(o){const tracks=(o.tracks||[]).filter(t=>t.confirmed&&
    finalPoints.some(p=>p.track_id===t.id));
   for(const tr of tracks){const chip=document.createElement('span');chip.className='track';
    chip.textContent='#'+tr.id+' · '+(tr.display_state==='fresh_weak'?'weak/recovered':tr.status)+' · '+tr.distance_m.toFixed(1)+' m';el('objects').appendChild(chip);}}
 el('details').textContent=(!o)?'Waiting for first processed frame.':
  !o.compensation_trusted?'Compensation is unverified ('+(o.compensation_reason||'no fit')+'); no new moving objects are accepted.':
  !finalPoints.length?('No fresh confirmed-object points this frame. '+(tentativePoints.length?'Tentative points are current-frame associations outside confirmed detections and alert evidence. ':'')+'Dashed rings show short-lived predictions.'):
  'Current-frame points belong to confirmed IDs. The weak/recovered color indicates weak spatial support. Dashed rings show predictions.';
 const freshIds=new Set(finalPoints.map(p=>p.track_id));
 const predicted=o?(o.tracks||[]).filter(tr=>tr.confirmed&&!freshIds.has(tr.id)):[];
 render(raw,finalPoints,predicted,zone?.min_range??0,tentativePoints);
}
async function updateLive(){
 try{
  const response=await fetch('/api/latest',{cache:'no-store'});
  if(!response.ok) throw Error('HTTP '+response.status);
  show(await response.json());
 }catch(err){el('radar').textContent='Dashboard disconnected: '+err.message;}
}
function startReplay(){
 el('replay-controls').hidden=false;
 let data;
 try{
  data=JSON.parse(el('replay-data').textContent);
  if(!data.frames.length) throw Error('Empty replay');
 }catch(err){
  const error=el('replay-error');
  error.textContent='Unable to read the recorded frames: '+err.message;
  error.hidden=false;
  return;
 }
 const {name,speed,frames,watchdog,final,duration}=data;
 const slider=el('slider'), speedControl=el('speed'), play=el('play');
 const last=frames.length-1;
 zone=data.alert_zone;
 document.title=name+' · Live radar replay';
 el('subtitle').textContent=name+' · Recorded radar and IMU frames';
 slider.max=last;
 play.disabled=slider.disabled=speedControl.disabled=last===0;
 if(!Array.from(speedControl.options).some(option=>Number(option.value)===speed)){
  speedControl.add(new Option(speed+'×',speed));
 }
 speedControl.value=speed;

 let index=0, playing=false, currentTime=frames[0].t, anchorTime=currentTime;
 let anchorWall=0, request=0, playbackSpeed=speed;
 let shownState, shownAlert;

 function controls(){
  slider.value=index;
  play.textContent=playing?'Pause':'Play';
  el('first').disabled=el('prev').disabled=index===0;
  el('next').disabled=el('last').disabled=index===last;
  el('frame-readout').textContent=(index+1)+' of '+frames.length;
 }
 function draw(ended=false){
  const frame=frames[index];
  const state=ended?final:frame.state;
  const event=watchdog[lastAt(watchdog,currentTime)];
  const alert=!ended&&event&&event.t>frame.t?event.decision:state.alert_decision;
  if(state!==shownState||alert!==shownAlert){
   shownState=state;
   shownAlert=alert;
   show({...state,alert_decision:alert});
   controls();
  }
 }
 function lastAt(items,t){
  let low=0,high=items.length;
  while(low<high){
   const mid=Math.floor((low+high)/2);
   if(items[mid].t<=t)low=mid+1;
   else high=mid;
  }
  return low-1;
 }
 function anchor(){
  anchorTime=currentTime;
  anchorWall=performance.now();
 }
 function seek(next){
  index=Math.max(0,Math.min(last,next));
  currentTime=frames[index].t;
  if(index===last&&playing)setPlaying(false);
  anchor();
  draw();
 }
 function tick(now){
  currentTime=anchorTime+(now-anchorWall)*playbackSpeed/1000;
  if(currentTime>=duration){
   index=last;
   setPlaying(false);
   draw(true);
   return;
  }
  index=Math.max(0,lastAt(frames,currentTime));
  draw();
  request=requestAnimationFrame(tick);
 }
 function setPlaying(next){
  cancelAnimationFrame(request);
  playing=next && last>0;
  if(playing){
   if(index===last)seek(0);
   anchor();
   request=requestAnimationFrame(tick);
  }
  controls();
 }
 el('first').addEventListener('click',()=>seek(0));
 el('prev').addEventListener('click',()=>seek(index-1));
 play.addEventListener('click',()=>setPlaying(!playing));
 el('next').addEventListener('click',()=>seek(index+1));
 el('last').addEventListener('click',()=>seek(last));
 slider.addEventListener('input',()=>seek(slider.valueAsNumber));
 speedControl.addEventListener('change',()=>{
  playbackSpeed=Number(speedControl.value);
  if(playing)anchor();
 });
 document.addEventListener('keydown',event=>{
  if(event.defaultPrevented||event.altKey||event.ctrlKey||event.metaKey||
     event.target.closest('button, input, select, textarea, a, [contenteditable], [tabindex="0"]'))return;
  if(event.key==='ArrowLeft'||event.key==='ArrowRight'){
   event.preventDefault();
   seek(index+(event.key==='ArrowLeft'?-1:1));
  }else if(event.code==='Space'){
   event.preventDefault();
   if(!event.repeat)setPlaying(!playing);
  }
 });
 draw();
 setPlaying(true);
}

refreshPalette();
for(const query of ['(prefers-color-scheme: dark)','(forced-colors: active)']){
 matchMedia(query).addEventListener('change',refreshPalette);
}
if(replay){startReplay();}else{updateLive();setInterval(updateLive,200);}
})();
</script></body></html>'''


def build_live_dashboard(*, replay_data=None):
    """Return the physical dashboard or an offline replay of its two panels."""
    template = LIVE_HTML
    if replay_data is not None:
        template = template.replace('data-view="live"', 'data-view="replay"', 1)
    return embed_dashboard_assets(template, replay_data)


def add_to_html(_old_html):
    """Compatibility with earlier tests/callers; v8 replaces the old page."""
    return build_live_dashboard()
