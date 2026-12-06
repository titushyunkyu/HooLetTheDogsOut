"""Optional live-only diagnostic page for v8 detection. Serves /debug.

Display only: the tracker, alert decisions, radar config, and disk-recording mode
are unchanged. All plotted stages share one processed radar frame.
"""

from dashboard_rendering import embed_dashboard_assets


HTML = embed_dashboard_assets(r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Radar Pipeline · Diagnostics</title>
<style>
:root{color-scheme:dark;font-family:system-ui,Segoe UI,sans-serif}*{box-sizing:border-box}
body{background:#0b1420;color:#edf5ff;margin:0;padding:20px}main{max-width:1450px;margin:auto}
h1{margin:0 0 5px;font-size:25px}h2{font-size:16px;margin:0 0 6px}p{color:#aac0d6;line-height:1.45;margin:0 0 12px;font-size:13px}
header{display:flex;justify-content:space-between;align-items:start;gap:12px;flex-wrap:wrap;margin-bottom:14px}
a{color:#9bceff}.summary{border:1px solid #365268;border-radius:11px;padding:12px 15px;background:#19293a;margin-bottom:12px}
.summary strong{color:#f1d69a}.counts{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
.count{border:1px solid #34495c;background:#172839;padding:9px 11px;border-radius:9px;min-width:110px;font-size:12px;color:#aabfd2}
.count b{display:block;color:#f4f7fb;font-size:20px;margin-top:3px}.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.panel{background:#162637;border:1px solid #35495d;border-radius:12px;padding:13px;min-width:0}
.panel p{min-height:32px;margin-bottom:8px}canvas{width:100%;height:auto;display:block;background:#0e1a29;border:1px solid #344457;border-radius:8px}
.guide{margin-top:14px;padding:12px;background:#182c3d;border-radius:9px;color:#bcd0de;font-size:13px;line-height:1.6}
@media(max-width:840px){.plots{grid-template-columns:1fr}}
</style></head><body><main>
<header><div><h1>Radar perception · Pipeline diagnostics</h1><p>Stage-by-stage live inspection · same processed radar frame · no files saved</p></div>
<a href="/">Back to clean demo dashboard</a></header>
<div class="summary"><strong id="finding">Waiting for first processed frame…</strong><div id="quality" style="font-size:12px;color:#b5c9da;margin-top:5px"></div></div>
<div class="counts" id="counts"></div>
<div class="plots">
 <div class="panel"><h2>1 · Radar detections (raw)</h2><p>All decoded XYZ points. Not raw ADC samples.</p><canvas id="raw" width="620" height="347"></canvas></div>
 <div class="panel"><h2>2 · Compensated Doppler</h2><p>Same XYZ points; gray = fails is_mover, orange = passes. Compensation changes velocity, not XYZ.</p><canvas id="comp" width="620" height="347"></canvas></div>
 <div class="panel"><h2>3 · Compensated moving seeds</h2><p>Orange points provide motion evidence; hybrid mode also retains gray compensated points for spatial clustering.</p><canvas id="mover" width="620" height="347"></canvas></div>
 <div class="panel"><h2>4 · DBSCAN cluster candidates</h2><p>Colored: spatial cluster points (including slow-Doppler members). Hollow: motion seeds. Birth still requires repeated motion seeds.</p><canvas id="dbscan" width="620" height="347"></canvas></div>
 <div class="panel"><h2>5 · Track association</h2><p>Fresh points owned by active tracks. Track IDs are shown: Hungarian pooled, v13 recovery, and v14 guided current-frame associations may appear.</p><canvas id="assigned" width="620" height="347"></canvas></div>
 <div class="panel"><h2>6 · Kalman filter estimates</h2><p>Predicted/updated track center positions (not additional radar returns). Hollow rings indicate coasting or weak tracks.</p><canvas id="kalman" width="620" height="347"></canvas></div>
 <div class="panel"><h2>7 · Final tracked objects</h2><p>Teal supported; yellow weak/recovered; orange verified moving; blue tentative (not alert eligible).</p><canvas id="final" width="620" height="347"></canvas></div>
 <div class="panel"><h2>How to interpret</h2><p>Where the counts fall tells you which part of the pipeline to investigate.</p>
  <div class="guide">If 2 is blocked: check IMU availability and ego-motion quality.<hr>
  If 3 is empty: no motion seeds. Hybrid DBSCAN may still form spatial clusters, but no new track can pass the motion-birth gate.<hr>
  If 3 has seeds but 4 is empty: inspect spatial DBSCAN density, history, cluster spread, and motion-birth evidence.<hr>
  If 4 has candidates but 5 is empty or IDs restart: inspect birth requirements, association gate and ego-quality interruptions.<hr>
  If tracks appear in 5/6 but 7 is empty: inspect <code>confirmed</code>, <code>status</code>, fresh associated indices and support windows.</div>
 </div>
</div><div class="guide">All panels show radar-relative coordinates (x lateral ±10 m, y forward 0–10 m) for the current frame. The shaded alert zone shows the radial cutoffs at radar height. DBSCAN uses a history-pooled world-aligned point cloud, and hybrid mode requires repeated motion-seed support to create tracks; these views draw its current-frame members in radar coordinates. Visualization runs in RAM and does not alter detection or alert logic.</div>
</main><script>
(()=>{'use strict';const W=620,H=347,L=54,R=26,T=27,B=50,XM=10,YM=10, colors=['#f4ad67','#7bc2ed','#c8a0e9','#9de6b8','#f0d17c','#ef8ba7','#80d5cf'];
const el=id=>document.getElementById(id), xpx=x=>L+(x+XM)/(2*XM)*(W-L-R), ypx=y=>H-B-y/YM*(H-T-B);
let zone;
const palette={confirmed:'#80d5cf',seed:'#f4ad67',neutral:'#8aa8bf',axis:'#8aa8bf',muted:'#bdcbd8'};
/* ALERT_ZONE_GUIDES */
function base(id){const c=el(id).getContext('2d');c.fillStyle='#0d1a29';c.fillRect(0,0,W,H);c.font='12px system-ui';c.lineWidth=1;
for(let y=0;y<=10;y+=2){c.strokeStyle='#334758';c.beginPath();c.moveTo(L,ypx(y));c.lineTo(W-R,ypx(y));c.stroke();c.fillStyle='#bdcbd8';c.fillText(y+'m',10,ypx(y)+4)}
for(let x=-XM;x<=XM;x+=2){c.strokeStyle='#334758';c.beginPath();c.moveTo(xpx(x),T);c.lineTo(xpx(x),H-B);c.stroke();c.fillStyle='#bdcbd8';c.fillText(x+'m',xpx(x)-12,H-B+18)}
c.save();c.beginPath();c.rect(L,T,W-L-R,H-T-B);c.clip();
drawAlertZone({ctx:c,x:xpx,y:ypx},zone,palette,YM);c.restore();return c;}
function dot(c,x,y,color,r=3.2,hollow=false){if(!Number.isFinite(x)||!Number.isFinite(y)||Math.abs(x)>XM||y<0||y>YM)return;
c.beginPath();c.arc(xpx(x),ypx(y),r,0,2*Math.PI);if(hollow){c.lineWidth=1.8;c.strokeStyle=color;c.stroke()}else{c.fillStyle=color;c.fill()}}
function idtext(c,x,y,str,color){if(!Number.isFinite(x)||!Number.isFinite(y)||Math.abs(x)>XM||y<0||y>YM)return;c.font='bold 13px system-ui';c.fillStyle=color;c.fillText(str,xpx(x)+8,ypx(y)-8)}
const isarray=Array.isArray;
function draw(o,decision={}){const pts=o.frame_points||[],rec=o.compensation_debug_points||[],tracks=o.tracks||[],final=o.object_points||[],tentative=o.tentative_points||[];
 const byidx=new Map(rec.map(p=>[p.point_index,p]));const mover=rec.filter(p=>p.is_mover);const clusters=o.debug_candidates||[];
 let c=base('raw');pts.forEach(p=>dot(c,p[0],p[1],'#82b6fc'));
 c=base('comp');pts.forEach((p,i)=>dot(c,p[0],p[1],byidx.has(i)?(byidx.get(i).is_mover?'#ffb369':'#6d7e8c'):'#39495b'));
 c=base('mover');mover.forEach(p=>dot(c,p.x_m,p.y_m,'#ffb369',4));
 c=base('dbscan');mover.forEach(p=>dot(c,p.x_m,p.y_m,'#526677',2.6,true));clusters.forEach((cl,j)=>{
  (cl.point_indices||[]).forEach(i=>{const p=pts[i];if(p)dot(c,p[0],p[1],colors[j%colors.length],4.2)});
  const ids=cl.point_indices||[];const p=pts[ids[0]];if(p)idtext(c,p[0],p[1],`${cl.mover_points??'?'} seeds / ${cl.current_points??'?'} pts${cl.birth_ok?' BIRTH':''}`,colors[j%colors.length])});
 c=base('assigned');tracks.forEach((tr,j)=>{let ids=tr.current_point_indices||[];if(!ids.length)return;
  ids.forEach(i=>{const p=pts[i];if(p)dot(c,p[0],p[1],colors[j%colors.length],4)});
  if(Number.isFinite(tr.lateral_m)&&Number.isFinite(tr.forward_m))idtext(c,tr.lateral_m,tr.forward_m,'#'+tr.id,colors[j%colors.length]);});
 c=base('kalman');tracks.forEach((tr,j)=>{const color=tr.status==='moving'?'#f4ad67':tr.confirmed?'#84ddcc':'#b1a4ed';
  dot(c,tr.lateral_m,tr.forward_m,color,8,tr.status==='coasting'||tr.status==='weak'||!tr.confirmed);
  idtext(c,tr.lateral_m,tr.forward_m,'#'+tr.id+' '+tr.status+(tr.hits?' ·'+tr.hits:''),color)});
 c=base('final');tentative.forEach(p=>dot(c,p.xyz[0],p.xyz[1],'#90a8e9',3.3));final.forEach(p=>dot(c,p.xyz[0],p.xyz[1],p.display_state==='fresh_weak'?'#e9c36c':p.status==='moving'?'#f4ad67':'#80d5cf',4.4));
 const owners=[...new Set(final.map(p=>p.track_id))];owners.forEach(id=>{const pp=final.filter(p=>p.track_id===id);let x=pp.reduce((a,p)=>a+p.xyz[0],0)/pp.length,y=pp.reduce((a,p)=>a+p.xyz[1],0)/pp.length;idtext(c,x,y,'#'+id,'#e2faf6')});
 const assigned=tracks.filter(tr=>(tr.current_point_indices||[]).length>0),confirmed=tracks.filter(tr=>tr.confirmed),quality=!!o.compensation_trusted;
 const vals=[['Raw',pts.length],['Compensated',o.compensated_points??rec.length],['Motion seeds',o.mover_points??mover.length],['Spatial input',o.spatial_input_points??mover.length],['DBSCAN valid',clusters.length],['Birth-ready',clusters.filter(c=>c.birth_ok).length],['Fresh tracks',assigned.length],['Confirmed tracks',confirmed.length],['Fresh confirmed points',final.length],['Tentative points',tentative.length]];
 el('counts').replaceChildren();vals.forEach(([n,v])=>{let a=document.createElement('span');a.className='count';a.textContent=n;let b=document.createElement('b');b.textContent=v;a.append(b);el('counts').append(a)});
 const why= !quality?'COMPENSATION GATE: '+(o.compensation_reason||'untrusted pose / fit'):
 final.length?'FRESH TRACKED POINTS: supported and weak current-frame associations are shown. Only verified motion is alert eligible':
 tentative.length?'TENTATIVE POINTS: real current-frame returns near a candidate prediction; NOT confirmed and NEVER alert evidence':
 assigned.length?'ASSOCIATED POINTS: tracks own current-frame returns, but none are confirmed':
 !mover.length?'MOTION SEEDS: no corrected radial speeds exceed threshold; no NEW moving tracks can start':
 !clusters.length?'POOLED CLUSTERS: no valid multi-frame candidate. Kalman-guided recovery may still use local points':
 'TRACK BIRTH / ASSOCIATION: candidates exist but none are owned by a confirmed track';
 el('finding').textContent=why;el('quality').textContent=`Frame ${o.frame_num} · cluster ${o.cluster_input_mode||'?'} · mode ${o.compensation_mode||'?'} · ego ${o.doppler_status||'unknown'} · IMU pose ${o.imu_pose_available?'available':'unavailable'} · trusted ${quality?'YES':'NO'} · compute ${o.compensation_window_ms??'?'}ms · capture lag ${decision.capture_to_process_ms??'?'}ms · IMU tail hold ${o.imu_tail_hold_ms??0}ms · trimmed future frames ${o.imu_trimmed_frames??0} · usable future ${o.effective_future_frames??'?'} · ego speed ${o.ego_speed_m_s??'?'} m/s · mover threshold ${o.mover_threshold_m_s??'?'} m/s · active tracks ${tracks.length} · history candidates ${clusters.length} · rejected spread ${o.rejected_clusters||0} · minimum object range ${o.min_object_range_m??0.45} m · Hungarian pooled ${o.assignment_diagnostics?.pooled_matches??0} / cluster recovery ${o.assignment_diagnostics?.recovery_matches??0} / guided ${o.assignment_diagnostics?.guided_matches??0} / guided attempts ${o.assignment_diagnostics?.guided_attempts??0} / tentative guided ${o.assignment_diagnostics?.tentative_guided_matches??0} / unmatched ${o.assignment_diagnostics?.unmatched_existing_tracks??0}`;
 }
let prev=-1;async function poll(){try{const res=await fetch('/api/latest',{cache:'no-store'});if(!res.ok)throw Error('HTTP '+res.status);const d=await res.json();zone=d.alert_zone;if(d.object_tracking){draw(d.object_tracking,d.alert_decision||{});prev=d.object_tracking.frame_num}else{el('finding').textContent='No processed frame yet; radar / compensation thread may not be running'}}catch(e){el('finding').textContent='Dashboard connection error: '+e.message}}
['raw','comp','mover','dbscan','assigned','kalman','final'].forEach(base);poll();setInterval(poll,250);
})();
</script></body></html>''')
