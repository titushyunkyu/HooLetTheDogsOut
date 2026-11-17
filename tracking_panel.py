"""Optional live debug HUD for the leash detector.

Consumes *frame-synchronous* point and track snapshots from /api/latest.
No GPIO/haptic output and no change to the detector's alert policy.
"""
HUD = r'''
<style>
#leashDebug{margin:12px 0 18px;font-family:system-ui,Arial}
#leashAlert{display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:14px 16px;
 border:2px solid #54657a;border-radius:12px;background:#202d39}
#leashAlert .alertLamp{font-weight:800;font-size:24px;min-width:150px;letter-spacing:.02em}
#leashAlert .alertInfo{flex:1;min-width:190px;font-size:13px}
#leashAlert .alertReason{opacity:.86;font-size:12px;margin-top:5px;overflow-wrap:anywhere}
#leashAlert[data-mode="on"]{background:#55211e;border-color:#ff8a72;color:#fff}
#leashAlert[data-mode="off"]{background:#153b34;border-color:#3db89a;color:#f2fff8}
#leashAlert[data-mode="uncertain"]{background:#3b3020;border-color:#dfa74a;color:#fff5df}
#leashAlert[data-mode="waiting"]{background:#252c39;border-color:#778699;color:#f4f6fc}
#leashDebugStats{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
#leashDebugStats span{background:#25323e;border-radius:6px;padding:7px 10px;font-size:12px}
#leashViz{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(240px,.8fr);gap:16px}
#leashViz canvas{display:block;width:100%;aspect-ratio:1.25;border-radius:7px;background:#111d28}
#leashObjectList{max-height:360px;overflow-y:auto;display:grid;gap:6px}
.leashItem{background:#203040;padding:7px 8px;border-radius:5px;font-size:12px;line-height:1.5}
#leashLegend{font-size:12px;color:#b9c8d4;line-height:1.8;margin-top:10px}
#leashDetail{font-size:12px;color:#cbd7e3;margin-top:10px;min-height:20px}
@media(max-width:800px){#leashViz{grid-template-columns:1fr}}
</style>
<section id="leashDebug" aria-label="Radar detection diagnostics">
 <div id="leashAlert" data-mode="waiting" role="status" aria-live="polite">
  <div class="alertLamp" id="leashLamp">ALERT —</div>
  <div class="alertInfo"><b id="leashAlertState">Detector starting</b>
   <div class="alertReason" id="leashAlertWhy">Waiting for processed radar frame.</div>
  </div>
 </div>
 <div id="leashDebugStats"><span id="leashRadarFrame">Frame —</span>
  <span id="leashPointCount">Points —</span><span id="leashClusterCount">Raw clusters —</span>
  <span id="leashMoverCount">Post-comp movers —</span><span id="leashTrackCount">Tracks —</span><span id="leashQuality">Motion quality —</span></div>
 <div class="panel" style="margin:8px 0 16px">
  <h3>Detection debug · same-frame points and object associations</h3>
  <div id="leashViz">
   <div><canvas id="leashDebugCanvas" width="640" height="500"></canvas>
    <div id="leashLegend">Gray: original raw point (not used in DBSCAN) · Yellow: post-comp is_mover cluster ·
      Blue: tentative/weak track (optional) · Cyan: well-supported cluster · Orange: moving evidence ·
      <strong style="color:#ff8e88">Red ring: object triggering the alert</strong></div></div>
   <div>
    <h3 style="margin-top:0">Object hypotheses (not necessarily people)</h3>
    <label style="display:block;font-size:12px;margin-bottom:8px;color:#b9c8d4"><input type="checkbox" id="leashShowWeak"> Show tentative / weak / coasting tracks</label>
    <div id="leashObjectList">No processed frames yet.</div>
    <div id="leashDetail"></div>
    <p style="margin:10px 0 0;font-size:12px">Yellow groups are formed from post-compensation <code>is_mover</code> points, not raw radar points. If compensation is unavailable, there are no eligible moving-point clusters. Only confirmed tracks can request a vibration.</p>
   </div>
  </div>
 </div>
</section>
'''

JS = r'''<script>
(function(){
'use strict';
const $ = id => document.getElementById(id);
const cv=$('leashDebugCanvas'), ctx=cv.getContext('2d');
const W=cv.width,H=cv.height,L=52,R=18,T=20,B=38;
let showWeak=false;
$('leashShowWeak').addEventListener('change',e=>{showWeak=e.target.checked;update();});
function visible(tr,alerts){return showWeak || alerts.has(tr.id) || (tr.status==='object'||tr.status==='moving');}
const X=x=>L+(x+5)/10*(W-L-R), Y=y=>H-B-y/8*(H-T-B);
function draw(frame, decision){
 ctx.fillStyle='#111d28';ctx.fillRect(0,0,W,H);
 ctx.strokeStyle='#36495a';ctx.lineWidth=1;ctx.fillStyle='#aebdcd';ctx.font='12px system-ui';
 for(let y=0;y<=8;y+=2){ctx.beginPath();ctx.moveTo(L,Y(y));ctx.lineTo(W-R,Y(y));ctx.stroke();ctx.fillText(y+'m',16,Y(y)+4)}
 for(let x=-4;x<=4;x+=2){ctx.beginPath();ctx.moveTo(X(x),T);ctx.lineTo(X(x),H-B);ctx.stroke();ctx.fillText(x+'m',X(x)-13,H-10)}
 // The chart always shows current *radar-local* X/Y, unaffected by map drift.
 const zone = 3.0;ctx.strokeStyle='#657381';ctx.setLineDash([5,5]);
 ctx.strokeRect(X(-zone),Y(8),X(zone)-X(-zone),Y(0.5)-Y(8));ctx.setLineDash([]);
 const p=frame?.frame_points || [];
 const rawGroup=new Set();
 for(const cluster of (frame?.raw_clusters || [])) for(const idx of cluster.point_indices) rawGroup.add(idx);
 const ownership=new Map();
 for(const tr of (frame?.tracks || [])){
   for(const idx of (tr.current_point_indices||[])) ownership.set(idx,tr);
 }
 const alerts = new Set(decision?.alert_target_ids || []);
 for(let i=0;i<p.length;i++){
   const a=p[i];if(a.length<2||!Number.isFinite(a[0])||!Number.isFinite(a[1])||a[0]<-5||a[0]>5||a[1]<0||a[1]>8) continue;
   const tr0=ownership.get(i);
   const tr=tr0&&visible(tr0,alerts)?tr0:null;
   let color='#8695a6',radius=2.8;
   if(rawGroup.has(i)){color='#d8b95b';radius=4;}
   if(tr){color=tr.status==='moving'?'#ffb15c':tr.confirmed?'#59d7de':'#8cb6fa';radius=5.2;}
   if(tr&&alerts.has(tr.id)){color='#ff766e';radius=6.5;}
   ctx.fillStyle=color;ctx.beginPath();ctx.arc(X(a[0]),Y(a[1]),radius,0,2*Math.PI);ctx.fill();
 }
 // ID markers, and explicit outline around the track that actually justified the alert.
 for(const tr of (frame?.tracks || [])){
   if(!visible(tr,alerts))continue;
   if(!Number.isFinite(tr.lateral_m)||!Number.isFinite(tr.forward_m)||tr.lateral_m<-5||tr.lateral_m>5||tr.forward_m<0||tr.forward_m>8) continue;
   const highlight=alerts.has(tr.id);
   ctx.strokeStyle=highlight?'#ff675d':tr.status==='moving'?'#ffb15c':tr.confirmed?'#59d7de':'#8cb6fa';
   ctx.lineWidth=highlight?3:1.5;ctx.beginPath();ctx.arc(X(tr.lateral_m),Y(tr.forward_m),highlight?16:11,0,Math.PI*2);ctx.stroke();
   ctx.fillStyle=highlight?'#ff9188':'#f4f6f9';ctx.font='bold 13px system-ui';ctx.fillText('#'+tr.id,X(tr.lateral_m)+16,Y(tr.forward_m)-8);
 }
 // Draw the historical alert location only when it is not in the current frame;
 // it is labelled HIST so it cannot be confused with the current point cloud.
 if(!decision?.alert_active && decision?.last_alert_age_s!==null && decision?.last_alert_age_s<=6){for(const a of (decision?.last_alert_objects||[])){
   if(!Number.isFinite(a.lateral_m)||!Number.isFinite(a.forward_m)||a.lateral_m<-5||a.lateral_m>5||a.forward_m<0||a.forward_m>8) continue;
   ctx.strokeStyle='#b37b74';ctx.lineWidth=1;ctx.setLineDash([3,4]);
   ctx.beginPath();ctx.arc(X(a.lateral_m),Y(a.forward_m),16,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);
   ctx.fillStyle='#dba29c';ctx.font='11px system-ui';ctx.fillText('last #'+a.id,X(a.lateral_m)+18,Y(a.forward_m)+14);
 }}
 ctx.fillStyle='#fff';ctx.beginPath();ctx.moveTo(X(0),Y(0)-9);ctx.lineTo(X(0)-8,Y(0)+3);ctx.lineTo(X(0)+8,Y(0)+3);ctx.fill();
}
async function update(){
 try{
  const r=await fetch('/api/latest',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);
  const d=await r.json(),a=d.alert_decision,o=d.object_tracking;
  const mode=!a || a.state==='STARTING' || a.state==='STALE' ? 'waiting' :
             a.alert_active ? 'on' : a.state==='UNVERIFIED' ? 'uncertain' : 'off';
  $('leashAlert').dataset.mode=mode;
  $('leashLamp').textContent='ALERT '+(a?.alert_active?'ON':a?'OFF':'—');
  $('leashAlertState').textContent=a?('State: '+a.state+' · Object detected: '+(a.object_detected?'YES':'NO')):'Waiting for detector';
  const ids=a?.alert_target_ids||[];
  const last=a?.last_alert_track_ids||[];
  const which=ids.length?' · Alert from track '+ids.map(i=>'#'+i).join(', '):
    last.length?' · Last triggered by '+last.map(i=>'#'+i).join(', ')+
      (a.last_alert_age_s!=null?' ('+a.last_alert_age_s.toFixed(1)+' s ago)':''):'';
  $('leashAlertWhy').textContent=(a?.reason||'No result yet')+which;
  if(!o){
    $('leashPointCount').textContent='Processing not ready';$('leashObjectList').textContent='Waiting for tracking worker; check terminal errors and IMU.';
    draw(null,a);return;
  }
  $('leashRadarFrame').textContent='Processed frame '+o.frame_num;
  $('leashPointCount').textContent=(o.frame_points||[]).length+' raw points';
  $('leashMoverCount').textContent=(o.mover_points??0)+' points after compensation + is_mover filter';
  $('leashClusterCount').textContent=o.raw_cluster_count+' single-frame clusters';
  $('leashTrackCount').textContent=o.visible_track_count+' live/coasting tracks · '+o.object_count+' recently confirmed';
  $('leashQuality').textContent='Ego: '+o.quality+' · pose: '+(o.imu_pose_available?'yes':'no');
  const mismatch=a&&a.frame_num!==o.frame_num;
  // If watchdog has updated to STALE, do not call a historical target "currently alerting".
  const localDecision=mismatch?Object.assign({},a,{alert_target_ids:[]}):a;
  draw(o,localDecision);
  const items=(o.tracks||[]).filter(tr=>visible(tr,new Set(a?.alert_target_ids||[])));
  $('leashObjectList').replaceChildren();
  if(!items.length){$('leashObjectList').textContent='No well-supported object currently visible. Toggle tentative/weak/coasting to inspect noise hypotheses.';}
  for(const tr of items){
    const el=document.createElement('div');el.className='leashItem';
    const prefix=(a?.alert_active&&ids.includes(tr.id))?'ALERTING · ':'';
    el.textContent=prefix+'#'+tr.id+' · '+tr.status.toUpperCase()+' · '+tr.distance_m.toFixed(2)+' m · '+
      tr.current_point_indices.length+' highlighted points · '+(tr.recent_strong_observations??0)+' recent strong frames · '+tr.hits+' matches · '+tr.speed_m_s.toFixed(2)+' m/s'+
      (tr.movement_method&&tr.movement_method!=='none'?' · evidence: '+tr.movement_method:'');
    $('leashObjectList').appendChild(el);
  }
  const extra=[];
  if(o.track_reset_count)extra.push('Tracker reset after '+o.track_reset_count+' prolonged ego-quality gap(s).');
  if(o.ego_quality_gaps)extra.push('Short ego-quality interruptions: '+o.ego_quality_gaps+'; tracks coast without updating during those gaps.');
  if(o.rejected_clusters)extra.push('Loose clusters rejected (cumulative): '+o.rejected_clusters+'.');
  if(a?.state==='UNVERIFIED')extra.push('Motion not verified: no vibration request. Check IMU and live_ego.csv.');
  if(o.raw_cluster_count && !o.visible_track_count)extra.push('Yellow groups are compensated-mover clusters, not persistent objects.');
  if(!o.compensation_trusted)extra.push('Compensation unverified: '+(o.compensation_reason||'unknown')+'; no new alert.');
  if(mismatch)extra.push('Alert and track frames differ (watchdog or worker updating); no current-frame target highlight.');
  if(a?.last_alert_track_ids?.length)extra.push('Dashed "last #" marks the LAST alert location, not a current detection.');
  $('leashDetail').textContent=extra.join(' ');
 }catch(e){$('leashAlert').dataset.mode='waiting';$('leashAlertWhy').textContent='Dashboard disconnected: '+e.message;}
}
draw(null,null);update();setInterval(update,200);
})();
</script>'''


def add_to_html(html):
    if '<body><main>' not in html:
        raise ValueError('Dashboard HTML layout changed; cannot insert alert HUD')
    return html.replace('<body><main>', '<body><main>' + HUD, 1).replace('</body>', JS+'</body>', 1)
