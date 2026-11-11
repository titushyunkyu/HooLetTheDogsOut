"""Additional dashboard panel; requires existing /api/latest endpoint."""
PANEL = r'''
<div class="panel" style="margin-top:16px" id="object-panel">
<h3>Leash radar: live binary alert decision</h3>
<p id="alertDecision" style="font-weight:600;color:#e8f0f9">Waiting for detector...</p>
<p style="font-size:12px">The boolean alert is the product output; this chart is optional debugging only. No motor is connected yet.</p>
<h3>Experimental object tracker · DBSCAN + Hungarian + Kalman</h3>
<p id="objStatus">Waiting for tracker...</p>
<div class="plots">
<div><canvas id="objCanvas" width="560" height="450" style="width:100%;aspect-ratio:1.25"></canvas></div>
<div><h3>Objects in front of radar</h3><div id="objRows" style="font-size:13px">No data yet.</div>
<p style="margin-top:12px;font-size:12px">Object ≠ dog. 'Moving' requires calibrated ego-motion evidence. If the motion fit is unavailable, results are unverified. TI tracks are shown separately for comparison.</p>
<div id="tiRows" style="font-size:12px"></div></div>
</div></div>
'''
JS = r'''<script>
(function(){
 const cv=document.getElementById('objCanvas'),ct=cv.getContext('2d');
 function draw(items){
  const w=cv.width,h=cv.height,L=55,R=17,T=20,B=36;
  const px=x=>L+(x+5)/10*(w-L-R),py=y=>h-B-y/8*(h-T-B);
  ct.fillStyle='#111d28';ct.fillRect(0,0,w,h);
  ct.strokeStyle='#405160';ct.fillStyle='#c1ccd6';ct.font='12px system-ui';
  for(let n=0;n<=8;n+=2){ct.beginPath();ct.moveTo(L,py(n));ct.lineTo(w-R,py(n));ct.stroke();ct.fillText(n+'m',12,py(n)+4)}
  for(let n=-4;n<=4;n+=2){ct.beginPath();ct.moveTo(px(n),T);ct.lineTo(px(n),h-B);ct.stroke();ct.fillText(n+'m',px(n)-12,h-10)}
  ct.fillStyle='white';ct.beginPath();ct.moveTo(px(0),py(0)-8);ct.lineTo(px(0)-6,py(0)+2);ct.lineTo(px(0)+6,py(0)+2);ct.fill();
  for(const a of items){let x=a.lateral_m,y=a.forward_m;if(x<-5||x>5||y<0||y>8)continue;
    ct.fillStyle=a.status==='moving'?'#f9b15c':a.status==='object'?'#7ee0c6':'#8aa1b5';
    ct.beginPath();ct.arc(px(x),py(y),a.confirmed?10:6,0,Math.PI*2);ct.fill();
    ct.fillStyle='#f2f6ff';ct.fillText('#'+a.id,px(x)+12,py(y)-7);
  }
 }
 async function poll(){try{
  const response=await fetch('/api/latest',{cache:'no-store'}),d=await response.json();
  const a=d.alert_decision;
  document.getElementById('alertDecision').textContent = a ?
    `VIBRATION REQUEST: ${a.alert_triggered?'TRIGGER PULSE':a.alert_active?'ACTIVE':'OFF'} · ${a.state} · ${a.reason}` :
    'Waiting for detector...';
  const o=d.object_tracking;
  if(!o){document.getElementById('objStatus').textContent='Tracker not enabled';return;}
  document.getElementById('objStatus').textContent=`Frame ${o.frame_num} · ${o.object_count} confirmed objects · ${o.moving_count} moving · ego source: ${o.quality} · IMU: ${o.imu_pose_available?'available':'not synchronized'}`;
  const objects=o.tracks.filter(a=>a.in_front);
  draw(objects);
  document.getElementById('objRows').textContent=objects.length?objects.map(a=>`#${a.id} ${a.status.toUpperCase()} · ${a.distance_m.toFixed(2)} m · X ${a.lateral_m.toFixed(2)} m · ${a.speed_m_s.toFixed(2)} m/s · ${a.points} points`).join(' \n'):'No current clusters in detection region.';
  document.getElementById('objRows').style.whiteSpace='pre-line';
  document.getElementById('tiRows').textContent='TI firmware tracks (reference): '+(d.ti_targets||[]).map(a=>`#${a.tid} (${a.x.toFixed(1)},${a.y.toFixed(1)} m)`).join('; ');
 }catch(e){document.getElementById('objStatus').textContent='Tracker display error: '+e.message;}}
 draw([]);poll();setInterval(poll,200);
})();
</script>'''


def add_to_html(html):
    return html.replace('</main>', PANEL + '</main>', 1).replace('</body>', JS + '</body>', 1)
