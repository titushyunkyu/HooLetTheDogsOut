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

HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HooLetTheDogsOut — Live Radar</title>
<style>
:root{color-scheme:dark;font-family:system-ui,Arial}body{background:#101720;color:#edf4fc;margin:0;padding:22px}
main{max-width:1190px;margin:auto}h1{margin:0 0 6px;font-size:25px}p{color:#b5c2cf;margin:0 0 16px}
.stat{display:flex;flex-wrap:wrap;gap:9px;margin:10px 0 18px}.stat span{background:#202d39;padding:9px 13px;border-radius:8px;font-size:13px}
.plots{display:grid;grid-template-columns:1fr 1fr;gap:18px}.panel{background:#19232e;border-radius:12px;padding:12px;min-width:0}
.panel h3{margin:2px 0 10px;font-weight:600;font-size:16px}.panel canvas{width:100%;aspect-ratio:1.25;display:block}
footer{color:#9caebf;margin-top:15px;font-size:13px}.legend{display:inline-block;width:115px;height:10px;
background:linear-gradient(90deg,#3c8dff,#f3f3f3,#ed6e61);border-radius:10px;margin:0 7px}
@media(max-width:800px){.plots{grid-template-columns:1fr}} </style></head>
<body><main><h1>Live radar point cloud</h1>
<p>Raw detected points (not TI tracked objects) · newest available frame · hover for XYZ and Doppler</p>
<div class="stat"><span id="status">Connecting...</span><span id="frame">Frame: —</span>
<span id="num">Points: —</span><span id="total">Recorded: —</span><span id="drops">Bad frames: —</span></div>
<div class="plots">
<div class="panel"><h3>Top-down · X / Y</h3><canvas id="xy" width="560" height="450"></canvas></div>
<div class="panel"><h3>Side view · Y / Z</h3><canvas id="yz" width="560" height="450"></canvas></div>
</div><footer>Blue: negative radial Doppler <i class="legend"></i> Red: positive radial Doppler ·
Colors clipped at ±3 m/s. Display refresh ~5 Hz; recording runs at radar frame rate.
<br>Coordinates are relative to the radar, not corrected using IMU data yet.</footer>
</main>
<script>
const pts={xy:[],yz:[]};let dataset=[];let frame=-1;
const dims={xy:{a:0,b:1,aMin:-5,aMax:5,bMin:0,bMax:8,labelA:'X (m)',labelB:'Forward Y (m)'},
            yz:{a:1,b:2,aMin:0,aMax:8,bMin:-3,bMax:3,labelA:'Forward Y (m)',labelB:'Z (m)'}};
function dopplerColor(v){v=Math.max(-3,Math.min(3,v));
 if(v<0){let t=(v+3)/3;return `rgb(${Math.round(60+180*t)},${Math.round(141+100*t)},${Math.round(255-15*t)})`;}
 let t=v/3;return `rgb(${Math.round(240-4*t)},${Math.round(241-131*t)},${Math.round(240-143*t)})`;}
function draw(name){const c=document.getElementById(name),ctx=c.getContext('2d'),d=dims[name];
 const w=c.width,h=c.height,L=60,R=18,T=24,B=44;const px=(x)=>L+(x-d.aMin)/(d.aMax-d.aMin)*(w-L-R);
 const py=(y)=>h-B-(y-d.bMin)/(d.bMax-d.bMin)*(h-T-B);
 ctx.fillStyle='#19232e';ctx.fillRect(0,0,w,h);
 ctx.strokeStyle='#3c4a57';ctx.lineWidth=1;ctx.font='12px system-ui';ctx.fillStyle='#c5d0dd';
 for(let i=0;i<=5;i++){let a=d.aMin+i*(d.aMax-d.aMin)/5,b=d.bMin+i*(d.bMax-d.bMin)/5;
  ctx.beginPath();ctx.moveTo(px(a),T);ctx.lineTo(px(a),h-B);ctx.moveTo(L,py(b));ctx.lineTo(w-R,py(b));ctx.stroke();
  ctx.fillText(a.toFixed(1),px(a)-14,h-B+20);ctx.fillText(b.toFixed(1),12,py(b)+4);}
 ctx.fillText(d.labelA,w/2-22,h-8);ctx.fillText(d.labelB,8,13);
 if(name==='xy'){ctx.fillStyle='#f0f3f5';ctx.beginPath();ctx.moveTo(px(0),py(0)-8);ctx.lineTo(px(0)-7,py(0)+1);ctx.lineTo(px(0)+7,py(0)+1);ctx.fill();}
 pts[name]=[];
 for(const p of dataset){const a=p[d.a],b=p[d.b];if(a<d.aMin||a>d.aMax||b<d.bMin||b>d.bMax)continue;
  const x=px(a),y=py(b);ctx.fillStyle=dopplerColor(p[3]);ctx.beginPath();ctx.arc(x,y,3.4,0,2*Math.PI);ctx.fill();pts[name].push({x,y,p});}
}
function hover(name,event){const c=event.target,rect=c.getBoundingClientRect(),x=(event.clientX-rect.left)*c.width/rect.width,
 y=(event.clientY-rect.top)*c.height/rect.height;let best=null,dist=100;
 for(const v of pts[name]){let k=(v.x-x)**2+(v.y-y)**2;if(k<dist){dist=k;best=v.p;}}
 c.title=best?`X ${best[0].toFixed(2)}m, Y ${best[1].toFixed(2)}m, Z ${best[2].toFixed(2)}m, Doppler ${best[3].toFixed(2)}m/s, SNR ${best[4].toFixed(2)}`:'';}
for(const name of ['xy','yz'])document.getElementById(name).addEventListener('mousemove',e=>hover(name,e));
async function refresh(){try{const res=await fetch('/api/latest',{cache:'no-store'});if(!res.ok)throw Error('HTTP '+res.status);
const data=await res.json();document.getElementById('status').textContent=data.error?('Error: '+data.error):data.running?'Radar connected':'Waiting for radar';
document.getElementById('frame').textContent='Frame: '+(data.frame_num??'—');
document.getElementById('num').textContent='Points in latest frame: '+data.points.length;
document.getElementById('total').textContent='Frames: '+data.total_frames+' · points: '+data.total_points;
document.getElementById('drops').textContent='Malformed: '+data.invalid_frames+' · missing: '+data.missing_frames;
if(frame!==data.frame_num){frame=data.frame_num;dataset=data.points;draw('xy');draw('yz');}
}catch(e){document.getElementById('status').textContent='Disconnected: '+e.message;}}
draw('xy');draw('yz');refresh();setInterval(refresh,200);
</script></body></html>'''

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
                content=json.dumps(shared.snapshot(),allow_nan=False).encode('utf-8');kind='application/json'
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
