#!/usr/bin/env python3
"""Live dashboard for the PRJ_IV Sim Controller (Windows, macOS, Linux).

Reads the controller's USB serial console and serves a web page with live
bars, raw-value graphs and sensor fault status.

    pip install pyserial
    python monitor.py            # auto-detects the controller (USB ID 1EAF:0032)
    python monitor.py COM7       # or give the port: COM7, /dev/cu.usbmodem11302, /dev/ttyACM0
    then open http://localhost:8765

Close other serial monitors first; only one program can open the port.
"""

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial is missing. Install it with:  pip install pyserial")

USB_VID, USB_PID = 0x1EAF, 0x0032
HTTP_PORT = 8765
STATUS_EVERY_S = 1.0

state = {
    "connected": False,
    "port": None,
    "last_update": 0.0,
    "steer_deg": 0.0, "steer": 0.5, "steer_raw": 0, "magnet": "?", "i2c_errors": 0,
    "i2c_rate": 0.0, "steer_fault": True,
    "accel_raw": 0.0, "accel": 0.0,
    "brake_raw": 0.0, "brake": 0.0, "brake_offset": 0, "brake_fault": True,
    "settings": "",
    "log": [],
}
lock = threading.Lock()
tx_queue = []

STREAM_RE = re.compile(r"steer_deg=(-?[\d.]+) steer=([\d.]+) accel_raw=(-?\d+) accel=([\d.]+) "
                       r"brake_raw=(-?\d+) brake=([\d.]+)")
STEER_RE = re.compile(r"steer: raw=(\d+) deg=(-?[\d.]+) out=([\d.]+) magnet=(\S+) i2c_errors=(\d+)")
BRAKE_RE = re.compile(r"brake: delta=(-?\d+) offset=(-?\d+) out=([\d.]+)")


def find_port():
    for p in list_ports.comports():
        if p.vid == USB_VID and p.pid == USB_PID:
            return p.device
    return None


def open_port(path):
    # USB CDC ignores the baud rate. DTR must be asserted: the firmware only
    # sends console output while a terminal holds DTR high.
    port = serial.Serial(path, 115200, timeout=0.05, write_timeout=1)
    port.dtr = True
    return port


def handle_line(line):
    with lock:
        m = STREAM_RE.search(line)
        if m:
            state.update(steer_deg=float(m[1]), steer=float(m[2]), accel_raw=int(m[3]),
                         accel=float(m[4]), brake_raw=int(m[5]), brake=float(m[6]),
                         last_update=time.time())
            return
        m = STEER_RE.search(line)
        if m:
            errors = int(m[5])
            now = time.time()
            prev = state.get("_err_prev")
            if prev:
                dt = now - prev[1]
                state["i2c_rate"] = max(0.0, (errors - prev[0]) / dt) if dt > 0 else 0.0
            state["_err_prev"] = (errors, now)
            state.update(steer_raw=int(m[1]), magnet=m[4], i2c_errors=errors,
                         steer_fault="FAULT" in line)
            return
        m = BRAKE_RE.search(line)
        if m:
            state.update(brake_offset=int(m[2]), brake_fault="FAULT" in line)
            return
        if line.startswith("settings:"):
            state["_settings_buf"] = [line]
            return
        if line.startswith(("accel_rest=", "brake_max=")):
            state.setdefault("_settings_buf", []).append(line)
            state["settings"] = "\n".join(state["_settings_buf"])
            return
        if line.startswith("accel:"):
            return
        if line and not line.startswith(">"):
            state["log"] = (state["log"] + [line])[-30:]


def serial_worker(fixed_port):
    while True:
        path = fixed_port or find_port()
        if not path:
            with lock:
                state.update(connected=False, port=None)
            time.sleep(0.5)
            continue
        try:
            port = open_port(path)
        except (serial.SerialException, OSError):
            with lock:
                state.update(connected=False, port=None)
            time.sleep(0.5)
            continue
        with lock:
            state.update(connected=True, port=path, _err_prev=None)
        buf = b""
        last_status = 0.0
        try:
            time.sleep(0.3)
            port.reset_input_buffer()
            port.write(b"\r\nstream on\r\n")
            while True:
                now = time.time()
                if now - last_status > STATUS_EVERY_S:
                    port.write(b"status\r\n")
                    last_status = now
                with lock:
                    pending, tx_queue[:] = list(tx_queue), []
                for cmd in pending:
                    port.write((cmd + "\r\n").encode())
                data = port.read(4096)   # returns after timeout with whatever arrived
                if data:
                    buf += data
                    *lines, buf = buf.split(b"\n")
                    for raw in lines:
                        handle_line(raw.decode(errors="replace").strip().lstrip("> ").strip())
        except (serial.SerialException, OSError):
            pass   # unplugged: fall through and reconnect
        finally:
            try:
                port.write(b"stream off\r\n")
            except (serial.SerialException, OSError):
                pass
            port.close()
        with lock:
            state.update(connected=False)
        time.sleep(0.5)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>PRJ_IV Sim Controller</title>
<style>
 body{background:#111;color:#ddd;font:14px -apple-system,Helvetica,sans-serif;margin:24px}
 h1{font-size:18px;margin:0 0 4px} .sub{color:#888;margin-bottom:20px}
 .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
 .card{background:#1b1b1b;border:1px solid #333;border-radius:10px;padding:16px}
 .card h2{font-size:15px;margin:0 0 10px;display:flex;justify-content:space-between}
 .badge{font-size:12px;padding:2px 8px;border-radius:10px}
 .ok{background:#1e4d2b;color:#7ee29a} .bad{background:#5a1d1d;color:#ff8a8a}
 .bar{height:26px;background:#262626;border-radius:6px;position:relative;overflow:hidden}
 .fill{position:absolute;top:0;bottom:0;border-radius:6px}
 .mid{position:absolute;left:50%;top:0;bottom:0;width:2px;background:#666}
 .big{font-size:28px;font-weight:600;margin:10px 0 4px}
 .kv{color:#999;font-family:Menlo,monospace;font-size:12px;line-height:1.6}
 canvas{width:100%;height:90px;background:#151515;border-radius:6px;margin-top:10px}
 pre{background:#151515;padding:10px;border-radius:6px;font-size:12px;white-space:pre-wrap;margin:0}
 input{background:#222;color:#ddd;border:1px solid #444;border-radius:6px;padding:6px 8px;width:260px}
 button{background:#2d6cdf;color:white;border:0;border-radius:6px;padding:6px 12px;cursor:pointer;margin-left:4px}
 .row{margin-top:16px;display:grid;grid-template-columns:1fr 1fr;gap:16px}
</style></head><body>
<h1>PRJ_IV Sim Controller</h1><div class="sub" id="conn">connecting…</div>
<div class="grid">
 <div class="card"><h2>Steering <span id="sb" class="badge">…</span></h2>
  <div class="bar"><div class="mid"></div><div id="sf" class="fill" style="background:#3b82f6"></div></div>
  <div class="big" id="sv">0.0°</div>
  <div class="kv" id="sk"></div><canvas id="sc" width="600" height="180"></canvas></div>
 <div class="card"><h2>Accelerator <span id="ab" class="badge ok">live</span></h2>
  <div class="bar"><div id="af" class="fill" style="background:#2ecc71;left:0"></div></div>
  <div class="big" id="av">0%</div>
  <div class="kv" id="ak"></div><canvas id="ac" width="600" height="180"></canvas></div>
 <div class="card"><h2>Brake <span id="bb" class="badge">…</span></h2>
  <div class="bar"><div id="bf" class="fill" style="background:#e74c3c;left:0"></div></div>
  <div class="big" id="bv">0%</div>
  <div class="kv" id="bk"></div><canvas id="bc" width="600" height="180"></canvas></div>
</div>
<div class="row">
 <div class="card"><h2>Console</h2>
  <form id="f"><input id="cmd" placeholder="e.g. tare, center, cal accel_rest, save">
  <button>Send</button></form>
  <pre id="log" style="margin-top:10px;height:160px;overflow:auto"></pre></div>
 <div class="card"><h2>Settings on the board</h2><pre id="set"></pre>
  <div class="kv" style="margin-top:10px">The graphs show raw sensor values. A value that drifts slowly
  and ignores the pedal means the pin is floating (wire or power missing).</div></div>
</div>
<script>
const H={s:[],a:[],b:[]}, N=300;
function push(k,v){H[k].push(v); if(H[k].length>N) H[k].shift();}
function graph(id,arr,color){
 const c=document.getElementById(id),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
 if(arr.length<2)return; let lo=Math.min(...arr),hi=Math.max(...arr); if(hi-lo<10){const m=(hi+lo)/2;lo=m-5;hi=m+5;}
 x.strokeStyle=color;x.lineWidth=2;x.beginPath();
 arr.forEach((v,i)=>{const px=i/(N-1)*c.width,py=c.height-8-(v-lo)/(hi-lo)*(c.height-16);i?x.lineTo(px,py):x.moveTo(px,py);});
 x.stroke();x.fillStyle='#888';x.font='20px Menlo';x.fillText(hi.toFixed(0),6,22);x.fillText(lo.toFixed(0),6,c.height-6);}
function badge(id,ok,txt){const e=document.getElementById(id);e.className='badge '+(ok?'ok':'bad');e.textContent=txt;}
async function tick(){
 try{
  const s=await (await fetch('/state')).json();
  const age=(Date.now()/1000-s.last_update);
  document.getElementById('conn').textContent = s.connected
    ? `Connected: ${s.port}` + (age>1?`  (no data for ${age.toFixed(0)} s)`:'') : 'Board not connected — plug in the micro-USB';
  const st=Math.max(0,Math.min(1,s.steer)), sf=document.getElementById('sf');
  sf.style.left=Math.min(st,.5)*100+'%'; sf.style.width=Math.abs(st-.5)*100+'%';
  document.getElementById('sv').textContent=s.steer_deg.toFixed(1)+'°';
  document.getElementById('sk').innerHTML=`raw=${s.steer_raw} magnet=${s.magnet}<br>i2c_errors=${s.i2c_errors} (${s.i2c_rate.toFixed(0)}/s)`;
  badge('sb',!s.steer_fault, s.steer_fault?'FAULT':'ok');
  document.getElementById('af').style.width=s.accel*100+'%';
  document.getElementById('av').textContent=(s.accel*100).toFixed(0)+'%';
  document.getElementById('ak').innerHTML=`raw=${s.accel_raw}`;
  document.getElementById('bf').style.width=s.brake*100+'%';
  document.getElementById('bv').textContent=(s.brake*100).toFixed(0)+'%';
  document.getElementById('bk').innerHTML=`raw delta=${s.brake_raw} offset=${s.brake_offset}`;
  badge('bb',!s.brake_fault, s.brake_fault?'FAULT':'ok');
  push('s',s.steer_raw);push('a',s.accel_raw);push('b',s.brake_raw);
  graph('sc',H.s,'#3b82f6');graph('ac',H.a,'#2ecc71');graph('bc',H.b,'#e74c3c');
  document.getElementById('set').textContent=s.settings;
  const lg=document.getElementById('log'); lg.textContent=s.log.join('\n'); lg.scrollTop=1e9;
 }catch(e){document.getElementById('conn').textContent='monitor.py not running';}
}
setInterval(tick,50);
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const c=document.getElementById('cmd');
 await fetch('/cmd',{method:'POST',body:c.value});c.value='';};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body, ctype):
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/state":
            with lock:
                snap = {k: v for k, v in state.items() if not k.startswith("_")}
            self._send(json.dumps(snap), "application/json")
        else:
            self._send(PAGE, "text/html; charset=utf-8")

    def do_POST(self):
        if self.path == "/cmd":
            n = int(self.headers.get("Content-Length", 0))
            cmd = self.rfile.read(n).decode(errors="replace").strip()[:60]
            if cmd:
                with lock:
                    tx_queue.append(cmd)
                    state["log"] = (state["log"] + ["> " + cmd])[-30:]
        self._send("ok", "text/plain")


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else None
    threading.Thread(target=serial_worker, args=(port,), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), Handler)
    print(f"Dashboard: http://localhost:{HTTP_PORT}  (Ctrl+C to quit)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
