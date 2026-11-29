#!/bin/bash
# Before a robot slot: robot, program, camera, taught poses, models. Moves nothing.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
PY="${PAVING_PY:-python3}"          # environment with requests, numpy, opencv, ifm3dpy (robot + camera)
ML="${PAVING_ML_PY:-$PY}"           # environment that also has PyTorch, Grounding DINO and SAM 2 (camera pick)
export HF_HUB_DISABLE_PROGRESS_BARS=1
ok() { echo "  OK   $*"; }; bad() { echo "  FIX  $*"; }
echo "== robot"
$PY -s - <<'PY' 2>&1 | grep -v Warn
import sys, re; sys.path.insert(0, "src")
try:
    from paving.robot import connect
    r = connect(); s = r.state(); p = r.pose()
    print(f"  {'OK ' if s.op_mode.upper()=='AUTO' and s.ctrl_state=='motoron' else 'FIX'}  controller {s.ctrl_state}, {s.op_mode}, RAPID running={s.rapid_running}")
    print(f"  {'OK ' if r.module_loaded() else 'FIX'}  PavingServer loaded={r.module_loaded()}")
    do1 = re.findall(r"lvalue': '(\d)", str(r.rws.get("/rw/iosystem/signals/ABB_Scalable_IO_0_DO1")))
    print(f"  {'OK ' if do1 == ['1'] else 'FIX'}  suction {'OFF' if do1 == ['1'] else 'ON (stone on the gripper?)'}")
    print(f"  --   tool at ({p.x:.0f}, {p.y:.0f}, {p.z:.0f})"); r.close()
except Exception as e:
    print(f"  FIX  robot not reachable: {e}")
PY
echo "== camera"
$PY -s - <<'PY' 2>&1 | grep -v Warn
import sys; sys.path.insert(0, "src")
try:
    from paving import config
    from ifm3dpy.device import O3R
    o = O3R(__import__("paving.stack", fromlist=["x"]).site()["camera_ip"])
    ports = [p.port for p in o.ports()]
    need = [config.WRIST_PORT_2D, config.WRIST_PORT_3D]
    print(f"  {'OK ' if all(n in ports for n in need) else 'FIX'}  O3R ports {ports}, need {need}"
          + ("" if all(n in ports for n in need) else "  -> reboot the camera box: O3R(ip).reboot()"))
except Exception as e:
    print(f"  FIX  camera not reachable: {e}")
PY
echo "== taught poses and seats"
$PY -s - <<'PY' 2>&1 | grep -v Warn
import sys, json; sys.path.insert(0, "src")
from paving import stack, place_teach
from paving.config import POSITIONS
st = json.loads(POSITIONS.read_text())
for n in ["row_pick", "pile_view", stack.site()["ref_pose"]]:
    print(f"  {'OK ' if n in st else 'FIX'}  {n}")
s = place_teach.Seats(POSITIONS)
print(f"  OK   bed fit from {len(s.rows)} taught slots: " + ", ".join(f"{r['name'][5:]} {e:.0f}mm" for r, e in zip(s.rows, s.fit['res'])))
bad = [r['name'] for r, e in zip(s.rows, s.fit['res']) if e > 25]
print(f"  {'FIX' if bad else 'OK '}  slots far off the plan (reteach): {bad or 'none'}")
print(f"  --   grab offset across {stack.site()['out_mm']} / along {stack.site()['along_mm']} mm")
PY
echo "== models"
$ML -s -c "import torch; print('  OK   torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | grep -v Warn
