"""L3 MuJoCo demonstration launcher. Simulation only; never sends hardware commands.
Cups: reproduce verified fixed-fixture assisted physics with a separate display model.
Cubes: launch existing live perception + motion GUI. No source files overwritten.
"""
import argparse
import copy
import importlib
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

BASE = Path(__file__).resolve().parent
MENU = {'1':'cube-normal', '2':'cube-defect', '3':'cup-normal', '4':'cup-defect'}
ROUTES = {
    'normal': ('l3_cup_db_rim_placement_probe_v12',
        'cup_db_rim_lift_probe_v5_runs/20261127_024742_583317/report.json',
        'cup_db_rim_placement_probe_v11_runs/20261127_025000_667473/report.json'),
    'defect': ('l3_cup_db_rim_placement_probe_v7',
        'cup_db_rim_lift_probe_v4_runs/20261127_015900_772622/report.json',
        'cup_db_rim_placement_probe_v5_runs/20261127_021824_960802/report.json'),
}
COMMANDS = {'normal':'정상 종이컵을 왼쪽 박스로 옮겨줘',
            'defect':'찌그러진 종이컵을 오른쪽 박스로 옮겨줘'}

# Strictly patch two unique points in the tested backends, in memory only.
# Silent collision/physics preflight trials are not displayed.
STEP = "row['last']=m;row['peak_penetration_mm']=max(row.get('peak_penetration_mm',0.),m['max_pad_penetration_mm']);guard(m,phase)"
END = "if not silent:emit('[STAGE]',row);save()"
def patched_source(src):
    for old in (STEP, END):
        # STEP also occurs as a substring of the endpoint line; match whole lines.
        if sum(line.strip()==old for line in src.splitlines()) != 1:
            raise ValueError('Backend version mismatch: '+old)
    result=[]
    for line in src.splitlines():
        result.append(line)
        if line.strip()==STEP:
            result.append(line[:len(line)-len(line.lstrip())]+"if not silent: _demo_frame(model,state,phase)")
        elif line.strip()==END:
            result.append(line[:len(line)-len(line.lstrip())]+"if not silent: _demo_frame(model,state,phase,True)")
    return '\n'.join(result)+'\n'

class DemoDisplay:
    def __init__(self,speed):
        self.speed=speed;self.handle=None;self.phase=None;self.last_sim=None;self.last_wall=None
    def frame(self,model,state,phase,force=False):
        import mujoco
        import mujoco.viewer
        if self.handle is None:
            # Separate display-only copy: viewer perturbations never reach the
            # engine's model, qpos, controls or contact calculations.
            try:
                self.model=copy.copy(model)
            except Exception:
                with tempfile.TemporaryDirectory() as tmp:
                    name=str(Path(tmp)/'demo.mjb')
                    mujoco.mj_saveModel(model,name,None)
                    self.model=mujoco.MjModel.from_binary_path(name)
            if self.model is model:raise RuntimeError('Display model isolation failed')
            self.data=mujoco.MjData(self.model)
            self.data.qpos[:]=state.qpos;self.data.qvel[:]=state.qvel
            self.data.eq_active[:]=0
            mujoco.mj_forward(self.model,self.data)
            self.handle=mujoco.viewer.launch_passive(self.model,self.data,show_left_ui=False,show_right_ui=False)
            with self.handle.lock():
                self.handle.cam.type=mujoco.mjtCamera.mjCAMERA_FREE
                self.handle.cam.lookat[:]=[.13,0,.09]
                self.handle.cam.distance=.78
                self.handle.cam.azimuth=180
                self.handle.cam.elevation=-35
                self.handle.opt.geomgroup[5]=0
            print('[VIEWER] Cup motion: separate display model, assisted simulation only.',flush=True)
        if not self.handle.is_running():raise KeyboardInterrupt('Demo window closed')
        t=float(state.time)
        changed=phase!=self.phase
        if changed:
            print('[VIEWER PHASE]',phase,flush=True);self.phase=phase
        elapsed=0 if self.last_sim is None else t-self.last_sim
        if not force and not changed and 0<=elapsed<1/30:return
        # Match simulation time, but never try to catch up after a long preflight.
        now=time.monotonic()
        if self.last_wall is not None and 0<elapsed<.2:
            time.sleep(max(0,min(.2,elapsed/self.speed-(now-self.last_wall))))
        with self.handle.lock():
            self.data.qpos[:]=state.qpos;self.data.qvel[:]=state.qvel
            self.data.time=t;self.data.eq_active[:]=0
            self.data.qfrc_applied[:]=0;self.data.xfrc_applied[:]=0
            mujoco.mj_forward(self.model,self.data)
        self.handle.sync()
        self.last_sim=t;self.last_wall=time.monotonic()
    def hold(self):
        if self.handle is None:return
        print('[VIEWER] Final frame. Close MuJoCo window to finish.',flush=True)
        while self.handle.is_running():
            self.handle.sync();time.sleep(.05)
    def close(self):
        if self.handle is not None:self.handle.close()

def check_paths(paths):
    for path in paths:
        if not path.is_file():raise FileNotFoundError(str(path))

def run_cup(target,fresh,speed,headless=False):
    name,lift,placement=ROUTES[target]
    path=BASE/(name+'.py');check_paths([path,BASE/lift,BASE/placement])
    display = None if headless else DemoDisplay(speed)
    oldargv = sys.argv[:]
    oldmod = sys.modules.get(name)
    if display is None:
        mod = importlib.import_module(name)
    else:
        source = patched_source(path.read_text(encoding='utf-8-sig'))
        mod = types.ModuleType(name)
        mod.__file__ = str(path)
        mod._demo_frame = display.frame
    try:
        if display is not None:
            sys.modules[name] = mod
            exec(compile(source, str(path), 'exec'), mod.__dict__)
        if fresh:
            integrated=importlib.import_module('l3_cup_db_integrated_v1')
            sys.argv=['l3_cup_db_integrated_v1.py','--command',COMMANDS[target]]
            rc=integrated.main()
        else:
            sys.argv=[str(path),'--target',target,'--assisted-report',str(BASE/lift),'--placement-report',str(BASE/placement)]
            print('[DEMO] Saved fixture motion replay with fresh physics checks; no new YOLO/LLM.',flush=True)
            rc=mod.main()
        if not fresh:
            print('[DEMO RESULT] '+('PASS' if rc==0 else 'REVIEW'),flush=True)
        if display is not None:
            display.hold()
        return rc
    finally:
        if display is not None:
            display.close()
        sys.argv = oldargv
        if oldmod is None:sys.modules.pop(name,None)
        else:sys.modules[name]=oldmod

def self_test():
    for name,_,_ in ROUTES.values():
        path=BASE/(name+'.py');src=path.read_text(encoding='utf-8-sig')
        out=patched_source(src);compile(out,str(path),'exec')
        assert out.count('_demo_frame(')==2
        assert out.replace('                if not silent: _demo_frame(model,state,phase)\n','').replace('            if not silent: _demo_frame(model,state,phase,True)\n','').splitlines()==src.splitlines()
    try:patched_source('pass')
    except ValueError:pass
    else:raise AssertionError('Version mismatch accepted')
    for script in ('l3_pink_cube_pair_execution_v1.py', 'l3_cup_db_integrated_v1.py'):
        subprocess.run([sys.executable, '-X', 'utf8', str(BASE / script), '--self-test'],
                       cwd=BASE, check=True)
    print('[SELF TEST] Viewer hooks compile and target-selection checks passed.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--demo',choices=tuple(MENU.values()))
    p.add_argument('--headless', action='store_true', help='Cup: print validation results without opening a viewer')
    p.add_argument('--fresh',action='store_true',help='Cup: run fresh perception/LLM before motion (Ollama required)')
    p.add_argument('--speed',type=float,default=1.,help='Cup display speed factor, 0.25..4')
    p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return 0
    if not .25<=a.speed<=4:p.error('--speed must be 0.25..4')
    if not a.demo:
        print('\nL3 MuJoCo 시연 (시뮬레이션 전용)\n1. 정상 원목 큐브 (Ollama 필요)\n2. 불량 원목 큐브 (Ollama 필요)\n3. 정상 종이컵 (Ollama 불필요: 경로 재실행)\n4. 불량 종이컵 (Ollama 불필요: 경로 재실행)\n')
        a.demo=MENU.get(input('번호 선택: ').strip())
        if not a.demo:p.error('1~4 중 선택하세요.')
    kind,target=a.demo.split('-')
    if kind=='cube':
        if a.headless or a.fresh:
            p.error('--headless and --fresh are cup options. Cube demos always use live Ollama.')
        path=BASE/'l3_pink_cube_pair_execution_v1.py';check_paths([path])
        print('[DEMO] Existing cube GUI with fresh observation and Ollama.',flush=True)
        return subprocess.call([sys.executable,'-X','utf8','-u',str(path),'--target',target,'--execute'],cwd=str(BASE))
    return run_cup(target,a.fresh,a.speed,a.headless)

if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:print('\n[DEMO STOPPED]');raise SystemExit(130)
    except Exception as e:print(f'[DEMO ERROR] {type(e).__name__}: {e}',file=sys.stderr);raise SystemExit(1)
