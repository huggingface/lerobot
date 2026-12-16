"""
界面使用说明
1. 在 web-twin 目录运行 python3 live.py，浏览器打开 http://127.0.0.1:8765/。
   只用手动仿真和历史回放时，可直接双击 DualArmLab.html。
2. 手动仿真：拖动 J1–J6 滑块。取消“从臂跟随主臂”可单独选臂；“初始姿态”复位双臂。
   点“开始采集”，操作后点“停止采集”，再点“导出 CSV”。刷新前请导出，采集中不能换模式。
3. 实机同步：已有 DualArmLab 遥操程序输出日志时，点“实机同步”查看两臂实测值。
   等待表示还没有新数据；超时会保留最后姿态。页面只读，退出同步不会停止真实机械臂。
4. 历史回放：点“历史回放”查看内置示例，或“导入 CSV”载入本页导出的文件。
   点“播放”或拖动时间条，可调倍速。导入双臂 robot.csv 前先选择度数或旧版归一化。
5. 黑色为主臂，白色为从臂。J1–J5 显示度数，J6 为开度百分比，0% 表示闭合。
   左上角可切换自由、全局、从臂腕部和俯视视角。“复位视角”只改变镜头。
"""

from math import radians
import xml.etree.ElementTree as E, json, base64, gzip, os, subprocess
from pathlib import Path
from demo import make_demo
base=Path(os.environ.get('SO_ARM100','SO-ARM100')) / 'Simulation/SO101'
root=E.Element('mujoco')
E.SubElement(root,'compiler',angle='radian',eulerseq='XYZ',balanceinertia='true')
E.SubElement(root,'option',gravity='0 0 0',integrator='implicitfast',timestep='.002')
world=E.SubElement(root,'worldbody')
act=E.SubElement(root,'actuator')
assets={}
parts=[]
limits=[]
def pack(b):
 return base64.b64encode(gzip.compress(b,5,mtime=0)).decode()
def body(parent,name,xyz,rpy,j=None):
 link=ur.find(f"link[@name='{name}']")
 b=E.SubElement(parent,'body',name=prefix+name,pos=xyz,euler=rpy)
 if j is not None and j.get('type')=='revolute':
  lim=j.find('limit')
  limits.append([float(lim.get(k)) for k in ['lower','upper']])
  key=prefix+j.get('name')
  if key == 'Fgripper':
   # Tip contact in the pinned follower STL. Simulation only, never a servo limit.
   limits[-1][0] = radians(-11.409534834)
  E.SubElement(b,'joint',name=key,axis=j.find('axis').get('xyz'),range=' '.join(map(str,limits[-1])),armature='.028',damping='1')
  E.SubElement(act,'position',joint=key,kp='80',kv='4')
 it=link.find('inertial')
 if 'frame_link' not in name and it is not None and float(it.find('mass').get('value'))>0:
  E.SubElement(b,'inertial',mass=it.find('mass').get('value'),pos=it.find('origin').get('xyz'),fullinertia=' '.join(it.find('inertia').get(k) for k in 'ixx iyy izz ixy ixz iyz'.split()))
 vs=[]
 for v in link.findall('visual'):
  m=v.find('geometry/mesh')
  if m is None: continue
  f=m.get('filename')
  if f not in assets: assets[f]=pack((base/f).read_bytes())
  o=v.find('origin')
  vs.append([f,o.get('xyz'),o.get('rpy'),m.get('scale','1 1 1')])
 parts.append([prefix+name,vs])
 for sub in ur.findall('joint'):
  if sub.find('parent').get('link')==name:
   o=sub.find('origin')
   body(b,sub.find('child').get('link'),o.get('xyz'),o.get('rpy'),sub)
for prefix,file,pos in [('L','so101_leader_new_calib','0 -.42 0'),('F','so101_new_calib_camera','0 0 0')]:
 ur=E.parse(base/(file+'.urdf'))
 body(world,'base_link',pos,'0 0 0')
frames=make_demo()
wasm=pack(Path('node_modules/@mujoco/mujoco/mujoco.wasm').read_bytes())
payload=json.dumps(dict(wasm=wasm,assets=assets,parts=parts,xml=E.tostring(root,encoding='unicode'),limits=limits,frames=frames))
subprocess.run(['node_modules/.bin/esbuild','app.js','--format=esm','--bundle','--minify','--external:module','--external:node:*','--outfile=bundle.js'],check=True)
Path('DualArmLab.html').write_text(Path('ui.html').read_text()+'<script type="module">const DB='+payload+';\n'+Path('bundle.js').read_text().replace('</script','<\\/script')+'</script>')
