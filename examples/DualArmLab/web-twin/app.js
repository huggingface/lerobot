/*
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
*/

import load from '@mujoco/mujoco'
async function unpack(x){return new Response(new Blob([Uint8Array.from(atob(x),c=>c.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()}
const mj=await load({wasmBinary:new Uint8Array(await unpack(DB.wasm))})
const m=mj.MjModel.from_xml_string(DB.xml),d=new mj.MjData(m)
if(m.nq!==12||m.nbody!==DB.parts.length+1)throw Error("关节或连杆数量异常")
import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {STLLoader} from 'three/addons/loaders/STLLoader.js'
const $=id=>document.getElementById(id), box=$('scene'),scene=new T.Scene(),camera=new T.PerspectiveCamera(38,1,.003,8)
const r=new T.WebGLRenderer({antialias:true})
box.prepend(r.domElement)
r.setPixelRatio(Math.min(devicePixelRatio,1.5))
r.shadowMap.enabled=true
r.shadowMap.type=T.PCFShadowMap
scene.background=new T.Color(0xdde6e8)
camera.up.set(0,0,1)
const orbit=new OrbitControls(camera,r.domElement)
orbit.maxPolarAngle=1.55;orbit.minDistance=.18;orbit.maxDistance=2
const sun=new T.DirectionalLight(0xfff9ed,2.1)
sun.position.set(.6,-.6,1.5);sun.castShadow=true
Object.assign(sun.shadow.camera,{left:-.85,right:.85,top:.85,bottom:-.85,near:.01,far:4})
sun.shadow.mapSize.set(1024,1024);sun.shadow.bias=-.0004;sun.shadow.normalBias=.001
const fill=new T.DirectionalLight(0xdceeff,1.7);fill.position.set(-1,1,1)
scene.add(sun,fill,new T.HemisphereLight(0xffffff,0xb3ccd7,1.7))
const table=new T.Mesh(new T.PlaneGeometry(7,7),new T.MeshStandardMaterial({color:0xc6d1d2}))
table.position.z=-.003;table.receiveShadow=true;scene.add(table)
const grid=new T.GridHelper(5,100,0x879fa3,0xa4b7ba)
grid.rotation.x=Math.PI/2;grid.position.z=-.0028;scene.add(grid)
const geos={},objects={},loader=new STLLoader(),vec=x=>x.split(/\s+/).map(Number)
await Promise.all(Object.entries(DB.assets).map(async([key,x])=>geos[key]=loader.parse(await unpack(x))))
for(const [name,parts] of DB.parts){
 const group=objects[name]=new T.Group()
 for(const [f,p,a,s] of parts){
  const dark=/sts3215|camera_so/.test(f)
  const mesh=new T.Mesh(geos[f],new T.MeshStandardMaterial({color:dark?0x1b232b:name[0]=='L'?0x303946:0xfaf9f4,roughness:.48,metalness:.18}))
  mesh.position.fromArray(vec(p));mesh.rotation.set(...vec(a),'ZYX');mesh.scale.fromArray(vec(s));mesh.castShadow=true;mesh.receiveShadow=true;group.add(mesh)
 }
 scene.add(group)
}
const body=id=>DB.parts.findIndex(p=>p[0]==id)+1
const tip=[body('Lhandle_frame_link'),body('Fgripper_frame_link')]
function draw(){
 const pos=d.xpos,q=d.xquat
 DB.parts.forEach(([name],i)=>{
  const o=objects[name],j=(i+1)*4
  o.position.fromArray(pos,3*(i+1));o.quaternion.set(q[j+1],q[j+2],q[j+3],q[j])
 })
 if($('view').selectedIndex===2){
  const o=objects.Fwrist_camera_link
  camera.position.copy(o.position).add(new T.Vector3(0,0,.035).applyQuaternion(o.quaternion))
  camera.quaternion.copy(o.quaternion).multiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),Math.PI))
 }
 r.render(scene,camera)
}
function view(){
 const i=$('view').selectedIndex
 orbit.enabled=i===0
 camera.fov=i===2?72:38
 camera.position.fromArray([[.82,-.84,.53],[.96,-.21,.75],[1,0,0],[.15,-.21,1.25]][i])
 orbit.target.set(.10,-.21,i===3?0:.17);orbit.update()
 camera.updateProjectionMatrix();draw()
}
$('view').onchange=view
$('reset').onclick=()=>{$('view').selectedIndex=0;view()}
new ResizeObserver(()=>{camera.aspect=box.clientWidth/box.clientHeight;camera.updateProjectionMatrix();r.setSize(box.clientWidth,box.clientHeight,false);draw()}).observe(box)
orbit.addEventListener('change',draw)
const rad=Math.PI/180,names=['底座','肩部','肘部','腕俯仰','腕旋转','扳机 / 夹爪']
let manual=true,playing=false,index=0,elapsed=0,recording=false,rows=[],last=performance.now(),acc=0,steps=0
const limits=DB.limits
// LeRobot DEGREES and RANGE_0_100, using the synthetic encoder in demo.py.
function tick(value,i,min=i%6===5?0:1,max=4095){
 if(i%6===5)return Math.max(0,Math.min(1,(value-min)/(max-min)))*100
 return (value-(min+max)/2)*360/4095
}
function openingAngle(percent,i){
 const [closed,open]=limits[i]
 return closed+(open-closed)*percent/100
}
function toRadians(value,i,legacy=false){
 const [lo,hi]=limits[i]
 if(i%6===5){
  if(value<0||value>100)throw Error('开度超出范围')
  return openingAngle(value,i)
 }
 if(legacy)return value*(value<0?-lo:hi)/100
 return value*rad
}
function display(value,i){
 if(i%6!==5)return value/rad
 const [closed,open]=limits[i]
 return 100*(value-closed)/(open-closed)
}
function follow(i){
 d.ctrl[i+6]=i===5 ? toRadians(display(d.ctrl[i],i),i+6) : d.ctrl[i]
}
let frames=DB.frames.map(([t,...a])=>[t,...a.map((v,i)=>toRadians(tick(v,i),i))])
const sliders=names.map((n,i)=>{
 let lab=document.createElement('label'),s=document.createElement('input')
 lab.innerHTML='J'+(i+1)+'　'+n+'<output></output><output></output>'
 s.type='range';s.step='.1'
 $('axes').append(lab,s)
 s.oninput=()=>{
  const j=i+6*$('arm').selectedIndex
  d.ctrl[j]=toRadians(+s.value,j)
  if($('link').checked)follow(i)
  update()
 }
 return [s,...lab.querySelectorAll('output')]
})
function update(){
 const offset=$('arm').selectedIndex*6
 sliders.forEach(([s,l,f],i)=>{
  const j=i+offset
  s.min=(i===5?0:limits[j][0])/rad;s.max=i===5?100:limits[j][1]/rad;s.disabled=!manual
  s.value=display(manual?d.ctrl[j]:d.qpos[j],j)
  l.value=display(d.qpos[i],i).toFixed(1);f.value=display(d.qpos[i+6],i+6).toFixed(1)
 })
 $('time').max=frames.length-1;$('time').value=index
 $('clock').textContent=frames[index][0].toFixed(2)+' / '+frames.at(-1)[0].toFixed(2)+' s'
 $('play').textContent=playing?'Ⅱ 暂停':'▶ 播放'
 $('count').textContent=frames.length+' 帧'
 $('export').disabled=!rows.length||recording
 $('export').textContent='导出 CSV'+(rows.length?' · '+rows.length+' 帧':'')
}
function setPose(a){d.ctrl.set(a);d.qpos.set(a);d.qvel.fill(0);mj.mj_forward(m,d);draw();update()}
function syncFollower(){
 for(let i=0;i<6;i++)follow(i)
}
let liveSession=null
function mode(next){
 if(recording)return
 if(next==='live' && liveSession)return
 const leavingReplay=!manual&&!liveSession
 const saved=liveSession?.saved
 liveSession?.close()
 liveSession=null
 playing=false
 manual=next==='manual'
 const live=next==='live'
 document.body.classList.toggle('sync',live)
 for(const id of ['manual','live','history']){
  $(id).classList.toggle('active',id===next)
  $(id).setAttribute('aria-pressed',String(id===next))
 }
 $('connect').hidden=true
 $('waiting').hidden=true
 $('error').textContent=''
 $('status').style.color=''
 r.domElement.style.visibility='visible'
 document.querySelector('h2').textContent=live?'实机关节反馈':'关节控制'
 $('record').disabled=$('link').disabled=!manual
 $('arm').disabled=!manual||$('link').checked
 if(live){
  liveSession=liveView(leavingReplay)
  return
 }
 $('status').textContent=manual?'● 手动仿真 · 本地':'● 历史回放 · 本地'
 $('msg').textContent=manual?'拖动滑块控制关节。仿真采集频率为 20 Hz，不连接真实机械臂。':'回放使用记录中的双臂反馈。切换至手动仿真可从当前姿态继续。'
 if(manual){
  if(saved){
   setPose(saved.pose)
   d.ctrl.set(saved.targets)
   d.qvel.set(saved.velocity)
  }else if(leavingReplay)d.ctrl.set(d.qpos)
  if((leavingReplay||saved?.fromReplay)&&$('link').checked)syncFollower()
  update()
 }else seek(index)
}
function seek(i){index=i;elapsed=frames[i][0];setPose(frames[i].slice(1))}
$('manual').onclick=()=>mode('manual');$('history').onclick=()=>mode('history')
$('live').onclick=()=>mode('live')
$('link').onchange=()=>{
 const linked=$('link').checked
 $('arm').disabled=linked
 if(linked){
  $('arm').selectedIndex=0
  syncFollower()
 }
 update()
}
$('arm').onchange=update
$('home').onclick=()=>{mode('manual');setPose([0,-62,45,48,0,0,0,-62,45,48,0,0].map((v,i)=>toRadians(v,i)))}
$('play').onclick=()=>{if(manual)mode('history');if(index===frames.length-1)seek(0);playing=!playing;update()}
$('time').oninput=e=>{const i=+e.target.value;mode('history');seek(i)}
$('record').onclick=()=>{
 if(!recording&&rows.length&&!confirm('开始新采集将清空上次记录，是否继续？'))return
 recording=!recording
 if(recording){rows=[];steps=0;acc=0;sample()}
 for(const id of ['live','history','play','time','import','home','manual'])$(id).disabled=recording
 $('record').textContent=recording?'■　停止采集':'●　开始采集'
 $('record').classList.toggle('on',recording);update()
}
function sample(){
 mj.mj_forward(m,d)
 rows.push([steps*.002,...d.qpos,...d.ctrl,...tip.flatMap(i=>[...d.xpos.slice(i*3,i*3+3),...d.xquat.slice(i*4,i*4+4)])])
}
const cols=['leader','follower'].flatMap(p=>names.map((_,i)=>p+'_j'+(i+1)+'_rad'))
$('export').onclick=()=>{
 const header=['sim_s',...cols,...cols.map(c=>'target_'+c),...['handle','gripper'].flatMap(p=>['x_m','y_m','z_m','qw','qx','qy','qz'].map(x=>p+'_'+x))]
 const url=URL.createObjectURL(new Blob([[header,...rows].map(a=>a.join(',')).join('\n')],{type:'text/csv'}))
 const a=document.createElement('a');a.href=url;a.download='SO101_'+Date.now()+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),3000)
}
$('import').onclick=()=>$('file').click()
$('file').onchange=async e=>{
 const f=e.target.files[0];if(!f)return
 try{
 const [h,...lines]=(await f.text()).trim().split(/\r?\n/),fields=h.replaceAll('"','').split(',')
 const hist=fields.includes('state_ns'),keys=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
 const ids=(hist?['state_ns',...['leader_','state_'].flatMap(p=>keys.map(k=>p+k))]:['sim_s',...cols]).map(k=>fields.indexOf(k))
 let start,prev=-1
 const arr=lines.map(line=>{
  const a=line.split(','),vals=ids.map(i=>a[i]?.trim()?Number(a[i]):NaN)
  start??=vals[0];const t=(vals[0]-start)/(hist?1e9:1)
  const pose=vals.slice(1).map((v,i)=>hist?toRadians(v,i,$('units').value==='legacy'):v)
  if(!Number.isFinite(t)||t<=prev||pose.some((v,i)=>!Number.isFinite(v)||v<limits[i][0]-.05||v>limits[i][1]+.05))throw Error()
  prev=t;return [t,...pose]
 })
 if(!arr.length)throw Error()
 frames=arr;index=0;$('title').textContent=f.name;$('error').textContent='';mode('history')
 }catch{$('error').textContent='请使用本页导出的 CSV 或双臂会话 robot.csv。'}
 e.target.value=''
}
function loop(now){
 const dt=Math.max(0,Math.min(.15,(now-last)/1000));last=now
 if(liveSession)liveSession.paint()
 else if(manual){
  acc+=dt
  while(acc>=.002){mj.mj_step(m,d);steps++;acc-=.002;if(recording&&steps%25===0)sample()}
  if(recording||d.qvel.some(v=>Math.abs(v)>1e-6)){draw();update()}
 }else if(playing){
  elapsed+=dt*parseFloat($('speed').value)
  let i=index
  while(i<frames.length-1&&frames[i+1][0]<=elapsed)i++
  if(i===frames.length-1)playing=false
  if(i!==index){index=i;setPose(frames[i].slice(1))}
 }
 requestAnimationFrame(loop)
}
function liveView(fromReplay){
 const saved={pose:d.qpos.slice(),targets:d.ctrl.slice(),velocity:d.qvel.slice(),fromReplay}
 for(const [slider,l,f] of sliders){
  slider.disabled=true
  l.value=f.value='—'
 }
 $('msg').textContent='只读镜像主从臂反馈，不发送控制指令。退出同步不会停止实机。'
 const labels={waiting:'等待遥操作反馈',stale:'反馈超时',invalid:'反馈不完整',stopped:'遥操作已结束',offline:'服务断开，正在重连'}
 let pending=null, last=0
 function pause(state){
  pending=null
  $('status').textContent=labels[state]+(last?' · 保留最后姿态':'')
  $('status').style.color='#a04a16'
  r.domElement.style.visibility=last?'visible':'hidden'
  $('waiting').hidden=!!last
  $('waitTitle').textContent=labels[state]
 }
 pause('waiting')
 if(!document.documentElement.hasAttribute('data-live')){
  $('status').textContent=$('waitTitle').textContent='离线打开 · 需要本机服务'
  $('msg').textContent='请在 web-twin 目录运行 python3 live.py，再打开本机统一页面。离开前请导出需要保留的数据。'
  $('connect').hidden=false
  return {saved,paint(){},close(){}}
 }
 const stream=new EventSource('/feedback')
 stream.onerror=()=>pause('offline')
 stream.onmessage=e=>{
  const frame=JSON.parse(e.data)
  if(frame.state!=='live')return pause(frame.state)
  pending=frame
 }
 function paint(){
  if(pending){
   const {time,joints}=pending
   pending=null
   if(Date.now()-time*1000>500)pause('stale')
   else{
    last=time*1000
    const outside=[]
    const pose=joints.map((v,i)=>{
     const grip=i%6===5
     const q=grip?openingAngle(v,i):v*rad
     if(grip?v<0||v>100:q<limits[i][0]||q>limits[i][1])
      outside.push((i<6?'主臂':'从臂')+' J'+(i%6+1))
     return q
    })
    // Kinematic display only. No servo simulation, integration or target writes.
    d.qpos.set(pose)
    mj.mj_forward(m,d)
    draw()
    sliders.forEach(([,l,f],i)=>{l.value=joints[i].toFixed(2);f.value=joints[i+6].toFixed(2)})
    $('error').textContent=outside.length?'超出模型范围，按实测值显示：'+outside.join('、'):''
    $('status').textContent='● 实机反馈 · 只读'
    $('status').style.color=''
    $('waiting').hidden=true
    r.domElement.style.visibility='visible'
   }
  }else if(last&&Date.now()-last>500&&$('status').textContent.startsWith('●'))pause('stale')
 }
 return {saved,paint,close(){
  stream.onmessage=stream.onerror=null
  stream.close()
 }}
}
$('load').remove()
$('home').click()
view()
if(location.hash==='#live')mode('live')
requestAnimationFrame(loop)
