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
function mode(isManual){
 const leavingReplay=!manual&&isManual
 manual=isManual;playing=false
 $('manual').classList.toggle('active',manual);$('history').classList.toggle('active',!manual)
 $('record').disabled=$('link').disabled=!manual
 $('arm').disabled=!manual||$('link').checked
 $('msg').textContent=manual?'拖动滑块控制关节。仿真采集频率为 20 Hz，不连接真实机械臂。':'回放使用记录中的双臂反馈。切换至手动仿真可从当前姿态继续。'
 if(manual){
  d.ctrl.set(d.qpos)
  if(leavingReplay&&$('link').checked)syncFollower()
  update()
 }else seek(index)
}
function seek(i){index=i;elapsed=frames[i][0];setPose(frames[i].slice(1))}
$('manual').onclick=()=>mode(true);$('history').onclick=()=>mode(false)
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
$('home').onclick=()=>{mode(true);setPose([0,-62,45,48,0,0,0,-62,45,48,0,0].map((v,i)=>toRadians(v,i)))}
$('play').onclick=()=>{if(manual)mode(false);if(index===frames.length-1)seek(0);playing=!playing;update()}
$('time').oninput=e=>{const i=+e.target.value;mode(false);seek(i)}
$('record').onclick=()=>{
 if(!recording&&rows.length&&!confirm('开始新采集将清空上次记录，是否继续？'))return
 recording=!recording
 if(recording){rows=[];steps=0;acc=0;sample()}
 for(const id of ['history','play','time','import','home','manual'])$(id).disabled=recording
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
 frames=arr;index=0;$('title').textContent=f.name;$('error').textContent='';mode(false)
 }catch{$('error').textContent='请使用本页导出的 CSV 或双臂会话 robot.csv。'}
 e.target.value=''
}
function loop(now){
 const dt=Math.max(0,Math.min(.15,(now-last)/1000));last=now
 if(manual){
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
$('status').textContent='●　MuJoCo 本地运行'
$('load').remove();$('home').click();view();requestAnimationFrame(loop)
