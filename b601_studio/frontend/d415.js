// Frame-matched point cloud, mask filters and direct camera-space measurement.
// Created on 2026-12-18, updated 2026-12-25
// @author: https://github.com/Linmoqian
import * as THREE from "three";
import {OrbitControls} from "/three/OrbitControls.js";
const el = id=>document.getElementById(id);
const box=el("cloud"), views=[...document.querySelectorAll("figure canvas")];
const scene=new THREE.Scene(), camera=new THREE.PerspectiveCamera(53,1,5,4500);
const renderer=new THREE.WebGLRenderer({alpha:true,antialias:false});
box.append(renderer.domElement);
const orbit=new OrbitControls(camera,renderer.domElement);
const geo=new THREE.BufferGeometry();
const packed=new THREE.BufferAttribute(new Uint8Array(848*480*2),2).setUsage(THREE.DynamicDrawUsage);
geo.setAttribute('position',packed);
const colorFrame=new THREE.Texture();
colorFrame.generateMipmaps=false;
colorFrame.flipY=false;
colorFrame.minFilter=colorFrame.magFilter=THREE.NearestFilter;
const mat=new THREE.ShaderMaterial({
 uniforms:{colorFrame:{value:colorFrame},K:{value:new THREE.Vector4()},stride:{value:2},filterMode:{value:0},diameter:{value:3}},
 vertexShader:`
 uniform sampler2D colorFrame;
 uniform vec4 K;
 uniform float stride,filterMode,diameter;
 varying vec3 rgb;
 void main(){
  float label=floor(position.y/64.);
  float z=position.x+256.0*mod(position.y,64.);
  float index=float(gl_VertexID);
  float width=848.0/stride;
  vec2 pixel=vec2(mod(index,width),floor(index/width))*stride;
  vec2 xy=(pixel-K.zw)*z/K.xy;
  gl_Position=projectionMatrix*modelViewMatrix*vec4(xy.x,-xy.y,-z,1.);
  if(z==0. || (filterMode>=2. && label<filterMode)) gl_Position=vec4(2.,2.,2.,1.);
  // Match the projected sample spacing while zooming, without filling large depth gaps.
  float spacing=diameter*z/max(gl_Position.w,1.)/K.x;
  gl_PointSize=clamp(spacing,1.8,8.);
  rgb=texelFetch(colorFrame,ivec2(pixel),0).rgb;
  if(filterMode==1. && label==1.) rgb=mix(rgb,vec3(.72,.92,.18),.68);
 }`,
 fragmentShader:`
 varying vec3 rgb;
 void main(){
  if(length(gl_PointCoord-.5)>.5) discard;
  gl_FragColor=vec4(rgb,1.);
 }`
});
const points=new THREE.Points(geo,mat);
points.frustumCulled=false;
geo.setDrawRange(0,0);
scene.add(points);
const trail=document.createElement('canvas');
trail.id='trail';box.append(trail);
const pen=trail.getContext('2d'), paths=new Map();
const palette=getComputedStyle(document.documentElement);
const past=palette.getPropertyValue('--mark'),future=palette.getPropertyValue('--lime');
let tracing=true,envelope=true,current=null;
const orbitColor=palette.getPropertyValue('--orbit');
const circle=Array.from({length:32},(_,i)=>[Math.cos(i*Math.PI/16),Math.sin(i*Math.PI/16)]);
// Precompose the view transform once per overlay. Reuse projection scratch space.
const viewProjection=new THREE.Matrix4(),screen=new THREE.Vector3();
function project(x,y,z){
 screen.set(x,-y,-z).applyMatrix4(viewProjection);
 screen.x=(screen.x+1)*trail.width/2;
 screen.y=(1-screen.y)*trail.height/2;
 return screen;
}
function drawEnvelope(k){
 const [x,y,z]=k.center_mm,[a,b,c]=k.radii_mm;
 pen.save();pen.lineWidth=1;pen.strokeStyle=orbitColor;pen.setLineDash([]);
 for(let axis=0;axis<3;axis++){
  pen.beginPath();
  for(const [u,v] of circle){
   if(axis===0)project(x+a*u,y+b*v,z);
   else if(axis===1)project(x+a*u,y,z+c*v);
   else project(x,y+b*u,z+c*v);
   pen.lineTo(screen.x,screen.y);
  }
  pen.closePath();pen.stroke();
 }
 pen.restore();
}
el('envelope').onclick=()=>{
 envelope=!envelope;el('envelope').setAttribute('aria-pressed',String(envelope));drawTrails();
};
function remember(m){
 const now=m.capture_ms;
 for(const [id,path] of paths){
  while(path.length&&now-path[0].t>1000)path.shift();
  if(!path.length)paths.delete(id);
 }
 for(const o of m.objects){
  if(!o.track_id)continue;
  const path=paths.get(o.track_id)??[];
  path.push({t:now,xyz:o.xyz});
  paths.set(o.track_id,path);
 }
}
function drawTrails(){
 const w=trail.width,h=trail.height;
 pen.clearRect(0,0,w,h);
 if(!current)return;
 viewProjection.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
 pen.lineWidth=2;
 for(const o of current.m.objects){
  if(envelope&&o.kalman)drawEnvelope(o.kalman);
  if(!tracing)continue;
  const path=paths.get(o.track_id);
  if(!path)continue;
  pen.beginPath();pen.setLineDash([]);pen.strokeStyle=past;
  for(const sample of path){project(...sample.xyz);pen.lineTo(screen.x,screen.y)}
  pen.stroke();
  const {x,y}=project(...o.xyz);
  pen.fillStyle=past;pen.beginPath();pen.arc(x,y,3,0,2*Math.PI);pen.fill();
  pen.font='bold 12px monospace';pen.fillText('#'+o.track_id,x+6,y-5);
  if(o.forecast_mm&&Math.hypot(...o.velocity_mm_s)>0){
   const {x:a,y:b}=project(...o.forecast_mm);
   pen.strokeStyle=future;pen.setLineDash([4,3]);pen.beginPath();
   pen.moveTo(x,y);pen.lineTo(a,b);pen.stroke();
   pen.setLineDash([]);pen.beginPath();pen.arc(a,b,4,0,2*Math.PI);pen.stroke();
  }
 }
}
el('traces').onclick=()=>{
 tracing=!tracing;el('traces').setAttribute('aria-pressed',String(tracing));drawTrails();
};
let overlayMs=0;
const render=()=>{
 mat.uniforms.diameter.value=mat.uniforms.stride.value*renderer.domElement.height*camera.projectionMatrix.elements[5]*.86;
 renderer.render(scene,camera);
 const start=performance.now();drawTrails();overlayMs=performance.now()-start;
};
orbit.addEventListener("change",render);
function reset(){
 camera.position.set(90,115,125);
 orbit.target.set(30,-50,-650);
 orbit.update();render();
}
reset();
el("reset").onclick=reset;
new ResizeObserver(()=>{
 camera.aspect=box.clientWidth/box.clientHeight;
 camera.updateProjectionMatrix();
 trail.width=box.clientWidth;trail.height=box.clientHeight;
 renderer.setSize(box.clientWidth,box.clientHeight,false);render();
}).observe(box);
let active=true, mode=0, socket=null,retry,watchdog;
let windowStart=performance.now(),frames=0,fps='--';
function redraw(){
 if(!current)return;
 const {m}=current;
 mat.uniforms.filterMode.value=mode;

 el('hud').textContent=m.kernel.toUpperCase()+'   '+m.counts[mode].toLocaleString()+' pts   '+fps+' FPS   '+m.compute_ms+' ms';
 render();
}
const buttons=[...document.querySelectorAll('[data-mode]')];
for(const b of buttons)b.onclick=()=>{
 mode=Number(b.dataset.mode);
 buttons.forEach(k=>k.setAttribute('aria-pressed',String(k===b)));redraw();
};
el('pause').onclick=()=>{
 active=!active;connect();
 el('pause').textContent=active?'暂停预览':'继续预览';
 el('stats').textContent=active?'重新连接中':'已冻结 · 仅显示最后一帧';
};
function show(m,images,bytes){
 if(m.format!=='z14l2'||bytes.length!==848*480*2/(m.stride*m.stride))throw Error('Invalid raster');
 colorFrame.image=images[0];
 colorFrame.needsUpdate=true;
 current={m};remember(m);
 packed.array.set(bytes);
 packed.clearUpdateRanges();packed.addUpdateRange(0,bytes.length);packed.needsUpdate=true;
 geo.setDrawRange(0,bytes.length/2);
 mat.uniforms.K.value.fromArray(m.k);
 mat.uniforms.stride.value=m.stride;
 const now=performance.now();
 frames++;
 if(now-windowStart>=1000){
  fps=(frames*1000/(now-windowStart)).toFixed(1);frames=0;windowStart=now;
 }
 images.forEach((img,i)=>{
  const ctx=views[i].getContext('2d');
  ctx.drawImage(img,0,0);ctx.lineWidth=3;ctx.font='bold 19px system-ui';
  m.objects.forEach((o,n)=>{
   const [x,y,w,h]=o.box;
   ctx.strokeStyle=ctx.fillStyle=o.xyz?'#b9d51e':'#36e6cd';
   ctx.strokeRect(x,y,w,h);ctx.fillRect(x,y-26,54,26);
   ctx.fillStyle='#14201f';ctx.fillText(String(o.track_id??'–'),x+7,y-6);
  });
 });
 el('stats').textContent='848 × 480　采集 '+m.fps+' 帧/s　深度有效 '+m.valid+'%　候选 '+m.objects.length+' 个';
 el('plane').textContent=m.plane?'内点 '+m.inliers+'%　相机至平面垂距 '+m.plane[3].toFixed(1)+' mm':'未找到可信桌面';
 const cards=[...m.objects,...m.missing].sort((a,b)=>(a.track_id??Infinity)-(b.track_id??Infinity));
 el('objects').replaceChildren(...cards.map(o=>{
  const card=document.createElement('article'),title=document.createElement('b');
  title.textContent=(o.track_id?'#'+o.track_id+' · ':'')+o.name;
  card.append(title);
  const line=text=>{const s=document.createElement('span');s.textContent=text;card.append(s)};
  if(o.missing_ms!=null)line('缺测 '+o.missing_ms+' ms');
  else if(!o.xyz)line('仅 2D');
  else{
   line('相机 '+o.xyz.join(' / ')+' mm · 高 '+o.height+' mm');
   const b=camToBase(o.xyz);
   if(b)line('Base '+b.map(Math.round).join(' / ')+' mm · '+baseLabel);
   if(!o.velocity_mm_s)line('正在估速');
   else{
    line('速度 '+Math.round(Math.hypot(...o.velocity_mm_s))+' mm/s');
    line('+'+m.horizon_ms+' ms  '+o.forecast_mm.map(Math.round).join(' / '));
    if(o.kalman){
     const k=o.kalman;
     if(k.ca_pct){
      line('IMM '+k.engine.toUpperCase()+' · XYZ (%)');
      line(k.ca_pct.join(' / ')+' · 尺度 ×'+k.scale.toFixed(2));
     }
     line('椭球半轴 '+k.radii_mm.map(x=>x.toFixed(1)).join('/')+' mm');
     line(k.total?'椭球命中 '+k.hits+'/'+k.total+' · '+Math.round(100*k.hits/k.total)+'%':'等待核对');
    }
    line(o.error_p90_mm==null?'核对中 '+o.error_samples+'/10':'误差 P90 '+o.error_p90_mm+' mm · '+o.error_samples+' 次');
   }
  }
  return card;
 }));
 redraw();
}
let liveTcpMm=null,liveRpy=[0,0,0],baseLabel='已标定';
function camToBase(xyz){
 if(!liveTcpMm||!xyz||xyz.length<3)return null;
 const [xc,yc,zc]=xyz;
 const px=-0.0878*xc-0.8341*yc-0.5447*zc+110.2203;
 const py= 0.9959*xc-0.0612*yc-0.0669*zc-32.1381;
 const pz= 0.0225*xc-0.5483*yc+0.8360*zc-145.7830;
 const cr=Math.cos(liveRpy[0]),sr=Math.sin(liveRpy[0]);
 const cp=Math.cos(liveRpy[1]),sp=Math.sin(liveRpy[1]);
 const cy=Math.cos(liveRpy[2]),sy=Math.sin(liveRpy[2]);
 const r00=cy*cp,r01=cy*sp*sr-sy*cr,r02=cy*sp*cr+sy*sr;
 const r10=sy*cp,r11=sy*sp*sr+cy*cr,r12=sy*sp*cr-cy*sr;
 const r20=-sp,r21=cp*sr,r22=cp*cr;
 return [
  liveTcpMm[0]+r00*px+r01*py+r02*pz,
  liveTcpMm[1]+r10*px+r11*py+r12*pz,
  liveTcpMm[2]+r20*px+r21*py+r22*pz,
 ];
}
async function pollTcp(){
 try{
  const r=await fetch('/api/state');
  if(!r.ok)return;
  const s=await r.json();
  const p=s.tcp?.xyz||s.tcp?.position_m||s.tcp;
  if(Array.isArray(p)&&p.length>=3)liveTcpMm=[p[0]*1000,p[1]*1000,p[2]*1000];
  if(Array.isArray(s.tcp?.rpy)&&s.tcp.rpy.length>=3)liveRpy=s.tcp.rpy;
 }catch{}
}
pollTcp();setInterval(pollTcp,300);
function connect(){
 clearTimeout(retry);clearTimeout(watchdog);
 socket?.close();socket=null;
 if(!active)return;
 paths.clear();frames=0;windowStart=performance.now();fps='--';
 const ws=new WebSocket('ws://'+location.host+'/stream?compact=true&stride='+el('quality').value);
 socket=ws;
 ws.binaryType='arraybuffer';
 const ages=[];
 function arm(){
  clearTimeout(watchdog);
  watchdog=setTimeout(()=>{if(socket===ws)ws.close()},3500);
 }
 arm();
 ws.onclose=()=>{
  if(socket!==ws)return;
  clearTimeout(watchdog);
  el('stats').textContent='连接中断 · 等待重连';
  retry=setTimeout(connect,500);
 };
 ws.onmessage=async({data:buf})=>{
  if(socket!==ws)return;
  arm();
  if(typeof buf==='string'){
   el('stats').textContent=JSON.parse(buf).detail;
   return;
  }
  try{
   const received=performance.now();
   const n=new DataView(buf).getUint32(0,true)+4;
   const m=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,4,n-4)));
   const images=await Promise.all([[n,m.rgb],[n+m.rgb,m.heat]].map(([a,len])=>createImageBitmap(new Blob([new Uint8Array(buf,a,len)],{type:'image/jpeg'}))));
   try{
    if(ws!==socket||ws.readyState!==WebSocket.OPEN)return;
    const decoded=performance.now();
    show(m,images,new Uint8Array(buf,n+m.rgb+m.heat));
    // Keep the displayed JPEG without tracking overlays. Copy only when requested.
    const rgb = new Uint8Array(buf,n,m.rgb);
    views[0].snapshot = () => new Blob([rgb], {type:'image/jpeg'});
    views[0].displayedAt = Date.now();
    const end=performance.now();
    ws.send(String(m.tick));
    if(m.ack_ms!=null){
     ages.push(m.ack_ms);
     if(ages.length>120)ages.shift();
     const sorted=ages.slice().sort((a,b)=>a-b);
     const pct=q=>sorted[Math.ceil(q*sorted.length)-1];
     el('stats').textContent+='　回执 P50 / P95 '+pct(.5)+' / '+pct(.95)+' ms';
     el('stats').title='Z14L2 '+buf.byteLength+' B | '+'最近 '+ages.length+' 帧 · 主机收到相机帧至绘制提交回执（含往返） | 分析完成时帧龄 '+m.source_ms+' ms | JPEG '+(decoded-received).toFixed(1)+' ms | 轨迹层 '+overlayMs.toFixed(2)+' ms | 提交 '+(end-decoded).toFixed(1)+' ms';
    }
   }finally{images.forEach(img=>img.close())}
  }catch{ws.close()}
 };
}
el('quality').onchange=connect;
window.addEventListener('pagehide',()=>{active=false;connect()});
window.addEventListener('pageshow',e=>{if(e.persisted){active=el('pause').textContent==='暂停预览';connect()}});
for(const c of views)c.onclick=async e=>{
 if(!active||!current)return;
 const b=c.getBoundingClientRect(),x=Math.floor((e.clientX-b.left)*848/b.width),y=Math.floor((e.clientY-b.top)*480/b.height);
 try{
  const r=await fetch('/point?tick='+current.m.tick+'&x='+x+'&y='+y), data=await r.json();
  el('probe').textContent='像素 ('+x+', '+y+')　'+(r.ok?'XYZ　'+data.mm.join(' / ')+' mm':data.detail);
 }catch{el('probe').textContent='测量失败'}
};
connect();
