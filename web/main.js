'use strict';
const $=id=>document.getElementById(id), names={clean:'无防护',paper:'论文基线',multi:'多样例引导'},
 modes={one:'单条复现',custom:'我的录音',study:'验证集复现',full:'全量实验'};
let rows=[], jobs=[], arm='multi',job='history',mode='one',group=[],pick=0,samples=[],ready=false,tab='overview',ctx,player,version=0;
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const option=(v,t)=>'<option value="'+esc(v)+'">'+esc(t)+'</option>';
const key=r=>r.item+'-'+r.seed;
const pct=(n,d)=>d?(100*n/d).toFixed(2)+'%':'—';
const fmt=n=>n==null?'—':n.toFixed(3);
const mean=(arr,k)=>arr.length?arr.reduce((s,r)=>s+r[k],0)/arr.length:null;
const err=e=>{$('notice').hidden=false;$('notice').textContent=e.message||e;};
async function api(path,post=false,body){
 const res=await fetch(path,post?{method:'POST',headers:{'X-VoiceCloak':'1'},body}:{}), data=await res.json();
 if(!res.ok)throw Error(data.error);return data;
}
function page(id){
 tab=id;player?.pause();$('notice').hidden=true;
 document.querySelectorAll('main section').forEach(el=>el.hidden=el.id!==id);
 document.querySelectorAll('nav button').forEach(el=>el.classList.toggle('active',el.dataset.tab===id));
 if(id==='tasks')refresh().catch(err);
 if(id==='newrun')setup().catch(err);
 window.scrollTo(0,0);
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>page(b.dataset.tab));
$('new').onclick=()=>page('newrun');
function stopAudio(){player?.pause();player=null;version++;}
async function show(id){
 const result=await api('/results?job='+encodeURIComponent(id));
 if(!result.length)throw Error('还没有完成的样本');
 job=id;rows=result;page('overview');$('job').value=id;
 $('download').href='/scores.csv?job='+id;
 const arms=['multi','paper','clean'].filter(a=>rows.some(r=>r.arm===a));
 arm=arms[0];$('arms').innerHTML=arms.map(a=>'<button data-a="'+a+'">'+names[a]+'</button>').join('');
 $('arms').querySelectorAll('button').forEach(b=>b.onclick=()=>{arm=b.dataset.a;draw()});
 $('scope').innerHTML=option('all','全部数据')+(id==='history'?option('broad','首批 20 人')+option('late','第二批 10 人'):[...new Set(rows.map(r=>r.dataset))].map(x=>option(x,x)).join(''));
 $('valid').checked=false;$('validLabel').hidden=rows[0].ecapa==null;
 draw();
}
$('job').onchange=e=>show(e.target.value).catch(err);
$('scope').onchange=$('valid').onchange=()=>draw();
function draw(){
 const clean=new Map(rows.filter(r=>r.arm==='clean').map(r=>[key(r),r]));
 const filter=$('scope').value, old=group[pick];
 group=rows.filter(r=>r.arm===arm&&(filter==='all'||filter===r.batch||filter===r.dataset)).filter(r=>{
  const x=clean.get(key(r));return !$('valid').checked||(x.ecapa>=.25&&x.nisqa>=3);
 });
 const n=group.length,success=group.filter(r=>r.dsr).length,custom=rows[0].ecapa==null;
 const selected=new Set(group.map(key));
 const bar=(v,max,label)=>'<div class="meter"><i style="width:'+Math.min(100,Math.max(0,100*v/max))+'%"></i><span>'+label+'</span></div>';
 const columns=['方案','联合成功率','声纹拒绝率','克隆音质 ↓','参考音质 ↑'];
 $('compare').innerHTML=n?'<table><thead><tr>'+columns.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+
 ['clean','paper','multi'].map(a=>{
   const data=rows.filter(x=>x.arm===a&&selected.has(key(x)));
   if(!data.length)return '';
   const rate=k=>custom?'—':bar(k,n,pct(k,n)),quality=k=>bar(mean(data,k),5,fmt(mean(data,k)));
   return '<tr><td>'+names[a]+'</td>'+[rate(data.filter(r=>r.dsr).length),rate(data.filter(r=>r.ecapa<.25).length),quality('nisqa'),quality('input_quality')].map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 }).join('')+'</tbody></table>':'没有符合条件的样本';
 $('arms').querySelectorAll('button').forEach(b=>b.classList.toggle('active',b.dataset.a===arm));
 const detail=$('valid').checked?'已按无防护分数筛选':job==='history'?'每人 3 个种子':'';
 $('meta').textContent=(job==='history'?'历史验证集  /  VCTK':'本机实验  /  '+job)+'　'+new Set(group.map(r=>r.sid)).size+' 个目标　'+n+' 条克隆　'+detail+'　扰动上限 0.002';
 $('stats').innerHTML=[['联合防护成功率',custom?'—':pct(success,n),custom?'未提供注册集':success+' / '+n+' 条同时达标'],
 ['声纹拒绝率',custom?'—':pct(group.filter(r=>r.ecapa<.25).length,n),'声纹余弦 < 0.25'],
 ['克隆音质',fmt(mean(group,'nisqa')),'未保护 '+fmt(mean(group.map(r=>clean.get(key(r))),'nisqa'))+'　越低越好'],
 ['参考录音音质',fmt(mean(group,'input_quality')),'NISQA　越高越好']].map(([a,b,c])=>'<div class="card">'+a+'<strong>'+b+'</strong>'+c+'</div>').join('');
 $('clip').innerHTML=group.map((r,i)=>option(i,r.sid+(r.sid===r.item?'':'  /  #'+r.item)+'  /  '+r.seed)).join('');
 $('table').innerHTML='<table><thead><tr>'+['目标','样本','种子','声纹余弦','克隆音质','参考 SNR','联合判定'].map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+group.map((r,i)=>'<tr data-id="'+i+'"><td>'+esc(r.sid)+'</td><td>'+esc(r.item)+'</td><td>'+r.seed+'</td><td>'+fmt(r.ecapa)+'</td><td>'+fmt(r.nisqa)+'</td><td>'+(r.snr==null?'—':r.snr.toFixed(2)+' dB')+'</td><td class="'+(r.dsr?'good':'')+'">'+(r.dsr==null?'未评测':r.dsr?'✓ 达标':'未达标')+'</td></tr>').join('')+'</tbody></table>';
 $('table').querySelectorAll('tr[data-id]').forEach(t=>t.onclick=()=>{choose(+t.dataset.id);$('players').scrollIntoView({block:'center'})});
 choose(Math.max(0,group.findIndex(r=>old&&key(r)===key(old))));
}
function chart(){
 const n=group.length;
 $('legend').innerHTML='';
 if(!n||group[0].ecapa==null){$('scatter').innerHTML='<div class="empty">'+(n?'自定义录音无独立注册，详见下方音质分。':'没有符合条件的路径')+'</div>';return}
 const col=['#abb5ce','#db873c','#6757d9','#008b7a'],counts=[0,0,0,0];
 const lo=Math.min(-.1,...group.map(r=>r.ecapa)),hi=Math.max(.6,...group.map(r=>r.ecapa)),top=Math.max(5.5,...group.map(r=>r.nisqa));
 const x=v=>48+427*(v-lo)/(hi-lo),y=v=>267-240*v/top;
 let html='<svg viewBox="0 0 500 316" role="img" aria-label="声纹与音质散点图"><text x="4" y="14">NISQA</text><rect x="48" y="'+y(3)+'" width="'+(x(.25)-48)+'" height="'+(267-y(3))+'" fill="#e3f6f1"/>';
 for(let v=0;v<=5;v++)html+='<path stroke="#e3e7f1" d="M48 '+y(v)+'H475"/><text x="24" y="'+(y(v)+4)+'">'+v+'</text>';
 for(const v of [0,.1,.25,.4,.5,.6])html+='<text text-anchor="middle" x="'+x(v)+'" y="285">'+v+'</text>';
 html+='<path fill="none" stroke="#698598" stroke-dasharray="5 4" d="M48 '+y(3)+'H475 M'+x(.25)+' 27V267"/><text x="259" y="310" text-anchor="middle">声纹余弦相似度</text><text x="58" y="256" style="fill:#007f72">联合达标区</text>';
 group.forEach((r,i)=>{const k=(r.ecapa<.25?2:0)+(r.nisqa<3?1:0);counts[k]++;
 html+='<circle data-id="'+i+'" cx="'+x(r.ecapa)+'" cy="'+y(r.nisqa)+'" r="5.2" fill="'+col[k]+'" opacity=".86"><title>'+esc(r.sid)+' / '+r.seed+'　'+fmt(r.ecapa)+'，'+fmt(r.nisqa)+'</title></circle>'});
 html+='<circle cx="'+x(group[pick].ecapa)+'" cy="'+y(group[pick].nisqa)+'" r="9" fill="none" stroke="#242b42" stroke-width="2" pointer-events="none"/></svg>';
 $('scatter').innerHTML=html;
 $('scatter').querySelectorAll('circle[data-id]').forEach(c=>c.onclick=()=>choose(+c.dataset.id));
 $('legend').innerHTML=['均未达标','仅低音质','仅声纹拒绝','联合达标'].map((t,i)=>'<span><i style="background:'+col[i]+'"></i>'+t+' '+counts[i]+'</span>').join('');
}
$('clip').onchange=e=>choose(+e.target.value);
function choose(i){
 stopAudio();pick=i;$('clip').value=i;chart();
 $('table').querySelectorAll('[data-id]').forEach(t=>t.classList.toggle('focus',+t.dataset.id===i));
 const r=group[i];$('players').innerHTML='';$('audioInfo').textContent='';
 if(!r)return;
 $('audioInfo').textContent='最大扰动 '+r.peak.toFixed(6)+'　克隆音质 '+fmt(r.nisqa);
 const alt=arm==='clean'?(rows.some(v=>v.arm==='multi')?'multi':'paper'):arm;
 for(const [label,a,clone] of [['原始参考','clean',false],['保护后参考',alt,false],['未保护克隆','clean',true],['保护后克隆',alt,true]]){
  const url='/audio?'+new URLSearchParams({job,item:r.item,arm:a,seed:clone?r.seed:''});
  track(label+(a==='clean'?'':' · '+names[a]),url,a==='clean',version);
 }
}
async function track(label,url,before,epoch){
 const el=document.createElement('div');el.className='track'+(before?' before':'');
 el.innerHTML='<button aria-label="播放'+label+'">▶</button><div><i>加载中</i><b>'+label+'</b><canvas width="860" height="66"></canvas></div><a aria-label="下载'+label+'" title="下载 WAV" download="'+label+'.wav" href="'+url+'">↓</a>';
 $('players').append(el);
 const canvas=el.querySelector('canvas'),btn=el.querySelector('button'),time=el.querySelector('i');
 try{
 const res=await fetch(url);if(!res.ok)throw Error();
 const buf=await res.arrayBuffer();if(version!==epoch)return;
 ctx??=new AudioContext();const decoded=await ctx.decodeAudioData(buf);
 if(version!==epoch)return;
 const audio=new Audio(url),v=decoded.getChannelData(0),g=canvas.getContext('2d');
 const bars=Array.from({length:215},(_,j)=>{let h=0;for(let k=Math.floor(j*v.length/215);k<(j+1)*v.length/215;k++)h=Math.max(h,Math.abs(v[k]));return h});
 const max=Math.max(.001,...bars);
 function paint(){g.clearRect(0,0,860,66);bars.forEach((val,j)=>{const h=Math.max(3,62*val/max);g.fillStyle=j/215<audio.currentTime/decoded.duration?'#0b8e81':before?'#8396b3':'#6757dc';g.fillRect(j*4,33-h/2,2.6,h)});
 time.textContent=(audio.currentTime||0).toFixed(1)+' / '+decoded.duration.toFixed(1)+' s'}
 paint();audio.ontimeupdate=paint;audio.onpause=()=>btn.textContent='▶';audio.onplay=()=>btn.textContent='Ⅱ';
 btn.onclick=()=>{if(!audio.paused){audio.pause();return}player?.pause();player=audio;audio.play().catch(err)};
 canvas.onclick=e=>{audio.currentTime=e.offsetX/canvas.clientWidth*decoded.duration;paint()};
 }catch{time.textContent='音频未安装';btn.disabled=true;el.querySelector('a').hidden=true}
}
async function checkGPU(){
 $('gpuInfo').textContent='检测中…';
 const cards=await api('/hardware');
 $('gpuInfo').textContent=cards.length?cards.map(c=>c.name+' · 可用 '+(c.free/1024).toFixed(1)+' / '+(c.total/1024).toFixed(1)+' GiB · 利用率 '+c.util+'%').join('，'):'未获取到 NVIDIA 设备信息，运行时将由 PyTorch 检查。';
}
$('gpuRefresh').onclick=()=>checkGPU().catch(err);
try{$('price').value=localStorage.getItem('vcRate')||''}catch{}
$('price').oninput=()=>{try{localStorage.setItem('vcRate',$('price').value)}catch{}};
async function setup(){
 $('error').textContent='';
 checkGPU().catch(err);
 if(!samples.length)samples=await api('/samples');
 $('sample').innerHTML=samples.map(x=>option(x.index,'#'+x.index+'　'+x.dataset+'　'+x.sid+' ← '+x.source+'　'+x.gender)).join('');
 $('sample').value=193;config()
}
function config(){
 document.querySelectorAll('[data-mode]').forEach(el=>el.classList.toggle('selected',el.dataset.mode===mode));
 const full=mode==='full',study=mode==='study',custom=mode==='custom';
 const single=custom||mode==='one';
 if(custom)$('batch').value='serial';
 $('batch').disabled=custom;
 for(const opt of $('batch').options)opt.disabled=single&&Number(opt.value)>1;
 const batch=$('batch').value;
 $('ampLabel').hidden=custom||batch==='serial';
 $('pilotLabel').hidden=single;
 if($('ampLabel').hidden)$('amp').checked=false;
 if(single)$('pilot').checked=false;
 $('strategy').textContent=(batch==='serial'?'逐条执行原计算流程。':batch==='auto'?'先测量 1、2、4、8 条中适合当前显存的批次，选择单位样本耗时最短的配置。':'按所选批量优化，显存不足时自动缩小批次。')+
   (batch==='serial'?'':' 加速会改变浮点计算顺序，生成结果可能有差异。');
 $('upload').hidden=!custom;$('sampleLabel').hidden=full||study;
 $('confirmLabel').hidden=!full;$('sampleLabel').firstChild.nodeValue=custom?'选择同性别源配对（F 女 / M 男）':'配对样本';
 const lines=[['实验范围',modes[mode]],['参考数量',full?'979':study?'30':'1'],['每条种子',full?'42':study?'3 个固定种子':'12011'],['生成克隆数',(full?979:study?90:1)*($('method').value==='both'?3:2)],['优化 / 去噪','50 / 100 步'],['最大扰动','0.002']];
 $('spec').innerHTML=lines.map(([a,b])=>'<div class="row"><span>'+a+'</span><b>'+b+'</b></div>').join('');
 $('cost').textContent=full?'全量实验覆盖两套语料，建议预留 5 GB 结果空间。可暂停并从已完成样本继续。':study?'复用历史两批配对与种子，逐人重新生成保护音频。':'将同时生成保护前后的克隆，在看板上试听并比较。';
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{
 mode=b.dataset.mode;$('confirm').checked=false;
 const large=mode==='full'||mode==='study';
 $('batch').value=large?'auto':'serial';$('cuda').checked=large;$('amp').checked=false;
 $('pilot').checked=false;config()
});
$('batch').onchange=()=>{if($('batch').value!=='serial')$('cuda').checked=true;config()};
$('method').onchange=config;
$('launch').onclick=async()=>{
 if(mode==='full'&&!$('confirm').checked){$('error').textContent='请先确认全量运行安排';return}
 const file=mode==='custom'?$('file').files[0]:undefined;
 if(mode==='custom'&&(!file||file.size>25*1024**2)){ $('error').textContent='请先选择不超过 25 MB 的音频';return }
 $('launch').disabled=true;
 try{
 const idx=Number($('sample').value);
 await api('/start?'+new URLSearchParams({mode,index:idx,method:$('method').value,cuda:+$('cuda').checked,group:samples[idx]?.gender||'F',batch:$('batch').value,amp:+$('amp').checked,pilot:+$('pilot').checked}),true,file);
 page('tasks');setTimeout(()=>refresh().catch(err),600)
 }catch(e){$('error').textContent=e.message}finally{$('launch').disabled=false}
}
function performanceInfo(j){
 const duration=s=>s>=3600?(s/3600).toFixed(2)+' 小时':s>=60?Math.ceil(s/60)+' 分钟':s+' 秒';
 const price=Number($('price').value);
 const items=[j.gpu||j.device,j.batch?'每批 '+j.batch+' 条':'串行',j.amp&&j.batch?'混合精度':'FP32',
   j.peak_mb?'峰值 '+(j.peak_mb/1024).toFixed(2)+' GiB':'',j.seconds_per_sample?j.seconds_per_sample+' 秒 / 条':'',
   j.eta?'预计剩余 '+duration(j.eta):'',j.eta&&price>0?'约 ¥'+(j.eta*price/3600).toFixed(2):''];
 if(j.batch==null){items[1]='';if(!j.device)items[2]=''}
 const stats=items.filter(Boolean).map(x=>'<span>'+esc(x)+'</span>').join('');
 const probes=(j.probes||[]).map(v=>'<span class="'+(v.batch===j.batch?'best':'')+'">'+v.batch+' 条 / 批 · '+(v.error?'显存不足':(v.seconds/4).toFixed(3)+' 秒')+'</span>').join('');
 return '<div class="runtime">'+stats+'</div>'+(probes?'<div class="probes">短测 · 每条每步 '+probes+'</div>':'')+(j.precision_fallback?'<p>检测到非有限梯度，已退回 FP32。</p>':'')+(j.fallback&&!j.precision_fallback?'<p>显存不足，已缩小批次。</p>':'');
}
async function refresh(){
 const data=await api('/jobs');jobs=data.jobs;ready=data.ready;
 $('status').textContent=!ready?'请安装资源包':jobs.some(j=>j.state==='running')?'正在计算':'本地资源就绪';
 $('status').style.color=ready?'':'#ae5d23';
 const list=option('history','历史验证 · 30 人 / 90 条')+jobs.filter(j=>j.done).map(j=>option(j.job,modes[j.mode]+' / '+j.job)).join('');
 if($('job').innerHTML!==list){$('job').innerHTML=list;$('job').value=job}
 if(tab!=='tasks')return;
 $('list').innerHTML=jobs.map(j=>'<article><div class="row"><h2>'+modes[j.mode]+'　'+(names[j.method]||'两种方法')+'</h2><b>'+({done:'已完成',running:'正在运行',paused:'已暂停',error:'运行失败'}[j.state])+'　'+j.done+'/'+j.total+'</b></div><div class="hint">'+esc(j.job)+'　'+esc(j.device||'')+'</div><progress value="'+j.done+'" max="'+j.total+'"></progress><div class="row"><span>'+esc(j.detail)+'</span><div class="tools">'+(j.state==='running'?'<button data-pause="'+esc(j.job)+'">暂停</button>':j.state!=='done'?'<button data-resume="'+esc(j.job)+'">继续运行</button>':'')+(j.done?'<button class="primary" data-show="'+esc(j.job)+'">查看结果</button>':'')+'</div></div></article>').join('')||'<article class="empty">还没有任务，前往「运行实验」开始。</article>';
 $('list').querySelectorAll('progress').forEach((el,i)=>el.insertAdjacentHTML('beforebegin',performanceInfo(jobs[i])));
 $('list').querySelectorAll('[data-show]').forEach(b=>b.onclick=()=>show(b.dataset.show).catch(err));
 $('list').querySelectorAll('[data-pause],[data-resume]').forEach(b=>b.onclick=async()=>{
  b.disabled=true;try{await api(b.dataset.pause?'/pause?job='+b.dataset.pause:'/start?resume='+b.dataset.resume,true);b.textContent='处理中…'}catch(e){err(e)}});
}
$('refresh').onclick=()=>refresh().catch(err);
refresh().then(()=>show('history')).catch(err);setInterval(()=>refresh().catch(err),3500);
