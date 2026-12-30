(() => {
'use strict';
const $=id=>document.getElementById(id), D=JSON.parse($('experiment-data').textContent), g=D.grid, rates=D.rates;
const initial={version:5,experiment:'mixture',di:24,ai:20,wi:g.widths.indexOf(2),ri:24,axis:'change',metric:'total',uncertainty:true};
let state={...initial};try{const saved=JSON.parse(localStorage.getItem('controlled-clustering-v5'));if(saved?.version===5)state={...state,...saved};}catch{}
let timer=null,heatFrame=null,controlNotice='';const colors=()=>{let s=getComputedStyle(document.documentElement);return Object.fromEntries(['fg','muted','line','global','partition','blue','red','over','missing','neutral','soft'].map(k=>[k,s.getPropertyValue('--'+k).trim()]));};
const fmt=(x,n=2)=>Number.isFinite(x)?x.toFixed(n):'—';
const interp=(a,b,t)=>a+(b-a)*t;
function validWidths(){return g.widths.map((_,i)=>i).filter(i=>g.tighten[i][state.di]!==null);}
function normalize(){
 state.di=Math.max(0,Math.min(g.distances.length-1,state.di|0));state.ri=Math.max(0,Math.min(rates.length-1,state.ri|0));state.ai=Math.max(0,Math.min(g.alphas.length-1,state.ai|0));
 if(!['mixture','tighten'].includes(state.experiment))state.experiment='mixture';if(!['change','distance'].includes(state.axis))state.axis='change';
 state.wi=Math.max(0,Math.min(g.widths.length-1,state.wi|0));
 if(state.experiment==='tighten'&&g.tighten[state.wi][state.di]===null){state.wi=g.widths.indexOf(2);controlNotice='Restored an admissible 2-mile side for this center separation.';}
}
function changeDistance(di){if(state.experiment==='tighten'&&g.tighten[state.wi][di]===null){controlNotice=`With side w = ${fmt(g.widths[state.wi],2)} mi, separation must be between ${fmt(Math.max(2,g.widths[state.wi]),2)} and ${fmt(Math.min(18,20-g.widths[state.wi]),2)} mi. Neither parameter was changed.`;return;}state.di=di;}
function changeWidth(wi){if(g.tighten[wi][state.di]===null){controlNotice=`At d = ${fmt(g.distances[state.di],1)} mi, side w must be at most ${fmt(Math.min(g.distances[state.di],20-g.distances[state.di],12),2)} mi. Centers and width were kept unchanged.`;return;}state.wi=wi;}
function caseAt(di=state.di,ci=state.experiment==='mixture'?state.ai:state.wi){const id=g[state.experiment][ci]?.[di];return id==null?null:D.cases[id];}
function columns(){
 if(state.axis==='distance')return g.distances.map((x,di)=>({x,di,ci:state.experiment==='mixture'?state.ai:state.wi,c:caseAt(di)}));
 const indices=state.experiment==='mixture'?g.alphas.map((_,i)=>i):validWidths();
 return indices.map(ci=>({x:state.experiment==='mixture'?g.alphas[ci]:g.widths[ci],di:state.di,ci,c:caseAt(state.di,ci)}));
}
function xlabel(){return state.axis==='distance'?'Cluster-center separation d (miles)':state.experiment==='mixture'?'Cluster mixture weight α':'Cluster side w (miles) · smaller →';}
function total(c,p,ri){const q=c?.queue[p][ri];return Number.isFinite(q)?q+c.tour[p]+(p?180:90)/rates[ri]:null;}
function benefit(c,ri){let a=total(c,0,ri),b=total(c,1,ri);return a===null||b===null?null:a-b;}
function metric(c,p,ri){if(!c)return null;return state.metric==='total'?total(c,p,ri):state.metric==='queue'?c.queue[p][ri]:state.metric==='workload'?rates[ri]*c.tour[p]/480:c.tour[p];}
function metricCI(c,p,ri){return state.metric==='total'?c.totalCI[p][ri]:state.metric==='queue'?c.queueCI[p][ri]:state.metric==='workload'?rates[ri]*c.tourCI[p]/480:c.tourCI[p];}
function save(){try{localStorage.setItem('controlled-clustering-v5',JSON.stringify(state));}catch{}}
function frame(id,right=18){const el=$(id),w=el.clientWidth,h=el.clientHeight,dpr=devicePixelRatio||1;el.width=w*dpr;el.height=h*dpr;let ctx=el.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);ctx.font='12px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';return {el,ctx,w,h,l:56,r:w-right,t:18,b:h-48,c:colors()};}
function text(f,txt,x,y,color=f.c.muted,align='left'){f.ctx.fillStyle=color;f.ctx.textAlign=align;f.ctx.fillText(txt,x,y);}
function segment(f,x1,y1,x2,y2,color,width=1,dash=[]){let c=f.ctx;c.beginPath();c.setLineDash(dash);c.strokeStyle=color;c.lineWidth=width;c.moveTo(x1,y1);c.lineTo(x2,y2);c.stroke();c.setLineDash([]);}
function ticks(min,max,n=5){let span=max-min,raw=span/n,pow=10**Math.floor(Math.log10(raw||1)),r=raw/pow,step=(r<1.5?1:r<3?2:r<7?5:10)*pow;let out=[];for(let x=Math.ceil(min/step)*step;x<=max+1e-9;x+=step)out.push(x);return out;}
function axes(f,xvalues,ymin,ymax,xlab,ylab){
 const xp=i=>f.l+i/Math.max(1,xvalues.length-1)*(f.r-f.l),yp=v=>f.b-(v-ymin)/(ymax-ymin)*(f.b-f.t);
 for(const y of ticks(ymin,ymax)){let py=yp(y);segment(f,f.l,py,f.r,py,f.c.line);text(f,String(Number(y.toFixed(2))),f.l-9,py+4,f.c.muted,'right');}
 const stride=Math.max(1,Math.ceil((xvalues.length-1)/(f.w<500?3:6)));
 let inds=[...new Set([0,...xvalues.map((_,i)=>i).filter(i=>i%stride===0),xvalues.length-1])];if(inds.length>2&&inds.at(-1)-inds.at(-2)<stride*.45)inds.splice(-2,1);
 for(const i of inds){const value=xvalues[i],label=Math.abs(value-Math.round(value))<1e-8?String(Math.round(value)):String(Number(value.toFixed(2)));text(f,label,xp(i),f.b+19,f.c.muted,'center');}
 segment(f,f.l,f.b,f.r,f.b,f.c.line);text(f,xlab,(f.l+f.r)/2,f.h-9,f.c.muted,'center');
 f.ctx.save();f.ctx.translate(14,(f.t+f.b)/2);f.ctx.rotate(-Math.PI/2);text(f,ylab,0,0,f.c.muted,'center');f.ctx.restore();return {xp,yp};
}
function blend(a,b,t){const rgb=h=>{if(h.length===4)h='#'+[...h.slice(1)].map(v=>v+v).join('');return [1,3,5].map(i=>parseInt(h.slice(i,i+2),16));};let x=rgb(a),y=rgb(b);return `rgb(${x.map((v,i)=>Math.round(interp(v,y[i],t))).join(',')})`;}
function path(f,pts,color,width=2,dash=[]){let ctx=f.ctx;ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);let started=false;for(const p of pts){if(!p||!p.every(Number.isFinite)){started=false;continue;}if(started)ctx.lineTo(...p);else{ctx.moveTo(...p);started=true;}}ctx.stroke();ctx.setLineDash([]);pts.forEach((p,i)=>{if(p&&(!pts[i-1])&&(!pts[i+1])){ctx.beginPath();ctx.arc(...p,3,0,2*Math.PI);ctx.fillStyle=color;ctx.fill();}});}
function band(f,upper,lower,color){let ctx=f.ctx;ctx.fillStyle=color;ctx.globalAlpha=.13;let start=0;while(start<upper.length){while(start<upper.length&&(!upper[start]||!lower[start]))start++;let end=start;while(end<upper.length&&upper[end]&&lower[end])end++;if(end>start){ctx.beginPath();ctx.moveTo(...upper[start]);for(let i=start+1;i<end;i++)ctx.lineTo(...upper[i]);for(let i=end-1;i>=start;i--)ctx.lineTo(...lower[i]);ctx.closePath();ctx.fill();}start=end+1;}ctx.globalAlpha=1;}
function pattern(f,x,y,w,h,type,color=f.c.muted){let c=f.ctx;c.save();c.beginPath();c.rect(x,y,w,h);c.clip();c.globalAlpha=.35;c.strokeStyle=color;c.lineWidth=.7;
 if(type==='hatch'){for(let u=x-h;u<x+w+h;u+=8){c.beginPath();c.moveTo(u,y+h);c.lineTo(u+h,y);c.stroke();}}
 else if(type==='dots'){c.fillStyle=color;for(let u=x+Math.min(3,w/2);u<x+w;u+=7)for(let v=y+Math.min(3,h/2);v<y+h;v+=7)c.fillRect(u,v,1,1);}
 else{const u=x+w/2,v=y+h/2;c.beginPath();c.moveTo(u-2,v-2);c.lineTo(u+2,v+2);c.moveTo(u-2,v+2);c.lineTo(u+2,v-2);c.stroke();}c.restore();}
function drawHeat(cols){
 const f=frame('heat',70),ctx=f.ctx;let xp=i=>f.l+i/(cols.length-1)*(f.r-f.l),yp=y=>f.b-(y-2)/26*(f.b-f.t);
 ctx.save();ctx.beginPath();ctx.rect(f.l,f.t,f.r-f.l,f.b-f.t);ctx.clip();
 cols.forEach((col,i)=>{let left=i? (xp(i-1)+xp(i))/2:f.l,right=i===cols.length-1?f.r:(xp(i)+xp(i+1))/2,c=col.c;
  if(!c){ctx.fillStyle=f.c.soft;ctx.fillRect(left,f.t,right-left,f.b-f.t);pattern(f,left,f.t,right-left,f.b-f.t,'hatch');if(i%4===0){ctx.save();ctx.translate((left+right)/2,(f.t+f.b)/2);ctx.rotate(-Math.PI/2);text(f,'Inadmissible geometry',0,0,f.c.muted,'center');ctx.restore();}return;}
  rates.forEach((rate,ri)=>{const top=yp(Math.min(28,rate+.125)),bottom=yp(Math.max(2,rate-.125)),w=right-left,h=bottom-top;let color=f.c.missing,mode='dots';
   if(c){let below=c.capacity.map(v=>rate<v),v=benefit(c,ri);
    if(!below[0]&&!below[1]){color=f.c.over;mode=null;}
    else if(below[0]!==below[1]){color=blend(f.c.neutral,below[1]?f.c.partition:f.c.global,.12);mode='hatch';}
    else if(v!==null){color=blend(f.c.neutral,v>=0?f.c.blue:f.c.red,Math.min(Math.abs(v)/20,1)*.85);mode=state.uncertainty&&c.benefitCI[ri]>=Math.abs(v)&&ri%4===0&&i%2===0?'cross':null;}
   }
   ctx.fillStyle=color;ctx.fillRect(left,top,w+.5,h+.5);if(mode)pattern(f,left,top,w,h,mode);
  });
 });
 // Full zero contours, without assuming a unique or monotone crossing.
 for(let i=0;i<cols.length-1;i++)for(let j=0;j<rates.length-1;j++){
  let vals=[benefit(cols[i].c,j),benefit(cols[i+1].c,j),benefit(cols[i+1].c,j+1),benefit(cols[i].c,j+1)];if(vals.some(v=>v===null))continue;
  let pts=[[xp(i),yp(rates[j])],[xp(i+1),yp(rates[j])],[xp(i+1),yp(rates[j+1])],[xp(i),yp(rates[j+1])]],cuts=[];
  for(let k=0;k<4;k++){let z=(k+1)%4;if((vals[k]<=0&&vals[z]>0)||(vals[k]>0&&vals[z]<=0)){let t=-vals[k]/(vals[z]-vals[k]);cuts.push([interp(pts[k][0],pts[z][0],t),interp(pts[k][1],pts[z][1],t)]);}}
  for(let k=0;k+1<cuts.length;k+=2)segment(f,...cuts[k],...cuts[k+1],f.c.fg,1.7);
 }
 // A single admissible column still has an estimable vertical zero crossing.
 cols.forEach((col,i)=>{if(!col.c||cols[i-1]?.c||cols[i+1]?.c)return;for(let j=0;j<rates.length-1;j++){let a=benefit(col.c,j),b=benefit(col.c,j+1);if(a!==null&&b!==null&&a!==b&&((a<=0&&b>=0)||(a>=0&&b<=0))){let y=yp(interp(rates[j],rates[j+1],-a/(b-a)));ctx.beginPath();ctx.arc(xp(i),y,3,0,Math.PI*2);ctx.fillStyle=f.c.fg;ctx.fill();}}});
 for(let p=0;p<2;p++){let color=p?f.c.partition:f.c.global;band(f,cols.map((z,i)=>z.c?[xp(i),yp(z.c.capacityHi[p])]:null),cols.map((z,i)=>z.c?[xp(i),yp(z.c.capacityLo[p])]:null),color);path(f,cols.map((z,i)=>z.c?[xp(i),yp(z.c.capacity[p])]:null),color,2.4,p?[5,3]:[]);}
 ctx.restore();axes(f,cols.map(z=>z.x),2,28,xlabel(),'Regional arrivals λ (passengers / hour)');
 let si=cols.findIndex(z=>z.di===state.di&&z.ci===(state.experiment==='mixture'?state.ai:state.wi));if(si>=0){let x=xp(si),y=yp(rates[state.ri]);segment(f,x,f.t,x,f.b,f.c.muted,.8,[3,4]);ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fillStyle=f.c.neutral;ctx.fill();ctx.strokeStyle=f.c.fg;ctx.lineWidth=1.5;ctx.stroke();}
 const bx=f.r+20,by=f.t+25,bh=f.b-f.t-50;for(let y=0;y<bh;y++){let val=20-40*y/bh;ctx.fillStyle=blend(f.c.neutral,val>=0?f.c.blue:f.c.red,Math.abs(val)/20*.85);ctx.fillRect(bx,by+y,10,1.5);}for(let val of [20,0,-20])text(f,(val===20?'+': '')+val,bx+15,by+(20-val)/40*bh+4);text(f,'min',bx,by-10);heatFrame={f,cols,xp,yp};
 $('heat').setAttribute('aria-label',`Full-time benefit versus ${xlabel()} and arrival rate. Selected: ${$('selection').textContent}`);
}
function drawTrend(cols){
 const f=frame('trend'),values=cols.flatMap(z=>[0,1].map(p=>metric(z.c,p,state.ri))).filter(Number.isFinite),allUpper=cols.flatMap(z=>z.c?[0,1].map(p=>{let v=metric(z.c,p,state.ri);return v===null?null:v+(metricCI(z.c,p,state.ri)||0);}):[]).filter(Number.isFinite);
 let max=Math.max(1,...allUpper)*1.08,unit=state.metric==='workload'?'Fleet utilization ρ':state.metric==='tour'?'Miles / tour':'Minutes / passenger';
 const {xp,yp}=axes(f,cols.map(z=>z.x),0,max,xlabel(),unit);
 f.ctx.save();f.ctx.beginPath();f.ctx.rect(f.l,f.t,f.r-f.l,f.b-f.t);f.ctx.clip();
 for(let p=0;p<2;p++){let color=p?f.c.partition:f.c.global;const pts=cols.map((z,i)=>{let v=metric(z.c,p,state.ri);return v===null?null:[xp(i),yp(v)];});
 band(f,cols.map((z,i)=>{let v=metric(z.c,p,state.ri);return v===null?null:[xp(i),yp(v+(metricCI(z.c,p,state.ri)||0))];}),cols.map((z,i)=>{let v=metric(z.c,p,state.ri);return v===null?null:[xp(i),yp(Math.max(0,v-(metricCI(z.c,p,state.ri)||0)))];}),color);path(f,pts,color,2.2,p?[5,3]:[]);}
 if(state.metric==='workload')segment(f,f.l,yp(1),f.r,yp(1),f.c.fg,1,[3,3]);f.ctx.restore();if(!values.length)text(f,'No finite estimates at this arrival rate',(f.l+f.r)/2,(f.t+f.b)/2,f.c.muted,'center');
}
function drawMap(c){
 const f=frame('map'),ctx=f.ctx,scale=Math.min((f.w-55)/22,(f.h-45)/20),ox=f.w/2,oy=(f.h+16*scale-30)/2;
 const X=x=>ox+x*scale,Y=y=>oy-y*scale,alpha=state.experiment==='mixture'?g.alphas[state.ai]:1,w=state.experiment==='mixture'?2:g.widths[state.wi],d=g.distances[state.di];
 ctx.fillStyle=blend(f.c.neutral,f.c.blue,.12*(1-alpha));ctx.fillRect(X(-10),Y(16),20*scale,12*scale);
 ctx.strokeStyle=f.c.line;ctx.strokeRect(X(-10),Y(16),20*scale,12*scale);
 if(alpha>0){ctx.fillStyle=blend(f.c.neutral,f.c.blue,.1+.5*alpha);for(const cx of [-d/2,d/2]){ctx.fillRect(X(cx-w/2),Y(10+w/2),w*scale,w*scale);ctx.beginPath();ctx.arc(X(cx),Y(10),2.5,0,Math.PI*2);ctx.fillStyle=f.c.fg;ctx.fill();ctx.fillStyle=blend(f.c.neutral,f.c.blue,.1+.5*alpha);}}
 segment(f,X(0),Y(4),X(0),Y(16),f.c.muted,1,[4,4]);ctx.beginPath();ctx.arc(X(0),Y(0),4,0,Math.PI*2);ctx.fillStyle=f.c.fg;ctx.fill();text(f,'Depot (0, 0)',X(0)+9,Y(0)+4,f.c.fg);text(f,'x < 0',X(-5),Y(16)-8,f.c.muted,'center');text(f,'x ≥ 0',X(5),Y(16)-8,f.c.muted,'center');text(f,'20 × 12 mile fixed region',ox,Y(4)+19,f.c.muted,'center');
 if(alpha>0){const yy=Y(17.3);segment(f,X(-d/2),yy,X(d/2),yy,f.c.fg);for(const xx of [-d/2,d/2])segment(f,X(xx),yy-3,X(xx),yy+3,f.c.fg);text(f,`d = ${fmt(d,1)} mi`,ox,yy-7,f.c.fg,'center');}
 $('geometry-text').textContent=`Cluster centers: (${fmt(-d/2,1)}, 10) and (${fmt(d/2,1)}, 10) mi. Side: ${fmt(w,2)} mi. Geographic conditional-mean gap: ${fmt(c.districtMeanGap)} mi. Mean depot distance: ${fmt(c.radius)} mi. Each district carries 50% of demand.`;
}
function selected(c){let ri=state.ri,rate=rates[ri],v=benefit(c,ri),ci=c.benefitCI[ri],sg=rate<c.capacity[0],sp=rate<c.capacity[1];
 let msg;if(!sg&&!sp)msg='Both policies are overloaded; no finite steady-state passenger-time comparison.';else if(sg!==sp)msg=`Only ${sp?'partition':'global'} is below estimated capacity; the other has no finite steady-state mean.`;else if(v===null)msg='Both policies are below capacity, but this point is beyond the measured queue range.';else msg=`${v>=0?'Partition':'Global'} saves ${fmt(Math.abs(v))} min / passenger. Paired benefit: ${fmt(v)} ± ${fmt(ci)} min (95% CI)${Math.abs(v)<=ci?' · winner unresolved':''}.`;
 $('selection').textContent=`λ = ${fmt(rate,2)} /h · ${msg}`;
 const vals=[['Batch formation (min)',90/rate,180/rate],['Wait for a free vehicle (min)',...c.queue.map(a=>a[ri])],['Ride until drop-off (min)',...c.tour],['Full passenger time (min)',total(c,0,ri),total(c,1,ri)],['Vehicle tour length (miles)',...c.tour],['Fleet utilization ρ',...c.tour.map(v=>rate*v/480)],['Capacity (passengers / hour)',...c.capacity]];
 $('decomposition').innerHTML=vals.map(([label,a,b],i)=>`<tr><td>${label}</td><td>${fmt(a)}${i===3&&Number.isFinite(a)?' ± '+fmt(c.totalCI[0][ri]):''}</td><td>${fmt(b)}${i===3&&Number.isFinite(b)?' ± '+fmt(c.totalCI[1][ri]):''}</td><td>${Number.isFinite(a)&&Number.isFinite(b)?fmt(a-b):'—'}</td></tr>`).join('');
 $('capacity-text').textContent=`Capacity 95% intervals: global [${fmt(c.capacityLo[0])}, ${fmt(c.capacityHi[0])}] /h; partition [${fmt(c.capacityLo[1])}, ${fmt(c.capacityHi[1])}] /h. A dash means unavailable, never zero.`;
}
function drawLoad(c){
 if(!$('load-panel').open)return;
 const f=frame('load'),series=[0,1].map(p=>{let rows=rates.map((r,i)=>({x:r,y:total(c,p,i),ci:c.totalCI[p][i]})).filter(z=>z.y!==null&&z.x<c.tailRates[p][0]);return rows.concat(c.tailRates[p].map((x,i)=>({x,y:c.tailTotal[p][i],ci:c.tailTotalCI[p][i]})));});
 let xmax=Math.max(...c.capacity)*1.02,ymax=Math.max(...series.flatMap(a=>a.map(z=>z.y+z.ci)))*1.05;
 const {yp}=axes(f,[2,xmax],0,ymax,'Regional arrivals λ (passengers / hour)','Full passenger time (minutes)');const xp=x=>f.l+(x-2)/(xmax-2)*(f.r-f.l);
 // Replace sparse x tick labels with evenly spaced load ticks.
 f.ctx.clearRect(f.l-15,f.b+4,f.r-f.l+35,20);for(let x of ticks(2,xmax,5))text(f,fmt(x,0),xp(x),f.b+19,f.c.muted,'center');
 for(let p=0;p<2;p++){let color=p?f.c.partition:f.c.global,a=series[p];band(f,a.map(z=>[xp(z.x),yp(z.y+z.ci)]),a.map(z=>[xp(z.x),yp(Math.max(0,z.y-z.ci))]),color);path(f,a.map(z=>[xp(z.x),yp(z.y)]),color,2.2,p?[5,3]:[]);segment(f,xp(c.capacity[p]),f.t,xp(c.capacity[p]),f.b,color,1,[4,4]);for(let z of a.slice(-3)){f.ctx.beginPath();f.ctx.arc(xp(z.x),yp(z.y),3,0,Math.PI*2);f.ctx.fillStyle=color;f.ctx.fill();}}
}
function render(){
 normalize();$('experiment').value=state.experiment;$('axis').value=state.axis;
 $('distance').min=0;
 $('distance').max=g.distances.length-1;
 $('distance').value=state.di;$('arrival').value=state.ri;$('line-metric').value=state.metric;$('uncertainty').checked=state.uncertainty;
 $('distance-value').textContent=fmt(g.distances[state.di],1)+' miles';$('arrival-value').textContent=fmt(rates[state.ri],2)+' / hour';
 $('change').max=state.experiment==='mixture'?g.alphas.length-1:g.widths.length-1;$('change').value=state.experiment==='mixture'?state.ai:state.wi;
 $('change-label').textContent=state.experiment==='mixture'?'Cluster mixture weight α':'Cluster side w';$('change-value').textContent=state.experiment==='mixture'?fmt(g.alphas[state.ai],3):fmt(g.widths[state.wi],2)+' miles';
 $('experiment-caption').textContent=state.experiment==='mixture'?'Uniform baseline → increasing mass in two fixed 2-mile-side clusters. Centers and cluster width are fixed; the total geographic distribution changes.':`Pure contraction at fixed centers. Slider scales stay fixed. At d = ${fmt(g.distances[state.di],1)} mi, admissible side: 0.50–${fmt(Math.min(g.distances[state.di],20-g.distances[state.di],12),2)} mi. Invalid combinations leave both parameters unchanged.`;
 $('control-notice').textContent=controlNotice;$('control-notice').classList.toggle('hidden',!controlNotice);
 const c=caseAt(),cols=columns();selected(c);drawHeat(cols);drawMap(c);drawTrend(cols);drawLoad(c);
 $('validation-text').textContent=D.validation?D.validation.summary:'Independent geometry checks passed. Finite-run uncertainty is shown; near-capacity intervals do not rule out all warm-up bias.';
}
function update(f){try{controlNotice='';f();render();save();}catch(e){$('error').classList.remove('hidden');$('error').textContent='Unable to render this state: '+e.message;console.error(e);}}
$('experiment').addEventListener('change',e=>update(()=>{state.experiment=e.target.value;}));$('axis').addEventListener('change',e=>update(()=>state.axis=e.target.value));$('distance').addEventListener('input',e=>update(()=>changeDistance(+e.target.value)));$('arrival').addEventListener('input',e=>update(()=>state.ri=+e.target.value));$('change').addEventListener('input',e=>update(()=>{if(state.experiment==='mixture')state.ai=+e.target.value;else changeWidth(+e.target.value);}));$('line-metric').addEventListener('change',e=>update(()=>state.metric=e.target.value));$('uncertainty').addEventListener('change',e=>update(()=>state.uncertainty=e.target.checked));
$('uniform').addEventListener('click',()=>update(()=>{state.experiment='mixture';state.ai=0;}));
$('play').addEventListener('click',()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='Play demand change';return;}$('play').textContent='Pause';timer=setInterval(()=>update(()=>{if(state.experiment==='mixture')state.ai=(state.ai+1)%g.alphas.length;else{let v=validWidths();state.wi=v[(v.indexOf(state.wi)+1)%v.length];}}),650);});
$('heat').addEventListener('click',e=>{const {f,cols}=heatFrame,r=$('heat').getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;if(x<f.l||x>f.r||y<f.t||y>f.b)return;let i=Math.round((x-f.l)/(f.r-f.l)*(cols.length-1)),ri=Math.round(((f.b-y)/(f.b-f.t)*26)/.25);if(!cols[i].c)return;update(()=>{state.di=cols[i].di;state.ri=Math.min(rates.length-1,Math.max(0,ri));if(state.experiment==='mixture')state.ai=cols[i].ci;else state.wi=cols[i].ci;});});
$('load-panel').addEventListener('toggle',()=>drawLoad(caseAt()));let resize;window.addEventListener('resize',()=>{clearTimeout(resize);resize=setTimeout(render,100);});matchMedia('(prefers-color-scheme: dark)').addEventListener('change',render);
window.addEventListener('error',e=>{$('error').classList.remove('hidden');$('error').textContent=e.message;});
render();
})();
