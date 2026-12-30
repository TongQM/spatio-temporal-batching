#!/usr/bin/env python3
"""Interactive HTML: cost, provider and rider cost, waits, ride, worst-off rider and
fleet against the arrival rate, by region, demand pattern and fleet cap.

Designs follow regime_data.design: under a cap each service keeps its priced-fleet
design (system-cost choice) if its fleet fits, otherwise its fleet-budget design
(shortest mean trip with at most B vehicles).  Both are chosen on validation days;
every number is the mean over the 20 shared test batches.

Measures (per rider unless noted):
  cost        system cost, $ per rider
  provider    vehicles + km, $ per rider
  rider_cost  rider time at $19.60/h, $ per rider
  wait        wait before the ride starts: at the depot until dispatch (ours), for a
              vehicle (on-demand), at the stop (fixed routes)
  ride        time on board
  trip        wait + ride + walk
  worst       day-worst trip: the longest trip of any rider on a test day, averaged
              over the test days
  fleet       vehicles the design runs

Views: charts (one measure, rows = caps), phase strips (best service on every
measure along the arrival rate; paler = tie, paired 95% interval), table.

Writes a single self-contained HTML file (no external scripts).

Usage: python scripts/plots/regime_capped_dashboard.py [--out results/regime_fine/regime_dashboard.html]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regime_data import REGIONS, SERVICES, load_cells, design, per_batch, best  # noqa: E402

THETAS = (1.0, 0.0)
MEASURES = ("cost", "provider", "rider_cost", "wait", "ride", "walk", "trip", "worst", "fleet", "km")
STRIP_MEASURES = ("cost", "provider", "rider_cost", "wait", "ride", "trip", "worst", "fleet")


def build():
    out = {"budgets": None, "regions": []}
    for key, name, area in REGIONS:
        reg = {"key": key, "name": name, "area": area, "byTheta": {}}
        for th in THETAS:
            cells = load_cells(key, th)
            if not cells:
                continue
            budgets = cells[next(iter(cells))]["budgets"]
            out["budgets"] = budgets
            per_L = {}
            for L, c in cells.items():
                per_cap = {}
                for cap in [None] + budgets:
                    vals, row = {}, {}
                    for k in SERVICES:
                        batches, src = design(c, k, cap)
                        v = per_batch(batches, L)
                        vals[k] = v
                        row[k] = {m: round(float(v[m].mean()), 4) for m in MEASURES}
                        row[k]["src"] = src
                    win = {}
                    for m in STRIP_MEASURES:
                        w, tie, ru = best(vals, m)
                        win[m] = [w, int(tie), ru]
                    row["win"] = win
                    per_cap["none" if cap is None else str(cap)] = row
                per_L[f"{L:g}"] = per_cap
            reg["byTheta"][f"{th:g}"] = {"lambdas": [float(L) for L in cells], "cells": per_L}
        out["regions"].append(reg)
    return out


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Service Regimes by Fleet Cap</title>
<style>
:root{--bg:#ffffff;--surface:#ffffff;--ink:#1d1d1f;--ink2:#424245;--muted:#6e6e73;--grid:#e8e8ed;--axis:#c7c7cc;
--chip:#f2f2f7;--chipOn:#1d1d1f;--chipOnInk:#fff;--ours:#0071e3;--od:#48484a;--fr:#e8590c;--tip:#ffffff;--tipBorder:#d2d2d7;--none:#f4f4f6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#111113;--surface:#111113;--ink:#f5f5f7;--ink2:#d2d2d7;
--muted:#98989d;--grid:#2c2c2e;--axis:#48484a;--chip:#1c1c1e;--chipOn:#f5f5f7;--chipOnInk:#111113;--ours:#3d9bff;--od:#b8b8bd;
--fr:#ff8a3d;--tip:#1c1c1e;--tipBorder:#3a3a3c;--none:#1c1c1e}}
:root[data-theme="dark"]{--bg:#111113;--surface:#111113;--ink:#f5f5f7;--ink2:#d2d2d7;--muted:#98989d;--grid:#2c2c2e;--axis:#48484a;
--chip:#1c1c1e;--chipOn:#f5f5f7;--chipOnInk:#111113;--ours:#3d9bff;--od:#b8b8bd;--fr:#ff8a3d;--tip:#1c1c1e;--tipBorder:#3a3a3c;--none:#1c1c1e}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue",Arial,sans-serif}
main{max-width:1400px;margin:0 auto;padding:28px 24px 48px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}
.sub{color:var(--muted);margin:0 0 20px;max-width:900px}
.controls{display:flex;flex-wrap:wrap;gap:16px 28px;align-items:flex-start;margin-bottom:14px}
.group{display:flex;flex-direction:column;gap:6px}
.group label.h{font-size:12px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{border:0;background:var(--chip);color:var(--ink);padding:6px 12px;border-radius:999px;font:inherit;font-size:13px;cursor:pointer}
.chip[aria-pressed="true"]{background:var(--chipOn);color:var(--chipOnInk)}
.chip[disabled]{opacity:.45;cursor:default}
.legend{display:flex;flex-wrap:wrap;gap:16px;align-items:center;margin:4px 0 12px;color:var(--ink2);font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{display:inline-block;width:16px;height:10px;border-radius:2px}
.grid{display:grid;grid-template-columns:120px repeat(4,minmax(0,1fr));gap:6px 14px;align-items:stretch}
.colhead{font-weight:700;font-size:17px;padding-left:44px}
.grid.strips .colhead{padding-left:86px}
.colhead small{display:block;font-weight:400;font-size:12px;color:var(--muted)}
.rowhead{display:flex;align-items:center;font-weight:600;font-size:13px;color:var(--ink2)}
svg{width:100%;height:auto;display:block;overflow:visible}
.empty{color:var(--muted);font-size:12px;padding:40px 0 0 44px}
.note{color:var(--muted);font-size:12px;margin-top:18px;max-width:1100px}
#tip{position:fixed;pointer-events:none;background:var(--tip);border:1px solid var(--tipBorder);border-radius:10px;padding:10px 12px;
font-size:12.5px;box-shadow:0 6px 24px rgba(0,0,0,.12);display:none;z-index:9;min-width:240px}
#tip table{border-collapse:collapse;width:100%}#tip td{padding:1px 6px 1px 0;white-space:nowrap}#tip td.n{text-align:right;font-variant-numeric:tabular-nums}
#tip .t{font-weight:700;margin-bottom:4px}
.tablewrap{overflow-x:auto;margin-top:18px;display:none}
table.data{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}
table.data th,table.data td{border-bottom:1px solid var(--grid);padding:4px 10px;text-align:right}
table.data th:first-child,table.data td:first-child,table.data th:nth-child(2),table.data td:nth-child(2){text-align:left}
@media (max-width:900px){.grid{grid-template-columns:1fr}.rowhead{margin-top:10px}.colhead{display:none}.mobile-reg{display:block!important}}
.mobile-reg{display:none;font-weight:700;font-size:13px;margin:6px 0 0 44px}
</style></head><body><main>
<h1>Service regimes by fleet cap</h1>
<p class="sub">Our design, fully on-demand and fixed routes across four Pennsylvania footprints, as the arrival rate grows.
Each row gives every service the same maximum number of vehicles. Hover a panel for all measures at that arrival rate.</p>
<div class="controls">
  <div class="group"><label class="h">Demand</label><div class="chips" id="theta"></div></div>
  <div class="group"><label class="h">View</label><div class="chips" id="view"></div></div>
  <div class="group" id="metricGroup"><label class="h">Measure</label><div class="chips" id="metric"></div></div>
  <div class="group"><label class="h">Fleet caps (rows)</label><div class="chips" id="caps"></div></div>
</div>
<div class="legend" id="legend"></div>
<div class="grid" id="grid"></div>
<div class="tablewrap" id="tablewrap"></div>
<p class="note" id="note"></p>
<div id="tip" role="status"></div>
</main>
<script>
const DATA = __DATA__;
const SERV = [{k:"ours",name:"Our design",short:"Ours",shape:"circle"},{k:"od",name:"Fully on-demand",short:"On-demand",shape:"tri"},
              {k:"fr",name:"Fixed routes",short:"Fixed",shape:"square"}];
const M = {
 cost:{name:"System cost",unit:"$ per rider",fmt:v=>"$"+v.toFixed(2),lo:5,hi:100,log:true,ticks:[5,10,20,50,100],tf:v=>"$"+v},
 provider:{name:"Provider cost",unit:"$ per rider",fmt:v=>"$"+v.toFixed(2),lo:2,hi:100,log:true,ticks:[2,5,10,20,50,100],tf:v=>"$"+v},
 rider_cost:{name:"Rider time cost",unit:"$ per rider",fmt:v=>"$"+v.toFixed(2),lo:0.5,hi:100,log:true,ticks:[1,3,10,30,100],tf:v=>"$"+v},
 wait:{name:"Mean wait before ride",unit:"min",fmt:v=>v.toFixed(1)+" min",lo:0.5,hi:240,log:true,ticks:[1,3,10,30,100],tf:v=>v},
 ride:{name:"Mean time on board",unit:"min",fmt:v=>v.toFixed(1)+" min",lo:0,hi:40,log:false,ticks:[0,10,20,30,40],tf:v=>v},
 trip:{name:"Mean total trip",unit:"min",fmt:v=>v.toFixed(1)+" min",lo:2,hi:240,log:true,ticks:[3,10,30,100],tf:v=>v},
 worst:{name:"Worst-off rider",unit:"min, day-worst trip",fmt:v=>v.toFixed(0)+" min",lo:5,hi:600,log:true,ticks:[10,30,100,300],tf:v=>v},
 fleet:{name:"Vehicles used",unit:"vehicles",fmt:v=>v.toFixed(0),lo:1,hi:80,log:true,ticks:[1,2,5,10,20,50],tf:v=>v},
};
const CHART_M = ["cost","provider","rider_cost","wait","ride","trip","worst","fleet"];
const STRIP_M = ["cost","provider","rider_cost","wait","ride","trip","worst","fleet"];
const STRIP_NAME = {cost:"System cost",provider:"Provider cost",rider_cost:"Rider time cost",wait:"Wait",ride:"Time on board",
                    trip:"Total trip",worst:"Worst-off rider",fleet:"Vehicles used"};
const OVER = 120, LTICKS=[2,5,10,20,50,100,200,400];
const THETAS=[{v:"1",label:"As it is (population-weighted)"},{v:"0",label:"Dispersed (even per km²)"}];
const CAP_OPTIONS = ["none"].concat(DATA.budgets.map(String));
const state = {metric:"cost", caps:["none","20","10","5"], view:"chart", theta:"1"};
try{const s=JSON.parse(localStorage.getItem("regimeDash2")||"null"); if(s){Object.assign(state,s);}}catch(e){}
const save=()=>{try{localStorage.setItem("regimeDash2",JSON.stringify(state))}catch(e){}};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const capLabel=c=>c==="none"?"No cap":"≤ "+c+" vehicles";
const NS="http://www.w3.org/2000/svg";
const lx=(W,P)=>v=>P.l+(Math.log(v)-Math.log(1.6))/(Math.log(520)-Math.log(1.6))*(W-P.l-P.r);
function mix(hex,a){const c=hex.replace("#","");const n=[0,2,4].map(i=>parseInt(c.substr(i,2),16));const bg=css("--surface").replace("#","");
  const b=[0,2,4].map(i=>parseInt(bg.substr(i,2),16));return "rgb("+n.map((x,i)=>Math.round(b[i]+(x-b[i])*a)).join(",")+")";}

function chips(el, opts, isOn, onClick){
  el.innerHTML="";
  opts.forEach(o=>{const b=document.createElement("button");b.className="chip";b.textContent=o.label;
    b.setAttribute("aria-pressed",isOn(o.v)?"true":"false");if(o.disabled)b.disabled=true;b.onclick=()=>onClick(o.v);el.appendChild(b);});
}
function renderControls(){
  chips(document.getElementById("theta"), THETAS.map(t=>({...t,disabled:!DATA.regions.some(r=>r.byTheta[t.v])})), v=>v===state.theta,
        v=>{state.theta=v;save();render();});
  chips(document.getElementById("view"), [{v:"chart",label:"Charts"},{v:"strips",label:"Phase strips"},{v:"table",label:"Table"}], v=>v===state.view,
        v=>{state.view=v;save();render();});
  document.getElementById("metricGroup").style.display=state.view==="strips"?"none":"flex";
  chips(document.getElementById("metric"), CHART_M.map(k=>({v:k,label:M[k].name})), v=>v===state.metric,
        v=>{state.metric=v;save();render();});
  chips(document.getElementById("caps"), CAP_OPTIONS.map(c=>({v:c,label:c==="none"?"No cap":c})), v=>state.caps.includes(v),
        v=>{const i=state.caps.indexOf(v); if(i>=0){ if(state.caps.length>1) state.caps.splice(i,1);} else state.caps.push(v);
            state.caps.sort((a,b)=>(a==="none"?-1:b==="none"?1:(+b)-(+a))); save(); render();});
}
function shape(s,x,y,r,fill,stroke){
  let e;
  if(s==="circle"){e=document.createElementNS(NS,"circle");e.setAttribute("cx",x);e.setAttribute("cy",y);e.setAttribute("r",r);}
  else if(s==="square"){e=document.createElementNS(NS,"rect");e.setAttribute("x",x-r*.9);e.setAttribute("y",y-r*.9);e.setAttribute("width",r*1.8);e.setAttribute("height",r*1.8);e.setAttribute("rx",1.5);}
  else {e=document.createElementNS(NS,"path");const h=r*1.15;e.setAttribute("d",`M${x-h},${y-h*.75}L${x+h},${y-h*.75}L${x},${y+h}Z`);}
  e.setAttribute("fill",fill);e.setAttribute("stroke",stroke);e.setAttribute("stroke-width",1.6);return e;
}
function renderLegend(){
  const el=document.getElementById("legend");el.innerHTML="";
  if(state.view==="strips"){
    SERV.forEach(s=>{const sp=document.createElement("span");sp.innerHTML=`<i class="sw" style="background:var(--${s.k})"></i>${s.name} best`;el.appendChild(sp);});
    const t=document.createElement("span");t.innerHTML=`<i class="sw" style="background:${mix(css("--ours"),.42)}"></i>Paler: tie with runner-up (paired 95% interval)`;el.appendChild(t);
    const o=document.createElement("span");o.innerHTML=`<i class="sw" style="border:1px solid var(--axis)"></i>×: winner's mean trip over ${OVER} min`;el.appendChild(o);
    return;}
  SERV.forEach(s=>{const sp=document.createElement("span");const sv=document.createElementNS(NS,"svg");
    sv.setAttribute("width",30);sv.setAttribute("height",12);sv.style.width="30px";
    const l=document.createElementNS(NS,"line");l.setAttribute("x1",0);l.setAttribute("x2",30);l.setAttribute("y1",6);l.setAttribute("y2",6);
    l.setAttribute("stroke",css("--"+s.k));l.setAttribute("stroke-width",2);sv.appendChild(l);sv.appendChild(shape(s.shape,15,6,4,css("--"+s.k),css("--surface")));
    sp.appendChild(sv);sp.appendChild(document.createTextNode(s.name));el.appendChild(sp);});
  const h=document.createElement("span");const sv=document.createElementNS(NS,"svg");sv.setAttribute("width",14);sv.setAttribute("height",12);sv.style.width="14px";
  sv.appendChild(shape("circle",7,6,4,css("--surface"),css("--muted")));h.appendChild(sv);
  h.appendChild(document.createTextNode("Hollow: mean trip over "+OVER+" min (service does not keep up)"));el.appendChild(h);
}
function regData(reg){return reg.byTheta[state.theta];}
function hover(svg,W,P,Ls,reg,cap,H){
  const X=lx(W,P);
  const add=(tag,at)=>{const e=document.createElementNS(NS,tag);for(const k in at)e.setAttribute(k,at[k]);svg.appendChild(e);return e;};
  const hit=add("rect",{x:P.l,y:P.t,width:W-P.l-P.r,height:H-P.t-P.b,fill:"transparent"});
  const guide=add("line",{y1:P.t,y2:H-P.b,stroke:css("--axis"),"stroke-width":1,visibility:"hidden","pointer-events":"none"});
  hit.addEventListener("mousemove",ev=>{
    const r=svg.getBoundingClientRect();const x=(ev.clientX-r.left)*W/r.width;
    let b=Ls[0];Ls.forEach(L=>{if(Math.abs(X(L)-x)<Math.abs(X(b)-x))b=L;});
    guide.setAttribute("x1",X(b));guide.setAttribute("x2",X(b));guide.setAttribute("visibility","visible");showTip(ev,reg,cap,b);});
  hit.addEventListener("mouseleave",()=>{guide.setAttribute("visibility","hidden");hideTip();});
}
function axisX(svg,W,H,P){const X=lx(W,P);
  LTICKS.forEach(t=>{const tx=document.createElementNS(NS,"text");tx.setAttribute("x",X(t));tx.setAttribute("y",H-P.b+14);tx.setAttribute("text-anchor","middle");
    tx.setAttribute("font-size",10);tx.setAttribute("fill",css("--muted"));tx.textContent=t;svg.appendChild(tx);});}
function chartPanel(reg, cap, m){
  const D=regData(reg); if(!D) return null;
  const W=320,H=190,P={l:44,r:8,t:8,b:26};
  const svg=document.createElementNS(NS,"svg");svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
  svg.setAttribute("role","img");svg.setAttribute("aria-label",`${m.name}, ${reg.name}, ${capLabel(cap)}`);
  const X=lx(W,P), clamp=v=>Math.min(Math.max(v,m.lo),m.hi);
  const ly=v=>{v=clamp(v); const f=m.log?(Math.log(v)-Math.log(m.lo))/(Math.log(m.hi)-Math.log(m.lo)):(v-m.lo)/(m.hi-m.lo); return H-P.b-f*(H-P.t-P.b);};
  const add=(tag,at)=>{const e=document.createElementNS(NS,tag);for(const k in at)e.setAttribute(k,at[k]);svg.appendChild(e);return e;};
  m.ticks.forEach(t=>{const y=ly(t);add("line",{x1:P.l,x2:W-P.r,y1:y,y2:y,stroke:css("--grid"),"stroke-width":1});
    const tx=add("text",{x:P.l-6,y:y+3.5,"text-anchor":"end","font-size":10,fill:css("--muted")});tx.textContent=(t===m.hi?"≥":"")+m.tf(t);});
  if(!m.ticks.includes(m.hi)){const tx=add("text",{x:P.l-6,y:ly(m.hi)+3.5,"text-anchor":"end","font-size":10,fill:css("--muted")});tx.textContent="≥"+m.tf(m.hi);}
  add("line",{x1:P.l,x2:W-P.r,y1:H-P.b,y2:H-P.b,stroke:css("--axis"),"stroke-width":1});
  axisX(svg,W,H,P);
  const Ls=D.lambdas;
  SERV.forEach(s=>{const col=css("--"+s.k);
    const pts=Ls.map(L=>{const d=D.cells[String(L)][cap][s.k];return {d,x:X(L),y:ly(d[state.metric])};});
    add("polyline",{points:pts.map(p=>p.x+","+p.y).join(" "),fill:"none",stroke:col,"stroke-width":2,"stroke-linejoin":"round"});
    pts.forEach(p=>{const bad=p.d.trip>OVER;svg.appendChild(shape(s.shape,p.x,p.y,3.4,bad?css("--surface"):col,bad?col:css("--surface")));});});
  hover(svg,W,P,Ls,reg,cap,H);
  return svg;
}
function stripPanel(reg, cap){
  const D=regData(reg); if(!D) return null;
  const W=320,rowH=15,P={l:86,r:8,t:4,b:24},H=P.t+P.b+rowH*STRIP_M.length;
  const svg=document.createElementNS(NS,"svg");svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
  svg.setAttribute("role","img");svg.setAttribute("aria-label",`Best service by measure, ${reg.name}, ${capLabel(cap)}`);
  const X=lx(W,P), Ls=D.lambdas;
  const ed=Ls.map((L,i)=>i===0?L*L/Math.sqrt(L*Ls[1]):Math.sqrt(L*Ls[i-1])).concat([Ls[Ls.length-1]**2/Math.sqrt(Ls[Ls.length-1]*Ls[Ls.length-2])]);
  const add=(tag,at)=>{const e=document.createElementNS(NS,tag);for(const k in at)e.setAttribute(k,at[k]);svg.appendChild(e);return e;};
  STRIP_M.forEach((m,r)=>{const y=P.t+r*rowH;
    const tx=add("text",{x:P.l-6,y:y+rowH/2+3.5,"text-anchor":"end","font-size":9.5,fill:css("--ink2")});tx.textContent=STRIP_NAME[m];
    Ls.forEach((L,i)=>{const c=D.cells[String(L)][cap];const [w,tie]=c.win[m];const over=c[w].trip>OVER;
      const x0=Math.max(X(ed[i]),P.l),x1=Math.min(X(ed[i+1]),W-P.r);
      add("rect",{x:x0,y:y+1.5,width:Math.max(x1-x0-0.6,0.5),height:rowH-3,fill:over?css("--surface"):(tie?mix(css("--"+w),.42):css("--"+w)),
        stroke:over?css("--axis"):"none","stroke-width":over?0.6:0});
      if(over){const t=add("text",{x:(x0+x1)/2,y:y+rowH/2+3,"text-anchor":"middle","font-size":8,fill:css("--muted")});t.textContent="×";}});});
  axisX(svg,W,H,P);
  hover(svg,W,P,Ls,reg,cap,H);
  return svg;
}
function showTip(ev,reg,cap,L){
  const c=regData(reg).cells[String(L)][cap];const tip=document.getElementById("tip");
  const rows=[["System cost","cost",v=>"$"+v.toFixed(2)],["Provider cost","provider",v=>"$"+v.toFixed(2)],["Rider time cost","rider_cost",v=>"$"+v.toFixed(2)],
    ["Wait before ride","wait",v=>v.toFixed(1)],["Time on board","ride",v=>v.toFixed(1)],["Walk","walk",v=>v.toFixed(1)],["Total trip","trip",v=>v.toFixed(1)],
    ["Worst-off rider","worst",v=>v.toFixed(0)],["Vehicles","fleet",v=>v.toFixed(0)],["km per rider","km",v=>v.toFixed(2)]];
  let h=`<div class="t">${reg.name} · ${L} riders/h · ${capLabel(cap)}</div><table><tr><td></td>`+SERV.map(s=>`<td class="n" style="color:var(--${s.k});font-weight:700">${s.short}</td>`).join("")+"</tr>";
  rows.forEach(([n,k,f])=>{const w=c.win[k]?c.win[k][0]:null;
    h+=`<tr><td>${n}</td>`+SERV.map(s=>`<td class="n"${w===s.k?' style="font-weight:700"':''}>${f(c[s.k][k])}</td>`).join("")+"</tr>";});
  h+=`<tr><td style="color:var(--muted)">Design</td>`+SERV.map(s=>`<td class="n" style="color:var(--muted)">${c[s.k].src==="cap"?"at cap":"priced"}</td>`).join("")+"</tr></table>";
  h+=`<div style="color:var(--muted);margin-top:4px">Per rider; times in minutes. Bold: best on that measure.</div>`;
  tip.innerHTML=h;tip.style.display="block";
  const w=tip.offsetWidth,hh=tip.offsetHeight;let x=ev.clientX+14,y=ev.clientY+14;
  if(x+w>innerWidth-8)x=ev.clientX-w-14; if(y+hh>innerHeight-8)y=ev.clientY-hh-14;
  tip.style.left=x+"px";tip.style.top=y+"px";
}
function hideTip(){document.getElementById("tip").style.display="none";}
function renderTable(){
  const m=M[state.metric],wrap=document.getElementById("tablewrap");
  let h=`<table class="data"><thead><tr><th>Region</th><th>Fleet cap</th><th>Riders/h</th>`+SERV.map(s=>`<th>${s.name}</th>`).join("")+`<th>Best</th></tr></thead><tbody>`;
  DATA.regions.forEach(reg=>{const D=regData(reg);if(!D)return;state.caps.forEach(cap=>D.lambdas.forEach(L=>{const c=D.cells[String(L)][cap];
    const w=c.win[state.metric];
    h+=`<tr><td>${reg.name}</td><td>${capLabel(cap)}</td><td>${L}</td>`+SERV.map(s=>`<td>${m.fmt(c[s.k][state.metric])}${c[s.k].trip>OVER?" *":""}</td>`).join("")+
      `<td>${w?SERV.find(s=>s.k===w[0]).short+(w[1]?" (tie)":""):""}</td></tr>`;}));});
  wrap.innerHTML=`<p class="note">${m.name} (${m.unit}).</p>`+h+"</tbody></table><p class='note'>* mean trip over "+OVER+" min.</p>";
}
function render(){
  renderControls();renderLegend();
  const grid=document.getElementById("grid"),tw=document.getElementById("tablewrap");
  grid.innerHTML="";grid.className="grid"+(state.view==="strips"?" strips":"");
  if(state.view==="table"){grid.style.display="none";tw.style.display="block";renderTable();}
  else{grid.style.display="grid";tw.style.display="none";
    grid.appendChild(document.createElement("div"));
    DATA.regions.forEach(r=>{const d=document.createElement("div");d.className="colhead";d.innerHTML=`${r.name}<small>${r.area.toFixed(0)} km²</small>`;grid.appendChild(d);});
    state.caps.forEach(cap=>{const rh=document.createElement("div");rh.className="rowhead";rh.textContent=capLabel(cap);grid.appendChild(rh);
      DATA.regions.forEach(r=>{const cell=document.createElement("div");const mr=document.createElement("div");mr.className="mobile-reg";mr.textContent=r.name;cell.appendChild(mr);
        const p=state.view==="strips"?stripPanel(r,cap):chartPanel(r,cap,M[state.metric]);
        if(p)cell.appendChild(p);else{const e=document.createElement("div");e.className="empty";e.textContent="Not run for this demand pattern yet.";cell.appendChild(e);}
        grid.appendChild(cell);});});
  }
  const what=state.view==="strips"?"Each strip: the service with the lowest mean on that measure at each arrival rate; the provider and rider parts of system cost are shown separately. ":
    `${M[state.metric].name} (${M[state.metric].unit}${M[state.metric].log?", log scale":""}). Values beyond the axis are drawn at its edge. `;
  document.getElementById("note").textContent=what+
   "System cost = vehicles at $54.13/h + km at $0.682 + rider time at $19.60/h. Under a cap each service keeps its priced-fleet design if its fleet fits; "+
   "otherwise its shortest-trip design with at most that many vehicles. Both are chosen on 20 validation days; every number is the mean over 20 shared test batches of 10 days "+
   "(regime_pilot.py). Demand as it is: riders in proportion to population; dispersed: riders spread evenly per km² (θ = 0). "+
   "Wait is at the depot until dispatch for our design, for a vehicle for on-demand, and at the stop for fixed routes, whose riders also walk. "+
   "Worst-off rider = the longest trip of any rider on a test day, averaged over test days.";
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",render);
render();
</script></body></html>
"""


def main(a):
    data = build()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write(HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/regime_fine/regime_dashboard.html")
    main(ap.parse_args())
