const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(__dirname+'/dashboard.js','utf8'),data=JSON.parse(fs.readFileSync(__dirname+'/data.json','utf8'));
const elements={},state={experiment:'tighten',di:24,wi:data.grid.widths.indexOf(2),ai:20,ri:24,axis:'change',metric:'total',uncertainty:true};
const context={state,g:data.grid,rates:data.rates,D:data,$:id=>elements[id]??=( {classList:{toggle:()=>{}}} ),fmt:(x,n)=>x.toFixed(n),normalize:()=>{},caseAt:()=>({}),columns:()=>[],selected:()=>{},drawHeat:()=>{},drawMap:()=>{},drawTrend:()=>{},drawLoad:()=>{},controlNotice:''};
context.validWidths=()=>data.grid.widths.map((_,i)=>i).filter(i=>data.grid.tighten[i][state.di]!==null);
vm.createContext(context);
vm.runInContext(source.slice(source.indexOf('function render(){'),source.indexOf('function update(')),context);
for(const w of [2,6,.5,4]){
 state.wi=data.grid.widths.indexOf(w);context.render();
 assert.equal(elements.distance.min,0,'The d slider minimum must not change when side changes');
 assert.equal(elements.distance.max,32,'The d slider maximum must not change when side changes');
 assert.equal(elements.distance.value,24,'The selected center separation must remain 14 miles');
 assert.equal(elements.change.value,state.wi,'Width uses a fixed scale, not a reindexed feasible subset');
}
vm.runInContext(source.match(/function changeWidth\(.*\n/)[0]+source.match(/function changeDistance\(.*\n/)[0],context);
state.wi=data.grid.widths.indexOf(6);state.di=24;
context.changeWidth(data.grid.widths.indexOf(8));assert.equal(state.wi,data.grid.widths.indexOf(6));assert.equal(state.di,24);assert(context.controlNotice.includes('unchanged'));
context.changeDistance(32);assert.equal(state.di,24);assert.equal(state.wi,data.grid.widths.indexOf(6));
context.changeWidth(data.grid.widths.indexOf(2));assert.equal(state.di,24);assert.equal(state.wi,data.grid.widths.indexOf(2));
context.changeDistance(32);assert.equal(state.di,32);assert.equal(state.wi,data.grid.widths.indexOf(2));
console.log('Fixed control scales and unchanged center separation passed across side changes.');
