const fs=require('fs'),vm=require('vm'),assert=require('assert');
const root=__dirname,source=fs.readFileSync(root+'/dashboard.js','utf8'),html=fs.readFileSync(root+'/dashboard.template.html','utf8');
const c={};vm.createContext(c);vm.runInContext('const interp=(a,b,t)=>a+(b-a)*t;'+source.match(/function blend\(.*\n/)[0],c);
assert.equal(c.blend('#fff','#000',.5),'rgb(128,128,128)');
assert.equal(c.blend('#ffffff','#216b9c',0),'rgb(255,255,255)');
assert.equal(c.blend('#ffffff','#216b9c',1),'rgb(33,107,156)');
for(const match of source.matchAll(/\$\('([^']+)'\)/g))assert(html.includes(`id="${match[1]}"`),`Missing DOM id ${match[1]}`);
assert(!/atob|__PACKED__/.test(source));
console.log('Dashboard color parsing, DOM bindings and payload regression checks passed.');
