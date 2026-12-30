const test=require('node:test')
const assert=require('node:assert/strict')
const vm=require('node:vm')
const fs=require('node:fs')
function fixture(load){
 class Element{
  constructor(){this.children=[];this.attrs={};this.events={};this.value='';this.hidden=false}
  setAttribute(k,v){this.attrs[k]=v} removeAttribute(k){delete this.attrs[k]}
  append(...nodes){this.children.push(...nodes)} replaceChildren(){this.children=[]}
  addEventListener(k,fn){this.events[k]=fn} closest(){return form}
  before(node){wrapper=node} scrollIntoView(){}
  emit(k,props={}){const e={preventDefault(){this.prevented=true},...props};this.events[k]?.(e);return e}
 }
 let wrapper;const form=new Element(),input=new Element(),selected=[];const timers=new Map();let next=0
 const doc={activeElement:input,createElement:()=>new Element()}
 const context={document:doc,window:{dispatchEvent(){}},AbortController,Promise,CustomEvent:class{},setTimeout:fn=>{timers.set(++next,fn);return next},clearTimeout:id=>timers.delete(id)}
 vm.createContext(context);vm.runInContext(fs.readFileSync('web/autocomplete.js','utf8'),context)
 const component=context.attachAutocomplete(input,{load,select:v=>selected.push(v)})
 return{input,selected,component,list:()=>wrapper.children[1],async type(value){input.value=value;input.emit('input');const work=[...timers.values()];timers.clear();for(const fn of work)await fn()}}
}
test('keyboard selection and Escape control the dropdown',async()=>{
 const f=fixture(async()=>[{kind:'query',label:'invoice',value:'invoice'},{kind:'file',label:'invoice.pdf',id:4}])
 await f.type('invo');assert.equal(f.input.attrs['aria-expanded'],'true')
 assert.ok(f.input.emit('keydown',{key:'ArrowDown'}).prevented)
 assert.equal(f.input.attrs['aria-activedescendant'],'suggestion-0')
 f.input.emit('keydown',{key:'Enter'});assert.equal(f.selected[0].value,'invoice');assert.ok(f.list().hidden)
 await f.type('invo');f.input.emit('keydown',{key:'Escape'});assert.ok(f.list().hidden)
})
test('an old response cannot replace newer suggestions',async()=>{
 let resolve;const f=fixture(q=>q==='old'?new Promise(r=>resolve=r):Promise.resolve([{kind:'query',label:'newer',value:'newer'}]))
 const old=f.type('old');await f.type('new');resolve([{kind:'query',label:'old result',value:'old result'}]);await old
 assert.equal(f.list().children[0].children[0].textContent,'newer')
 f.input.emit('blur');assert.ok(f.list().hidden)
})
test('short inputs and failed requests do not leave stale suggestions',async()=>{
 let calls=0;const f=fixture(async()=>{calls++;throw Error('unavailable')})
 await f.type('a');assert.equal(calls,0)
 await f.type('invo');assert.equal(calls,1);assert.ok(f.list().hidden)
})
