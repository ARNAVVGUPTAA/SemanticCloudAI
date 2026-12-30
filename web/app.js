const $ = s => document.querySelector(s)
const paths = {
 folder:'M2 6a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2z M2 10h20',
 grid:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
 star:'M12 2l3 6.5 7 1-5 5 1.2 7L12 18l-6.2 3.5 1.2-7-5-5 7-1z',
 pulse:'M2 12h5l3-9 4 18 3-9h5',plus:'M5 12h14 M12 5v14',
 search:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0 M15 15l6 6',
 arrow:'M4 12h16m-7-7 7 7-7 7',upload:'M3 16v4h18v-4 M12 15V3m-5 5 5-5 5 5',
 doc:'M5 2h9l5 5v15H5z M14 2v6h5 M9 12h6 M9 16h6'
}
function icon(name,fill=false){
 return '<svg width="21" height="21" viewBox="0 0 24 24" fill="'+(fill?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[name]+'"/></svg>'
}
document.querySelectorAll('i').forEach(i=>i.innerHTML=icon(i.dataset.i))
// Layered ridgelines drawn at native canvas resolution.
const canvas=$('canvas'), c=canvas.getContext('2d')
canvas.width=2000;canvas.height=550
const sky=c.createLinearGradient(0,0,1800,520)
;['#d0c8ff','#eee8ff','#ffe5d7'].forEach((v,i)=>sky.addColorStop(i/2,v))
c.fillStyle=sky;c.fillRect(0,0,2000,550)
c.fillStyle='#fff9e0';c.beginPath();c.arc(1630,188,95,0,7);c.fill()
;['#c4b6fa','#ae99ee','#947ce6','#7358d1','#5036a3'].forEach((color,j)=>{
 c.beginPath();c.moveTo(0,550)
 for(let x=0;x<=2000;x++){
  const y=380+48*j-(.24+.04*Math.sin(j))*Math.abs(x-1000)+60*Math.sin(x/210+2*j)+23*Math.cos(x/81+j)+5*Math.sin(x/16+j)
  c.lineTo(x,y)
 }
 c.lineTo(2000,550);c.fillStyle=color;c.fill()
})
const pixels=c.getImageData(0,0,2000,550)
for(let i=0;i<pixels.data.length;i+=4){
 const noise=Math.random()*16-8
 for(let k=0;k<3;k++) pixels.data[i+k]+=noise
}
c.putImageData(pixels,0,0)
let view='Library', seq=0, timer, lastSearch=null
const q=$('#q'), rows=$('#rows'), statusLine=$('#status'), dialog=$('dialog')
const native=window.__TAURI__?.core
async function api(path,options={}){
 if(native){
  if(options.signal?.aborted)throw new DOMException('Aborted','AbortError')
  const body=options.body?new Uint8Array(await options.body.arrayBuffer()):new Uint8Array()
  try{
   const result=await native.invoke('api',body,{headers:{'x-sc-path':path,'x-sc-method':options.method||'GET'}})
   if(options.signal?.aborted)throw new DOMException('Aborted','AbortError')
   return result
  }catch(error){throw error instanceof Error?error:new Error(String(error))}
 }
 const response=await fetch('/api/'+path,options)
 const data=await response.json()
 if(!response.ok) throw Error(data.error||response.statusText)
 return data
}
function report(e){statusLine.textContent=e.message}
window.onunhandledrejection=e=>report(e.reason)
window.addEventListener('autocomplete-error',e=>report(e.detail))
function change(next){
 autocomplete.hide();
 view=next
 document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.view===view))
 $('#heading').textContent=view
 $('#library').hidden=$('#hero').hidden=view==='Diagnostics'
 $('pre').hidden=view!=='Diagnostics'
 refresh()
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>change(b.dataset.view))
async function refresh(){
 const id=++seq
 if(view==='Diagnostics'){
  const info=await api('status')
  $('pre').textContent=JSON.stringify({info,lastSearch},null,2)
  return
 }
 const params=new URLSearchParams({q:q.value.trim(),type:$('#type').value,starred:Number(view==='Starred')})
 const data=await api('search?'+params)
 if(id!==seq)return
 const searching=!!params.get('q')
 const corrections=data.results[0]?.corrections
 if(searching)lastSearch={query:q.value,corrections,ms:data.ms,results:data.results.map(({name,score,reason})=>({name,score,reason}))}
 $('#title').textContent=searching?'Matches':view==='Starred'?'Starred':'All files'
 $('#count').textContent=data.total
 rows.replaceChildren()
 if(!data.total){
  if(searching||view==='Starred'||$('#type').value){
   rows.textContent=searching?'No confident matches. Try a more specific phrase.':'No files here yet.'
   return
  }
  rows.innerHTML='<button id="drop"><i>'+icon('upload')+'</i>Drop files here or browse<span>PDF, TXT, Markdown, PNG or JPEG</span></button>'
  $('#drop').onclick=()=>$('#add').click()
 }
 if(corrections){
  const hint=document.createElement('p')
  hint.className='correction'
  hint.textContent='Matched using '+Object.entries(corrections).map(([a,b])=>a+' → '+b).join(' · ')
  rows.append(hint)
 }
 let shown=0
 function more(){
  $('#more')?.remove()
  for(const file of data.results.slice(shown,shown+50)){
   const row=document.createElement('div')
   row.className='row'
   row.innerHTML='<button><i class="doc">'+icon('doc')+'</i><span></span></button><em></em><button class="star">'+icon('star',file.starred)+'</button>'
   row.querySelector('span').textContent=file.name
   row.querySelector('em').textContent=file.reason||file.type
   row.firstChild.onclick=()=>openFile(file)
   row.lastChild.ariaLabel=(file.starred?'Unstar ':'Star ')+file.name
   row.lastChild.onclick=async()=>{await api('files/'+file.id+'/star',{method:'POST'});refresh()}
   rows.append(row)
  }
  shown+=50
  if(shown<data.total){
   const button=document.createElement('button')
   button.id='more';button.textContent='Show more';button.onclick=more;rows.append(button)
  }
 }
 more()
}
async function openFile(file){
    const doc=await api('files/'+file.id)
    $('dialog h3').textContent=file.name
    const preview=$('article')
    preview.replaceChildren()
    const fields=document.createElement('dl')
    for(const [key,label] of Object.entries({document_type:'Document type',institution:'Institution',academic_year:'Academic year',semester:'Semester'})){
     if(!doc.metadata?.[key])continue
     const term=document.createElement('dt'),value=document.createElement('dd')
     term.textContent=label
     value.textContent=doc.metadata[key]
     fields.append(term,value)
    }
    if(fields.childElementCount)preview.append(fields)
    const tags=document.createElement('div')
    tags.className='tags'
    for(const tag of doc.metadata?.tags||[]){
     const chip=document.createElement('button')
     chip.textContent=tag
     chip.title='Search library for '+tag
     chip.onclick=()=>{dialog.close();q.value=tag;$('#type').value='';change('Library')}
     tags.append(chip)
    }
    if(tags.childElementCount){
     const caption=document.createElement('h4')
     caption.textContent='Semantic tags'
     preview.append(caption,tags)
    }
    const details=document.createElement('details'),summary=document.createElement('summary')
    summary.textContent='Extracted text'
    details.open=!preview.childElementCount
    details.append(summary,document.createTextNode(doc.body))
    preview.append(details)
    preview.scrollTop=0
    $('#remove').onclick=async()=>{await api('files/'+file.id,{method:'DELETE'});dialog.close();refresh()}
    dialog.showModal()
   }
$('#close').onclick=()=>dialog.close()
$('#type').onchange=()=>{autocomplete.hide();refresh()}
$('form').onsubmit=e=>{e.preventDefault();autocomplete.hide();clearTimeout(timer);refresh()}
const autocomplete=attachAutocomplete(q,{
 load:async(value,signal)=>{
  const params=new URLSearchParams({q:value,type:$('#type').value,starred:Number(view==='Starred')})
  return (await api('suggest?'+params,{signal})).suggestions
 },
 select:async(item)=>{
  clearTimeout(timer)
  if(item.kind==='file'){await openFile(item)}
  else{q.value=item.value;await refresh()}
 },
})
q.oninput=()=>{seq++;rows.replaceChildren();clearTimeout(timer);timer=setTimeout(refresh,160)}
document.onkeydown=e=>{if(e.key==='/'&&document.activeElement!==q&&!dialog.open&&view!=='Diagnostics'){e.preventDefault();q.focus()}}
$('#add').onclick=()=>$('#files').click()
$('#add-folder').onclick=()=>$('#folder').click()
if(native){
 const watch=document.createElement('button')
 watch.textContent='Watch folder';watch.title='Choose the folder to index automatically'
 $('.actions').prepend(watch)
 watch.onclick=async()=>{
  watch.disabled=true
  try{
   const selected=await native.invoke('choose_folder')
   if(selected){q.value='';autocomplete.hide();await refresh();await checkDownloads()}
  }catch(error){report(error instanceof Error?error:new Error(String(error)))}
  finally{watch.disabled=false}
 }
}
let importing=false
async function upload(files){
 if(importing||!files.length)return
 importing=true
 $('#add').disabled=$('#add-folder').disabled=true
 const issues=$('#issues')
 issues.hidden=true
 issues.open=false
 const errors=[]
 let processed=0, skipped=0
 try{
  for(const [i,file] of files.entries()){
   const name=file.webkitRelativePath||file.name
   if(!/\.(pdf|txt|md|png|jpe?g)$/i.test(name)){
    skipped++
    continue
   }
   statusLine.textContent='Indexing '+(i+1)+' of '+files.length+' · '+name
   try{
    if(!file.size||file.size>32*1024**2)throw Error('Select a nonempty file up to 32 MiB')
    await api('files?name='+encodeURIComponent(name),{method:'POST',body:file})
    processed++
   }catch(e){errors.push(name+' — '+e.message)}
  }
  statusLine.textContent=processed+' processed · '+skipped+' unsupported files skipped · '+errors.length+' failed'
  if(errors.length){
   $('#issues summary').textContent='View failed files'
   $('#issues div').textContent=errors.join('\n')
   issues.hidden=false
  }
  q.value='';$('#type').value=''
  change('Library')
 }finally{
  $('#add').disabled=$('#add-folder').disabled=false
  importing=false
 }
}
for(const picker of [$('#files'),$('#folder')]){
 picker.onchange=()=>{
  const selected=[...picker.files]
  picker.value=''
  upload(selected)
 }
}
document.ondragover=e=>{e.preventDefault();document.body.classList.add('drag')}
document.ondragleave=()=>document.body.classList.remove('drag')
document.ondrop=e=>{e.preventDefault();document.body.classList.remove('drag');upload([...e.dataTransfer.files])}
let revision,backendReady=false
async function checkDownloads(){
 const info=await api('status')
 const local=$('#local')
 local.lastChild.textContent=info.encoder.includes('MiniLM')?'MiniLM · Active':'Keyword mode'
 local.title=info.encoder
 if(native&&!backendReady){backendReady=true;statusLine.textContent='';await refresh()}
 const sync=info.downloads
 if(!sync)return
 $('#watch').textContent=(sync.scanning?'Scanning ':'Watching ')+sync.folder+' · '+sync.linked
 const changed=revision!==undefined&&revision!==sync.revision
 revision=sync.revision
 if(changed&&!importing&&!dialog.open)await refresh()
}
async function pollDownloads(){
 try{if(!document.hidden)await checkDownloads()}
 catch(e){$('#watch').textContent=native?'Search engine loading or unavailable':'Server unavailable'}
 finally{setTimeout(pollDownloads,5000)}
}
pollDownloads()
refresh()
