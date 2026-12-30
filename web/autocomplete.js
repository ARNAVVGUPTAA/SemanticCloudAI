/* Indexed suggestions are optional. A failed request leaves normal search available. */
function attachAutocomplete(input,{load,select}){
 const wrapper=document.createElement('div')
 wrapper.className='search-box'
 const form=input.closest('form')
 form.before(wrapper);wrapper.append(form)
 const list=document.createElement('div')
 list.id='suggestions';list.className='suggestions';list.hidden=true
 list.setAttribute('role','listbox');list.setAttribute('aria-label','Indexed suggestions')
 wrapper.append(list)
 input.setAttribute('role','combobox')
 input.setAttribute('aria-autocomplete','list')
 input.setAttribute('aria-haspopup','listbox')
 input.setAttribute('aria-controls',list.id)
 input.setAttribute('aria-expanded','false')
 input.setAttribute('autocomplete','off')
 let items=[],active=-1,generation=0,timer,controller
 function hide(){
  generation++;clearTimeout(timer);controller?.abort()
  items=[];active=-1;list.replaceChildren();list.hidden=true
  input.setAttribute('aria-expanded','false');input.removeAttribute('aria-activedescendant')
 }
 function activate(index){
  active=index
  Array.from(list.children).forEach((row,i)=>row.setAttribute('aria-selected',String(i===active)))
  if(active>=0){input.setAttribute('aria-activedescendant',list.children[active].id);list.children[active].scrollIntoView({block:'nearest'})}
  else input.removeAttribute('aria-activedescendant')
 }
 function choose(index){
  const item=items[index];if(!item)return
  hide();Promise.resolve(select(item)).catch(error=>window.dispatchEvent(new CustomEvent('autocomplete-error',{detail:error})))
 }
 async function update(){
  hide()
  if(input.value.trim().length<2||input.value.length>500||document.activeElement!==input)return
  const value=input.value,version=generation
  timer=setTimeout(async()=>{
   controller=new AbortController()
   try{
    const result=await load(value,controller.signal)
    if(version!==generation||input.value!==value||document.activeElement!==input)return
    items=result.slice(0,8)
    items.forEach((item,i)=>{
     const row=document.createElement('button'),label=document.createElement('span'),kind=document.createElement('small')
     row.type='button';row.tabIndex=-1;row.id='suggestion-'+i
     row.setAttribute('role','option');row.setAttribute('aria-selected','false')
     label.textContent=item.label
     kind.textContent=(item.kind==='file'?'File':'Complete search')+(item.fuzzy?' · Similar spelling':'')
     row.append(label,kind)
     row.onpointerdown=e=>e.preventDefault()
     row.onclick=()=>choose(i)
     list.append(row)
    })
    list.hidden=!items.length;input.setAttribute('aria-expanded',String(!!items.length))
   }catch(error){if(version===generation)hide()}
  },120)
 }
 input.addEventListener('input',e=>{if(!e.isComposing)update();else hide()})
 input.addEventListener('compositionend',update)
 input.addEventListener('focus',update)
 input.addEventListener('blur',hide)
 input.addEventListener('keydown',e=>{
  if(e.isComposing||!items.length)return
  if(e.key==='ArrowDown'||e.key==='ArrowUp'){
   e.preventDefault()
   activate(e.key==='ArrowDown'?(active+1)%items.length:(active<0?items.length-1:(active+items.length-1)%items.length))
  }else if((e.key==='Enter'||e.key==='Tab')&&active>=0){e.preventDefault();choose(active)}
  else if(e.key==='Escape'){e.preventDefault();hide()}
 })
 return {hide}
}
if(typeof module!=='undefined')module.exports={attachAutocomplete}
