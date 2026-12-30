const test=require('node:test')
const assert=require('node:assert/strict')
const {createHmac}=require('node:crypto')
const {Readable}=require('node:stream')
const {messages,makeBridge,groupKey}=require('./bridge')
const {webhook,cloudApi}=require('./cloud')
const {inbox}=require('./bot')
const owner='15550000001',friend='15550000002',group='opaque-group-id'
const allowed=n=>[owner,friend].includes(n)
const event=(messages,phone='123')=>({object:'whatsapp_business_account',entry:[{changes:[{
  field:'messages',value:{metadata:{phone_number_id:phone},messages}
}]}]})
const message={id:'wamid.A',from:owner,type:'text',text:{body:'!test'}}
const parse=e=>[...messages(e,'123',allowed)]
function setup(results=[{id:'d8'}]) {
  const sent=[],calls=[]
  const cloud={
    send:(...args)=>sent.push(args),download:async()=>Buffer.from('attachment'),
    upload:async(name,mime,bytes)=>{
      assert.equal(name,'a.pdf')
      assert.equal(mime,'application/pdf')
      assert.equal(bytes.toString(),'original')
      return '778'
    }
  }
  const handle=makeBridge({owner,allowed,cloud,lookup:()=>null,request:async(sender,route,bytes)=>{
    calls.push({sender,route,bytes})
    if(route.includes('search?'))return Response.json({results,total:results.length})
    if(route.includes('download?'))return Response.json({id:8,name:'a.pdf'})
    return new Response('original',{headers:{'X-Filename':'a.pdf'}})
  }})
  return {sent,calls,handle}
}

test('only approved senders on the selected number, with commands or attachments',()=>{
  assert.equal(parse(event([message], '456')).length,0)
  assert.equal(parse(event([{...message,from:'15550000003'}])).length,0)
  assert.equal(parse(event([{...message,text:{body:'hello'}}])).length,0)
  assert.equal(parse(event([])).length,0)
  assert.equal(parse(event([message,message])).length,2)
})
test('verification challenge and exact signature check before enqueue',async()=>{
  const accepted=[]
  const handler=webhook({verify:'verify',secret:'key',enqueue:e=>accepted.push(e)})
  async function run(method,url,body='',signature=''){
    const req=Object.assign(Readable.from([Buffer.from(body)]),{method,url,headers:{'x-hub-signature-256':signature}})
    const output=[]
    await handler(req,{writeHead:code=>output.push(code),end:text=>output.push(text)})
    return output
  }
  assert.deepEqual(await run('GET','/webhook?hub.mode=subscribe&hub.verify_token=verify&hub.challenge=42'),[200,'42'])
  assert.equal((await run('GET','/webhook'))[0],403)
  assert.equal((await run('GET','/api/search'))[0],404)
  const body=JSON.stringify(event([message]))
  const signature='sha256='+createHmac('sha256','key').update(body).digest('hex')
  assert.equal((await run('POST','/webhook',body+' ',signature))[0],403)
  assert.equal((await run('POST','/webhook',body,signature))[0],200)
  assert.equal(accepted.length,1)
})
test('duplicate deliveries and quoted media are scoped to the sender and chat',async()=>{
  const q=inbox(':memory:')
  const msg={id:'in',sender:owner,group,action:'save',media:{id:'44'}}
  q.add(msg);q.add(msg)
  assert.equal(q.lookup('in',friend,group),undefined)
  assert.equal(q.lookup('in',owner,null),undefined)
  assert.equal(q.lookup('in',owner,group).id,'44')
  let count=0
  await q.drain(()=>count++)
  q.add(msg)
  await q.drain(()=>count++)
  assert.equal(count,1)
  q.close()
})
test('owner group lookup returns original to group using personal route',async()=>{
  const {handle,calls,sent}=setup()
  const [msg]=parse(event([{...message,group_id:group,text:{body:'!find alex3rd sem grade card'}}]))
  await handle(msg)
  assert.deepEqual(calls.map(c=>c.route),['search?q=alex%203rd%20sem%20grade%20card','files/d8'])
  assert.deepEqual(sent,[[group,true,{type:'document',document:{id:'778',filename:'a.pdf'}}]])
})
test('other members receive personal files in direct chat',async()=>{
  const {handle,sent}=setup()
  await handle({sender:friend,group,action:'get',arg:'1'})
  assert.equal(sent[0][0],friend)
  assert.equal(sent[0][1],false)
})
test('shared uploads and searches use distinct group scopes',async()=>{
  const {handle,calls,sent}=setup([{id:8}])
  const [msg]=parse(event([{...message,type:'document',group_id:group,document:{filename:'a.pdf',caption:'!share',id:'234'}}]))
  await handle(msg)
  await handle({sender:friend,group,action:'gfind',arg:'report'})
  assert.ok(calls.every(c=>c.route.startsWith('groups/'+groupKey(group)+'/')))
  assert.notEqual(groupKey(group),groupKey('other'))
  assert.equal(calls[0].bytes.toString(),'attachment')
  assert.ok(sent.every(s=>s[0]===group&&s[1]))
})
test('shared commands cannot select private downloads or run in DMs',async()=>{
  const {handle,calls}=setup()
  await handle({sender:owner,group,action:'gget',arg:'d8'})
  await handle({sender:owner,action:'gfind',arg:'example'})
  assert.equal(calls.length,0)
})
test('test replies in place',async()=>{
  const {handle,sent}=setup()
  await handle({sender:owner,group,action:'test'})
  assert.equal(sent[0][0],group)
})
test('ambiguous and missing results send text only',async()=>{
  for (const rows of [[],[{id:3,name:'a'},{id:4,name:'b'}]]) {
    const {handle,sent,calls}=setup(rows)
    await handle({sender:owner,action:'find',arg:'paper'})
    assert.equal(calls.length,1)
    assert.equal(sent[0][2].type,'text')
  }
})
test('Graph requests use bearer auth, multipart upload and group recipient type',async()=>{
  const api=cloudApi({phoneId:'123',version:'v27.0',token:'mock'},async(url,opts)=>{
    assert.equal(opts.headers.Authorization,'Bearer mock')
    if(url.endsWith('/media')){
      assert.equal(opts.body.get('file').name,'doc.pdf')
      return Response.json({id:'9'})
    }
    assert.equal(JSON.parse(opts.body).recipient_type,'group')
    return Response.json({})
  })
  assert.equal(await api.upload('doc.pdf','application/pdf',Buffer.from('pdf')),'9')
  await api.send(group,true,{type:'text',text:{body:'OK'}})
})
test('download only follows trusted Meta media URLs',async()=>{
  for(const host of ['lookaside.fbsbx.com','example.com']){
    const api=cloudApi({phoneId:'123',version:'v27.0',token:'mock'},async url=>
      String(url).startsWith('https://graph.facebook.com')?Response.json({url:'https://'+host+'/data'}):new Response('abc'))
    if(host==='example.com')await assert.rejects(api.download('123'))
    else assert.equal((await api.download('123')).toString(),'abc')
  }
})
