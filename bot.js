const fs=require('node:fs')
const path=require('node:path')
const http=require('node:http')
const {DatabaseSync}=require('node:sqlite')
const {makeBridge,messages}=require('./bridge')
const {cloudApi,webhook}=require('./cloud')

// Commit delivery IDs before acknowledging Meta. Remove command contents after processing.
function inbox(filename) {
  const db=new DatabaseSync(filename)
  db.exec('CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, created INTEGER, payload TEXT, attachment TEXT)')
  const insert=db.prepare('INSERT OR IGNORE INTO events VALUES(?,unixepoch(),?,?)')
  const next=db.prepare('SELECT id,payload FROM events WHERE payload IS NOT NULL ORDER BY rowid LIMIT 1')
  const done=db.prepare('UPDATE events SET payload=NULL WHERE id=?')
  const media=db.prepare('SELECT attachment FROM events WHERE id=? AND created>unixepoch()-86400')
  const prune=db.prepare('DELETE FROM events WHERE created<unixepoch()-691200')
  const clear=db.prepare('UPDATE events SET attachment=NULL WHERE attachment IS NOT NULL AND created<unixepoch()-86400')
  function clean() {prune.run();clear.run()}
  clean()
  return {
    clean,
    add(msg) {
      const {sender,group,media}=msg
      insert.run(msg.id,msg.action?JSON.stringify(msg):null,
        media?JSON.stringify({sender,group,media}):null)
    },
    lookup(id,sender,group) {
      const saved=JSON.parse(media.get(id)?.attachment||'null')
      if (saved && sender===saved.sender && group===saved.group) return saved.media
    },
    async drain(handle) {
      for (let row; (row=next.get());) {
        try {await handle(JSON.parse(row.payload))}
        catch (e) {console.error('Command failed:',e.message)}
        done.run(row.id)
      }
    },
    close:()=>db.close()
  }
}

function start() {
  process.umask(0o077)
  const state=name=>path.join(__dirname,'.whatsapp',name)
  const read=name=>fs.readFileSync(state(name),'utf8').trim()
  const required=name=>{
    if (!process.env[name]?.trim()) throw Error('Set '+name+' in .whatsapp/meta.env')
    return process.env[name].trim()
  }
  const phoneId=required('META_PHONE_NUMBER_ID')
  const secret=required('META_APP_SECRET')
  const verify=required('META_VERIFY_TOKEN')
  const cloud=cloudApi({phoneId,token:required('META_ACCESS_TOKEN'),version:process.env.META_GRAPH_VERSION||'v27.0'})
  const token=read('token')
  const allowed=sender=>read('allowed').split(/\s+/).includes(sender)
  const queue=inbox(state('inbox-'+phoneId+'.sqlite3'))
  const handle=makeBridge({cloud,allowed,owner:fs.existsSync(state('owner'))?read('owner'):null,
    lookup:queue.lookup,request:async(sender,route,body)=>{
      const base='http://127.0.0.1:'+Number(process.env.PORT||8765)+'/api/whatsapp/'
      const res=await fetch(base+route,{method:body?'POST':'GET',body,redirect:'error',
        headers:{Authorization:'Bearer '+token,'X-Sender':sender}})
      if (!res.ok) throw Error('Local API HTTP '+res.status)
      return res
    }})
  let busy=false
  async function run() {
    if (busy) return
    busy=true
    try {await queue.drain(handle)} finally {busy=false}
  }
  const enqueue=event=>{
    for (const msg of messages(event,phoneId,allowed)) queue.add(msg)
    setImmediate(run)
  }
  setInterval(queue.clean,3600000).unref()
  const port=Number(process.env.WEBHOOK_PORT||8766)
  http.createServer(webhook({verify,secret,enqueue})).listen(port,'127.0.0.1',()=>{
    console.log('Meta webhook listening at http://127.0.0.1:'+port+'/webhook')
    run()
  })
}
if (require.main===module) {
  try { start() }
  catch (error) {
    console.error(error.message)
    process.exitCode=1
  }
}
module.exports={inbox}
