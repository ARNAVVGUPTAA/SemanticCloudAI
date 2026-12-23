// Only signed Cloud API messages for the configured phone number reach this module.
const {createHash} = require('node:crypto')
const path = require('node:path')
const limit = 32 * 1024 ** 2
const formats = {pdf:'application/pdf',txt:'text/plain',md:'text/plain',jpg:'image/jpeg',jpeg:'image/jpeg',png:'image/png'}
const help = 'Caption a PDF, image or text document !save, or reply to your own recent upload with !save. Search with !find <description> or !get <id>.'
const groupHelp = help+' Use !share, !gfind and !gget for this group. Owner search results are posted here. Other personal results go by DM.'
const command = /^!(test|save|find|get|help|share|gfind|gget)(?:\s+([\s\S]+))?$/i

function groupKey(id) {
  return 'meta-'+createHash('sha256').update(id).digest('hex')
}

function* messages(event, phoneId, allowed) {
  if (event.object!=='whatsapp_business_account') return
  for (const entry of event.entry || []) {
    for (const {field,value} of entry.changes || []) {
      if (field!=='messages' || value?.metadata?.phone_number_id!==phoneId) continue
      for (const msg of value.messages || []) {
        if (!msg.id || !/^[1-9]\d{6,14}$/.test(msg.from) || !allowed(msg.from)) continue
        if ('group_id' in msg && (typeof msg.group_id!=='string' || !msg.group_id)) continue
        const media = ['document','image'].includes(msg.type) ? msg[msg.type] : null
        const body = msg.type==='text' ? msg.text?.body : media?.caption
        const match = command.exec(body?.trim() || '')
        if (!match && !media?.id) continue
        yield {id:msg.id,sender:msg.from,group:msg.group_id || null,
          action:match?.[1].toLowerCase(),arg:match?.[2]?.trim(),
          quoted:msg.context?.id,media:media && {id:media.id,mime:media.mime_type,name:media.filename}}
      }
    }
  }
}

function makeBridge({cloud,request,owner,allowed,lookup}) {
  return async function handle({sender,group,action,arg,media,quoted}) {
    if (!action || !allowed(sender)) return
    const shared = ['share','gfind','gget'].includes(action)
    if (shared && !group) return
    const publicReply = group && (shared || ['test','help'].includes(action) ||
      (sender===owner && ['find','get'].includes(action)))
    const to = publicReply ? group : sender
    const send = payload=>cloud.send(to,Boolean(publicReply),payload)
    const reply = body=>send({type:'text',text:{body}})
    const prefix = shared ? 'groups/'+groupKey(group)+'/' : ''
    const api = (route,body)=>request(sender,prefix+route,body)
    const usage = group ? groupHelp : help
    if (action==='test') return reply('Semantic Cloud is listening. Send !help for commands.')
    if (action==='help') return reply(usage)
    if (action==='save'||action==='share') {
      if (!media && quoted) media=lookup(quoted,sender,group)
      if (!media?.id) return reply(usage)
      const ext = Object.keys(formats).find(k=>formats[k]===media.mime)
      const name = media.name || ('upload-'+media.id+'.'+ext)
      if (!/\.(pdf|txt|md|jpe?g|png)$/i.test(name)) return reply(usage)
      const bytes = await cloud.download(media.id)
      if (!bytes.length || bytes.length>limit) return reply('Please send a file up to 32 MiB.')
      const res = await api('download?name='+encodeURIComponent(name),bytes)
      const file = await res.json()
      return reply((shared?'Shared with this group #':'Saved #')+file.id+' · '+file.name)
    }
    if (!arg) return reply(usage)
    let id
    if ((action==='get'||action==='gget') && /^d?\d+$/.test(arg)) {
      if (shared && arg.startsWith('d')) return reply('Use a group file ID.')
      id=arg
    } else {
      const query = arg.replace(/([a-z])(\d{1,2}(?:st|nd|rd|th)\s+sem(?:ester)?\b)/gi,'$1 $2')
      const res = await api('search?q='+encodeURIComponent(query))
      const {results,total} = await res.json()
      if (!total) return reply('No confident match. Try a name, date or document type.')
      if (total>1) return reply('Choose with '+(shared?'!gget':'!get')+' <id> or narrow your search.\n'+
        results.map(f=>'#'+f.id+' · '+f.name).join('\n'))
      id=results[0].id
    }
    const res = await api('files/'+id)
    const name = decodeURIComponent(res.headers.get('X-Filename'))
    const mime = formats[path.extname(name).slice(1).toLowerCase()]
    if (!mime) return reply('Unsupported file type.')
    const bytes = Buffer.from(await res.arrayBuffer())
    if (mime.startsWith('image/') && bytes.length>5*1024**2) return reply('Image exceeds the WhatsApp image size limit.')
    const mediaId = await cloud.upload(name,mime,bytes)
    return mime.startsWith('image/') ? send({type:'image',image:{id:mediaId}}) :
      send({type:'document',document:{id:mediaId,filename:name}})
  }
}

module.exports={makeBridge,messages,groupKey,limit}
