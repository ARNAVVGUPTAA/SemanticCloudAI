const {limit} = require('./bridge')
const {createHmac,timingSafeEqual} = require('node:crypto')

function validSignature(raw, header, secret) {
  if (!/^sha256=[a-f0-9]{64}$/.test(header)) return false
  return timingSafeEqual(createHmac('sha256',secret).update(raw).digest(),Buffer.from(header.slice(7),'hex'))
}

function cloudApi({phoneId,version,token},http=fetch) {
  if (!/^\d+$/.test(phoneId) || !/^v\d+\.\d+$/.test(version)) throw Error('Invalid Meta phone ID or API version')
  const graph = 'https://graph.facebook.com/'+version+'/'
  async function call(url,body) {
    const headers = {Authorization:'Bearer '+token}
    if (body && !(body instanceof FormData)) {
      headers['Content-Type']='application/json'
      body=JSON.stringify(body)
    }
    const res = await http(url,{method:body?'POST':'GET',body,headers,
      signal:AbortSignal.timeout(90000),redirect:'error'})
    if (!res.ok) {
      const code = (await res.json().catch(()=>null))?.error?.code
      throw Error('Meta HTTP '+res.status+(code?' (code '+code+')':''))
    }
    return res
  }
  return {
    async send(to,group,payload) {
      const res=await call(graph+phoneId+'/messages',{messaging_product:'whatsapp',
        recipient_type:group?'group':'individual',to,...payload})
      return res.json()
    },
    async upload(name,mime,bytes) {
      const data=new FormData()
      data.set('messaging_product','whatsapp')
      data.set('type',mime)
      data.set('file',new Blob([bytes],{type:mime}),name)
      const {id}=await (await call(graph+phoneId+'/media',data)).json()
      if (!id) throw Error('Missing uploaded media ID')
      return id
    },
    async download(id) {
      if (!/^\d+$/.test(id)) throw Error('Invalid media ID')
      const info=await (await call(graph+id+'?phone_number_id='+phoneId)).json()
      const url=new URL(info.url)
      if (url.origin!=='https://lookaside.fbsbx.com' || Number(info.file_size)>limit)
        throw Error('Unexpected media origin or size')
      const response=await call(url)
      const chunks=[]
      let size=0
      for await (const chunk of response.body) {
        size+=chunk.length
        if (size>limit) throw Error('Media exceeds 32 MiB')
        chunks.push(chunk)
      }
      return Buffer.concat(chunks)
    }
  }
}

function webhook({verify,secret,enqueue}) {
  return async (req,res)=>{
    const url=new URL('http://localhost'+req.url)
    const finish=(status,text='')=>{res.writeHead(status,{'Content-Type':'text/plain'});res.end(text)}
    if (url.pathname!=='/webhook') return finish(404)
    if (req.method==='GET') {
      const p=url.searchParams
      if (p.get('hub.mode')!=='subscribe'||p.get('hub.verify_token')!==verify||!p.has('hub.challenge'))
        return finish(403)
      return finish(200,p.get('hub.challenge'))
    }
    if (req.method!=='POST') return finish(405)
    try {
      const chunks=[]
      let size=0
      for await (const chunk of req) {
        size+=chunk.length
        if (size>1024*1024) return finish(413)
        chunks.push(chunk)
      }
      const body=Buffer.concat(chunks)
      if (!validSignature(body,req.headers['x-hub-signature-256'],secret)) return finish(403)
      enqueue(JSON.parse(body))
      return finish(200,'OK')
    } catch (error) {
      return finish(error instanceof SyntaxError?400:503)
    }
  }
}
module.exports={webhook,cloudApi,validSignature}
