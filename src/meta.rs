use super::*;
use hmac::{Hmac, Mac};
use reqwest::{
    blocking::{
        multipart::{Form, Part},
        Client,
    },
    redirect::Policy,
};
use rusqlite::params;
use sha2::Sha256;
use std::env::var;
pub struct Bot {
    phone: String,
    token: String,
    secret: String,
    verify: String,
    base: String,
    http: Client,
}
impl Bot {
    pub fn load() -> Result<Option<Self>> {
        if var("ENABLE_META").as_deref() != Ok("1") {
            return Ok(None);
        }
        let phone = var("META_PHONE_NUMBER_ID")?;
        let version = var("META_GRAPH_VERSION")?;
        ensure!(
            !phone.is_empty()
                && phone.bytes().all(|b| b.is_ascii_digit())
                && version.starts_with('v')
                && version[1..]
                    .bytes()
                    .all(|b| b == b'.' || b.is_ascii_digit()),
            "Invalid graph configuration"
        );
        let bot = Self {
            phone,
            token: var("META_ACCESS_TOKEN")?,
            verify: var("META_VERIFY_TOKEN")?,
            secret: var("META_APP_SECRET")?,
            base: format!("https://graph.facebook.com/{version}"),
            http: Client::builder()
                .redirect(Policy::none())
                .timeout(Duration::from_secs(60))
                .build()?,
        };
        ensure!(
            !bot.token.is_empty() && !bot.secret.is_empty() && !bot.verify.is_empty(),
            "Empty credential"
        );
        Ok(Some(bot))
    }
    pub fn handle(&self, e: &mut Engine, r: &mut Request, url: &url::Url) -> Result<Reply> {
        if r.method().as_str() == "GET" {
            let args = url.query_pairs().into_owned().collect::<HashMap<_, _>>();
            ensure!(
                args.get("hub.mode").map(String::as_str) == Some("subscribe")
                    && args.get("hub.verify_token") == Some(&self.verify),
                "Verification failed"
            );
            return Ok((
                200,
                "text/plain",
                args.get("hub.challenge")
                    .ok_or_else(|| anyhow::anyhow!("No challenge"))?
                    .as_bytes()
                    .to_vec(),
            ));
        }
        ensure!(r.method().as_str() == "POST", "Method");
        let sig = hex::decode(
            header(r, "X-Hub-Signature-256")
                .and_then(|s| s.strip_prefix("sha256="))
                .unwrap_or(""),
        )?;
        let bytes = read(r, 1024 * 1024)?;
        let mut mac = Hmac::<Sha256>::new_from_slice(self.secret.as_bytes())?;
        mac.update(&bytes);
        mac.verify_slice(&sig)?;
        let event: Value = serde_json::from_slice(&bytes)?;
        ensure!(event["object"] == "whatsapp_business_account", "Object");
        let allowed = fs::read_to_string(crate::platform::data_dir()?.join("whatsapp/allowed"))?;
        e.db.execute_batch("CREATE TABLE IF NOT EXISTS events(key TEXT PRIMARY KEY); CREATE TABLE IF NOT EXISTS media(doc INTEGER PRIMARY KEY REFERENCES docs ON DELETE CASCADE,data BLOB)")?;
        for entry in event["entry"].as_array().into_iter().flatten() {
            for c in entry["changes"].as_array().into_iter().flatten() {
                let v = &c["value"];
                if c["field"] != "messages"
                    || v["metadata"]["phone_number_id"] != self.phone.as_str()
                {
                    continue;
                }
                for m in v["messages"].as_array().into_iter().flatten() {
                    let Some(sender) = m["from"].as_str() else {
                        continue;
                    };
                    if !(7..=15).contains(&sender.len())
                        || !sender.bytes().all(|b| b.is_ascii_digit())
                        || !allowed.split_whitespace().any(|n| n == sender)
                    {
                        continue;
                    }
                    let Some(key) = m["id"].as_str() else {
                        continue;
                    };
                    if e.db.query_row(
                        "SELECT EXISTS(SELECT 1 FROM events WHERE key=?)",
                        [key],
                        |r| r.get::<_, bool>(0),
                    )? {
                        continue;
                    }
                    self.command(e, sender, m)?;
                    e.db.execute("INSERT OR IGNORE INTO events VALUES(?)", [key])?;
                }
            }
        }
        Ok(reply(json!({"ok":true})))
    }
    fn command(&self, e: &mut Engine, sender: &str, m: &Value) -> Result<()> {
        let group = m
            .get("group_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        if m.get("group_id").is_some() && group.is_none() {
            return Ok(());
        }
        let media = if m["type"] == "image" {
            &m["image"]
        } else {
            &m["document"]
        };
        let text = m["text"]["body"]
            .as_str()
            .or_else(|| media["caption"].as_str())
            .unwrap_or("")
            .trim();
        let (cmd, arg) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
        let arg = arg.trim();
        let shared = matches!(cmd, "!share" | "!gfind" | "!gget");
        if shared && group.is_none() {
            return Ok(());
        }
        let scope = if shared {
            format!("group-{}", engine::hash(group.unwrap().as_bytes()))
        } else {
            sender.to_string()
        };
        let public = group.is_some() && (shared || matches!(cmd, "!test" | "!help"));
        let to = if public { group.unwrap() } else { sender };
        let send = |mut payload: Value| -> Result<()> {
            payload["messaging_product"] = json!("whatsapp");
            payload["recipient_type"] = json!(if public { "group" } else { "individual" });
            payload["to"] = json!(to);
            self.http
                .post(format!("{}/{}/messages", self.base, self.phone))
                .bearer_auth(&self.token)
                .json(&payload)
                .send()?
                .error_for_status()?;
            Ok(())
        };
        let reply = |s: &str| send(json!({"type":"text","text":{"body":s}}));
        let owner = !shared
            && fs::read_to_string(crate::platform::data_dir()?.join("whatsapp/owner"))
                .is_ok_and(|s| s.trim() == sender);
        let mut id = arg.to_string();
        match cmd{
 "!test"=>return reply("Semantic Cloud is listening."),
 "!help"=>return reply("Caption a file !save, then !find words or !get id. For shared group files use !share, !gfind and !gget. Personal replies go by DM."),
 "!save"|"!share"=>{
 let Some(mid)=media["id"].as_str()else{return reply("Caption the attachment itself.")};
 ensure!(!mid.is_empty()&&mid.bytes().all(|b|b.is_ascii_digit()),"Media ID");
 let info:Value=self.http.get(format!("{}/{}?phone_number_id={}",self.base,mid,self.phone)).bearer_auth(&self.token).send()?.error_for_status()?.json()?;
 let u=url::Url::parse(info["url"].as_str().unwrap_or(""))?;ensure!(u.origin().ascii_serialization()=="https://lookaside.fbsbx.com","Media host");
 let mut data=Vec::new();self.http.get(u).bearer_auth(&self.token).send()?.error_for_status()?.take(LIMIT as u64+1).read_to_end(&mut data)?;
 let name=media["filename"].as_str().unwrap_or(if media["mime_type"]=="image/png"{"image.png"}else{"image.jpg"});
 ensure!(!name.contains(['/','\\','\0'])&&name.len()<=200&&data.len()<=LIMIT,"Invalid attachment");
 let doc=e.add(&scope,name,&data,None,"")?;
 e.db.execute("INSERT OR REPLACE INTO media VALUES(?,?)",params![doc,data])?;
 return reply(&format!("Saved #{doc}"))
 }
 "!find"|"!gfind" if !arg.is_empty()=>{
 let mut items=e.search(&scope,arg,"",false)?.into_iter().map(|v|(v["id"].to_string(),v["name"].as_str().unwrap().to_string())).collect::<Vec<_>>();
 if owner{for v in e.search("local",arg,"",false)?{
 let n=v["id"].as_i64().unwrap();
 if e.db.query_row("SELECT source IS NOT NULL FROM docs WHERE id=?",[n],|r|r.get::<_,bool>(0))?{items.push((format!("d{n}"),v["name"].as_str().unwrap().into()))}
 }}
 if items.is_empty(){return reply("No confident matches.")}
 if items.len()>1{return reply(&items.iter().take(5).map(|(k,n)|format!("{} {k} · {n}",if shared{"!gget"}else{"!get"})).collect::<Vec<_>>().join("\n"))}
 id=items.remove(0).0;
 }
 "!get"|"!gget"=>{}
 _=>return Ok(())
 }
        let (name, data): (String, Vec<u8>) = if let Some(s) = id.strip_prefix('d') {
            ensure!(owner, "Owner only");
            let root = e
                .root
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Monitoring off"))?;
            let (p, b) =
                original(e, s.parse()?, root).ok_or_else(|| anyhow::anyhow!("Unavailable"))?;
            (p.file_name().unwrap().to_string_lossy().into_owned(), b)
        } else {
            e.db.query_row(
                "SELECT name,data FROM media JOIN docs ON doc=id WHERE scope=? AND id=?",
                params![scope, id.parse::<i64>()?],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?
        };
        let mime = match name
            .rsplit('.')
            .next()
            .unwrap_or("")
            .to_lowercase()
            .as_str()
        {
            "pdf" => "application/pdf",
            "jpg" | "jpeg" => "image/jpeg",
            "png" => "image/png",
            _ => "text/plain",
        };
        let form = Form::new()
            .text("messaging_product", "whatsapp")
            .text("type", mime)
            .part(
                "file",
                Part::bytes(data).file_name(name.clone()).mime_str(mime)?,
            );
        let uploaded: Value = self
            .http
            .post(format!("{}/{}/media", self.base, self.phone))
            .bearer_auth(&self.token)
            .multipart(form)
            .send()?
            .error_for_status()?
            .json()?;
        send(json!({"type":"document","document":{"id":uploaded["id"],"filename":name}}))
    }
}
