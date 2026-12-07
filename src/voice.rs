//! Voice commands: the wake word settings and the delivery of a transcript.
//!
//! The screen listens (the browser's microphone, `ui/src/voice/`), spots the
//! wake word in short windows transcribed by the network's Whisper model,
//! records the command until silence and transcribes it. Where the text goes
//! is chosen here and kept in `<plugin dir>/voice.json`:
//!
//! - `chat`: the POM Chat, as a turn (the screen hands it over through the
//!   host SDK, `chat.send`); `prefix` (`@harness`) routes it to a plugin there;
//! - `plugin`: an event to another plugin of this machine,
//!   `plugin.message {type: "whisper.transcript", payload}` (`host_api`
//!   `POST /message`);
//! - `tool`: one of another plugin's MCP tools, called with the text in the
//!   argument the screen picked (`host_api` `POST /tools/call`).
//!
//! Nothing here records or keeps audio: the enrollment of a personal wake word
//! keeps only the spellings Whisper produced for it (`variants`).

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use crate::context::HostApi;

const FILE: &str = "voice.json";
const MAX_WORDS: usize = 8;
const MAX_VARIANTS: usize = 32;
const MAX_TEXT: usize = 16_000;
/// A tool call may take up to 10 s on the node; a little more here.
const CALL_TIMEOUT: Duration = Duration::from_secs(12);
pub const EVENT_TYPE: &str = "whisper.transcript";

fn clean_words(value: &Value, max: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        let word: String = word
            .trim()
            .chars()
            .filter(|c| !c.is_control())
            .take(48)
            .collect();
        if !word.is_empty() && !out.iter().any(|kept| kept.eq_ignore_ascii_case(&word)) {
            out.push(word);
        }
        if out.len() >= max {
            break;
        }
    }
    out
}

fn slug(value: &Value, max: usize) -> String {
    value
        .as_str()
        .unwrap_or_default()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '@'))
        .take(max)
        .collect()
}

/// The settings, validated: what is invalid falls back to the default.
pub fn sanitize(value: &Value) -> Value {
    let kind = value["target"]["kind"]
        .as_str()
        .filter(|kind| matches!(*kind, "chat" | "plugin" | "tool"))
        .unwrap_or("chat");
    json!({
        "wake_words": clean_words(&value["wake_words"], MAX_WORDS),
        "variants": clean_words(&value["variants"], MAX_VARIANTS),
        "model": value["model"].as_str().unwrap_or_default().chars().take(64).collect::<String>(),
        "language": slug(&value["language"], 8),
        "silence_ms": value["silence_ms"].as_u64().unwrap_or(1200).clamp(400, 5000),
        "max_seconds": value["max_seconds"].as_u64().unwrap_or(20).clamp(3, 120),
        "sensitivity": value["sensitivity"].as_f64().unwrap_or(0.5).clamp(0.0, 1.0),
        "target": {
            "kind": kind,
            "code": slug(&value["target"]["code"], 64),
            "tool": slug(&value["target"]["tool"], 48),
            "argument": slug(&value["target"]["argument"], 64),
            "prefix": value["target"]["prefix"].as_str().unwrap_or_default().chars().take(64).collect::<String>(),
            "submit": value["target"]["submit"].as_bool().unwrap_or(true),
        },
    })
}

pub fn load(base: &Path) -> Value {
    let raw = std::fs::read_to_string(base.join(FILE)).unwrap_or_default();
    sanitize(&serde_json::from_str(&raw).unwrap_or(Value::Null))
}

pub fn save(base: &Path, value: &Value) -> Result<Value, String> {
    let clean = sanitize(value);
    let path: PathBuf = base.join(FILE);
    let text = serde_json::to_string_pretty(&clean).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(clean)
}

/// A call to the node's `host_api`, over loopback.
fn host_call(
    api: &HostApi,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Result<Value, String> {
    let rest = api.base_url.split("://").nth(1).ok_or("bad host_api URL")?;
    let (authority, prefix) = rest
        .split_once('/')
        .map(|(a, p)| (a, format!("/{p}")))
        .unwrap_or((rest, String::new()));
    let port: u16 = authority
        .rsplit(':')
        .next()
        .and_then(|p| p.parse().ok())
        .ok_or("bad host_api port")?;
    let bytes = body.map(|b| serde_json::to_vec(b).unwrap_or_default());
    let mut headers = vec![("x-pom-plugin-host-token", api.token.as_str())];
    if bytes.is_some() {
        headers.push(("content-type", "application/json"));
    }
    let response = crate::http::request(
        method,
        port,
        &format!("{prefix}{path}"),
        &headers,
        bytes.as_deref(),
        CALL_TIMEOUT,
    )
    .map_err(|e| format!("the node did not answer: {e}"))?;
    let status = response.status;
    let mut body = Vec::new();
    std::io::Read::read_to_end(&mut std::io::Read::take(response.body, 4 << 20), &mut body)
        .map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    if status >= 300 {
        return Err(value["error"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("the node answered {status}")));
    }
    Ok(value)
}

/// The plugins of this machine a transcript may go to, with their MCP tools.
pub fn targets(api: Option<&HostApi>) -> Value {
    let Some(api) = api else {
        return json!({"plugins": [], "error": "no node around this plugin"});
    };
    let plugins = host_call(api, "GET", "/plugins", None).unwrap_or(Value::Null);
    let tools = host_call(api, "GET", "/tools", None).unwrap_or(Value::Null);
    let list: Vec<Value> = plugins["plugins"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|p| p["code"] != crate::PLUGIN_CODE)
        .map(|p| {
            let code = p["code"].as_str().unwrap_or_default();
            let group = tools["groups"].as_array().into_iter().flatten().find(|g| g["code"] == code);
            let tools: Vec<Value> = group
                .and_then(|g| g["tools"].as_array())
                .into_iter()
                .flatten()
                .map(|t| json!({"name": t["name"], "description": t["description"], "arguments": text_arguments(&t["input_schema"])}))
                .collect();
            json!({"code": code, "running": p["running"], "tools": tools})
        })
        .collect();
    json!({"plugins": list, "event_type": EVENT_TYPE})
}

/// The string arguments of a tool's input schema, required ones first: where
/// the text may go.
pub fn text_arguments(schema: &Value) -> Vec<String> {
    let required: Vec<&str> = schema["required"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let mut names: Vec<(bool, String)> = schema["properties"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, p)| p["type"] == "string")
        .map(|(name, _)| (!required.contains(&name.as_str()), name.clone()))
        .collect();
    names.sort();
    names.into_iter().map(|(_, name)| name).collect()
}

/// What one delivery sends: `(path, body)` on `host_api`.
pub fn delivery(config: &Value, transcript: &Value) -> Result<(&'static str, Value), String> {
    let text: String = transcript["text"]
        .as_str()
        .unwrap_or_default()
        .chars()
        .take(MAX_TEXT)
        .collect();
    if text.trim().is_empty() {
        return Err("the transcript is empty".into());
    }
    let target = &config["target"];
    let code = target["code"].as_str().unwrap_or_default();
    let payload = json!({
        "text": text,
        "wake_word": transcript["wake_word"],
        "language": transcript["language"],
        "duration": transcript["duration"],
        "at": transcript["at"],
    });
    match target["kind"].as_str() {
        Some("plugin") if !code.is_empty() => Ok((
            "/message",
            json!({"target": code, "type": EVENT_TYPE, "payload": payload}),
        )),
        Some("tool")
            if !code.is_empty() && !target["tool"].as_str().unwrap_or_default().is_empty() =>
        {
            let argument = target["argument"]
                .as_str()
                .filter(|a| !a.is_empty())
                .unwrap_or("text");
            let mut arguments = serde_json::Map::new();
            arguments.insert(argument.to_owned(), Value::String(text));
            Ok((
                "/tools/call",
                json!({"name": format!("{code}.{}", target["tool"].as_str().unwrap_or_default()), "arguments": arguments}),
            ))
        }
        Some("chat") => Err("the Chat is reached from the screen (chat.send)".into()),
        _ => Err("no target chosen for the transcript".into()),
    }
}

/// The outcome of the last delivery, for the screen.
#[derive(Default, Clone)]
pub struct Deliveries {
    last: Arc<Mutex<Value>>,
}

impl Deliveries {
    pub fn last(&self) -> Value {
        self.last
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Sends on a thread of its own (a tool call may take seconds; an RPC must
    /// answer at once) and keeps the outcome.
    pub fn send(
        &self,
        api: Option<HostApi>,
        config: &Value,
        transcript: &Value,
    ) -> Result<(), String> {
        let api = api.ok_or("no node around this plugin")?;
        let (path, body) = delivery(config, transcript)?;
        let last = Arc::clone(&self.last);
        let target = config["target"].clone();
        *last.lock().unwrap_or_else(PoisonError::into_inner) =
            json!({"state": "sending", "target": target});
        std::thread::Builder::new()
            .name(format!("pom-plugin-{}-voice", crate::PLUGIN_CODE))
            .spawn(move || {
                let outcome = match host_call(&api, "POST", path, Some(&body)) {
                    Ok(reply) if reply["is_error"] == true => {
                        json!({"state": "error", "target": target, "error": reply["content"]})
                    }
                    Ok(_) => json!({"state": "sent", "target": target}),
                    Err(error) => json!({"state": "error", "target": target, "error": error}),
                };
                *last.lock().unwrap_or_else(PoisonError::into_inner) = outcome;
            })
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_are_bounded_and_invalid_values_fall_back() {
        let clean = sanitize(&json!({
            "wake_words": ["Jarvis", "jarvis", " ", "Alexa\n"], "variants": ["Jarbas"],
            "silence_ms": 1, "max_seconds": 999, "target": {"kind": "evil", "code": "har ness;"}
        }));
        assert_eq!(clean["wake_words"], json!(["Jarvis", "Alexa"]));
        assert_eq!(clean["silence_ms"], 400);
        assert_eq!(clean["max_seconds"], 120);
        assert_eq!(clean["target"]["kind"], "chat");
        assert_eq!(clean["target"]["code"], "harness");
        assert_eq!(sanitize(&Value::Null)["target"]["submit"], true);
    }

    #[test]
    fn settings_round_trip_on_disk() {
        let dir = std::env::temp_dir().join(format!("pom-whisper-voice-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        save(
            &dir,
            &json!({"wake_words": ["Jarvis"], "target": {"kind": "plugin", "code": "harness"}}),
        )
        .unwrap();
        let loaded = load(&dir);
        assert_eq!(loaded["wake_words"], json!(["Jarvis"]));
        assert_eq!(loaded["target"]["code"], "harness");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_transcript_becomes_an_event_or_a_tool_call() {
        let transcript =
            json!({"text": "turn on the lights", "wake_word": "Jarvis", "language": "en"});
        let event = sanitize(&json!({"target": {"kind": "plugin", "code": "harness"}}));
        let (path, body) = delivery(&event, &transcript).unwrap();
        assert_eq!(path, "/message");
        assert_eq!(body["type"], EVENT_TYPE);
        assert_eq!(body["payload"]["text"], "turn on the lights");
        let tool = sanitize(
            &json!({"target": {"kind": "tool", "code": "openmausbot", "tool": "send_message", "argument": "message"}}),
        );
        let (path, body) = delivery(&tool, &transcript).unwrap();
        assert_eq!(path, "/tools/call");
        assert_eq!(body["name"], "openmausbot.send_message");
        assert_eq!(body["arguments"]["message"], "turn on the lights");
        assert!(delivery(&event, &json!({"text": "  "})).is_err());
        assert!(delivery(&sanitize(&Value::Null), &transcript).is_err());
    }

    #[test]
    fn the_text_arguments_of_a_schema_put_required_first() {
        let schema = json!({"type": "object", "required": ["message"],
            "properties": {"agent": {"type": "string"}, "message": {"type": "string"}, "n": {"type": "integer"}}});
        assert_eq!(text_arguments(&schema), vec!["message", "agent"]);
    }
}
