//! The transcription route the POM calls (`audio.upstream`), on loopback, in
//! front of the deployments' `whisper-server`s.
//!
//! `POST /pom/transcribe?deploy_id=&task=&language=&prompt=&temperature=&timestamps=`
//! with `Authorization: Bearer <token>` and the audio file as the body. The
//! answer is one JSON object per line:
//!
//! - `{"seg": {id, start, end, text, words?}}` one segment, in order (seconds);
//! - `{"done": {task, language, duration, text, timings: {total_ms}}}`, or
//!   `{"error": message}`; nothing follows either.
//!
//! The server decodes WAV, MP3, FLAC and Ogg Vorbis itself; anything else is
//! refused here by its first bytes, with a readable reason, before the server
//! sees it. Neither audio nor text is ever logged.

use crate::http::{self, NdjsonWriter, Request};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// How long one transcription may take on the server.
const SERVER_TIMEOUT: Duration = Duration::from_secs(1800);
const MAX_PROMPT: usize = 4096;

/// The loopback port of a deployment's server while it is ready.
pub type Target = Arc<dyn Fn(&str) -> Option<u16> + Send + Sync>;

/// Transcriptions running now, per deployment.
#[derive(Clone, Default)]
pub struct Counts(Arc<Mutex<BTreeMap<String, u32>>>);

impl Counts {
    pub fn of(&self, deploy_id: &str) -> u32 {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(deploy_id)
            .copied()
            .unwrap_or(0)
    }

    pub fn total(&self) -> u32 {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .sum()
    }

    fn enter(&self, deploy_id: &str) -> InFlight {
        *self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(deploy_id.to_owned())
            .or_default() += 1;
        InFlight(self.clone(), deploy_id.to_owned())
    }
}

struct InFlight(Counts, String);

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut counts = self.0 .0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(count) = counts.get_mut(&self.1) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                counts.remove(&self.1);
            }
        }
    }
}

pub struct Bridge {
    pub port: u16,
    pub token: String,
    pub counts: Counts,
    stop: Arc<AtomicBool>,
}

impl Bridge {
    pub fn start(target: Target) -> Result<Self, String> {
        let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|error| error.to_string())?;
        let port = listener
            .local_addr()
            .map_err(|error| error.to_string())?
            .port();
        let token = http::random_hex(24);
        let counts = Counts::default();
        let stop = Arc::new(AtomicBool::new(false));
        let (secret, shared, stopping) = (token.clone(), counts.clone(), Arc::clone(&stop));
        thread::Builder::new()
            .name(format!("pom-plugin-{}-bridge", crate::PLUGIN_CODE))
            .spawn(move || {
                for stream in listener.incoming() {
                    if stopping.load(Ordering::SeqCst) {
                        return;
                    }
                    let Ok(stream) = stream else { continue };
                    let (target, secret, counts) =
                        (Arc::clone(&target), secret.clone(), shared.clone());
                    let _ = thread::Builder::new()
                        .name(format!("pom-plugin-{}-request", crate::PLUGIN_CODE))
                        .spawn(move || serve(&stream, &target, &secret, &counts));
                }
            })
            .map_err(|error| error.to_string())?;
        Ok(Self {
            port,
            token,
            counts,
            stop,
        })
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Wakes the accept loop so it sees the flag and releases the port.
        let _ = TcpStream::connect(("127.0.0.1", self.port));
    }
}

fn serve(stream: &TcpStream, target: &Target, secret: &str, counts: &Counts) {
    let request = match http::read_request(stream) {
        Ok(request) => request,
        Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
            let _ = http::respond_json(
                stream,
                413,
                &json!({"error": format!("the audio is larger than {} MiB", http::MAX_BODY >> 20)}),
            );
            return;
        }
        Err(_) => return,
    };
    let presented = request
        .header("authorization")
        .and_then(|value| value.strip_prefix("Bearer "))
        .unwrap_or_default();
    if !http::same_secret(presented, secret) {
        let _ = http::respond_json(stream, 401, &json!({"error": "unauthorized"}));
        return;
    }
    match (request.method.as_str(), request.path.as_str()) {
        ("POST", "/pom/transcribe") => transcribe(stream, target, counts, &request),
        ("GET", "/pom/status") => {
            let _ = http::respond_json(stream, 200, &json!({"in_flight": counts.total()}));
        }
        _ => {
            let _ = http::respond_json(stream, 404, &json!({"error": "not found"}));
        }
    }
}

/// The container of an audio file by its first bytes: `Ok(ext)` for what the
/// server decodes, `Err(reason)` otherwise.
pub fn audio_format(bytes: &[u8]) -> Result<&'static str, String> {
    let starts = |magic: &[u8]| bytes.starts_with(magic);
    let unsupported = |name: &str| {
        Err(format!(
            "{name} audio is not supported: send WAV, MP3, FLAC or Ogg Vorbis"
        ))
    };
    if bytes.len() < 12 {
        return Err("the audio is empty or too short".into());
    }
    if starts(b"RIFF") && &bytes[8..12] == b"WAVE" {
        return Ok("wav");
    }
    if starts(b"fLaC") {
        return Ok("flac");
    }
    if starts(b"ID3") {
        return Ok("mp3");
    }
    if starts(b"OggS") {
        let head = &bytes[..bytes.len().min(256)];
        let has = |needle: &[u8]| head.windows(needle.len()).any(|w| w == needle);
        if has(b"\x01vorbis") {
            return Ok("ogg");
        }
        if has(b"OpusHead") {
            return unsupported("Opus");
        }
        return unsupported("this Ogg");
    }
    if bytes[0] == 0xFF && bytes[1] & 0xE0 == 0xE0 {
        // MPEG audio frame sync: layer bits 00 is AAC (ADTS), else MP3.
        return if (bytes[1] >> 1) & 0b11 == 0 {
            unsupported("AAC")
        } else {
            Ok("mp3")
        };
    }
    if &bytes[4..8] == b"ftyp" {
        return unsupported("M4A/MP4");
    }
    if starts(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return unsupported("WebM/Matroska");
    }
    Err("not an audio file the server reads: send WAV, MP3, FLAC or Ogg Vorbis".into())
}

/// The options of one transcription, from the query.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub deploy_id: String,
    pub translate: bool,
    /// An ISO code or `auto`.
    pub language: String,
    pub prompt: Option<String>,
    pub temperature: Option<f64>,
    pub words: bool,
}

impl Options {
    pub fn from_query(query: &BTreeMap<String, String>) -> Result<Self, String> {
        let get = |key: &str| query.get(key).map(String::as_str).filter(|v| !v.is_empty());
        let deploy_id = get("deploy_id").ok_or("deploy_id is missing")?.to_owned();
        let translate = match get("task").unwrap_or("transcribe") {
            "transcribe" => false,
            "translate" => true,
            other => return Err(format!("unknown task {other}: transcribe or translate")),
        };
        let language = get("language").unwrap_or("auto").to_ascii_lowercase();
        if !(language == "auto"
            || (2..=3).contains(&language.len())
                && language.bytes().all(|b| b.is_ascii_lowercase()))
        {
            return Err(format!("unknown language {language}: an ISO code or auto"));
        }
        let prompt = get("prompt").map(str::to_owned);
        if prompt.as_ref().is_some_and(|p| p.len() > MAX_PROMPT) {
            return Err(format!("the prompt is longer than {MAX_PROMPT} bytes"));
        }
        let temperature = match get("temperature") {
            None => None,
            Some(text) => Some(
                text.parse::<f64>()
                    .ok()
                    .filter(|t| (0.0..=1.0).contains(t))
                    .ok_or("temperature must be a number from 0 to 1")?,
            ),
        };
        let words = match get("timestamps").unwrap_or("segment") {
            "segment" => false,
            "word" => true,
            other => return Err(format!("unknown timestamps {other}: segment or word")),
        };
        Ok(Self {
            deploy_id,
            translate,
            language,
            prompt,
            temperature,
            words,
        })
    }
}

/// The `multipart/form-data` body of whisper-server's `/inference`, and its
/// boundary.
pub fn multipart(options: &Options, audio: &[u8], ext: &str) -> (String, Vec<u8>) {
    let boundary = format!("pom-whisper-{}", http::random_hex(12));
    let mut fields: Vec<(&str, String)> = vec![
        ("response_format", "verbose_json".into()),
        ("no_language_probabilities", "true".into()),
        ("translate", options.translate.to_string()),
        ("language", options.language.clone()),
        ("token_timestamps", options.words.to_string()),
        // Silence and noise made Whisper write captions ("[MÚSICA DE
        // FUNDO]", "(risos)"); suppressing non-speech tokens stops most.
        ("suppress_nst", "true".into()),
    ];
    if let Some(prompt) = &options.prompt {
        fields.push(("prompt", prompt.clone()));
    }
    if let Some(temperature) = options.temperature {
        fields.push(("temperature", temperature.to_string()));
    }
    let mut body = Vec::with_capacity(audio.len() + 1024);
    for (name, value) in fields {
        body.extend_from_slice(
            format!("--{boundary}\r\ncontent-disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n")
                .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\ncontent-disposition: form-data; name=\"file\"; filename=\"audio.{ext}\"\r\ncontent-type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(audio);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (boundary, body)
}

/// Text without the captions Whisper writes for what is not speech (`[MÚSICA
/// DE FUNDO]`, `[BLANK_AUDIO]`, `(risos)`, `*suspiro*`, `♪`), whitespace
/// collapsed. A caption is a whole bracketed span; words around it stay.
pub fn without_captions(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut closing: Option<char> = None;
    for c in text.chars() {
        match closing {
            Some(end) if c == end => closing = None,
            Some(_) => {}
            None => match c {
                '[' => closing = Some(']'),
                '(' => closing = Some(')'),
                '♪' | '♫' => {}
                _ => out.push(c),
            },
        }
    }
    // An unclosed bracket drops the rest: Whisper cut the caption short.
    let words: Vec<&str> = out.split_whitespace().collect();
    // `*suspiro*` alone, or a lone punctuation mark left by a caption.
    let words: Vec<&str> = words
        .into_iter()
        .filter(|w| !(w.len() > 2 && w.starts_with('*') && w.ends_with('*')))
        .collect();
    let joined = words.join(" ");
    if joined.chars().all(|c| !c.is_alphanumeric()) {
        String::new()
    } else {
        joined
    }
}

/// whisper-server's `verbose_json` as the bridge's lines.
pub fn answer_lines(answer: &Value, options: &Options, total: Duration) -> Vec<Value> {
    let mut lines = Vec::new();
    for (index, segment) in answer["segments"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let text = segment["text"].as_str().unwrap_or_default();
        if without_captions(text).is_empty() {
            continue;
        }
        let mut line = json!({
            "id": segment["id"].as_u64().unwrap_or(index as u64),
            "start": segment["start"],
            "end": segment["end"],
            "text": text,
        });
        if options.words {
            if let Some(words) = segment["words"].as_array() {
                line["words"] = Value::Array(
                    words
                        .iter()
                        .map(|word| {
                            json!({"word": word["word"], "start": word["start"], "end": word["end"],
                                   "probability": word["probability"]})
                        })
                        .collect(),
                );
            }
        }
        lines.push(json!({"seg": line}));
    }
    // Whitespace collapsed to one space: the server's `text` breaks lines
    // between segments.
    let text = without_captions(answer["text"].as_str().unwrap_or_default());
    lines.push(json!({"done": {
        "task": if options.translate { "translate" } else { "transcribe" },
        "language": answer["language"],
        "duration": answer["duration"],
        "text": text,
        "timings": {"total_ms": total.as_millis() as u64},
    }}));
    lines
}

fn transcribe(stream: &TcpStream, target: &Target, counts: &Counts, request: &Request) {
    let fail = |message: String| {
        if let Ok(mut out) = NdjsonWriter::start(stream) {
            let _ = out.line(&json!({"error": message}));
            let _ = out.finish();
        }
    };
    let options = match Options::from_query(&request.query) {
        Ok(options) => options,
        Err(error) => return fail(error),
    };
    let Some(port) = target(&options.deploy_id) else {
        return fail(format!(
            "the audio deployment {} is not ready on this machine",
            options.deploy_id
        ));
    };
    let ext = match audio_format(&request.body) {
        Ok(ext) => ext,
        Err(error) => return fail(error),
    };
    let _guard = counts.enter(&options.deploy_id);
    let started = Instant::now();
    let (boundary, body) = multipart(&options, &request.body, ext);
    let content_type = format!("multipart/form-data; boundary={boundary}");
    let response = match http::request(
        "POST",
        port,
        "/inference",
        &[("content-type", &content_type)],
        Some(&body),
        SERVER_TIMEOUT,
    ) {
        Ok(response) => response,
        Err(error) => return fail(format!("the server did not answer: {error}")),
    };
    let status = response.status;
    let mut text = String::new();
    if let Err(error) = { response.body }.read_to_string(&mut text) {
        return fail(format!("the server's answer broke: {error}"));
    }
    let answer: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    if status != 200 || answer.get("error").is_some() {
        let reason = answer["error"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| text.trim().chars().take(300).collect());
        return fail(format!("the server answered {status}: {reason}"));
    }
    if !answer.is_object() {
        return fail("the server's answer is not JSON".into());
    }
    let Ok(mut out) = NdjsonWriter::start(stream) else {
        return;
    };
    for line in answer_lines(&answer, &options, started.elapsed()) {
        if out.line(&line).is_err() {
            return;
        }
    }
    let _ = out.finish();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, Write};

    fn query(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn wav() -> Vec<u8> {
        let mut bytes = b"RIFF\x24\0\0\0WAVEfmt ".to_vec();
        bytes.extend_from_slice(&[0; 32]);
        bytes
    }

    #[test]
    fn formats_are_told_by_their_first_bytes() {
        assert_eq!(audio_format(&wav()), Ok("wav"));
        assert_eq!(audio_format(b"fLaC\0\0\0\x22rest-of-it"), Ok("flac"));
        assert_eq!(audio_format(b"ID3\x04\0\0\0\0\0\0rest"), Ok("mp3"));
        assert_eq!(audio_format(b"\xFF\xFB\x90\x00rest-of-frame"), Ok("mp3"));
        assert!(audio_format(b"\xFF\xF1\x50\x80rest-of-frame")
            .unwrap_err()
            .contains("AAC"));
        let mut vorbis = b"OggS\0\x02".to_vec();
        vorbis.extend_from_slice(&[0; 22]);
        vorbis.extend_from_slice(b"\x01vorbis");
        assert_eq!(audio_format(&vorbis), Ok("ogg"));
        let mut opus = b"OggS\0\x02".to_vec();
        opus.extend_from_slice(&[0; 22]);
        opus.extend_from_slice(b"OpusHead");
        assert!(audio_format(&opus).unwrap_err().contains("Opus"));
        assert!(audio_format(b"\0\0\0\x20ftypM4A \0\0")
            .unwrap_err()
            .contains("M4A"));
        assert!(audio_format(b"\x1A\x45\xDF\xA3webm-head")
            .unwrap_err()
            .contains("WebM"));
        assert!(audio_format(b"").is_err());
        assert!(audio_format(b"hello, plain text").is_err());
    }

    #[test]
    fn options_have_safe_defaults_and_refuse_nonsense() {
        let options = Options::from_query(&query(&[("deploy_id", "d")])).unwrap();
        assert_eq!(options.language, "auto");
        assert!(!options.translate && !options.words);
        let full = Options::from_query(&query(&[
            ("deploy_id", "d"),
            ("task", "translate"),
            ("language", "PT"),
            ("prompt", "POM, Ksia"),
            ("temperature", "0.2"),
            ("timestamps", "word"),
        ]))
        .unwrap();
        assert!(full.translate && full.words);
        assert_eq!(full.language, "pt");
        assert_eq!(full.temperature, Some(0.2));
        for bad in [
            vec![],
            vec![("deploy_id", "d"), ("task", "summarize")],
            vec![("deploy_id", "d"), ("language", "português")],
            vec![("deploy_id", "d"), ("temperature", "3")],
            vec![("deploy_id", "d"), ("timestamps", "char")],
        ] {
            assert!(Options::from_query(&query(&bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_multipart_carries_the_options_and_the_audio() {
        let options = Options::from_query(&query(&[
            ("deploy_id", "d"),
            ("language", "pt"),
            ("prompt", "olá"),
        ]))
        .unwrap();
        let (boundary, body) = multipart(&options, b"AUDIO", "wav");
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("name=\"response_format\"\r\n\r\nverbose_json\r\n"));
        assert!(text.contains("name=\"language\"\r\n\r\npt\r\n"));
        assert!(text.contains("name=\"translate\"\r\n\r\nfalse\r\n"));
        assert!(text.contains("name=\"prompt\"\r\n\r\nolá\r\n"));
        assert!(text.contains("filename=\"audio.wav\""));
        assert!(text.contains("\r\n\r\nAUDIO\r\n"));
        assert!(text.ends_with(&format!("--{boundary}--\r\n")));
    }

    #[test]
    fn verbose_json_becomes_segment_lines_and_a_done_line() {
        let answer = json!({"task": "transcribe", "language": "portuguese", "duration": 3.5,
        "text": " Olá mundo.\n Tudo bem? ",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.5, "text": " Olá mundo.", "tokens": [1, 2],
             "words": [{"word": " Olá", "start": 0.0, "end": 0.6, "probability": 0.9, "t_dtw": -1}]},
            {"id": 1, "start": 1.5, "end": 3.5, "text": " Tudo bem?"}
        ]});
        let segments = Options::from_query(&query(&[("deploy_id", "d")])).unwrap();
        let lines = answer_lines(&answer, &segments, Duration::from_millis(1234));
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["seg"]["text"], " Olá mundo.");
        assert!(lines[0]["seg"].get("words").is_none());
        assert!(lines[0]["seg"].get("tokens").is_none());
        assert_eq!(lines[2]["done"]["text"], "Olá mundo. Tudo bem?");
        assert_eq!(lines[2]["done"]["duration"], 3.5);
        assert_eq!(lines[2]["done"]["timings"]["total_ms"], 1234);
        let words =
            Options::from_query(&query(&[("deploy_id", "d"), ("timestamps", "word")])).unwrap();
        let lines = answer_lines(&answer, &words, Duration::ZERO);
        assert_eq!(lines[0]["seg"]["words"][0]["word"], " Olá");
        assert!(lines[0]["seg"]["words"][0].get("t_dtw").is_none());
    }

    /// A whisper-server stand-in: answers one `/inference` with
    /// `verbose_json` after checking the multipart it received.
    fn fake_server() -> (u16, thread::JoinHandle<String>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let request = http::read_request(&stream).unwrap();
            assert_eq!(request.path, "/inference");
            let body = String::from_utf8_lossy(&request.body).into_owned();
            assert!(request
                .header("content-type")
                .unwrap()
                .starts_with("multipart/form-data; boundary="));
            let answer = json!({"language": "en", "duration": 1.0, "text": " hello",
                "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": " hello"}]});
            http::respond_json(&stream, 200, &answer).unwrap();
            body
        });
        (port, handle)
    }

    fn post(port: u16, path: &str, token: &str, body: &[u8]) -> (u16, Vec<Value>) {
        let response = http::request(
            "POST",
            port,
            path,
            &[("authorization", &format!("Bearer {token}"))],
            Some(body),
            Duration::from_secs(10),
        )
        .unwrap();
        let status = response.status;
        let lines = response
            .body
            .lines()
            .map_while(Result::ok)
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(&line).unwrap())
            .collect();
        (status, lines)
    }

    #[test]
    fn the_bridge_transcribes_through_the_server_and_counts_in_flight() {
        let (server, handle) = fake_server();
        let bridge =
            Bridge::start(Arc::new(move |id: &str| (id == "d").then_some(server))).unwrap();
        let (status, lines) = post(
            bridge.port,
            "/pom/transcribe?deploy_id=d&language=en",
            &bridge.token,
            &wav(),
        );
        assert_eq!(status, 200);
        assert_eq!(lines[0]["seg"]["text"], " hello");
        assert_eq!(lines[1]["done"]["language"], "en");
        let sent = handle.join().unwrap();
        assert!(sent.contains("name=\"language\"\r\n\r\nen\r\n"));
        assert!(sent.contains("RIFF"));
        assert_eq!(bridge.counts.total(), 0);
    }

    #[test]
    fn the_bridge_refuses_strangers_unready_deployments_and_bad_audio() {
        let bridge = Bridge::start(Arc::new(|_: &str| None)).unwrap();
        let (status, _) = post(bridge.port, "/pom/transcribe?deploy_id=d", "wrong", &wav());
        assert_eq!(status, 401);
        let (_, lines) = post(
            bridge.port,
            "/pom/transcribe?deploy_id=d",
            &bridge.token,
            &wav(),
        );
        assert!(lines[0]["error"].as_str().unwrap().contains("not ready"));
        let ready = Bridge::start(Arc::new(|_: &str| Some(1))).unwrap();
        let (_, lines) = post(
            ready.port,
            "/pom/transcribe?deploy_id=d",
            &ready.token,
            b"\x1A\x45\xDF\xA3webm-head",
        );
        assert!(lines[0]["error"].as_str().unwrap().contains("WebM"));
        let mut stream = TcpStream::connect(("127.0.0.1", ready.port)).unwrap();
        write!(
            stream,
            "POST /pom/transcribe HTTP/1.1\r\ncontent-length: {}\r\n\r\n",
            http::MAX_BODY + 1
        )
        .unwrap();
        let mut answer = String::new();
        let _ = stream.read_to_string(&mut answer);
        assert!(answer.starts_with("HTTP/1.1 413"));
    }

    #[test]
    fn captions_for_what_is_not_speech_are_dropped() {
        assert_eq!(without_captions(" [MÚSICA DE FUNDO]"), "");
        assert_eq!(without_captions("[BLANK_AUDIO]\n"), "");
        assert_eq!(without_captions(" (risos) ♪ ♪ "), "");
        assert_eq!(without_captions(" *suspiro* ."), "");
        assert_eq!(
            without_captions(" Jarvis, [música] que horas são?"),
            "Jarvis, que horas são?"
        );
        assert_eq!(
            without_captions(" Olá mundo.\n Tudo bem? "),
            "Olá mundo. Tudo bem?"
        );
        assert_eq!(without_captions("3 * 4"), "3 * 4");
    }

    #[test]
    fn a_caption_segment_is_not_a_line() {
        let answer = json!({"language": "pt", "duration": 2.0, "text": " [MÚSICA DE FUNDO]\n Oi.",
            "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": " [MÚSICA DE FUNDO]"},
                         {"id": 1, "start": 1.0, "end": 2.0, "text": " Oi."}]});
        let options = Options::from_query(&query(&[("deploy_id", "d")])).unwrap();
        let lines = answer_lines(&answer, &options, Duration::from_millis(5));
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["seg"]["text"], " Oi.");
        assert_eq!(lines[1]["done"]["text"], "Oi.");
    }
}
