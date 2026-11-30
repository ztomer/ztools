//! `ask` against a socket: a served error status and a dead port are each a
//! refusal that names its reason, never an empty answer to score.

use super::*;

/// A loopback server answering every request with `status` and `body`.
fn answer_with(status: &'static str, body: &'static str) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            );
        }
    });
    format!("http://{addr}/v1/chat/completions")
}

#[test]
fn an_http_error_or_no_answer_is_a_refusal_naming_it() {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();
    let payload = serde_json::json!({});
    let url = answer_with("503 Service Unavailable", "{}");
    match ask(&client, &url, &payload) {
        Answer::Refused { reason, detail } => {
            assert!(reason.contains("answered HTTP 503"), "{reason}");
            assert_eq!(reason, detail);
        }
        Answer::Content(c) => panic!("a 503 is not an answer: {c:?}"),
    }
    let dead = crate::dead_endpoint::DeadEndpoint::hold();
    let url = format!("{}/v1/chat/completions", dead.url());
    match ask(&client, &url, &payload) {
        Answer::Refused { reason, detail } => {
            assert!(reason.contains("gave no answer"), "{reason}");
            assert!(detail.starts_with(&reason), "{detail}");
        }
        Answer::Content(c) => panic!("a dead server is not an answer: {c:?}"),
    }
}
