use super::*;

use crate::test_env::TestEnv;

/// The config these tests cluster against, and the sandbox it was built under,
/// as ONE binding.
///
/// `ZtoolsConfig::default()` names `~/…` paths — the twitter cache, the
/// collector checkout, the weekend data files — and resolves them through
/// `dirs::home_dir()`, which the shared sandbox redirects. A config built
/// outside the guard would resolve them against the operator's home, and
/// `cluster_tweets` reads the cache path, so "which config did this test get"
/// would be a race with every other test in the binary rather than a property
/// of this one.
fn sandboxed_config() -> (TestEnv, crate::config::ZtoolsConfig) {
    (TestEnv::new(), crate::config::ZtoolsConfig::default())
}

#[test]
fn test_cosine_similarity() {
    let a = vec![1.0, 0.0, 0.0];
    let b = vec![0.0, 1.0, 0.0];
    assert_exact!(cosine_similarity(&a, &b), 0.0);

    let c = vec![1.0, 0.0, 0.0];
    assert_exact!(cosine_similarity(&a, &c), 1.0);

    let d = vec![0.5, 0.5, 0.0];
    assert!(cosine_similarity(&a, &d) > 0.7);
}

#[test]
fn test_cluster_tweets_fallback() {
    let tweets = vec![
        Tweet {
            id: String::new(),
            screen_name: "u1".into(),
            text: "t1".into(),
            created_at: "now".into(),
            favorite_count: 0,
            retweet_count: 0,
            reply_to: None,
        },
        Tweet {
            id: String::new(),
            screen_name: "u2".into(),
            text: "t2".into(),
            created_at: "now".into(),
            favorite_count: 0,
            retweet_count: 0,
            reply_to: None,
        },
    ];

    let (env, config) = sandboxed_config();

    // A refused endpoint, so it triggers fallback
    let dead = crate::dead_endpoint::DeadEndpoint::hold();
    let result = cluster_tweets(&tweets, dead.url(), &config).clusters;

    // In fallback mode, it puts every tweet in its own cluster
    assert_eq!(result.len(), 2);
    assert_eq!(result[0].len(), 1);
    assert_eq!(result[1].len(), 1);
    drop(env);
}

#[test]
fn test_cluster_tweets_empty() {
    let tweets: Vec<Tweet> = vec![];
    let (env, config) = sandboxed_config();
    let dead = crate::dead_endpoint::DeadEndpoint::hold();
    let result = cluster_tweets(&tweets, dead.url(), &config).clusters;
    assert_empty!(result);
    drop(env);
}

#[test]
fn test_cosine_similarity_zero_vector() {
    let a = vec![0.0, 0.0, 0.0];
    let b = vec![1.0, 2.0, 3.0];
    assert_exact!(cosine_similarity(&a, &b), 0.0);
    assert_exact!(cosine_similarity(&b, &a), 0.0);
}

#[test]
fn test_cosine_similarity_opposite() {
    let a = vec![1.0, 0.0];
    let b = vec![-1.0, 0.0];
    assert!(cosine_similarity(&a, &b) < 0.9);
    let sim = cosine_similarity(&a, &b);
    assert!(sim < 0.0, "opposite vectors should be negative, got {sim}");
}

fn mock_tweet(name: &str) -> Tweet {
    Tweet {
        id: String::new(),
        screen_name: name.into(),
        text: format!("text of {name}"),
        created_at: "now".into(),
        favorite_count: 0,
        retweet_count: 0,
        reply_to: None,
    }
}

/// Local HTTP mock that answers every request with `status_line` + `body`.
/// Loopback only: no live endpoint is ever contacted.
fn serve(status_line: &'static str, body: &'static str) -> String {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        while let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf);
            let resp = format!(
                "{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status_line,
                body.len(),
                body
            );
            if stream.write_all(resp.as_bytes()).is_err() {
                break;
            }
        }
    });
    format!("http://{addr}")
}

#[test]
fn similar_tweets_merge_into_one_cluster_and_distant_ones_start_their_own() {
    // t0 and t1 point the same way (cosine ~0.999 >= the calibrated
    // threshold); t2 is orthogonal to t0 (cosine 0) so it must open a second
    // cluster.
    let body = r#"{"model":"potion-base-4M","data":[{"embedding":[1.0,1.0]},{"embedding":[1.0,0.9]},{"embedding":[-1.0,1.0]}]}"#;
    let url = serve("HTTP/1.1 200 OK", body);
    let tweets = vec![mock_tweet("t0"), mock_tweet("t1"), mock_tweet("t2")];
    let (env, config) = sandboxed_config();

    let result = cluster_tweets(&tweets, &url, &config).clusters;

    assert_eq!(
        result.len(),
        2,
        "one merged cluster plus one singleton: {result:?}"
    );
    assert_eq!(
        result[0].len(),
        2,
        "{:?}",
        result[0].iter().map(|t| &t.screen_name).collect::<Vec<_>>()
    );
    assert_eq!(result[0][0].screen_name, "t0");
    assert_eq!(result[0][1].screen_name, "t1");
    assert_eq!(result[1].len(), 1);
    assert_eq!(result[1][0].screen_name, "t2");
    drop(env);
}

#[test]
fn an_http_error_status_falls_back_to_singletons() {
    let url = serve("HTTP/1.1 500 Internal Server Error", "{}");
    let tweets = vec![mock_tweet("u1"), mock_tweet("u2"), mock_tweet("u3")];
    let (env, config) = sandboxed_config();

    let result = cluster_tweets(&tweets, &url, &config).clusters;

    assert_eq!(
        result.len(),
        3,
        "a failed embedding call must not merge anything"
    );
    assert!(result.iter().all(|c| c.len() == 1));
    drop(env);
}

#[test]
fn an_embedding_count_mismatch_falls_back_to_singletons() {
    // Two tweets but only one vector back: clustering would index out of sync
    // with the input, so the code must bail to singletons instead.
    let body = r#"{"model":"potion-base-4M","data":[{"embedding":[1.0,0.0]}]}"#;
    let url = serve("HTTP/1.1 200 OK", body);
    let tweets = vec![mock_tweet("u1"), mock_tweet("u2"), mock_tweet("u3")];
    let (env, config) = sandboxed_config();

    let result = cluster_tweets(&tweets, &url, &config).clusters;

    assert_eq!(result.len(), 3);
    assert!(result.iter().all(|c| c.len() == 1));
    drop(env);
}

fn off_reason(c: &Clustering) -> &str {
    let Outcome::Off { reason } = &c.outcome else {
        panic!("expected clustering to be off");
    };
    reason
}

#[test]
fn a_server_that_refuses_even_the_model_it_named_falls_back_to_singletons() {
    // The refusal names a calibrated model; asking for it is refused again.
    let body = r#"{"error":{"code":"unsupported_embedding_model","message":"no such model. Use 'potion-base-4M'"}}"#;
    let url = serve("HTTP/1.1 400 Bad Request", body);
    let tweets = vec![mock_tweet("u1"), mock_tweet("u2")];
    let (env, mut config) = sandboxed_config();
    config.twitter_embedding_model = Some("not-served".into());

    let result = cluster_tweets(&tweets, &url, &config);

    assert_eq!(result.clusters.len(), 2);
    assert!(
        off_reason(&result).contains("refuses 'potion-base-4M', the model it named"),
        "{}",
        off_reason(&result)
    );
    drop(env);
}

#[test]
fn an_answer_that_names_no_model_falls_back_to_singletons() {
    let body = r#"{"data":[{"embedding":[1.0,0.0]},{"embedding":[1.0,0.0]}]}"#;
    let url = serve("HTTP/1.1 200 OK", body);
    let tweets = vec![mock_tweet("u1"), mock_tweet("u2")];
    let (env, mut config) = sandboxed_config();
    config.twitter_embedding_model = None;

    let result = cluster_tweets(&tweets, &url, &config);

    assert_eq!(result.clusters.len(), 2);
    assert!(
        off_reason(&result).contains("did not say which embedding model"),
        "{}",
        off_reason(&result)
    );
    drop(env);
}

#[path = "embeddings_model_tests.rs"]
mod model_choice;

#[path = "embeddings_hebrew_tests.rs"]
mod hebrew_half;
