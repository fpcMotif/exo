//! ChatGPT-subscription login.
//!
//! Runs the PKCE OAuth flow against `auth.openai.com`, stores the tokens as an
//! `Secret::Oauth`, and points a model binding at the ChatGPT backend. A turn
//! then bills the user's ChatGPT plan instead of a metered API key.
//!
//! Access tokens are short lived, so `refresh_if_stale` mints a new one from the
//! refresh token before a turn starts. The store is append-only: a refresh
//! writes a new secret under the same name and re-registers the bindings that
//! pointed at the old one.

use std::collections::HashMap;
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, anyhow, bail};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD_NO_PAD, URL_SAFE_NO_PAD};
use clap::Subcommand;
use executor::{Binding, ExoHarness, PutSecretRequest, Secret, Uuid7};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Secret name `exo login chatgpt` writes, and the default model binding name.
pub(crate) const DEFAULT_SECRET_NAME: &str = "chatgpt";
/// Model the binding uses when the account list cannot be read. The API-key
/// catalog does not apply here: a ChatGPT plan serves its own model slugs.
pub(crate) const DEFAULT_UPSTREAM_MODEL: &str = "gpt-5.5";
/// Model list for the signed-in plan. `client_version` is required.
const MODELS_URL: &str = "https://chatgpt.com/backend-api/codex/models?client_version=0.154.0";
/// Responses endpoint that accepts ChatGPT OAuth tokens.
pub(crate) const CHATGPT_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";

// OpenAI accepts this client with one registered loopback redirect, so the port
// and the path are fixed rather than chosen. Any other pair sends the browser to
// `chatgpt.com/auth/login_with?callback_path=/` instead of back here.
const CLIENT_ID: &str = "app_69a1d78e929881919bba0dbda1f6436d";
const AUTHORIZE_URL: &str = "https://auth.openai.com/oauth/authorize";
const TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const SCOPE: &str = "openid profile email offline_access";
const DEFAULT_CALLBACK_PORT: u16 = 1455;
const CALLBACK_PATH: &str = "/auth/callback";
const LOGIN_TIMEOUT: Duration = Duration::from_secs(300);
const TOKEN_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Refresh this long before `exp`, so a turn never starts on a dying token.
const REFRESH_MARGIN: Duration = Duration::from_secs(300);
/// JWT claim that carries the ChatGPT account id and plan.
const AUTH_CLAIM: &str = "https://api.openai.com/auth";

#[derive(Debug, Subcommand)]
pub(crate) enum LoginCommands {
    /// Log in with a ChatGPT subscription and register a model binding for it.
    Chatgpt(Box<ChatgptLoginArgs>),
    /// Show the stored ChatGPT login: account, plan, and token expiry.
    Status {
        /// Secret holding the credentials (default: "chatgpt").
        #[arg(long, default_value = DEFAULT_SECRET_NAME)]
        secret: String,
    },
    /// Mint a fresh access token from the stored refresh token.
    Refresh {
        #[arg(long, default_value = DEFAULT_SECRET_NAME)]
        secret: String,
        /// Refresh even when the current token is still valid.
        #[arg(long)]
        force: bool,
    },
}

#[derive(Debug, clap::Args)]
pub(crate) struct ChatgptLoginArgs {
    /// Secret name to write the credentials to.
    #[arg(long, default_value = DEFAULT_SECRET_NAME)]
    pub(crate) secret: String,
    /// Model binding to register (default: the secret name). Empty skips it.
    #[arg(long)]
    pub(crate) bind: Option<String>,
    /// Upstream model the binding sends to (default: the plan's first model).
    #[arg(long)]
    pub(crate) model: Option<String>,
    /// Port for the local OAuth callback (default: 1455, the port OpenAI
    /// redirects to). Only useful with a client that registered another one.
    #[arg(long)]
    pub(crate) port: Option<u16>,
    /// Print the authorization URL instead of opening a browser.
    #[arg(long)]
    pub(crate) no_browser: bool,
    /// Skip the browser and import the login the Codex CLI already stored.
    #[arg(long)]
    pub(crate) from_codex: bool,
    /// Codex state directory to import from (default: $CODEX_HOME, else ~/.codex).
    #[arg(long)]
    pub(crate) codex_home: Option<std::path::PathBuf>,
}

/// A ChatGPT OAuth credential, as stored in `Secret::Oauth`.
#[derive(Debug, Clone)]
pub(crate) struct Credentials {
    pub(crate) access_token: String,
    pub(crate) refresh_token: Option<String>,
}

impl Credentials {
    fn claims(&self) -> Option<TokenClaims> {
        TokenClaims::decode(&self.access_token)
    }

    /// Seconds left before the access token expires, or `None` when the token
    /// carries no readable `exp`.
    fn expires_in(&self) -> Option<Duration> {
        let expires_at = self.claims()?.exp?;
        let now = unix_now();
        (expires_at > now).then(|| Duration::from_secs((expires_at - now) as u64))
    }

    fn is_stale(&self) -> bool {
        match self.expires_in() {
            Some(remaining) => remaining <= REFRESH_MARGIN,
            // No decodable expiry: treat it as fresh rather than burning the
            // refresh token on every turn.
            None => false,
        }
    }
}

#[derive(Debug, Default)]
struct TokenClaims {
    exp: Option<i64>,
    email: Option<String>,
    account_id: Option<String>,
    plan: Option<String>,
}

impl TokenClaims {
    fn decode(access_token: &str) -> Option<Self> {
        let payload = access_token.split('.').nth(1)?;
        let decoded = URL_SAFE_NO_PAD
            .decode(payload)
            .or_else(|_| STANDARD_NO_PAD.decode(payload))
            .ok()?;
        let value: serde_json::Value = serde_json::from_slice(&decoded).ok()?;
        let auth = value.get(AUTH_CLAIM);
        Some(Self {
            exp: value.get("exp").and_then(serde_json::Value::as_i64),
            email: string_field(&value, "email"),
            account_id: auth.and_then(|auth| string_field(auth, "chatgpt_account_id")),
            plan: auth.and_then(|auth| string_field(auth, "chatgpt_plan_type")),
        })
    }
}

fn string_field(value: &serde_json::Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

pub(crate) async fn handle(exoharness: &dyn ExoHarness, command: LoginCommands) -> Result<()> {
    match command {
        LoginCommands::Chatgpt(args) => login(exoharness, *args).await,
        LoginCommands::Status { secret } => status(exoharness, &secret).await,
        LoginCommands::Refresh { secret, force } => {
            let credentials = load(exoharness, &secret)
                .await?
                .ok_or_else(|| missing_login(&secret))?;
            if !force && !credentials.is_stale() {
                let remaining = credentials.expires_in().unwrap_or_default();
                println!(
                    "access token is still valid for {}; pass --force to refresh anyway",
                    format_duration(remaining)
                );
                return Ok(());
            }
            let refreshed = refresh(exoharness, &secret, &credentials).await?;
            print_summary(&secret, &refreshed);
            Ok(())
        }
    }
}

async fn login(exoharness: &dyn ExoHarness, args: ChatgptLoginArgs) -> Result<()> {
    if args.from_codex {
        let imported = read_codex_login(args.codex_home.as_deref())?;
        return finish_login(exoharness, &args, imported, "imported from the Codex CLI").await;
    }
    let verifier = random_token();
    let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
    let state = random_token();

    let (listener, port) = bind_callback_listener(args.port).await?;
    let redirect_uri = format!("http://localhost:{port}{CALLBACK_PATH}");
    let authorize_url = authorize_url(&redirect_uri, &challenge, &state);

    println!("Sign in with your ChatGPT account:\n\n  {authorize_url}\n");
    if !args.no_browser {
        open_browser(&authorize_url);
    }
    println!("Waiting for the callback on {redirect_uri} ...");

    let code = tokio::time::timeout(LOGIN_TIMEOUT, wait_for_callback(&listener, &state))
        .await
        .map_err(|_| anyhow!("timed out waiting for the browser callback"))??;

    let credentials = exchange_code(&code, &verifier, &redirect_uri).await?;
    finish_login(exoharness, &args, credentials, "signed in").await
}

/// Stores the credentials, registers the binding, and reports what a turn will
/// use. An imported token is usually expired, so it refreshes first.
async fn finish_login(
    exoharness: &dyn ExoHarness,
    args: &ChatgptLoginArgs,
    credentials: Credentials,
    source: &str,
) -> Result<()> {
    println!("{source}.");
    let mut credentials = credentials;
    let mut secret_id = store(exoharness, &args.secret, &credentials).await?;
    if credentials.is_stale() {
        credentials = refresh(exoharness, &args.secret, &credentials).await?;
        secret_id = newest_secret_id(exoharness, &args.secret)
            .await?
            .unwrap_or(secret_id);
    }

    let available = list_models(&credentials.access_token).await.unwrap_or_default();
    if !available.is_empty() {
        println!("models on this plan: {}", available.join(", "));
    }
    let model = args
        .model
        .clone()
        .or_else(|| available.first().cloned())
        .unwrap_or_else(|| DEFAULT_UPSTREAM_MODEL.to_string());

    let binding = args.bind.clone().unwrap_or_else(|| args.secret.clone());
    if !binding.is_empty() {
        exoharness
            .put_binding(Binding::Llm {
                name: binding.clone(),
                model: model.clone(),
                base_url: Some(CHATGPT_BASE_URL.to_string()),
                secret_id: Some(secret_id),
            })
            .await?;
        println!("registered model {binding} -> {model} (ChatGPT)");
    }
    print_summary(&args.secret, &credentials);
    if !binding.is_empty() {
        println!("\nStart a turn with:\n  exo repl --model {binding}");
    }
    Ok(())
}

/// Model slugs the signed-in plan serves, best first. A ChatGPT plan exposes
/// its own catalog, which does not match the API-key model names.
async fn list_models(access_token: &str) -> Result<Vec<String>> {
    let response = reqwest::Client::new()
        .get(MODELS_URL)
        .timeout(TOKEN_REQUEST_TIMEOUT)
        .bearer_auth(access_token)
        .header("OpenAI-Beta", "responses=experimental")
        .header("originator", "exo")
        .send()
        .await?
        .error_for_status()?;
    let body: ModelsResponse = response.json().await?;
    Ok(body
        .models
        .into_iter()
        .filter_map(|model| model.slug.or(model.id))
        .collect())
}

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    #[serde(default)]
    models: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    #[serde(default)]
    slug: Option<String>,
    #[serde(default)]
    id: Option<String>,
}

/// Reads the tokens the Codex CLI keeps in `auth.json`.
fn read_codex_login(codex_home: Option<&std::path::Path>) -> Result<Credentials> {
    let home = codex_home
        .map(std::path::Path::to_path_buf)
        .or_else(|| std::env::var_os("CODEX_HOME").map(std::path::PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|home| std::path::PathBuf::from(home).join(".codex")))
        .ok_or_else(|| anyhow!("cannot find a Codex home; pass --codex-home"))?;
    let path = home.join("auth.json");
    let contents = std::fs::read_to_string(&path)
        .with_context(|| format!("cannot read {}; run `codex login` first", path.display()))?;
    let file: CodexAuthFile = serde_json::from_str(&contents)
        .with_context(|| format!("{} is not a Codex auth file", path.display()))?;
    let tokens = file.tokens.ok_or_else(|| {
        anyhow!(
            "{} holds no ChatGPT tokens; run `codex login` and pick the subscription",
            path.display()
        )
    })?;
    Ok(Credentials {
        access_token: tokens.access_token,
        refresh_token: Some(tokens.refresh_token),
    })
}

#[derive(Debug, Deserialize)]
struct CodexAuthFile {
    tokens: Option<CodexTokens>,
}

#[derive(Debug, Deserialize)]
struct CodexTokens {
    access_token: String,
    refresh_token: String,
}

/// Listens on the callback port. There is no fallback port: OpenAI redirects
/// only to the registered `http://localhost:1455/auth/callback`, so a different
/// port ends the sign-in on chatgpt.com instead of here.
async fn bind_callback_listener(requested: Option<u16>) -> Result<(TcpListener, u16)> {
    let port = requested.unwrap_or(DEFAULT_CALLBACK_PORT);
    let listener = TcpListener::bind(("127.0.0.1", port))
        .await
        .with_context(|| {
            format!(
                "cannot listen on 127.0.0.1:{port}; another sign-in (exo or codex) is probably \
                 still running — stop it and try again"
            )
        })?;
    Ok((listener, port))
}

async fn status(exoharness: &dyn ExoHarness, secret: &str) -> Result<()> {
    let Some(credentials) = load(exoharness, secret).await? else {
        bail!(missing_login(secret));
    };
    print_summary(secret, &credentials);
    Ok(())
}

fn print_summary(secret: &str, credentials: &Credentials) {
    let claims = credentials.claims().unwrap_or_default();
    println!("secret:  {secret}");
    println!("account: {}", claims.email.unwrap_or_else(|| "-".to_string()));
    println!(
        "id:      {}",
        claims.account_id.unwrap_or_else(|| "-".to_string())
    );
    println!("plan:    {}", claims.plan.unwrap_or_else(|| "-".to_string()));
    println!(
        "expires: {}",
        credentials
            .expires_in()
            .map(|remaining| format!("in {}", format_duration(remaining)))
            .unwrap_or_else(|| "unknown".to_string())
    );
}

fn format_duration(duration: Duration) -> String {
    let total = duration.as_secs();
    let (hours, minutes) = (total / 3600, (total % 3600) / 60);
    if hours > 0 {
        format!("{hours}h {minutes}m")
    } else {
        format!("{minutes}m")
    }
}

fn missing_login(secret: &str) -> anyhow::Error {
    anyhow!("no ChatGPT login stored as {secret:?}; run `exo login chatgpt`")
}

/// Newest credentials stored under `name`, or `None` when there is no such
/// secret. A key secret under the same name is not a ChatGPT login.
pub(crate) async fn load(exoharness: &dyn ExoHarness, name: &str) -> Result<Option<Credentials>> {
    let Some(id) = newest_secret_id(exoharness, name).await? else {
        return Ok(None);
    };
    match exoharness.get_secret(&id).await? {
        Some(Secret::Oauth {
            access_token,
            refresh_token,
        }) => Ok(Some(Credentials {
            access_token,
            refresh_token,
        })),
        _ => Ok(None),
    }
}

async fn newest_secret_id(exoharness: &dyn ExoHarness, name: &str) -> Result<Option<Uuid7>> {
    Ok(exoharness
        .list_secrets()
        .await?
        .into_iter()
        .filter(|secret| secret.name == name)
        .max_by_key(|secret| secret.id)
        .map(|secret| secret.id))
}

async fn store(
    exoharness: &dyn ExoHarness,
    name: &str,
    credentials: &Credentials,
) -> Result<Uuid7> {
    exoharness
        .put_secret(PutSecretRequest {
            name: name.to_string(),
            secret: Secret::Oauth {
                access_token: credentials.access_token.clone(),
                refresh_token: credentials.refresh_token.clone(),
            },
        })
        .await
}

/// Mints a fresh access token, stores it, and re-points every model binding that
/// used the previous secret. Returns the stored credentials.
pub(crate) async fn refresh(
    exoharness: &dyn ExoHarness,
    name: &str,
    credentials: &Credentials,
) -> Result<Credentials> {
    let refresh_token = credentials
        .refresh_token
        .clone()
        .ok_or_else(|| anyhow!("stored ChatGPT login has no refresh token; run `exo login chatgpt` again"))?;
    let previous = newest_secret_id(exoharness, name).await?;
    let refreshed = exchange_refresh_token(&refresh_token).await?;
    let secret_id = store(exoharness, name, &refreshed).await?;
    if let Some(previous) = previous {
        repoint_bindings(exoharness, previous, secret_id).await?;
    }
    Ok(refreshed)
}

/// Refreshes when the stored access token is close to expiry. A missing login is
/// not an error: the agent may be running on an API key instead.
pub(crate) async fn refresh_if_stale(exoharness: &dyn ExoHarness, name: &str) -> Result<()> {
    let Some(credentials) = load(exoharness, name).await? else {
        return Ok(());
    };
    if !credentials.is_stale() {
        return Ok(());
    }
    match refresh(exoharness, name, &credentials).await {
        Ok(_) => Ok(()),
        Err(error) => {
            // A dead refresh token must not block commands that don't use it.
            eprintln!("warning: could not refresh the ChatGPT login: {error:#}");
            Ok(())
        }
    }
}

async fn repoint_bindings(
    exoharness: &dyn ExoHarness,
    previous: Uuid7,
    current: Uuid7,
) -> Result<()> {
    let mut latest: HashMap<String, Binding> = HashMap::new();
    for record in exoharness.list_bindings().await? {
        if let Binding::Llm { name, .. } = &record.binding {
            latest.insert(name.clone(), record.binding.clone());
        }
    }
    for binding in latest.into_values() {
        let Binding::Llm {
            name,
            model,
            base_url,
            secret_id: Some(secret_id),
        } = binding
        else {
            continue;
        };
        if secret_id != previous {
            continue;
        }
        exoharness
            .put_binding(Binding::Llm {
                name,
                model,
                base_url,
                secret_id: Some(current),
            })
            .await?;
    }
    Ok(())
}

fn authorize_url(redirect_uri: &str, challenge: &str, state: &str) -> String {
    let params = [
        ("client_id", CLIENT_ID),
        ("redirect_uri", redirect_uri),
        ("response_type", "code"),
        ("scope", SCOPE),
        ("state", state),
        ("code_challenge", challenge),
        ("code_challenge_method", "S256"),
        // The sign-in page needs both flags to hand a subscription token back to
        // a local client.
        ("id_token_add_organizations", "true"),
        ("codex_cli_simplified_flow", "true"),
    ];
    let query = params
        .iter()
        .map(|(key, value)| format!("{key}={}", urlencode(value)))
        .collect::<Vec<_>>()
        .join("&");
    format!("{AUTHORIZE_URL}?{query}")
}

fn urlencode(value: &str) -> String {
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (byte as char).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

fn open_browser(url: &str) {
    let opener = if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let _ = Command::new(opener).arg(url).spawn();
}

/// Serves the redirect, rejecting callbacks whose `state` is not ours.
async fn wait_for_callback(listener: &TcpListener, expected_state: &str) -> Result<String> {
    loop {
        let (mut stream, _) = listener.accept().await?;
        let mut buffer = vec![0_u8; 8192];
        let read = stream.read(&mut buffer).await?;
        let request = String::from_utf8_lossy(&buffer[..read]).to_string();
        let Some(target) = request.split_whitespace().nth(1) else {
            respond(&mut stream, "Malformed request.").await;
            continue;
        };
        let Some(query) = target.split_once('?').map(|(_, query)| query) else {
            respond(&mut stream, "Waiting for the OpenAI callback.").await;
            continue;
        };
        let params = parse_query(query);
        if let Some(error) = params.get("error") {
            respond(&mut stream, "Sign-in failed. Return to the terminal.").await;
            bail!("authorization failed: {error}");
        }
        let (Some(code), Some(state)) = (params.get("code"), params.get("state")) else {
            respond(&mut stream, "Waiting for the OpenAI callback.").await;
            continue;
        };
        if state != expected_state {
            respond(&mut stream, "Unexpected state. Start the login again.").await;
            bail!("callback state did not match the request");
        }
        respond(&mut stream, "Signed in. You can close this tab.").await;
        return Ok(code.clone());
    }
}

async fn respond(stream: &mut tokio::net::TcpStream, message: &str) {
    let body = format!("<!doctype html><meta charset=utf-8><p>{message}</p>");
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes()).await;
    let _ = stream.flush().await;
}

fn parse_query(query: &str) -> HashMap<String, String> {
    query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(key, value)| (key.to_string(), urldecode(value)))
        .collect()
}

fn urldecode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            b'%' if index + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(byte) => {
                        out.push(byte);
                        index += 3;
                    }
                    Err(_) => {
                        out.push(bytes[index]);
                        index += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

#[derive(Debug, Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: Option<String>,
}

async fn exchange_code(code: &str, verifier: &str, redirect_uri: &str) -> Result<Credentials> {
    post_token(&[
        ("grant_type", "authorization_code"),
        ("code", code),
        ("redirect_uri", redirect_uri),
        ("client_id", CLIENT_ID),
        ("code_verifier", verifier),
    ])
    .await
    .context("exchanging the authorization code failed")
}

async fn exchange_refresh_token(refresh_token: &str) -> Result<Credentials> {
    let refreshed = post_token(&[
        ("grant_type", "refresh_token"),
        ("refresh_token", refresh_token),
        ("client_id", CLIENT_ID),
    ])
    .await
    .context("refreshing the ChatGPT access token failed")?;
    Ok(Credentials {
        access_token: refreshed.access_token,
        // OpenAI omits the refresh token when it does not rotate it.
        refresh_token: refreshed
            .refresh_token
            .or_else(|| Some(refresh_token.to_string())),
    })
}

async fn post_token(form: &[(&str, &str)]) -> Result<Credentials> {
    let response = reqwest::Client::new()
        .post(TOKEN_URL)
        .timeout(TOKEN_REQUEST_TIMEOUT)
        .form(form)
        .send()
        .await?;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("{status}: {}", body.trim());
    }
    let token: TokenResponse = serde_json::from_str(&body)
        .with_context(|| format!("unexpected token response: {}", body.trim()))?;
    Ok(Credentials {
        access_token: token.access_token,
        refresh_token: token.refresh_token,
    })
}

fn random_token() -> String {
    let mut bytes = Vec::with_capacity(32);
    bytes.extend_from_slice(uuid::Uuid::new_v4().as_bytes());
    bytes.extend_from_slice(uuid::Uuid::new_v4().as_bytes());
    URL_SAFE_NO_PAD.encode(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token_with_claims(claims: serde_json::Value) -> String {
        let payload = URL_SAFE_NO_PAD.encode(claims.to_string());
        format!("header.{payload}.signature")
    }

    #[test]
    fn reads_account_and_plan_from_the_access_token() {
        let token = token_with_claims(serde_json::json!({
            "exp": unix_now() + 3600,
            "email": "user@example.com",
            AUTH_CLAIM: { "chatgpt_account_id": "acct_1", "chatgpt_plan_type": "pro" },
        }));
        let claims = TokenClaims::decode(&token).expect("claims");
        assert_eq!(claims.email.as_deref(), Some("user@example.com"));
        assert_eq!(claims.account_id.as_deref(), Some("acct_1"));
        assert_eq!(claims.plan.as_deref(), Some("pro"));
    }

    #[test]
    fn a_token_inside_the_refresh_margin_is_stale() {
        let fresh = Credentials {
            access_token: token_with_claims(serde_json::json!({ "exp": unix_now() + 3600 })),
            refresh_token: Some("refresh".to_string()),
        };
        let dying = Credentials {
            access_token: token_with_claims(serde_json::json!({ "exp": unix_now() + 60 })),
            refresh_token: Some("refresh".to_string()),
        };
        assert!(!fresh.is_stale());
        assert!(dying.is_stale());
    }

    #[test]
    fn an_opaque_token_is_never_treated_as_stale() {
        let credentials = Credentials {
            access_token: "not-a-jwt".to_string(),
            refresh_token: None,
        };
        assert!(!credentials.is_stale());
    }

    #[test]
    fn the_authorize_url_carries_the_pkce_challenge() {
        let url = authorize_url("http://localhost:1455/auth/callback", "challenge", "state");
        assert!(url.starts_with(AUTHORIZE_URL));
        assert!(url.contains(&format!("client_id={CLIENT_ID}")));
        assert!(url.contains("code_challenge=challenge"));
        assert!(url.contains("code_challenge_method=S256"));
        assert!(url.contains("redirect_uri=http%3A%2F%2Flocalhost%3A1455%2Fauth%2Fcallback"));
        assert!(url.contains("scope=openid%20profile%20email%20offline_access"));
        // Without both flags the sign-in never hands a token to a local client.
        assert!(url.contains("id_token_add_organizations=true"));
        assert!(url.contains("codex_cli_simplified_flow=true"));
    }

    #[test]
    fn imports_the_codex_auth_file() {
        let home = std::env::temp_dir().join(format!("exo-codex-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&home).expect("codex home");
        std::fs::write(
            home.join("auth.json"),
            serde_json::json!({
                "OPENAI_API_KEY": null,
                "tokens": {
                    "id_token": "id",
                    "access_token": "access",
                    "refresh_token": "refresh",
                    "account_id": "acct_1",
                },
            })
            .to_string(),
        )
        .expect("auth file");

        let credentials = read_codex_login(Some(&home)).expect("import");
        assert_eq!(credentials.access_token, "access");
        assert_eq!(credentials.refresh_token.as_deref(), Some("refresh"));
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn parses_the_callback_query() {
        let params = parse_query("code=abc%2F123&state=xyz");
        assert_eq!(params.get("code").map(String::as_str), Some("abc/123"));
        assert_eq!(params.get("state").map(String::as_str), Some("xyz"));
    }
}
