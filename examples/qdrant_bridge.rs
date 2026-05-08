//! TurboQuant bridge with real OpenAI embeddings + Qdrant HTTP API.
//!
//! Architecture:
//!   App -> OpenAI embeddings -> Qdrant ANN -> TurboQuant rerank -> LLM
//!
//! Required env vars:
//! - OPENAI_API_KEY
//! - OPENAI_EMBEDDING_MODEL (optional, default: text-embedding-3-small)
//! - QDRANT_URL (optional, default: http://localhost:6333)
//! - QDRANT_COLLECTION (optional, default: turboquant_docs)
//! - QDRANT_API_KEY (optional)

use std::cmp::Ordering;
use std::collections::HashMap;
use std::env;
use std::process::Command;

use qdrant_client::Qdrant;
use serde_json::{json, Value};
use turboquant::turboquant_prod::{ProdQuantized, TurboQuantProd};
use turboquant::utils::normalize;
use turboquant::{Result, TurboQuantError};

#[derive(Debug, Clone)]
struct IngestRequest {
    id: String,
    text: String,
}

#[derive(Debug, Clone)]
struct SearchResult {
    id: String,
    text: String,
    score: f64,
}

#[derive(Debug, Clone)]
struct Candidate {
    id: String,
    text: String,
}

trait EmbeddingClient {
    fn embed_text(&self, text: &str) -> Result<Vec<f64>>;
}

trait VectorDb {
    fn upsert(&mut self, id: &str, embedding: &[f64], text: &str) -> Result<()>;
    fn search(&self, query_embedding: &[f64], top_k: usize) -> Result<Vec<Candidate>>;
}

trait QuantizedStore {
    fn put(&mut self, id: &str, quantized: ProdQuantized) -> Result<()>;
    fn get(&self, id: &str) -> Option<&ProdQuantized>;
}

struct TurboQuantBridge<E: EmbeddingClient, V: VectorDb, Q: QuantizedStore> {
    embedder: E,
    vecdb: V,
    quant_store: Q,
    quantizer: TurboQuantProd,
}

impl<E: EmbeddingClient, V: VectorDb, Q: QuantizedStore> TurboQuantBridge<E, V, Q> {
    fn new(embedder: E, vecdb: V, quant_store: Q, dim: usize, bits: u8, seed: u64) -> Result<Self> {
        Ok(Self {
            embedder,
            vecdb,
            quant_store,
            quantizer: TurboQuantProd::new(dim, bits, seed)?,
        })
    }

    fn ingest(&mut self, request: IngestRequest) -> Result<()> {
        let embedding = self.embedder.embed_text(&request.text)?;
        if embedding.len() != self.quantizer.dim {
            return Err(TurboQuantError::DimensionMismatch {
                expected: self.quantizer.dim,
                got: embedding.len(),
            });
        }

        let unit = normalize(&embedding)?;
        self.vecdb.upsert(&request.id, &unit, &request.text)?;

        let quantized = self.quantizer.quantize(&unit)?;
        self.quant_store.put(&request.id, quantized)?;
        Ok(())
    }

    fn search(&self, query_text: &str, ann_top_k: usize, final_top_n: usize) -> Result<Vec<SearchResult>> {
        let query = self.embedder.embed_text(query_text)?;
        if query.len() != self.quantizer.dim {
            return Err(TurboQuantError::DimensionMismatch {
                expected: self.quantizer.dim,
                got: query.len(),
            });
        }
        let unit_query = normalize(&query)?;

        let candidates = self.vecdb.search(&unit_query, ann_top_k)?;
        let mut reranked = Vec::new();
        for candidate in candidates {
            if let Some(qvec) = self.quant_store.get(&candidate.id) {
                let score = self.quantizer.estimate_inner_product(qvec, &unit_query)?;
                reranked.push(SearchResult {
                    id: candidate.id,
                    text: candidate.text,
                    score,
                });
            }
        }

        reranked.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
        reranked.truncate(final_top_n.min(reranked.len()));
        Ok(reranked)
    }
}

struct OpenAiEmbeddingClient {
    api_key: String,
    model: String,
}

impl OpenAiEmbeddingClient {
    fn from_env() -> Result<Self> {
        let api_key = env::var("OPENAI_API_KEY").map_err(|_| {
            TurboQuantError::ModelConfig("missing OPENAI_API_KEY environment variable".into())
        })?;
        let model =
            env::var("OPENAI_EMBEDDING_MODEL").unwrap_or_else(|_| "text-embedding-3-small".into());
        Ok(Self { api_key, model })
    }
}

impl EmbeddingClient for OpenAiEmbeddingClient {
    fn embed_text(&self, text: &str) -> Result<Vec<f64>> {
        let body = json!({
            "model": self.model,
            "input": text,
        });
        let response = http_json(
            "POST",
            "https://api.openai.com/v1/embeddings",
            Some(&self.api_key),
            &body,
        )?;

        let values = response
            .get("data")
            .and_then(Value::as_array)
            .and_then(|rows| rows.first())
            .and_then(|first| first.get("embedding"))
            .and_then(Value::as_array)
            .ok_or_else(|| {
                TurboQuantError::Internal("OpenAI response missing embedding vector".into())
            })?;

        values
            .iter()
            .map(|value| {
                value.as_f64().ok_or_else(|| {
                    TurboQuantError::Internal("OpenAI embedding contains non-numeric value".into())
                })
            })
            .collect()
    }
}

struct QdrantHttpClient {
    base_url: String,
    collection: String,
    api_key: Option<String>,
}

impl QdrantHttpClient {
    fn from_env() -> Self {
        Self {
            base_url: env::var("QDRANT_URL").unwrap_or_else(|_| "http://localhost:6333".into()),
            collection: env::var("QDRANT_COLLECTION").unwrap_or_else(|_| "turboquant_docs".into()),
            api_key: env::var("QDRANT_API_KEY").ok(),
        }
    }

    fn ensure_collection(&self, dim: usize) -> Result<()> {
        let url = format!("{}/collections/{}", self.base_url, self.collection);
        let body = json!({
            "vectors": {
                "size": dim,
                "distance": "Cosine"
            }
        });
        http_json("PUT", &url, self.api_key.as_deref(), &body)?;
        Ok(())
    }
}

struct QdrantVecDb {
    client: QdrantHttpClient,
    texts: HashMap<String, String>,
}

impl QdrantVecDb {
    fn new(client: QdrantHttpClient) -> Self {
        Self {
            client,
            texts: HashMap::new(),
        }
    }
}

impl VectorDb for QdrantVecDb {
    fn upsert(&mut self, id: &str, embedding: &[f64], text: &str) -> Result<()> {
        let url = format!(
            "{}/collections/{}/points",
            self.client.base_url, self.client.collection
        );
        let body = json!({
            "points": [
                {
                    "id": id,
                    "vector": embedding,
                    "payload": {
                        "text": text
                    }
                }
            ]
        });
        http_json("PUT", &url, self.client.api_key.as_deref(), &body)?;
        self.texts.insert(id.to_string(), text.to_string());
        Ok(())
    }

    fn search(&self, query_embedding: &[f64], top_k: usize) -> Result<Vec<Candidate>> {
        let url = format!(
            "{}/collections/{}/points/search",
            self.client.base_url, self.client.collection
        );
        let body = json!({
            "vector": query_embedding,
            "limit": top_k,
            "with_payload": true
        });
        let response = http_json("POST", &url, self.client.api_key.as_deref(), &body)?;
        let points = response
            .get("result")
            .and_then(Value::as_array)
            .ok_or_else(|| TurboQuantError::Internal("Qdrant search response missing result".into()))?;

        let mut out = Vec::with_capacity(points.len());
        for point in points {
            let id = point
                .get("id")
                .and_then(|value| {
                    value
                        .as_str()
                        .map(ToOwned::to_owned)
                        .or_else(|| value.as_i64().map(|n| n.to_string()))
                })
                .ok_or_else(|| TurboQuantError::Internal("Qdrant point missing id".into()))?;

            let text = point
                .get("payload")
                .and_then(|payload| payload.get("text"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| self.texts.get(&id).cloned())
                .unwrap_or_default();

            out.push(Candidate { id, text });
        }
        Ok(out)
    }
}

#[derive(Default)]
struct InMemoryQuantStore {
    blobs: HashMap<String, ProdQuantized>,
}

impl QuantizedStore for InMemoryQuantStore {
    fn put(&mut self, id: &str, quantized: ProdQuantized) -> Result<()> {
        self.blobs.insert(id.to_string(), quantized);
        Ok(())
    }

    fn get(&self, id: &str) -> Option<&ProdQuantized> {
        self.blobs.get(id)
    }
}

fn main() -> Result<()> {
    let bits = 4;
    let seed = 42;

    qdrant_sdk_smoke_check_from_env();

    let embedder = OpenAiEmbeddingClient::from_env()?;
    let probe = embedder.embed_text("dimension probe for qdrant collection")?;
    let dim = probe.len();
    println!("Embedding model dimension: {dim}");

    let client = QdrantHttpClient::from_env();
    client.ensure_collection(dim)?;

    let vecdb = QdrantVecDb::new(client);
    let quant_store = InMemoryQuantStore::default();
    let mut bridge = TurboQuantBridge::new(embedder, vecdb, quant_store, dim, bits, seed)?;

    let docs = vec![
        IngestRequest {
            id: "doc-1".into(),
            text: "Qdrant is a high-performance vector database".into(),
        },
        IngestRequest {
            id: "doc-2".into(),
            text: "TurboQuant compresses vectors for KV-cache and reranking".into(),
        },
        IngestRequest {
            id: "doc-3".into(),
            text: "Rust services can connect LLM APIs and vector databases".into(),
        },
        IngestRequest {
            id: "doc-4".into(),
            text: "Use the same embedding model for both documents and query vectors".into(),
        },
    ];
    for doc in docs {
        bridge.ingest(doc)?;
    }

    let results = bridge.search("How can I connect LLM, Qdrant, and quantization?", 10, 3)?;
    println!("Top reranked results:");
    for (rank, item) in results.iter().enumerate() {
        println!(
            "{}. {} (score={:.5}) -> {}",
            rank + 1,
            item.id,
            item.score,
            item.text
        );
    }
    println!("\nSuccess: real OpenAI embeddings + real Qdrant ANN + TurboQuant rerank.");

    Ok(())
}

fn http_json(method: &str, url: &str, bearer_token: Option<&str>, body: &Value) -> Result<Value> {
    let mut command = Command::new("curl");
    command.arg("-sS").arg("-X").arg(method).arg(url);
    command.arg("-H").arg("Content-Type: application/json");
    if let Some(token) = bearer_token {
        command
            .arg("-H")
            .arg(format!("Authorization: Bearer {token}"));
        command.arg("-H").arg(format!("api-key: {token}"));
    }
    command.arg("-d").arg(body.to_string());

    let output = command.output().map_err(|error| {
        TurboQuantError::Io(format!("failed to execute curl for {url}: {error}"))
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(TurboQuantError::Io(format!(
            "curl request failed for {url}: {stderr}"
        )));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let value: Value = serde_json::from_str(&stdout).map_err(|error| {
        TurboQuantError::Internal(format!("invalid JSON response from {url}: {error}"))
    })?;
    if let Some(status) = value.get("status").and_then(Value::as_str) {
        if status == "error" {
            return Err(TurboQuantError::Io(format!(
                "request to {url} returned error payload: {value}"
            )));
        }
    }

    Ok(value)
}

fn qdrant_sdk_smoke_check_from_env() {
    let url = env::var("QDRANT_URL").unwrap_or_else(|_| "http://localhost:6333".into());
    let api_key = env::var("QDRANT_API_KEY").ok();
    let mut builder = Qdrant::from_url(&url);
    if let Some(key) = api_key {
        builder = builder.api_key(key);
    }
    let client = match builder.build() {
        Ok(client) => client,
        Err(error) => {
            eprintln!("Qdrant SDK smoke-check skipped (client build failed): {error}");
            return;
        }
    };

    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("Qdrant SDK smoke-check skipped (tokio runtime failed): {error}");
            return;
        }
    };

    match runtime.block_on(client.list_collections()) {
        Ok(collections) => {
            println!(
                "Qdrant SDK auth check ok ({} collections visible)",
                collections.collections.len()
            );
        }
        Err(error) => {
            eprintln!("Qdrant SDK smoke-check skipped (list_collections failed): {error}");
            eprintln!(
                "Continuing with REST flow. If needed, set QDRANT_URL to a REST endpoint (usually port 6333)."
            );
        }
    }
}
