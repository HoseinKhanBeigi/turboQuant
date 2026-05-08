use std::env;

use qdrant_client::qdrant::Document;
use qdrant_client::qdrant::Query;
use qdrant_client::qdrant::QueryPointsBuilder;
use qdrant_client::qdrant::{PointStruct, UpsertPointsBuilder};
use qdrant_client::Payload;
use qdrant_client::Qdrant;
use qdrant_client::QdrantError;

#[tokio::main]
async fn main() -> Result<(), QdrantError> {
    let url = env::var("QDRANT_URL")
        .unwrap_or_else(|_| "https://localhost:6334".to_string());
    let api_key = env::var("QDRANT_API_KEY").unwrap_or_default();
    let collection = env::var("QDRANT_COLLECTION").unwrap_or_else(|_| "turboquant_docs".to_string());
    let embedding_model = env::var("QDRANT_EMBEDDING_MODEL")
        .unwrap_or_else(|_| "sentence-transformers/all-minilm-l6-v2".to_string());

    let mut builder = Qdrant::from_url(&url);
    if !api_key.is_empty() {
        builder = builder.api_key(api_key);
    }
    let client = builder.build()?;

    client
        .upsert_points(
            UpsertPointsBuilder::new(
                collection.clone(),
                vec![PointStruct::new(
                    1,
                    Document::new(
                        "Recipe for baking chocolate chip cookies requires flour, sugar, eggs, and chocolate chips.",
                        &embedding_model,
                    ),
                    Payload::default(),
                )],
            )
            .wait(true),
        )
        .await?;

    let result = client
        .query(
            QueryPointsBuilder::new(collection).query(Query::new_nearest(Document::new(
                "Recipe for baking chocolate chip cookies requires flour, sugar, eggs, and chocolate chips.",
                &embedding_model,
            ))),
        )
        .await?;
    println!("Result: {:?}", result);

    Ok(())
}
