//! Serialization roundtrip tests for all quantizer types.
//!
//! Validates that quantizers can be serialized to JSON and deserialized back,
//! producing identical quantization results.

use turboquant::batch::BatchStats;
use turboquant::kv_cache::{KVCacheConfig, QuantStrategy};
use turboquant::polar::PolarQuant;
use turboquant::qjl::QJL;
use turboquant::turboquant_mse::TurboQuantMSE;
use turboquant::turboquant_prod::TurboQuantProd;
use turboquant::utils::normalize;

fn random_unit_vector(dim: usize, seed: u64) -> Vec<f64> {
    use rand::SeedableRng;
    use rand_distr::{Distribution, Normal};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let x: Vec<f64> = (0..dim).map(|_| normal.sample(&mut rng)).collect();
    normalize(&x).unwrap()
}

#[test]
fn test_turboquant_mse_serde_roundtrip() {
    let dim = 64;
    let tq = TurboQuantMSE::new(dim, 4, 42).unwrap();
    let x = random_unit_vector(dim, 1);

    // Quantize with original
    let q_orig = tq.quantize(&x).unwrap();
    let recon_orig = tq.dequantize(&q_orig).unwrap();

    // Serialize → deserialize
    let json = serde_json::to_string(&tq).unwrap();
    let tq2: TurboQuantMSE = serde_json::from_str(&json).unwrap();

    // Quantize with deserialized
    let q_deser = tq2.quantize(&x).unwrap();
    let recon_deser = tq2.dequantize(&q_deser).unwrap();

    // Results must be identical
    assert_eq!(q_orig.indices, q_deser.indices);
    assert_eq!(q_orig.bit_width, q_deser.bit_width);
    assert_eq!(q_orig.dim, q_deser.dim);
    for (a, b) in recon_orig.iter().zip(recon_deser.iter()) {
        assert!(
            (a - b).abs() < 1e-12,
            "reconstruction mismatch: {} vs {}",
            a,
            b
        );
    }
}

#[test]
fn test_turboquant_prod_serde_roundtrip() {
    let dim = 64;
    let tq = TurboQuantProd::new(dim, 3, 42).unwrap();
    let x = random_unit_vector(dim, 1);
    let y = random_unit_vector(dim, 2);

    // Quantize and estimate with original
    let q_orig = tq.quantize(&x).unwrap();
    let ip_orig = tq.estimate_inner_product(&q_orig, &y).unwrap();

    // Serialize → deserialize
    let json = serde_json::to_string(&tq).unwrap();
    let tq2: TurboQuantProd = serde_json::from_str(&json).unwrap();

    // Quantize and estimate with deserialized
    let q_deser = tq2.quantize(&x).unwrap();
    let ip_deser = tq2.estimate_inner_product(&q_deser, &y).unwrap();

    assert_eq!(q_orig.mse_indices, q_deser.mse_indices);
    assert_eq!(q_orig.qjl_signs, q_deser.qjl_signs);
    assert!((q_orig.residual_norm - q_deser.residual_norm).abs() < 1e-12);
    assert!((ip_orig - ip_deser).abs() < 1e-12);
}

#[test]
fn test_qjl_serde_roundtrip() {
    let dim = 32;
    let qjl = QJL::new(dim, 42).unwrap();
    let x = random_unit_vector(dim, 1);
    let y = random_unit_vector(dim, 2);

    let q_orig = qjl.quantize(&x).unwrap();
    let ip_orig = qjl.estimate_inner_product(&q_orig, &y).unwrap();

    let json = serde_json::to_string(&qjl).unwrap();
    let qjl2: QJL = serde_json::from_str(&json).unwrap();

    let q_deser = qjl2.quantize(&x).unwrap();
    let ip_deser = qjl2.estimate_inner_product(&q_deser, &y).unwrap();

    assert_eq!(q_orig.signs, q_deser.signs);
    assert!((ip_orig - ip_deser).abs() < 1e-12);
}

#[test]
fn test_polar_quant_serde_roundtrip() {
    let dim = 16;
    let pq = PolarQuant::new(dim, 42, 4).unwrap();

    let x: Vec<f64> = {
        use rand::SeedableRng;
        use rand_distr::{Distribution, Normal};
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let normal = Normal::new(0.0, 1.0).unwrap();
        (0..dim).map(|_| normal.sample(&mut rng)).collect()
    };

    let q_orig = pq.quantize(&x).unwrap();
    let recon_orig = pq.dequantize(&q_orig).unwrap();

    let json = serde_json::to_string(&pq).unwrap();
    let pq2: PolarQuant = serde_json::from_str(&json).unwrap();

    let q_deser = pq2.quantize(&x).unwrap();
    let recon_deser = pq2.dequantize(&q_deser).unwrap();

    assert_eq!(q_orig.radius_idx, q_deser.radius_idx);
    assert_eq!(q_orig.angle_indices, q_deser.angle_indices);
    for (a, b) in recon_orig.iter().zip(recon_deser.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn test_quantized_vector_serde_roundtrip() {
    let dim = 64;
    let tq = TurboQuantMSE::new(dim, 4, 42).unwrap();
    let x = random_unit_vector(dim, 1);
    let q = tq.quantize(&x).unwrap();

    let json = serde_json::to_string(&q).unwrap();
    let q2: turboquant::turboquant_mse::QuantizedVector = serde_json::from_str(&json).unwrap();

    assert_eq!(q.indices, q2.indices);
    assert_eq!(q.bit_width, q2.bit_width);
    assert_eq!(q.dim, q2.dim);

    // Can dequantize with original quantizer
    let recon1 = tq.dequantize(&q).unwrap();
    let recon2 = tq.dequantize(&q2).unwrap();
    assert_eq!(recon1, recon2);
}

#[test]
fn test_serde_json_size_reasonable() {
    // Ensure serialized size isn't absurdly large
    let tq = TurboQuantMSE::new(64, 4, 42).unwrap();
    let json = serde_json::to_string(&tq).unwrap();
    let json_bytes = json.len();

    // A 64x64 f64 matrix = 4096 doubles, ~32KB in binary.
    // JSON will be larger but should be under 1MB.
    assert!(
        json_bytes < 1_000_000,
        "serialized size {} too large",
        json_bytes
    );
    assert!(json_bytes > 0, "serialized size is 0");
}

#[test]
fn test_kv_cache_config_serde_roundtrip() {
    let config = KVCacheConfig {
        dim: 128,
        key_bits: 4,
        value_bits: 4,
        key_strategy: QuantStrategy::Prod,
        seed: 42,
        max_tokens: 1024,
    };

    let json = serde_json::to_string(&config).unwrap();
    let config2: KVCacheConfig = serde_json::from_str(&json).unwrap();

    assert_eq!(config.dim, config2.dim);
    assert_eq!(config.key_bits, config2.key_bits);
    assert_eq!(config.value_bits, config2.value_bits);
    assert_eq!(config.key_strategy, config2.key_strategy);
    assert_eq!(config.seed, config2.seed);
    assert_eq!(config.max_tokens, config2.max_tokens);
}

#[test]
fn test_batch_stats_serde_roundtrip() {
    let stats = BatchStats {
        count: 100,
        dim: 64,
        bit_width: 4,
        total_bytes: 3200,
        uncompressed_bytes: 25600,
        compression_ratio: 8.0,
        bytes_per_vector: 32.0,
    };

    let json = serde_json::to_string(&stats).unwrap();
    let stats2: BatchStats = serde_json::from_str(&json).unwrap();

    assert_eq!(stats.count, stats2.count);
    assert_eq!(stats.dim, stats2.dim);
    assert_eq!(stats.bit_width, stats2.bit_width);
    assert_eq!(stats.total_bytes, stats2.total_bytes);
    assert_eq!(stats.uncompressed_bytes, stats2.uncompressed_bytes);
    assert!((stats.compression_ratio - stats2.compression_ratio).abs() < 1e-12);
    assert!((stats.bytes_per_vector - stats2.bytes_per_vector).abs() < 1e-12);
}
