use magnetar_component_nemotron::nano_graph_weights::{
    CheckpointTensor, GraphWeight, NanoGraphWeightPlan, Placement, StorageDtype,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

const CONFIG: &[u8] = include_bytes!("fixtures/nano-config.json");
const PATTERN: &str = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

fn plan() -> NanoGraphWeightPlan {
    NanoGraphWeightPlan::from_huggingface_config(CONFIG).unwrap()
}

fn by_name<'a>(weights: &'a [GraphWeight], name: &str) -> &'a GraphWeight {
    weights.iter().find(|weight| weight.name == name).unwrap()
}

#[test]
fn all_graph_sources_match_the_independent_pinned_index() {
    let index: Value =
        serde_json::from_str(include_str!("fixtures/nano-graph-index.json")).unwrap();
    let plan = plan();
    let mut weights = plan.model_weights();
    for layer in 0..PATTERN.len() {
        weights.extend(plan.layer_weights(layer).unwrap());
    }
    assert_eq!(weights.len(), 401);
    let mut names = BTreeSet::new();
    for source in weights.iter().flat_map(|weight| &weight.sources) {
        assert!(
            names.insert(source.name.clone()),
            "duplicate {}",
            source.name
        );
    }
    assert_eq!(
        names.len(),
        index["tensor_count"].as_u64().unwrap() as usize
    );
    let mut digest = Sha256::new();
    for name in names {
        digest.update(name.as_bytes());
        digest.update(b"\n");
    }
    let actual: String = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(actual, index["names_sha256"].as_str().unwrap());
}

#[test]
fn every_source_shape_and_dtype_matches_the_audited_checkpoint_headers() {
    let mamba: Value =
        serde_json::from_str(include_str!("fixtures/nano-mamba2-headers.json")).unwrap();
    let full: Value =
        serde_json::from_str(include_str!("fixtures/nano-graph-headers.json")).unwrap();
    let sample: Value =
        serde_json::from_str(include_str!("fixtures/nano-graph-header-sample.json")).unwrap();
    let index: Value =
        serde_json::from_str(include_str!("fixtures/nano-graph-index.json")).unwrap();
    assert_eq!(full["revision"], index["revision"]);
    assert_eq!(full["config_sha256"], index["config_sha256"]);
    assert_eq!(full["index_sha256"], index["index_sha256"]);
    assert_eq!(full["sha256_of_raw_headers"].as_object().unwrap().len(), 13);
    for (name, digest) in mamba["sha256_of_raw_headers"].as_object().unwrap() {
        assert_eq!(digest, &full["sha256_of_raw_headers"][name]);
    }
    for (name, digest) in sample["sha256_of_raw_headers"].as_object().unwrap() {
        assert_eq!(digest, &full["sha256_of_raw_headers"][name]);
    }
    let plan = plan();
    let mut weights = plan.model_weights();
    for layer in 0..PATTERN.len() {
        weights.extend(plan.layer_weights(layer).unwrap());
    }
    let sources: BTreeMap<&str, &CheckpointTensor> = weights
        .iter()
        .flat_map(|weight| &weight.sources)
        .map(|source| (source.name.as_str(), source))
        .collect();
    let dtype_name = |source: &CheckpointTensor| match source.dtype {
        Some(StorageDtype::Bfloat16) => "BF16",
        Some(StorageDtype::Float32) => "F32",
        None => panic!("{} has no audited storage dtype", source.name),
    };
    let check_metadata = |name: &str, metadata: &Value| {
        let source = sources
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let shape: Vec<usize> = metadata["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(source.shape, shape, "{name}");
        assert_eq!(metadata["dtype"], dtype_name(source), "{name}");
    };
    let mut audited = 0;
    for (name, metadata) in mamba["tensors"]
        .as_object()
        .unwrap()
        .iter()
        .chain(full["tensors"].as_object().unwrap())
    {
        check_metadata(name, metadata);
        audited += 1;
    }
    for (name, metadata) in sample["tensors"].as_object().unwrap() {
        check_metadata(name, metadata);
    }
    // The full audit hashes every expert name, dtype and shape per layer,
    // sorted exactly as the generator did, without storing weight payloads.
    for (layer, expected) in full["expert_groups"].as_object().unwrap() {
        let prefix = format!("backbone.layers.{layer}.mixer.experts.");
        let mut digest = Sha256::new();
        let mut count = 0;
        for source in sources
            .values()
            .filter(|source| source.name.starts_with(&prefix))
        {
            let shape = source
                .shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            digest.update(format!(
                "{}\t{}\t{shape}\n",
                source.name,
                dtype_name(source)
            ));
            count += 1;
        }
        let actual: String = digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            count,
            expected["count"].as_u64().unwrap() as usize,
            "layer {layer}"
        );
        assert_eq!(
            actual,
            expected["sha256"].as_str().unwrap(),
            "layer {layer}"
        );
        audited += count;
    }
    assert_eq!(audited, sources.len());
}

#[test]
fn attention_and_expert_weights_follow_the_graph_layout() {
    let mamba = plan().layer_weights(0).unwrap();
    let convolution = by_name(&mamba, "layers.0.mamba2.conv");
    assert_eq!(convolution.shape, [6144, 4]);
    assert_eq!(convolution.sources[0].shape, [6144, 1, 4]);
    assert_eq!(convolution.sources[0].dtype, Some(StorageDtype::Bfloat16));
    assert_eq!(
        convolution.sources[0].placement,
        Placement::FlattenDepthwiseConvolution
    );
    let attention = plan().layer_weights(5).unwrap();
    let query = by_name(&attention, "layers.5.attention.q_proj");
    assert_eq!(query.shape, [2688, 4096]);
    assert_eq!(query.sources[0].shape, [4096, 2688]);
    assert_eq!(query.sources[0].placement, Placement::Transpose);
    let output = by_name(&attention, "layers.5.attention.o_proj");
    assert_eq!(output.shape, [4096, 2688]);
    assert_eq!(output.sources[0].shape, [2688, 4096]);

    let moe = plan().layer_weights(1).unwrap();
    for (name, shape, source_shape, columns) in [
        (
            "layers.1.moe.experts_in",
            vec![2688, 128 * 1856],
            vec![1856, 2688],
            1856,
        ),
        (
            "layers.1.moe.experts_out",
            vec![1856, 128 * 2688],
            vec![2688, 1856],
            2688,
        ),
    ] {
        let weight = by_name(&moe, name);
        assert_eq!(weight.shape, shape);
        assert_eq!(weight.sources.len(), 128);
        for (expert, source) in weight.sources.iter().enumerate() {
            assert_eq!(source.shape, source_shape);
            assert_eq!(
                source.placement,
                Placement::ExpertColumns {
                    column_offset: expert * columns
                }
            );
        }
    }
    assert_eq!(by_name(&moe, "layers.1.moe.router").shape, [2688, 128]);
    assert_eq!(by_name(&moe, "layers.1.moe.selection_bias").shape, [128]);
    assert_eq!(by_name(&moe, "layers.1.moe.shared.in").shape, [2688, 3712]);
    assert_eq!(by_name(&moe, "layers.1.moe.shared.out").shape, [3712, 2688]);
}

#[test]
fn only_the_exact_configuration_and_existing_layers_are_accepted() {
    let mut altered = CONFIG.to_vec();
    altered.push(b' ');
    assert!(NanoGraphWeightPlan::from_huggingface_config(&altered).is_err());
    assert!(plan().layer_weights(PATTERN.len()).is_err());
}
