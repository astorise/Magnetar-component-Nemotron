//! Checkpoint-to-graph weight layout for the pinned Nemotron-3 Nano profile.
//!
//! This is a plan only. It does not read or authenticate payloads, materialize
//! the multi-gigabyte expert tensors, execute BF16, or qualify full inference.
//! Source storage types and shapes were audited against the pinned checkpoint
//! headers; a loader must still authenticate the artifact before decoding it.

use crate::layout::{LayerKind, LayerLayout};
use crate::mamba2_profile::{Mamba2Profile, WeightTransform};
use sha2::{Digest, Sha256};
use std::{error::Error, fmt};

/// SHA-256 of the checkpoint's byte-exact configuration at revision fe4143e.
pub const NANO_CONFIG_SHA256: &str =
    "dd9fa380ac107b0477db5a26108db9febe6378e7bb3966a107944853ec4f76f8";

const HIDDEN: usize = 2688;
const VOCABULARY: usize = 131_072;
const QUERY_WIDTH: usize = 32 * 128;
const KV_WIDTH: usize = 2 * 128;
const EXPERTS: usize = 128;
const INTERMEDIATE: usize = 1856;
const SHARED_INTERMEDIATE: usize = 3712;

/// A storage type independently verified in the checkpoint headers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StorageDtype {
    Bfloat16,
    Float32,
}

/// How a checkpoint source is placed into the graph-facing tensor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Placement {
    /// Preserve the source's shape and element order.
    Identity,
    /// Transpose a two-dimensional `[out, in]` source to `[in, out]`.
    Transpose,
    /// Remove the singleton dimension from `[channels, 1, kernel]`.
    FlattenDepthwiseConvolution,
    /// Transpose `[out, in]`, then place its `out` columns starting at
    /// `column_offset` in a larger `[in, total_columns]` tensor. The offset
    /// is in elements, not bytes. No packed tensor is allocated by this plan.
    ExpertColumns { column_offset: usize },
}

/// One source tensor. This pinned profile reports an audited dtype for every
/// source; `None` remains reserved for any future unaudited profile.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Option<StorageDtype>,
    pub placement: Placement,
}

/// One f32 tensor named by the experimental Component's graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphWeight {
    pub name: String,
    pub shape: Vec<usize>,
    pub sources: Vec<CheckpointTensor>,
}

/// A plan for the byte-exact published configuration, with no mutable profile
/// fields that could silently turn it into a different checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct NanoGraphWeightPlan {
    layout: LayerLayout,
    mamba: Mamba2Profile,
}

impl NanoGraphWeightPlan {
    pub fn from_huggingface_config(bytes: &[u8]) -> Result<Self, GraphWeightError> {
        let digest: String = Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if digest != NANO_CONFIG_SHA256 {
            return Err(GraphWeightError(
                "unsupported Nemotron-3 Nano configuration".into(),
            ));
        }
        let layout = LayerLayout::from_huggingface_config(bytes)
            .map_err(|error| GraphWeightError(error.to_string()))?;
        let mamba = Mamba2Profile::from_huggingface_config(bytes)
            .map_err(|error| GraphWeightError(error.to_string()))?;
        Ok(Self { layout, mamba })
    }

    /// Embedding, final normalization and output head, in graph naming.
    pub fn model_weights(&self) -> Vec<GraphWeight> {
        vec![
            single(
                "token_embedding",
                "backbone.embeddings.weight",
                &[VOCABULARY, HIDDEN],
                &[VOCABULARY, HIDDEN],
                Some(StorageDtype::Bfloat16),
                Placement::Identity,
            ),
            single(
                "final_norm",
                "backbone.norm_f.weight",
                &[HIDDEN],
                &[HIDDEN],
                Some(StorageDtype::Bfloat16),
                Placement::Identity,
            ),
            single(
                "lm_head",
                "lm_head.weight",
                &[VOCABULARY, HIDDEN],
                &[HIDDEN, VOCABULARY],
                Some(StorageDtype::Bfloat16),
                Placement::Transpose,
            ),
        ]
    }

    /// Every graph weight needed by one ordered block. Source shapes and dtypes
    /// match the audited headers at the pinned NVIDIA checkpoint revision.
    pub fn layer_weights(&self, layer: usize) -> Result<Vec<GraphWeight>, GraphWeightError> {
        let kind = self
            .layout
            .layers()
            .get(layer)
            .ok_or_else(|| GraphWeightError("layer is out of range".into()))?;
        let prefix = format!("backbone.layers.{layer}.");
        let graph = |name: &str| format!("layers.{layer}.{name}");
        let mut weights = vec![single(
            &graph("norm"),
            &format!("{prefix}norm.weight"),
            &[HIDDEN],
            &[HIDDEN],
            Some(StorageDtype::Bfloat16),
            Placement::Identity,
        )];
        match kind {
            LayerKind::Mamba2 => {
                let invocation = self
                    .mamba
                    .invocation(layer, 1)
                    .map_err(|error| GraphWeightError(error.to_string()))?;
                let names = [
                    ("in_proj", "in_proj.weight"),
                    ("conv", "conv1d.weight"),
                    ("dt_bias", "dt_bias"),
                    ("a_log", "A_log"),
                    ("d", "D"),
                    ("norm", "norm.weight"),
                    ("out_proj", "out_proj.weight"),
                    ("conv_bias", "conv1d.bias"),
                ];
                if invocation.weights.len() != names.len() {
                    return Err(GraphWeightError("unexpected Mamba weight count".into()));
                }
                for ((name, suffix), source) in names.into_iter().zip(invocation.weights) {
                    if source.checkpoint_name != format!("{prefix}mixer.{suffix}") {
                        return Err(GraphWeightError("unexpected Mamba weight order".into()));
                    }
                    let dtype = match source.checkpoint_dtype {
                        "BF16" => StorageDtype::Bfloat16,
                        "F32" => StorageDtype::Float32,
                        _ => {
                            return Err(GraphWeightError("unsupported audited Mamba dtype".into()));
                        }
                    };
                    let placement = match source.transform {
                        WeightTransform::Identity => Placement::Identity,
                        WeightTransform::Transpose => Placement::Transpose,
                        WeightTransform::FlattenDepthwiseConvolution => {
                            Placement::FlattenDepthwiseConvolution
                        }
                    };
                    weights.push(single(
                        &graph(&format!("mamba2.{name}")),
                        &source.checkpoint_name,
                        &source.checkpoint_shape,
                        &source.operator_shape,
                        Some(dtype),
                        placement,
                    ));
                }
            }
            LayerKind::Attention => {
                for (name, source_shape, target_shape) in [
                    ("q_proj", [QUERY_WIDTH, HIDDEN], [HIDDEN, QUERY_WIDTH]),
                    ("k_proj", [KV_WIDTH, HIDDEN], [HIDDEN, KV_WIDTH]),
                    ("v_proj", [KV_WIDTH, HIDDEN], [HIDDEN, KV_WIDTH]),
                    ("o_proj", [HIDDEN, QUERY_WIDTH], [QUERY_WIDTH, HIDDEN]),
                ] {
                    weights.push(single(
                        &graph(&format!("attention.{name}")),
                        &format!("{prefix}mixer.{name}.weight"),
                        &source_shape,
                        &target_shape,
                        Some(StorageDtype::Bfloat16),
                        Placement::Transpose,
                    ));
                }
            }
            LayerKind::Moe => {
                weights.push(single(
                    &graph("moe.router"),
                    &format!("{prefix}mixer.gate.weight"),
                    &[EXPERTS, HIDDEN],
                    &[HIDDEN, EXPERTS],
                    Some(StorageDtype::Bfloat16),
                    Placement::Transpose,
                ));
                weights.push(packed_experts(
                    &graph("moe.experts_in"),
                    &prefix,
                    "up",
                    INTERMEDIATE,
                    HIDDEN,
                ));
                weights.push(packed_experts(
                    &graph("moe.experts_out"),
                    &prefix,
                    "down",
                    HIDDEN,
                    INTERMEDIATE,
                ));
                weights.push(single(
                    &graph("moe.selection_bias"),
                    &format!("{prefix}mixer.gate.e_score_correction_bias"),
                    &[EXPERTS],
                    &[EXPERTS],
                    Some(StorageDtype::Float32),
                    Placement::Identity,
                ));
                weights.push(single(
                    &graph("moe.shared.in"),
                    &format!("{prefix}mixer.shared_experts.up_proj.weight"),
                    &[SHARED_INTERMEDIATE, HIDDEN],
                    &[HIDDEN, SHARED_INTERMEDIATE],
                    Some(StorageDtype::Bfloat16),
                    Placement::Transpose,
                ));
                weights.push(single(
                    &graph("moe.shared.out"),
                    &format!("{prefix}mixer.shared_experts.down_proj.weight"),
                    &[HIDDEN, SHARED_INTERMEDIATE],
                    &[SHARED_INTERMEDIATE, HIDDEN],
                    Some(StorageDtype::Bfloat16),
                    Placement::Transpose,
                ));
            }
            LayerKind::Mlp => {
                return Err(GraphWeightError(
                    "dense blocks are absent from this profile".into(),
                ));
            }
        }
        Ok(weights)
    }
}

fn single(
    name: &str,
    source: &str,
    source_shape: &[usize],
    shape: &[usize],
    dtype: Option<StorageDtype>,
    placement: Placement,
) -> GraphWeight {
    GraphWeight {
        name: name.into(),
        shape: shape.into(),
        sources: vec![CheckpointTensor {
            name: source.into(),
            shape: source_shape.into(),
            dtype,
            placement,
        }],
    }
}

fn packed_experts(
    name: &str,
    prefix: &str,
    projection: &str,
    output: usize,
    input: usize,
) -> GraphWeight {
    GraphWeight {
        name: name.into(),
        shape: vec![input, EXPERTS * output],
        sources: (0..EXPERTS)
            .map(|expert| CheckpointTensor {
                name: format!("{prefix}mixer.experts.{expert}.{projection}_proj.weight"),
                shape: vec![output, input],
                dtype: Some(StorageDtype::Bfloat16),
                placement: Placement::ExpertColumns {
                    column_offset: expert * output,
                },
            })
            .collect(),
    }
}

/// A configuration or layer outside the pinned profile.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphWeightError(String);

impl fmt::Display for GraphWeightError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}
impl Error for GraphWeightError {}
