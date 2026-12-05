//! Splits full-band audio into frequency bands for the band-domain nodes.
//!
//! The reference splits each capture frame once, runs every multi-band
//! submodule (AEC3, noise suppression) on the bands, and merges once. A
//! [`SplitNode`] is the split half of that; [`crate::nodes::merge`] is the
//! other.

use crate::graph::{
    GraphBuilder, GraphResult, InputOptions, NodeControlState, NodeFactory, NodeId, NodeRunner,
    NodeSpec, OutPort, OutputOptions, Packet, ProcessCtx, SchedulePlan,
};

use super::audio::{AudioChunk, AudioFormat, SplitAudio, SplitFormat};
use super::util::{ChunkIo, validate_audio_format, validate_split_format};

#[derive(Debug, Clone, Copy)]
pub struct SplitNode {
    node_id: NodeId,
    pub audio_in: crate::graph::InPort<AudioChunk>,
    pub audio_out: OutPort<SplitAudio>,
}

impl SplitNode {
    pub fn node_id(&self) -> NodeId {
        self.node_id
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SplitNodeBuilder {
    input_format: AudioFormat,
    output_format: SplitFormat,
}

/// Starts a split node taking `input_format` audio, resampling it to
/// `output_format`'s rate if needed, and splitting it into bands.
///
/// Use [`SplitFormat::for_streams`] for the format the reference would process
/// at.
pub fn builder(input_format: AudioFormat, output_format: SplitFormat) -> SplitNodeBuilder {
    SplitNodeBuilder {
        input_format,
        output_format,
    }
}

impl SplitNodeBuilder {
    pub fn add_to(self, graph: &mut GraphBuilder) -> GraphResult<SplitNode> {
        graph.add_node(self)
    }
}

impl NodeSpec for SplitNodeBuilder {
    type Handles = SplitNode;

    fn register(self, graph: &mut GraphBuilder) -> GraphResult<Self::Handles> {
        validate_audio_format(self.input_format, "SplitNode")?;
        validate_split_format(self.output_format, "SplitNode")?;
        if self.input_format.channels != self.output_format.channels {
            return Err(crate::graph::GraphError::NodeError(format!(
                "SplitNode cannot change the channel count ({} to {})",
                self.input_format.channels, self.output_format.channels
            )));
        }

        let node = graph.new_node("split");
        let audio_in = graph.register_input::<AudioChunk>(
            node,
            "audio_in",
            InputOptions {
                format_key: Some(self.input_format.schema_key()),
                ..InputOptions::default()
            },
        );
        let audio_out = graph.register_output::<SplitAudio>(
            node,
            "audio_out",
            OutputOptions {
                format_key: Some(self.output_format.schema_key()),
            },
        );
        graph.finish_node(
            node,
            SchedulePlan::OnArrival {
                triggers: vec![audio_in.raw()],
            },
            Box::new(SplitFactory {
                input_format: self.input_format,
                output_format: self.output_format,
                audio_in,
                audio_out,
            }),
        )?;

        Ok(SplitNode {
            node_id: node,
            audio_in,
            audio_out,
        })
    }
}

struct SplitFactory {
    input_format: AudioFormat,
    output_format: SplitFormat,
    audio_in: crate::graph::InPort<AudioChunk>,
    audio_out: OutPort<SplitAudio>,
}

impl NodeFactory for SplitFactory {
    fn build(
        self: Box<Self>,
        _ctx: &mut crate::graph::BuildCtx,
    ) -> GraphResult<Box<dyn NodeRunner>> {
        Ok(Box::new(SplitRunner {
            io: ChunkIo::new(
                self.input_format,
                self.output_format.sample_rate_hz as usize,
            ),
            input_format: self.input_format,
            output_format: self.output_format,
            audio_in: self.audio_in,
            audio_out: self.audio_out,
        }))
    }
}

struct SplitRunner {
    io: ChunkIo,
    input_format: AudioFormat,
    output_format: SplitFormat,
    audio_in: crate::graph::InPort<AudioChunk>,
    audio_out: OutPort<SplitAudio>,
}

impl NodeRunner for SplitRunner {
    fn reset(&mut self) -> GraphResult<()> {
        self.io = ChunkIo::new(
            self.input_format,
            self.output_format.sample_rate_hz as usize,
        );
        Ok(())
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> GraphResult<()> {
        let Some(packet) = ctx.take(self.audio_in)? else {
            return Ok(());
        };
        // The output has a different type, so a bypassed split still splits.
        if ctx.control_state() == NodeControlState::Suspended {
            return Ok(());
        }

        self.io.load_chunk(packet.payload(), "SplitNode")?;
        self.io.audio_buffer_mut().split_into_frequency_bands();
        let mut audio = SplitAudio::silence(self.output_format);
        audio.store_from(self.io.audio_buffer());
        ctx.emit(
            self.audio_out,
            Packet {
                meta: packet.meta().clone(),
                payload: audio,
            },
        )
    }
}
