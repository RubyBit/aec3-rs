//! Merges band-split audio back into full-band audio.
//!
//! The counterpart of [`crate::nodes::split`].

use crate::graph::{
    GraphBuilder, GraphResult, InputOptions, NodeControlState, NodeFactory, NodeId, NodeRunner,
    NodeSpec, OutPort, OutputOptions, Packet, ProcessCtx, SchedulePlan,
};

use super::audio::{AudioChunk, AudioFormat, SplitAudio, SplitFormat};
use super::util::{ChunkIo, validate_audio_format, validate_split_format};

#[derive(Debug, Clone, Copy)]
pub struct MergeNode {
    node_id: NodeId,
    pub audio_in: crate::graph::InPort<SplitAudio>,
    pub audio_out: OutPort<AudioChunk>,
}

impl MergeNode {
    pub fn node_id(&self) -> NodeId {
        self.node_id
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MergeNodeBuilder {
    input_format: SplitFormat,
    output_format: AudioFormat,
}

/// Starts a merge node taking `input_format` bands, merging them, and
/// resampling the result to `output_format`'s rate if needed.
pub fn builder(input_format: SplitFormat, output_format: AudioFormat) -> MergeNodeBuilder {
    MergeNodeBuilder {
        input_format,
        output_format,
    }
}

impl MergeNodeBuilder {
    pub fn add_to(self, graph: &mut GraphBuilder) -> GraphResult<MergeNode> {
        graph.add_node(self)
    }
}

impl NodeSpec for MergeNodeBuilder {
    type Handles = MergeNode;

    fn register(self, graph: &mut GraphBuilder) -> GraphResult<Self::Handles> {
        validate_split_format(self.input_format, "MergeNode")?;
        validate_audio_format(self.output_format, "MergeNode")?;
        if self.input_format.channels != self.output_format.channels {
            return Err(crate::graph::GraphError::NodeError(format!(
                "MergeNode cannot change the channel count ({} to {})",
                self.input_format.channels, self.output_format.channels
            )));
        }

        let node = graph.new_node("merge");
        let audio_in = graph.register_input::<SplitAudio>(
            node,
            "audio_in",
            InputOptions {
                format_key: Some(self.input_format.schema_key()),
                ..InputOptions::default()
            },
        );
        let audio_out = graph.register_output::<AudioChunk>(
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
            Box::new(MergeFactory {
                input_format: self.input_format,
                output_format: self.output_format,
                audio_in,
                audio_out,
            }),
        )?;

        Ok(MergeNode {
            node_id: node,
            audio_in,
            audio_out,
        })
    }
}

struct MergeFactory {
    input_format: SplitFormat,
    output_format: AudioFormat,
    audio_in: crate::graph::InPort<SplitAudio>,
    audio_out: OutPort<AudioChunk>,
}

impl NodeFactory for MergeFactory {
    fn build(
        self: Box<Self>,
        _ctx: &mut crate::graph::BuildCtx,
    ) -> GraphResult<Box<dyn NodeRunner>> {
        Ok(Box::new(MergeRunner {
            io: ChunkIo::new(
                self.output_format,
                self.input_format.sample_rate_hz as usize,
            ),
            input_format: self.input_format,
            output_format: self.output_format,
            audio_in: self.audio_in,
            audio_out: self.audio_out,
        }))
    }
}

struct MergeRunner {
    io: ChunkIo,
    input_format: SplitFormat,
    output_format: AudioFormat,
    audio_in: crate::graph::InPort<SplitAudio>,
    audio_out: OutPort<AudioChunk>,
}

impl NodeRunner for MergeRunner {
    fn reset(&mut self) -> GraphResult<()> {
        self.io = ChunkIo::new(
            self.output_format,
            self.input_format.sample_rate_hz as usize,
        );
        Ok(())
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> GraphResult<()> {
        let Some(packet) = ctx.take(self.audio_in)? else {
            return Ok(());
        };
        // The output has a different type, so a bypassed merge still merges.
        if ctx.control_state() == NodeControlState::Suspended {
            return Ok(());
        }

        let audio = packet.payload();
        if audio.format() != self.input_format {
            return Err(crate::graph::GraphError::NodeError(format!(
                "MergeNode expected {}, got {}",
                self.input_format.schema_key(),
                audio.format().schema_key()
            )));
        }
        audio.load_bands_into(self.io.audio_buffer_mut());
        self.io.audio_buffer_mut().merge_frequency_bands();
        let mut chunk = AudioChunk::silence(self.output_format);
        self.io.store_chunk(&mut chunk)?;
        ctx.emit(
            self.audio_out,
            Packet {
                meta: packet.meta().clone(),
                payload: chunk,
            },
        )
    }
}
