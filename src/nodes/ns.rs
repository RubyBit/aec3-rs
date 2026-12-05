use crate::audio_processing::ns::{NoiseSuppressor, NsConfig};
use crate::graph::{
    Dependency, GraphBuilder, GraphResult, InputOptions, MatchPolicy, NodeControlState,
    NodeFactory, NodeId, NodeRunner, NodeSpec, OutPort, OutputOptions, ProcessCtx, SchedulePlan,
};

use super::audio::{SplitAudio, SplitFormat};
use super::util::{SplitIo, validate_split_format};

#[derive(Debug, Clone, Copy)]
pub struct NoiseSuppressorNode {
    node_id: NodeId,
    pub audio_in: crate::graph::InPort<SplitAudio>,
    /// Audio to estimate the noise from, when enabled with
    /// [`NoiseSuppressorNodeBuilder::with_analysis_input`]. Matched to
    /// `audio_in` by sequence number; without a match the node analyses
    /// `audio_in` itself.
    pub analysis_in: Option<crate::graph::InPort<SplitAudio>>,
    pub audio_out: OutPort<SplitAudio>,
}

#[derive(Debug, Clone, Copy)]
pub struct NoiseSuppressorNodeBuilder {
    format: SplitFormat,
    analysis_format: Option<SplitFormat>,
    config: NsConfig,
}

/// Starts a noise suppression node working on band-split audio in `format`.
pub fn builder(format: SplitFormat) -> NoiseSuppressorNodeBuilder {
    NoiseSuppressorNodeBuilder {
        format,
        analysis_format: None,
        config: NsConfig::default(),
    }
}

impl NoiseSuppressorNodeBuilder {
    /// Adds an `analysis_in` port taking `format` audio. The reference
    /// analyses the capture before echo removal, or the AEC3 linear output
    /// when `NsConfig::analyze_linear_aec_output_when_available` is set, and
    /// suppresses the capture after echo removal.
    pub fn with_analysis_input(mut self, format: SplitFormat) -> Self {
        self.analysis_format = Some(format);
        self
    }

    pub fn config(mut self, config: NsConfig) -> Self {
        self.config = config;
        self
    }

    pub fn add_to(self, graph: &mut GraphBuilder) -> GraphResult<NoiseSuppressorNode> {
        graph.add_node(self)
    }
}

impl NoiseSuppressorNode {
    pub fn node_id(&self) -> NodeId {
        self.node_id
    }
}

impl NodeSpec for NoiseSuppressorNodeBuilder {
    type Handles = NoiseSuppressorNode;

    fn register(self, graph: &mut GraphBuilder) -> GraphResult<Self::Handles> {
        validate_split_format(self.format, "NoiseSuppressorNode")?;
        if let Some(analysis_format) = self.analysis_format {
            validate_split_format(analysis_format, "NoiseSuppressorNode(analysis)")?;
            if analysis_format.channels != self.format.channels {
                return Err(crate::graph::GraphError::NodeError(format!(
                    "NoiseSuppressorNode analysis input has {} channels, audio has {}",
                    analysis_format.channels, self.format.channels
                )));
            }
        }

        let node = graph.new_node("noise_suppressor");
        let audio_in = graph.register_input::<SplitAudio>(
            node,
            "audio_in",
            InputOptions {
                format_key: Some(self.format.schema_key()),
                ..InputOptions::default()
            },
        );
        let analysis_in = self.analysis_format.map(|analysis_format| {
            graph.register_input::<SplitAudio>(
                node,
                "analysis_in",
                InputOptions {
                    format_key: Some(analysis_format.schema_key()),
                    ..InputOptions::default()
                },
            )
        });
        let audio_out = graph.register_output::<SplitAudio>(
            node,
            "audio_out",
            OutputOptions {
                format_key: Some(self.format.schema_key()),
            },
        );

        let schedule = if let Some(analysis_in) = analysis_in {
            SchedulePlan::AlignOn {
                trigger: audio_in.raw(),
                deps: vec![Dependency {
                    input: analysis_in.raw(),
                    required: false,
                    match_policy: MatchPolicy::BySequence,
                }],
            }
        } else {
            SchedulePlan::OnArrival {
                triggers: vec![audio_in.raw()],
            }
        };

        graph.finish_node(
            node,
            schedule,
            Box::new(NoiseSuppressorFactory {
                format: self.format,
                analysis_format: self.analysis_format,
                config: self.config,
                audio_in,
                analysis_in,
                audio_out,
            }),
        )?;

        Ok(NoiseSuppressorNode {
            node_id: node,
            audio_in,
            analysis_in,
            audio_out,
        })
    }
}

struct NoiseSuppressorFactory {
    format: SplitFormat,
    analysis_format: Option<SplitFormat>,
    config: NsConfig,
    audio_in: crate::graph::InPort<SplitAudio>,
    analysis_in: Option<crate::graph::InPort<SplitAudio>>,
    audio_out: OutPort<SplitAudio>,
}

impl NodeFactory for NoiseSuppressorFactory {
    fn build(
        self: Box<Self>,
        _ctx: &mut crate::graph::BuildCtx,
    ) -> GraphResult<Box<dyn NodeRunner>> {
        let internal_rate = self.format.sample_rate_hz as usize;
        Ok(Box::new(NoiseSuppressorRunner {
            config: self.config,
            sample_rate_hz: internal_rate,
            num_channels: self.format.channels as usize,
            audio_in: self.audio_in,
            analysis_in: self.analysis_in,
            audio_out: self.audio_out,
            io: SplitIo::new(self.format),
            analysis_io: self.analysis_format.map(SplitIo::new),
            suppressor: NoiseSuppressor::new(
                self.config,
                internal_rate,
                self.format.channels as usize,
            ),
        }))
    }
}

struct NoiseSuppressorRunner {
    config: NsConfig,
    sample_rate_hz: usize,
    num_channels: usize,
    audio_in: crate::graph::InPort<SplitAudio>,
    analysis_in: Option<crate::graph::InPort<SplitAudio>>,
    audio_out: OutPort<SplitAudio>,
    io: SplitIo,
    analysis_io: Option<SplitIo>,
    suppressor: NoiseSuppressor,
}

impl NodeRunner for NoiseSuppressorRunner {
    fn reset(&mut self) -> GraphResult<()> {
        self.suppressor = NoiseSuppressor::new(self.config, self.sample_rate_hz, self.num_channels);
        Ok(())
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> GraphResult<()> {
        let Some(mut packet) = ctx.take(self.audio_in)? else {
            return Ok(());
        };

        match ctx.control_state() {
            NodeControlState::Active => {}
            NodeControlState::Bypassed => {
                if let Some(analysis_port) = self.analysis_in {
                    let _ = ctx.take(analysis_port)?;
                }
                return ctx.emit_handle(self.audio_out, packet);
            }
            NodeControlState::Suspended => {
                if let Some(analysis_port) = self.analysis_in {
                    let _ = ctx.take(analysis_port)?;
                }
                return Ok(());
            }
        }

        self.io.load(packet.payload(), "NoiseSuppressorNode")?;

        if let (Some(analysis_port), Some(analysis_io)) =
            (self.analysis_in, self.analysis_io.as_mut())
        {
            if let Some(analysis_packet) = ctx.take(analysis_port)? {
                analysis_io.load(analysis_packet.payload(), "NoiseSuppressorNode(analysis)")?;
                self.suppressor.analyze(analysis_io.audio_buffer());
            } else {
                self.suppressor.analyze(self.io.audio_buffer());
            }
        } else {
            self.suppressor.analyze(self.io.audio_buffer());
        }

        self.suppressor.process(self.io.audio_buffer_mut());
        self.io.store_bands(packet.payload_mut());
        ctx.emit_handle(self.audio_out, packet)
    }
}
