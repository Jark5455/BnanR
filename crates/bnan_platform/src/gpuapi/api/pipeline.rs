use bitflags::bitflags;

use crate::gpuapi::api::descriptor::ShaderBinding;
use crate::gpuapi::api::format::Format;
use crate::gpuapi::api::image::SampleCount;
use crate::gpuapi::api::sampler::CompareOp;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderFormat {
    SpirV,
}

#[derive(Clone, Copy, Debug)]
pub struct Shader<'a> {
    pub format: ShaderFormat,
    pub code: &'a [u8],
    pub entry: &'a str,
}

impl<'a> Shader<'a> {
    pub fn spirv(code: &'a [u8]) -> Shader<'a> {
        Shader { format: ShaderFormat::SpirV, code, entry: "main" }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ComputePipelineDesc<'a> {
    pub shader: Shader<'a>,
    pub bindings: &'a [ShaderBinding],
    pub name: &'a str,
}

#[derive(Clone, Copy, Debug)]
pub struct VertexAttribute {
    pub location: u32,
    pub format: Format,
    pub offset: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct VertexBufferLayout<'a> {
    pub stride: u32,
    pub input_rate: VertexInputRate,
    pub attributes: &'a [VertexAttribute],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VertexInputRate {
    #[default]
    Vertex,
    Instance,
}

#[derive(Clone, Copy, Debug)]
pub enum GraphicsShaders<'a> {
    Mesh { task: Option<Shader<'a>>, mesh: Shader<'a>, fragment: Shader<'a> },
    Vertex { vertex: Shader<'a>, fragment: Shader<'a>, vertex_buffers: &'a [VertexBufferLayout<'a>] },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CullMode {
    #[default]
    None,
    Front,
    Back,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FrontFace {
    Clockwise,
    #[default]
    CounterClockwise,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Topology {
    #[default]
    TriangleList,
    TriangleStrip,
    LineList,
    PointList,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PolygonMode {
    #[default]
    Fill,
    Line,
    Point,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DepthBias {
    pub constant: f32,
    pub clamp: f32,
    pub slope: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterState {
    pub cull: CullMode,
    pub front_face: FrontFace,
    pub topology: Topology,
    pub primitive_restart: bool,
    pub polygon: PolygonMode,
    pub line_width: f32,
    pub depth_bias: Option<DepthBias>,
    pub depth_clamp: bool,
    pub rasterizer_discard: bool,
}

impl Default for RasterState {
    fn default() -> Self {
        Self {
            cull: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            topology: Topology::TriangleList,
            primitive_restart: false,
            polygon: PolygonMode::Fill,
            line_width: 1.0,
            depth_bias: None,
            depth_clamp: false,
            rasterizer_discard: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthState {
    pub test: bool,
    pub write: bool,
    pub compare: CompareOp,
    /// `Some([min, max])` enables the depth bounds test.
    pub bounds: Option<[f32; 2]>,
}

impl DepthState {
    pub fn new(test: bool, write: bool, compare: CompareOp) -> Self {
        Self { test, write, compare, bounds: None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StencilOp {
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
    IncrementWrap,
    DecrementWrap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail: StencilOp,
    pub pass: StencilOp,
    pub depth_fail: StencilOp,
    pub compare: CompareOp,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

impl Default for StencilFace {
    fn default() -> Self {
        Self {
            fail: StencilOp::Keep,
            pass: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            compare: CompareOp::Always,
            compare_mask: !0,
            write_mask: !0,
            reference: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StencilState {
    pub front: StencilFace,
    pub back: StencilFace,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultisampleState {
    pub samples: SampleCount,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    /// Minimum fraction of samples shaded individually. `None` shades once per pixel.
    pub sample_shading: Option<f32>,
    pub sample_mask: u64,
}

impl Default for MultisampleState {
    fn default() -> Self {
        Self { samples: SampleCount::X1, alpha_to_coverage: false, alpha_to_one: false, sample_shading: None, sample_mask: !0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    ConstantColor,
    OneMinusConstantColor,
    ConstantAlpha,
    OneMinusConstantAlpha,
    SrcAlphaSaturate,
    Src1Color,
    OneMinusSrc1Color,
    Src1Alpha,
    OneMinusSrc1Alpha,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendComponent {
    pub src: BlendFactor,
    pub dst: BlendFactor,
    pub op: BlendOp,
}

impl BlendComponent {
    pub const fn new(src: BlendFactor, dst: BlendFactor, op: BlendOp) -> Self {
        Self { src, dst, op }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Blend {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

impl Blend {
    pub const ALPHA: Blend = Blend {
        color: BlendComponent::new(BlendFactor::SrcAlpha, BlendFactor::OneMinusSrcAlpha, BlendOp::Add),
        alpha: BlendComponent::new(BlendFactor::One, BlendFactor::OneMinusSrcAlpha, BlendOp::Add),
    };
    pub const PREMULTIPLIED: Blend = Blend {
        color: BlendComponent::new(BlendFactor::One, BlendFactor::OneMinusSrcAlpha, BlendOp::Add),
        alpha: BlendComponent::new(BlendFactor::One, BlendFactor::OneMinusSrcAlpha, BlendOp::Add),
    };
    pub const ADDITIVE: Blend = Blend {
        color: BlendComponent::new(BlendFactor::One, BlendFactor::One, BlendOp::Add),
        alpha: BlendComponent::new(BlendFactor::One, BlendFactor::One, BlendOp::Add),
    };
}

bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct ColorWriteMask: u8 {
        const R = 1 << 0;
        const G = 1 << 1;
        const B = 1 << 2;
        const A = 1 << 3;
        const RGBA = Self::R.bits() | Self::G.bits() | Self::B.bits() | Self::A.bits();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorTargetBlend {
    /// `None` writes the fragment output unblended.
    pub blend: Option<Blend>,
    pub write_mask: ColorWriteMask,
}

impl ColorTargetBlend {
    pub const OPAQUE: ColorTargetBlend = ColorTargetBlend { blend: None, write_mask: ColorWriteMask::RGBA };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LogicOp {
    Clear,
    And,
    AndReverse,
    Copy,
    AndInverted,
    NoOp,
    Xor,
    Or,
    Nor,
    Equivalent,
    Invert,
    OrReverse,
    CopyInverted,
    OrInverted,
    Nand,
    Set,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlendState<'a> {
    /// One per color attachment. Empty = every attachment `ColorTargetBlend::OPAQUE`.
    pub targets: &'a [ColorTargetBlend],
    /// Replaces blending on every attachment.
    pub logic_op: Option<LogicOp>,
    pub constants: [f32; 4],
}

bitflags! {
    /// State set at record time instead of pipeline creation. Viewport and scissor are always dynamic.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct DynamicStates: u32 {
        const LINE_WIDTH           = 1 << 0;
        const DEPTH_BIAS           = 1 << 1;
        const BLEND_CONSTANTS      = 1 << 2;
        const DEPTH_BOUNDS         = 1 << 3;
        const STENCIL_COMPARE_MASK = 1 << 4;
        const STENCIL_WRITE_MASK   = 1 << 5;
        const STENCIL_REFERENCE    = 1 << 6;
        const CULL_MODE            = 1 << 7;
        const FRONT_FACE           = 1 << 8;
        const DEPTH_TEST           = 1 << 9;
        const DEPTH_WRITE          = 1 << 10;
        const DEPTH_COMPARE        = 1 << 11;
        const STENCIL_TEST         = 1 << 12;
        const STENCIL_OP           = 1 << 13;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StencilFaces {
    Front,
    Back,
    Both,
}

/// A value for one of `DynamicStates`. The bound pipeline MUST declare it dynamic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DynamicState {
    LineWidth(f32),
    DepthBias(DepthBias),
    BlendConstants([f32; 4]),
    DepthBounds([f32; 2]),
    StencilCompareMask(StencilFaces, u32),
    StencilWriteMask(StencilFaces, u32),
    StencilReference(StencilFaces, u32),
    CullMode(CullMode),
    FrontFace(FrontFace),
    DepthTest(bool),
    DepthWrite(bool),
    DepthCompare(CompareOp),
    StencilTest(bool),
    StencilOp { faces: StencilFaces, fail: StencilOp, pass: StencilOp, depth_fail: StencilOp, compare: CompareOp },
}

#[derive(Clone, Copy, Debug)]
pub struct GraphicsPipelineDesc<'a> {
    pub shaders: GraphicsShaders<'a>,
    pub bindings: &'a [ShaderBinding],
    pub color_formats: &'a [Format],
    pub depth_format: Option<Format>,
    pub raster: RasterState,
    /// `None` disables depth test and write.
    pub depth: Option<DepthState>,
    /// `None` disables the stencil test.
    pub stencil: Option<StencilState>,
    pub blend: BlendState<'a>,
    pub multisample: MultisampleState,
    pub dynamic: DynamicStates,
    /// Viewports and scissors the pipeline uses; set them with `set_viewports` / `set_scissors`.
    pub viewport_count: u32,
    /// Multiview: bit `i` renders view `i`. MUST match the `RenderingDesc` it draws in. 0 = off.
    pub view_mask: u32,
    pub name: &'a str,
}
