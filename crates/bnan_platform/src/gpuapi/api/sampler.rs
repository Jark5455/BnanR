#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MipmapMode {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressMode {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerDesc {
    pub mag_filter: Filter,
    pub min_filter: Filter,
    pub mipmap_mode: MipmapMode,
    pub address_mode: [AddressMode; 3],
    pub min_lod: f32,
    pub max_lod: f32,
    pub max_anisotropy: Option<f32>,
    /// Depth-compare sampler (shadow lookups).
    pub compare: Option<CompareOp>,
}

impl SamplerDesc {
    pub const NEAREST_CLAMP: SamplerDesc = SamplerDesc {
        mag_filter: Filter::Nearest,
        min_filter: Filter::Nearest,
        mipmap_mode: MipmapMode::Nearest,
        address_mode: [AddressMode::ClampToEdge; 3],
        min_lod: 0.0,
        max_lod: f32::MAX,
        max_anisotropy: None,
        compare: None,
    };

    pub const LINEAR_CLAMP: SamplerDesc = SamplerDesc {
        mag_filter: Filter::Linear,
        min_filter: Filter::Linear,
        mipmap_mode: MipmapMode::Linear,
        ..Self::NEAREST_CLAMP
    };

    pub const LINEAR_REPEAT: SamplerDesc = SamplerDesc {
        address_mode: [AddressMode::Repeat; 3],
        ..Self::LINEAR_CLAMP
    };
}
