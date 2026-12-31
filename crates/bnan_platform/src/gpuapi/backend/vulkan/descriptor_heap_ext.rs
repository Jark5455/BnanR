//! Temporary hand-written bindings for VK_EXT_descriptor_heap (spec revision 1).
//! Layouts copied from ash master (generated from vk.xml 1.4.352). Delete once ash releases them.

use std::ffi::{c_void, CStr};

use anyhow::{bail, Result};
use ash::vk;

pub const NAME: &CStr = c"VK_EXT_descriptor_heap";

pub mod structure_type {
    use ash::vk::StructureType;
    pub const TEXEL_BUFFER_DESCRIPTOR_INFO: StructureType = StructureType::from_raw(1_000_135_000);
    pub const IMAGE_DESCRIPTOR_INFO: StructureType = StructureType::from_raw(1_000_135_001);
    pub const RESOURCE_DESCRIPTOR_INFO: StructureType = StructureType::from_raw(1_000_135_002);
    pub const BIND_HEAP_INFO: StructureType = StructureType::from_raw(1_000_135_003);
    pub const PUSH_DATA_INFO: StructureType = StructureType::from_raw(1_000_135_004);
    pub const DESCRIPTOR_SET_AND_BINDING_MAPPING: StructureType = StructureType::from_raw(1_000_135_005);
    pub const SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO: StructureType = StructureType::from_raw(1_000_135_006);
    pub const PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES: StructureType = StructureType::from_raw(1_000_135_008);
    pub const PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES: StructureType = StructureType::from_raw(1_000_135_009);
}

pub const BUFFER_USAGE_DESCRIPTOR_HEAP: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(1 << 28);
pub const PIPELINE_CREATE_2_DESCRIPTOR_HEAP: vk::PipelineCreateFlags2KHR = vk::PipelineCreateFlags2KHR::from_raw(1 << 36);
pub const ACCESS_2_SAMPLER_HEAP_READ: vk::AccessFlags2 = vk::AccessFlags2::from_raw(1 << 61);
pub const ACCESS_2_RESOURCE_HEAP_READ: vk::AccessFlags2 = vk::AccessFlags2::from_raw(1 << 62);

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorMappingSource(pub i32);

impl DescriptorMappingSource {
    pub const HEAP_WITH_CONSTANT_OFFSET: Self = Self(0);
    pub const HEAP_WITH_PUSH_INDEX: Self = Self(1);
    pub const HEAP_WITH_INDIRECT_INDEX: Self = Self(2);
    pub const HEAP_WITH_INDIRECT_INDEX_ARRAY: Self = Self(3);
    pub const RESOURCE_HEAP_DATA: Self = Self(4);
    pub const PUSH_DATA: Self = Self(5);
    pub const PUSH_ADDRESS: Self = Self(6);
    pub const INDIRECT_ADDRESS: Self = Self(7);
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvResourceTypeFlags(pub vk::Flags);

impl SpirvResourceTypeFlags {
    pub const ALL: Self = Self(0x7fff_ffff);
    pub const SAMPLER: Self = Self(1 << 0);
    pub const SAMPLED_IMAGE: Self = Self(1 << 1);
    pub const READ_ONLY_IMAGE: Self = Self(1 << 2);
    pub const READ_WRITE_IMAGE: Self = Self(1 << 3);
    pub const COMBINED_SAMPLED_IMAGE: Self = Self(1 << 4);
    pub const UNIFORM_BUFFER: Self = Self(1 << 5);
    pub const READ_ONLY_STORAGE_BUFFER: Self = Self(1 << 6);
    pub const READ_WRITE_STORAGE_BUFFER: Self = Self(1 << 7);
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HostAddressRange {
    pub address: *mut c_void,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HostAddressRangeConst {
    pub address: *const c_void,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceAddressRange {
    pub address: vk::DeviceAddress,
    pub size: vk::DeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ImageDescriptorInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub p_view: *const vk::ImageViewCreateInfo<'static>,
    pub layout: vk::ImageLayout,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TexelBufferDescriptorInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub format: vk::Format,
    pub address_range: DeviceAddressRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union ResourceDescriptorData {
    pub p_image: *const ImageDescriptorInfo,
    pub p_texel_buffer: *const TexelBufferDescriptorInfo,
    pub p_address_range: *const DeviceAddressRange,
    pub p_tensor_arm: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ResourceDescriptorInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub ty: vk::DescriptorType,
    pub data: ResourceDescriptorData,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BindHeapInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub heap_range: DeviceAddressRange,
    pub reserved_range_offset: vk::DeviceSize,
    pub reserved_range_size: vk::DeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PushDataInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub offset: u32,
    pub data: HostAddressRangeConst,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DescriptorMappingSourceConstantOffset {
    pub heap_offset: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub sampler_heap_offset: u32,
    pub sampler_heap_array_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DescriptorMappingSourcePushIndex {
    pub heap_offset: u32,
    pub push_offset: u32,
    pub heap_index_stride: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub use_combined_image_sampler_index: vk::Bool32,
    pub sampler_heap_offset: u32,
    pub sampler_push_offset: u32,
    pub sampler_heap_index_stride: u32,
    pub sampler_heap_array_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DescriptorMappingSourceIndirectIndex {
    pub heap_offset: u32,
    pub push_offset: u32,
    pub address_offset: u32,
    pub heap_index_stride: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub use_combined_image_sampler_index: vk::Bool32,
    pub sampler_heap_offset: u32,
    pub sampler_push_offset: u32,
    pub sampler_address_offset: u32,
    pub sampler_heap_index_stride: u32,
    pub sampler_heap_array_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DescriptorMappingSourceHeapData {
    pub heap_offset: u32,
    pub push_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DescriptorMappingSourceIndirectAddress {
    pub push_offset: u32,
    pub address_offset: u32,
}

/// Untyped variants are omitted; IndirectIndex (56 bytes) is the largest C member, so the size matches.
#[repr(C)]
#[derive(Clone, Copy)]
pub union DescriptorMappingSourceData {
    pub constant_offset: DescriptorMappingSourceConstantOffset,
    pub push_index: DescriptorMappingSourcePushIndex,
    pub indirect_index: DescriptorMappingSourceIndirectIndex,
    pub heap_data: DescriptorMappingSourceHeapData,
    pub push_data_offset: u32,
    pub push_address_offset: u32,
    pub indirect_address: DescriptorMappingSourceIndirectAddress,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorSetAndBindingMapping {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub descriptor_set: u32,
    pub first_binding: u32,
    pub binding_count: u32,
    pub resource_mask: SpirvResourceTypeFlags,
    pub source: DescriptorMappingSource,
    pub source_data: DescriptorMappingSourceData,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ShaderDescriptorSetAndBindingMappingInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub mapping_count: u32,
    pub p_mappings: *const DescriptorSetAndBindingMapping,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceDescriptorHeapProperties {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub sampler_heap_alignment: vk::DeviceSize,
    pub resource_heap_alignment: vk::DeviceSize,
    pub max_sampler_heap_size: vk::DeviceSize,
    pub max_resource_heap_size: vk::DeviceSize,
    pub min_sampler_heap_reserved_range: vk::DeviceSize,
    pub min_sampler_heap_reserved_range_with_embedded: vk::DeviceSize,
    pub min_resource_heap_reserved_range: vk::DeviceSize,
    pub sampler_descriptor_size: vk::DeviceSize,
    pub image_descriptor_size: vk::DeviceSize,
    pub buffer_descriptor_size: vk::DeviceSize,
    pub sampler_descriptor_alignment: vk::DeviceSize,
    pub image_descriptor_alignment: vk::DeviceSize,
    pub buffer_descriptor_alignment: vk::DeviceSize,
    pub max_push_data_size: vk::DeviceSize,
    pub image_capture_replay_opaque_data_size: usize,
    pub max_descriptor_heap_embedded_samplers: u32,
    pub sampler_ycbcr_conversion_count: u32,
    pub sparse_descriptor_heaps: vk::Bool32,
    pub protected_descriptor_heaps: vk::Bool32,
}

impl Default for PhysicalDeviceDescriptorHeapProperties {
    fn default() -> Self {
        // SAFETY: plain-old-data; all-zero is a valid value for every field.
        let mut props: Self = unsafe { std::mem::zeroed() };
        props.s_type = structure_type::PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES;
        props
    }
}

unsafe impl vk::ExtendsPhysicalDeviceProperties2 for PhysicalDeviceDescriptorHeapProperties {}
// SAFETY: `p_next` is only non-null during the properties query; afterwards this is plain data.
unsafe impl Send for PhysicalDeviceDescriptorHeapProperties {}
unsafe impl Sync for PhysicalDeviceDescriptorHeapProperties {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceDescriptorHeapFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub descriptor_heap: vk::Bool32,
    pub descriptor_heap_capture_replay: vk::Bool32,
}

impl Default for PhysicalDeviceDescriptorHeapFeatures {
    fn default() -> Self {
        Self {
            s_type: structure_type::PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES,
            p_next: std::ptr::null_mut(),
            descriptor_heap: vk::FALSE,
            descriptor_heap_capture_replay: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceDescriptorHeapFeatures {}
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceDescriptorHeapFeatures {}

type PfnGetPhysicalDeviceDescriptorSize = unsafe extern "system" fn(vk::PhysicalDevice, vk::DescriptorType) -> vk::DeviceSize;
type PfnWriteSamplerDescriptors = unsafe extern "system" fn(vk::Device, u32, *const vk::SamplerCreateInfo<'_>, *const HostAddressRange) -> vk::Result;
type PfnWriteResourceDescriptors = unsafe extern "system" fn(vk::Device, u32, *const ResourceDescriptorInfo, *const HostAddressRange) -> vk::Result;
type PfnCmdBindHeap = unsafe extern "system" fn(vk::CommandBuffer, *const BindHeapInfo);
type PfnCmdPushData = unsafe extern "system" fn(vk::CommandBuffer, *const PushDataInfo);

pub struct DescriptorHeapFns {
    device: vk::Device,
    physical_device: vk::PhysicalDevice,
    get_physical_device_descriptor_size: PfnGetPhysicalDeviceDescriptorSize,
    write_sampler_descriptors: PfnWriteSamplerDescriptors,
    write_resource_descriptors: PfnWriteResourceDescriptors,
    cmd_bind_sampler_heap: PfnCmdBindHeap,
    cmd_bind_resource_heap: PfnCmdBindHeap,
    cmd_push_data: PfnCmdPushData,
}

impl DescriptorHeapFns {
    pub fn load(entry: &ash::Entry, instance: &ash::Instance, physical_device: vk::PhysicalDevice, device: &ash::Device) -> Result<Self> {
        unsafe fn device_fn<T>(instance: &ash::Instance, device: &ash::Device, name: &CStr) -> Result<T> {
            match unsafe { (instance.fp_v1_0().get_device_proc_addr)(device.handle(), name.as_ptr()) } {
                Some(f) => Ok(unsafe { std::mem::transmute_copy(&f) }),
                None => bail!("{} not found", name.to_string_lossy()),
            }
        }
        let instance_fn = unsafe { entry.get_instance_proc_addr(instance.handle(), c"vkGetPhysicalDeviceDescriptorSizeEXT".as_ptr()) };
        let Some(instance_fn) = instance_fn else { bail!("vkGetPhysicalDeviceDescriptorSizeEXT not found") };

        unsafe {
            Ok(Self {
                device: device.handle(),
                physical_device,
                get_physical_device_descriptor_size: std::mem::transmute(instance_fn),
                write_sampler_descriptors: device_fn(instance, device, c"vkWriteSamplerDescriptorsEXT")?,
                write_resource_descriptors: device_fn(instance, device, c"vkWriteResourceDescriptorsEXT")?,
                cmd_bind_sampler_heap: device_fn(instance, device, c"vkCmdBindSamplerHeapEXT")?,
                cmd_bind_resource_heap: device_fn(instance, device, c"vkCmdBindResourceHeapEXT")?,
                cmd_push_data: device_fn(instance, device, c"vkCmdPushDataEXT")?,
            })
        }
    }

    pub fn descriptor_size(&self, ty: vk::DescriptorType) -> vk::DeviceSize {
        unsafe { (self.get_physical_device_descriptor_size)(self.physical_device, ty) }
    }

    pub unsafe fn write_sampler_descriptors(&self, samplers: &[vk::SamplerCreateInfo], descriptors: &[HostAddressRange]) -> Result<()> {
        assert_eq!(samplers.len(), descriptors.len());
        unsafe { (self.write_sampler_descriptors)(self.device, samplers.len() as u32, samplers.as_ptr(), descriptors.as_ptr()).result()? };
        Ok(())
    }

    pub unsafe fn write_resource_descriptors(&self, resources: &[ResourceDescriptorInfo], descriptors: &[HostAddressRange]) -> Result<()> {
        assert_eq!(resources.len(), descriptors.len());
        unsafe { (self.write_resource_descriptors)(self.device, resources.len() as u32, resources.as_ptr(), descriptors.as_ptr()).result()? };
        Ok(())
    }

    pub unsafe fn cmd_bind_sampler_heap(&self, cb: vk::CommandBuffer, info: &BindHeapInfo) {
        unsafe { (self.cmd_bind_sampler_heap)(cb, info) }
    }

    pub unsafe fn cmd_bind_resource_heap(&self, cb: vk::CommandBuffer, info: &BindHeapInfo) {
        unsafe { (self.cmd_bind_resource_heap)(cb, info) }
    }

    pub unsafe fn cmd_push_data(&self, cb: vk::CommandBuffer, offset: u32, data: &[u8]) {
        let info = PushDataInfo {
            s_type: structure_type::PUSH_DATA_INFO,
            p_next: std::ptr::null(),
            offset,
            data: HostAddressRangeConst { address: data.as_ptr().cast(), size: data.len() },
        };
        unsafe { (self.cmd_push_data)(cb, &info) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    // Sizes printed from ash master's generated structs (x86_64).
    #[test]
    fn struct_layouts_match_c() {
        assert_eq!(size_of::<DeviceAddressRange>(), 16);
        assert_eq!(size_of::<HostAddressRange>(), 16);
        assert_eq!(size_of::<BindHeapInfo>(), 48);
        assert_eq!(size_of::<PushDataInfo>(), 40);
        assert_eq!(size_of::<ImageDescriptorInfo>(), 32);
        assert_eq!(size_of::<ResourceDescriptorInfo>(), 32);
        assert_eq!(size_of::<DescriptorMappingSourceConstantOffset>(), 24);
        assert_eq!(size_of::<DescriptorMappingSourcePushIndex>(), 48);
        assert_eq!(size_of::<DescriptorMappingSourceIndirectIndex>(), 56);
        assert_eq!(size_of::<DescriptorMappingSourceData>(), 56);
        assert_eq!(align_of::<DescriptorMappingSourceData>(), 8);
        assert_eq!(size_of::<DescriptorSetAndBindingMapping>(), 96);
        assert_eq!(size_of::<ShaderDescriptorSetAndBindingMappingInfo>(), 32);
        assert_eq!(size_of::<PhysicalDeviceDescriptorHeapProperties>(), 152);
        assert_eq!(size_of::<PhysicalDeviceDescriptorHeapFeatures>(), 24);
    }
}
