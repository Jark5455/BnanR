use std::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};
use std::fmt::{Debug, Formatter};

#[cfg(target_feature = "sse")]
use std::arch::x86_64::__m128;

#[cfg(target_feature = "avx")]
use std::arch::x86_64::__m256;

#[cfg(target_feature = "avx512f")]
use std::arch::x86_64::__m512;

use crate::rand::{Rand, Randomizable};

#[repr(C, align(16))]
#[derive(Copy, Clone)]
#[allow(non_camel_case_types)]
union f32x4 {

    pub data: [f32; 4],

    #[cfg(target_feature = "sse")]
    pub simd: __m128,
}

impl f32x4 {
    fn new(v: [f32; 4]) -> Self {
        Self { data: v }
    }
}

impl Index<usize> for f32x4 {
    type Output = f32;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        unsafe { &self.data[index] }
    }
}

impl IndexMut<usize> for f32x4 {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        unsafe { &mut self.data[index] }
    }
}

impl Randomizable for f32x4 {
    fn random(rng: &mut Rand) -> Self {
        Self { data: [f32::random(rng); 4] }
    }
}

impl Add for f32x4 {
    type Output = f32x4;

    #[cfg(target_feature = "sse")]
    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        use std::arch::x86_64::_mm_add_ps;
        Self { simd: unsafe { _mm_add_ps(self.simd, rhs.simd) } }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        unsafe {
            Self { data: [
                self.data[0] + rhs.data[0], self.data[1] + rhs.data[1],
                self.data[2] + rhs.data[2], self.data[3] + rhs.data[3],
            ]}
        }
    }
}

impl AddAssign for f32x4 {

    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}


impl Add<f32> for f32x4 {
    type Output = f32x4;

    #[inline(always)]
    fn add(self, rhs: f32) -> Self::Output {
        let v = Self::new([rhs; 4]);
        self + v
    }
}

impl AddAssign<f32> for f32x4 {

    #[inline(always)]
    fn add_assign(&mut self, rhs: f32) {
        *self = *self + rhs;
    }
}

impl Sub for f32x4 {
    type Output = f32x4;

    #[cfg(target_feature = "sse")]
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        use std::arch::x86_64::_mm_sub_ps;
        Self { simd: unsafe { _mm_sub_ps(self.simd, rhs.simd)} }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        unsafe {
            Self { data: [
                self.data[0] - rhs.data[0], self.data[1] - rhs.data[1],
                self.data[2] - rhs.data[2], self.data[3] - rhs.data[3],
            ]}
        }
    }
}

impl SubAssign for f32x4 {

    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for f32x4 {
    type Output = f32x4;

    #[cfg(target_feature = "sse")]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        use std::arch::x86_64::_mm_mul_ps;
        Self { simd: unsafe { _mm_mul_ps(self.simd, rhs.simd) } }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        unsafe {
            Self { data: [
                self.data[0] * rhs.data[0], self.data[1] * rhs.data[1],
                self.data[2] * rhs.data[2], self.data[3] * rhs.data[3],
            ]}
        }
    }
}

impl MulAssign for f32x4 {

    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Mul<f32> for f32x4 {
    type Output = f32x4;

    #[inline(always)]
    fn mul(self, rhs: f32) -> Self::Output {
        let v = Self::new([rhs; 4]);
        self * v
    }
}

impl MulAssign<f32> for f32x4 {

    #[inline(always)]
    fn mul_assign(&mut self, rhs: f32) {
        *self = *self * rhs;
    }
}

impl Div for f32x4 {
    type Output = f32x4;

    #[cfg(target_feature = "sse")]
    #[inline(always)]
    fn div(self, rhs: Self) -> Self::Output {
        use std::arch::x86_64::_mm_div_ps;
        Self { simd: unsafe { _mm_div_ps(self.simd, rhs.simd)} }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn div(self, rhs: Self) -> Self::Output {
        unsafe {
            Self { data: [
                self.data[0] / rhs.data[0], self.data[1] / rhs.data[1],
                self.data[2] / rhs.data[2], self.data[3] / rhs.data[3],
            ]}
        }
    }
}

impl DivAssign for f32x4 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl Div<f32> for f32x4 {
    type Output = f32x4;

    #[inline(always)]
    fn div(self, rhs: f32) -> Self::Output {
        let v = Self::new([rhs; 4]);
        self / v
    }
}

impl DivAssign<f32> for f32x4 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: f32) {
        *self = *self / rhs;
    }
}

impl Neg for f32x4 {
    type Output = f32x4;

    #[cfg(target_feature = "sse2")]
    #[inline(always)]
    fn neg(self) -> Self::Output {
        unsafe {
            use std::arch::x86_64::{_mm_castsi128_ps, _mm_set1_epi32, _mm_xor_ps};

            let sign_mask = _mm_castsi128_ps(_mm_set1_epi32(0x80000000_u32 as i32));
            Self { simd: _mm_xor_ps(self.simd, sign_mask) }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn neg(self) -> Self::Output {
        unsafe {
            Self { data: [-self.data[0], -self.data[1], -self.data[2], -self.data[3]] }
        }
    }
}

impl From<[f32; 4]> for f32x4 {

    #[inline(always)]
    fn from(v: [f32; 4]) -> Self {
        Self::new(v)
    }
}

impl From<[f32; 3]> for f32x4 {

    #[inline(always)]
    fn from([x, y, z]: [f32; 3]) -> Self {
        Self::new([x, y, z, 0.0])
    }
}

macro_rules! impl_op {
    ($struct_name:ident, $trait_name:ident, $method_name:ident) => {
        impl $trait_name for $struct_name {
            type Output = $struct_name;

            #[inline(always)]
            fn $method_name(self, rhs: Self) -> Self::Output {
                $struct_name(self.0.$method_name(rhs.0))
            }
        }
    };
}

macro_rules! impl_assign_op {
    ($struct_name:ident, $trait_name:ident, $method_name:ident) => {
        impl $trait_name for $struct_name {
            #[inline(always)]
            fn $method_name(&mut self, rhs: Self) {
                self.0.$method_name(rhs.0);
            }
        }
    };
}

#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct Vec3(f32x4);

#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct Vec4(f32x4);

impl_op!(Vec3, Add, add);
impl_op!(Vec3, Sub, sub);
impl_op!(Vec3, Mul, mul);
impl_op!(Vec3, Div, div);

impl_assign_op!(Vec3, AddAssign, add_assign);
impl_assign_op!(Vec3, SubAssign, sub_assign);
impl_assign_op!(Vec3, MulAssign, mul_assign);
impl_assign_op!(Vec3, DivAssign, div_assign);

impl_op!(Vec4, Add, add);
impl_op!(Vec4, Sub, sub);
impl_op!(Vec4, Mul, mul);
impl_op!(Vec4, Div, div);

impl_assign_op!(Vec4, AddAssign, add_assign);
impl_assign_op!(Vec4, SubAssign, sub_assign);
impl_assign_op!(Vec4, MulAssign, mul_assign);
impl_assign_op!(Vec4, DivAssign, div_assign);

impl Index<usize> for Vec3 {
    type Output = f32;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < 3, "Index out of bounds for Vec3");
        &self.0[index]
    }
}

impl IndexMut<usize> for Vec3 {

    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < 3, "Index out of bounds for Vec3");
        &mut self.0[index]
    }
}

impl Randomizable for Vec3 {
    fn random(rng: &mut Rand) -> Self {
        Self(f32x4::random(rng))
    }
}

impl Index<usize> for Vec4 {
    type Output = f32;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl IndexMut<usize> for Vec4 {

    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}

impl Randomizable for Vec4 {
    fn random(rng: &mut Rand) -> Self {
        Self(f32x4::random(rng))
    }
}

impl Vec4 {

    pub fn splat(v: f32) -> Self { Self::new([v; 4]) }
    pub fn new(v: [f32; 4]) -> Self {
        Self(v.into())
    }

    pub const fn zero() -> Self {
        Self( f32x4 { data: [0.0; 4] } )
    }

    pub fn magnitude(self) -> f32 {
        self.dot(self).sqrt()
    }

    #[cfg(target_feature = "sse4.1")]
    #[inline(always)]
    pub fn normalize(&mut self) {
        use std::arch::x86_64::{_mm_rsqrt_ps, _mm_mul_ps, _mm_dp_ps};

        unsafe {
            let dp = _mm_dp_ps(self.0.simd, self.0.simd, 0b11111111);
            let inv_len = _mm_rsqrt_ps(dp);
            self.0.simd = _mm_mul_ps(self.0.simd, inv_len);
        }
    }

    #[cfg(all(target_feature = "sse2", not(target_feature = "sse4.1")))]
    #[inline(always)]
    pub fn normalize(&mut self) {
        use std::arch::x86_64::{_mm_rsqrt_ps, _mm_mul_ps, _mm_shuffle_ps, _mm_add_ps};
        let v = *self * *self;

        unsafe {
            let swap1 = _mm_shuffle_ps(v.0.simd, v.0.simd, 0b01001110);
            let sum1 = _mm_add_ps(v.0.simd, swap1);
            let swap2 = _mm_shuffle_ps(sum1, sum1, 0b10110001);
            let sum2 = _mm_add_ps(sum1, swap2);

            let inv_len = _mm_rsqrt_ps(sum2);
            self.0.simd = _mm_mul_ps(self.0.simd, inv_len);
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn normalize(&mut self) {
        unsafe {
            let len_sq = self.0.data[0]*self.0.data[0] + self.0.data[1]*self.0.data[1] + self.0.data[2]*self.0.data[2] + self.0.data[3]*self.0.data[3];
            let inv_len = 1.0 / len_sq.sqrt();
            for i in 0..4 { self.0.data[i] *= inv_len; }
        }
    }

    #[cfg(all(target_feature = "sse"))]
    #[inline(always)]
    pub fn dot(self, other: Self) -> f32 {
        use std::arch::x86_64::{_mm_cvtss_f32, _mm_shuffle_ps, _mm_add_ps};
        let v = self * other;

        unsafe {
            let swap1 = _mm_shuffle_ps(v.0.simd, v.0.simd, 0b01001110);
            let sum1 = _mm_add_ps(v.0.simd, swap1);
            let swap2 = _mm_shuffle_ps(sum1, sum1, 0b10110001);
            let sum2 = _mm_add_ps(sum1, swap2);
            _mm_cvtss_f32(sum2)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn dot(self, other: Self) -> f32 {
        unsafe {
            self.0.data[0]*other.0.data[0] + self.0.data[1]*other.0.data[1] + self.0.data[2]*other.0.data[2] + self.0.data[3]*other.0.data[3]
        }
    }

    #[cfg(target_feature = "sse")]
    #[inline(always)]
    pub fn xyz(self) -> Vec3 {
        use std::arch::x86_64::{_mm_and_ps, _mm_castsi128_ps, _mm_set_epi32};

        unsafe {
            let mask = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));
            let xyz_simd = _mm_and_ps(self.0.simd, mask);
            Vec3(f32x4 {simd: xyz_simd})
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn xyz(self) -> Vec3 {
        unsafe {
            Vec3(f32x4 { data: [self.0.data[0], self.0.data[1], self.0.data[2], 0.0] })
        }
    }
}

impl Debug for Vec4 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vec4")
            .field("x", unsafe { &self.0.data[0] })
            .field("y", unsafe { &self.0.data[1] })
            .field("z", unsafe { &self.0.data[2] })
            .field("w", unsafe { &self.0.data[3] })
            .finish()
    }
}

impl Vec3 {

    pub fn splat(v: f32) -> Self { Self::new([v; 3]) }

    pub fn new(v: [f32; 3]) -> Self {
        Self(v.into())
    }

    pub const fn zero() -> Self{
        Self( f32x4 { data: [0.0; 4] } )
    }

    pub fn magnitude(self) -> f32 {
        self.dot(self).sqrt()
    }

    #[cfg(target_feature = "sse4.1")]
    #[inline(always)]
    pub fn normalize(&mut self) {
        use std::arch::x86_64::{_mm_rsqrt_ps, _mm_mul_ps, _mm_dp_ps};

        unsafe {
            let dp = _mm_dp_ps(self.0.simd, self.0.simd, 0b01111111);
            let inv_len = _mm_rsqrt_ps(dp);
            self.0.simd = _mm_mul_ps(self.0.simd, inv_len);
        }
    }

    #[cfg(all(target_feature = "sse2", not(target_feature = "sse4.1")))]
    #[inline(always)]
    pub fn normalize(&mut self) {
        use std::arch::x86_64::{_mm_rsqrt_ps, _mm_mul_ps, _mm_and_ps, _mm_castsi128_ps, _mm_set_epi32, _mm_shuffle_ps, _mm_add_ps};
        let mask: __m128 = unsafe { _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1)) };

        let v = unsafe { _mm_and_ps((*self * *self).0.simd, mask) };

        unsafe {
            let swap1 = _mm_shuffle_ps(v, v, 0b01001110);
            let sum1 = _mm_add_ps(v, swap1);
            let swap2 = _mm_shuffle_ps(sum1, sum1, 0b10110001);
            let sum2 = _mm_add_ps(sum1, swap2);

            let inv_len = _mm_rsqrt_ps(sum2);
            self.0.simd = _mm_mul_ps(self.0.simd, inv_len);
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn normalize(&mut self) {
        unsafe {
            let len_sq = self.0.data[0]*self.0.data[0] + self.0.data[1]*self.0.data[1]
                + self.0.data[2]*self.0.data[2];
            let inv_len = 1.0 / len_sq.sqrt();
            self.0.data[0] *= inv_len;
            self.0.data[1] *= inv_len;
            self.0.data[2] *= inv_len;
        }
    }

    #[cfg(all(target_feature = "sse2"))]
    #[inline(always)]
    pub fn dot(self, other: Self) -> f32 {

        use std::arch::x86_64::{_mm_and_ps, _mm_castsi128_ps, _mm_set_epi32, _mm_shuffle_ps, _mm_add_ps, _mm_cvtss_f32};
        let mask: __m128 = unsafe { _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1)) };

        let v = unsafe { _mm_and_ps((self * other).0.simd, mask) };

        unsafe {
            let swap1 = _mm_shuffle_ps(v, v, 0b01001110);
            let sum1 = _mm_add_ps(v, swap1);
            let swap2 = _mm_shuffle_ps(sum1, sum1, 0b10110001);
            let sum2 = _mm_add_ps(sum1, swap2);
            _mm_cvtss_f32(sum2)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn dot(self, other: Self) -> f32 {
        unsafe {
            self.0.data[0]*other.0.data[0] + self.0.data[1]*other.0.data[1] + self.0.data[2]*other.0.data[2]
        }
    }

    #[cfg(all(target_feature = "sse"))]
    #[inline(always)]
    pub fn cross(self, other: Self) -> Self {

        use std::arch::x86_64::{_mm_shuffle_ps, _mm_mul_ps, _mm_sub_ps};

        unsafe {
            let a = self.0.simd;
            let b = other.0.simd;

            let a_yzx = _mm_shuffle_ps(a, a, 0b1100_1001);
            let b_zxy = _mm_shuffle_ps(b, b, 0b1101_0010);

            let a_zxy = _mm_shuffle_ps(a, a, 0b1101_0010);
            let b_yzx = _mm_shuffle_ps(b, b, 0b1100_1001);

            let left = _mm_mul_ps(a_yzx, b_zxy);
            let right = _mm_mul_ps(a_zxy, b_yzx);

            let result = _mm_sub_ps(left, right);

            Vec3(f32x4 { simd: result })
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn cross(self, other: Self) -> Self {
        unsafe {
            let (ax, ay, az) = (self.0.data[0], self.0.data[1], self.0.data[2]);
            let (bx, by, bz) = (other.0.data[0], other.0.data[1], other.0.data[2]);
            Vec3(f32x4 { data: [
                ay*bz - az*by,
                az*bx - ax*bz,
                ax*by - ay*bx,
                0.0,
            ]})
        }
    }
}

impl Debug for Vec3 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vec3")
            .field("x", unsafe { &self.0.data[0] })
            .field("y", unsafe { &self.0.data[1] })
            .field("z", unsafe { &self.0.data[2] })
            .finish()
    }
}

#[repr(C, align(16))]
#[derive(Copy, Clone)]
#[allow(non_camel_case_types)]
union f32x16 {
    #[cfg(target_feature = "sse")]
    pub sse: [__m128; 4],

    #[cfg(target_feature = "avx")]
    pub avx: [__m256; 2],

    #[cfg(target_feature = "avx512f")]
    pub avx512: __m512,

    pub data: [f32; 16],
    pub data2: [[f32; 4]; 4],
}

impl f32x16 {
    fn new(v: [f32; 16]) -> Self {
        Self { data: v }
    }
}

impl Add for f32x16 {
    type Output = Self;

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {

        use std::arch::x86_64::_mm512_add_ps;

        unsafe {
            Self { avx512: _mm512_add_ps(self.avx512, rhs.avx512) }
        }
    }

    #[cfg(all(target_feature = "avx", not(target_feature = "avx512f")))]
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {

        use std::arch::x86_64::_mm256_add_ps;

        unsafe {
            let h1 = _mm256_add_ps(self.avx[0], rhs.avx[0]);
            let h2 = _mm256_add_ps(self.avx[1], rhs.avx[1]);

            Self { avx: [h1, h2] }
        }
    }

    #[cfg(all(target_feature = "sse", not(any(target_feature = "avx", target_feature = "avx512f"))))]
    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {

        use std::arch::x86_64::_mm_add_ps;

        unsafe {
            let v1 = _mm_add_ps(self.sse[0], rhs.sse[0]);
            let v2 = _mm_add_ps(self.sse[1], rhs.sse[1]);
            let v3 = _mm_add_ps(self.sse[2], rhs.sse[2]);
            let v4 = _mm_add_ps(self.sse[3], rhs.sse[3]);

            Self { sse: [v1, v2, v3, v4] }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        unsafe {
            let mut out = [0.0f32; 16];
            for i in 0..16 { out[i] = self.data[i] + rhs.data[i]; }
            Self { data: out }
        }
    }
}

impl AddAssign for f32x16 {

    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Add<f32> for f32x16 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: f32) -> Self::Output {
        let v = Self::new([rhs; 16]);
        self + v
    }
}

impl AddAssign<f32> for f32x16 {

    #[inline(always)]
    fn add_assign(&mut self, rhs: f32) {
        *self = *self + rhs;
    }
}

impl Sub for f32x16 {
    type Output = Self;

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {

        use std::arch::x86_64::_mm512_sub_ps;

        unsafe {
            Self { avx512: _mm512_sub_ps(self.avx512, rhs.avx512) }
        }
    }

    #[cfg(all(target_feature = "avx", not(target_feature = "avx512f")))]
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {

        use std::arch::x86_64::_mm256_sub_ps;

        unsafe {
            let h1 = _mm256_sub_ps(self.avx[0], rhs.avx[0]);
            let h2 = _mm256_sub_ps(self.avx[1], rhs.avx[1]);

            Self { avx: [h1, h2] }
        }
    }

    #[cfg(all(target_feature = "sse", not(any(target_feature = "avx", target_feature = "avx512f"))))]
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {

        use std::arch::x86_64::_mm_sub_ps;

        unsafe {
            let v1 = _mm_sub_ps(self.sse[0], rhs.sse[0]);
            let v2 = _mm_sub_ps(self.sse[1], rhs.sse[1]);
            let v3 = _mm_sub_ps(self.sse[2], rhs.sse[2]);
            let v4 = _mm_sub_ps(self.sse[3], rhs.sse[3]);

            Self { sse: [v1, v2, v3, v4] }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        unsafe {
            let mut out = [0.0f32; 16];
            for i in 0..16 { out[i] = self.data[i] - rhs.data[i]; }
            Self { data: out }
        }
    }
}

impl SubAssign for f32x16 {

    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Sub<f32> for f32x16 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: f32) -> Self::Output {
        let v = Self::new([rhs; 16]);
        self - v
    }
}

impl SubAssign<f32> for f32x16 {

    #[inline(always)]
    fn sub_assign(&mut self, rhs: f32) {
        *self = *self - rhs;
    }
}

impl Mul<f32> for f32x16 {
    type Output = Self;

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {

        use std::arch::x86_64::{_mm512_mul_ps, _mm512_load_ps};
        let v = unsafe { _mm512_load_ps(&[rhs; 16] as *const f32) };

        unsafe {
            Self { avx512: _mm512_mul_ps(self.avx512, v) }
        }
    }

    #[cfg(all(target_feature = "avx", not(target_feature = "avx512f")))]
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {

        use std::arch::x86_64::{_mm256_mul_ps, _mm256_load_ps};
        let v = unsafe { _mm256_load_ps(&[rhs; 8] as *const f32) };

        unsafe {
            let h1 = _mm256_mul_ps(self.avx[0], v);
            let h2 = _mm256_mul_ps(self.avx[1], v);

            Self { avx: [h1, h2] }
        }
    }

    #[cfg(all(target_feature = "sse", not(any(target_feature = "avx", target_feature = "avx512f"))))]
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self::Output {

        use std::arch::x86_64::{_mm_mul_ps, _mm_loadu_ps};

        let v = unsafe { _mm_loadu_ps(&[rhs; 4] as *const f32) };

        unsafe {
            let v1 = _mm_mul_ps(self.sse[0], v);
            let v2 = _mm_mul_ps(self.sse[1], v);
            let v3 = _mm_mul_ps(self.sse[2], v);
            let v4 = _mm_mul_ps(self.sse[3], v);

            Self { sse: [v1, v2, v3, v4] }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self::Output {
        unsafe {
            let mut out = [0.0f32; 16];
            for i in 0..16 { out[i] = self.data[i] * rhs; }
            Self { data: out }
        }
    }
}

impl MulAssign<f32> for f32x16 {

    #[inline(always)]
    fn mul_assign(&mut self, rhs: f32) {
        *self = *self * rhs;
    }
}

impl Div<f32> for f32x16 {
    type Output = Self;

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    fn div(self, rhs: f32) -> Self {

        use std::arch::x86_64::{_mm512_div_ps, _mm512_load_ps};
        let v = unsafe { _mm512_load_ps(&[rhs; 16] as *const f32) };

        unsafe {
            Self { avx512: _mm512_div_ps(self.avx512, v) }
        }
    }

    #[cfg(all(target_feature = "avx", not(target_feature = "avx512f")))]
    #[inline(always)]
    fn div(self, rhs: f32) -> Self {

        use std::arch::x86_64::{_mm256_div_ps, _mm256_load_ps};
        let v = unsafe { _mm256_load_ps(&[rhs; 8] as *const f32) };

        unsafe {
            let h1 = _mm256_div_ps(self.avx[0], v);
            let h2 = _mm256_div_ps(self.avx[1], v);

            Self { avx: [h1, h2] }
        }
    }

    #[cfg(all(target_feature = "sse", not(any(target_feature = "avx", target_feature = "avx512f"))))]
    #[inline(always)]
    fn div(self, rhs: f32) -> Self::Output {

        use std::arch::x86_64::{_mm_div_ps, _mm_loadu_ps};

        let v = unsafe { _mm_loadu_ps(&[rhs; 4] as *const f32) };

        unsafe {
            let v1 = _mm_div_ps(self.sse[0], v);
            let v2 = _mm_div_ps(self.sse[1], v);
            let v3 = _mm_div_ps(self.sse[2], v);
            let v4 = _mm_div_ps(self.sse[3], v);

            Self { sse: [v1, v2, v3, v4] }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn div(self, rhs: f32) -> Self::Output {
        unsafe {
            let mut out = [0.0f32; 16];
            for i in 0..16 { out[i] = self.data[i] / rhs; }
            Self { data: out }
        }
    }
}

impl DivAssign<f32> for f32x16 {

    #[inline(always)]
    fn div_assign(&mut self, rhs: f32) {
        *self = *self / rhs;
    }
}

impl Randomizable for f32x16 {
    fn random(rng: &mut Rand) -> Self {
        Self { data: [f32::random(rng); 16] }
    }
}

#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct Mat3(f32x16);

#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct Mat4(f32x16);

impl_op!(Mat3, Add, add);
impl_op!(Mat3, Sub, sub);

impl_assign_op!(Mat3, AddAssign, add_assign);
impl_assign_op!(Mat3, SubAssign, sub_assign);

impl_op!(Mat4, Add, add);
impl_op!(Mat4, Sub, sub);

impl_assign_op!(Mat4, AddAssign, add_assign);
impl_assign_op!(Mat4, SubAssign, sub_assign);

impl Index<usize> for Mat3 {
    type Output = Vec3;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < 3, "Index out of bounds for Mat3");

        unsafe {
            let col_ptr = self.0.data.as_ptr().add(index * 4);
            &*(col_ptr as *const Vec3)
        }
    }
}

impl IndexMut<usize> for Mat3 {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < 3, "Index out of bounds for Mat3");

        unsafe {
            let col_ptr = self.0.data.as_mut_ptr().add(index * 4);
            &mut *(col_ptr as *mut Vec3)
        }
    }
}

impl Randomizable for Mat3 {
    fn random(rng: &mut Rand) -> Self {
        Self(f32x16::random(rng))
    }
}

impl Index<usize> for Mat4 {
    type Output = Vec4;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        unsafe {
            let col_ptr = self.0.data.as_ptr().add(index * 4);
            &*(col_ptr as *const Vec4)
        }
    }
}

impl IndexMut<usize> for Mat4 {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        unsafe {
            let col_ptr = self.0.data.as_mut_ptr().add(index * 4);
            &mut *(col_ptr as *mut Vec4)
        }
    }
}

impl Randomizable for Mat4 {
    fn random(rng: &mut Rand) -> Self {
        Self(f32x16::random(rng))
    }
}

impl Mul for Mat3 {
    type Output = Self;

    /*
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        use std::arch::x86_64::{_mm512_add_ps, _mm512_mul_ps, _mm512_shuffle_f32x4, _mm512_shuffle_ps};

        unsafe {
            let a = self.0.avx512;
            let b = rhs.0.avx512;

            let a0 = _mm512_shuffle_f32x4(a, a, 0x00);
            let a1 = _mm512_shuffle_f32x4(a, a, 0x55);
            let a2 = _mm512_shuffle_f32x4(a, a, 0xAA);

            let mut out = _mm512_mul_ps(a0, _mm512_shuffle_ps(b, b, 0x00));
            out = _mm512_add_ps(_mm512_mul_ps(a1, _mm512_shuffle_ps(b, b, 0x55)), out);
            out = _mm512_add_ps(_mm512_mul_ps(a2, _mm512_shuffle_ps(b, b, 0xAA)), out);

            Mat3(f32x16 { avx512: out })
        }
    }
     */

    #[cfg(all(target_feature = "avx"))]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        use std::arch::x86_64::{_mm256_add_ps, _mm256_and_ps, _mm256_castsi256_ps, _mm256_mul_ps, _mm256_permute2f128_ps, _mm256_permute_ps, _mm256_set_epi32, _mm_setzero_ps};

        unsafe {
            let mut result = Mat3(f32x16 { data: [0.0; 16] });

            let a0_a0 = _mm256_permute2f128_ps(self.0.avx[0], self.0.avx[0], 0x00);
            let a1_a1 = _mm256_permute2f128_ps(self.0.avx[0], self.0.avx[0], 0x11);
            let a2_a2 = _mm256_permute2f128_ps(self.0.avx[1], self.0.avx[1], 0x00);

            let mask = _mm256_castsi256_ps(_mm256_set_epi32(0, -1, -1, -1, 0, -1, -1, -1));

            for i in 0..2 {
                let b = rhs.0.avx[i];

                let mut out = _mm256_mul_ps(a0_a0, _mm256_permute_ps(b, 0x00));
                out = _mm256_add_ps(out, _mm256_mul_ps(a1_a1, _mm256_permute_ps(b, 0x55)));
                out = _mm256_add_ps(out, _mm256_mul_ps(a2_a2, _mm256_permute_ps(b, 0xAA)));

                result.0.avx[i] = _mm256_and_ps(out, mask);
            }


            result.0.sse[3] = _mm_setzero_ps();
            result
        }
    }

    #[cfg(all(target_feature = "sse", not(any(target_feature = "avx"))))]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        use std::arch::x86_64::{_mm_add_ps, _mm_and_ps, _mm_castsi128_ps, _mm_mul_ps, _mm_set_epi32, _mm_setzero_ps, _mm_shuffle_ps};

        unsafe {
            let mut result = Mat3(f32x16 { sse: [_mm_setzero_ps(); 4] });
            let mask = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));

            for i in 0..3 {
                let b_col = rhs.0.sse[i];

                let b_x = _mm_shuffle_ps(b_col, b_col, 0b00_00_00_00);
                let mut out = _mm_mul_ps(self.0.sse[0], b_x);

                let b_y = _mm_shuffle_ps(b_col, b_col, 0b01_01_01_01);
                out = _mm_add_ps(out, _mm_mul_ps(self.0.sse[1], b_y));

                let b_z = _mm_shuffle_ps(b_col, b_col, 0b10_10_10_10);
                out = _mm_add_ps(out, _mm_mul_ps(self.0.sse[2], b_z));

                result.0.sse[i] = _mm_and_ps(out, mask);
            }

            result
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        unsafe {
            let a = &self.0.data;
            let b = &rhs.0.data;
            let mut out = [0.0f32; 16];
            for col in 0..3 {
                for row in 0..3 {
                    out[col*4 + row] = a[0*4+row]*b[col*4+0] + a[1*4+row]*b[col*4+1] + a[2*4+row]*b[col*4+2];
                }
            }
            Mat3(f32x16 { data: out })
        }
    }
}

impl MulAssign for Mat3 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Mul<Vec3> for Mat3 {
    type Output = Vec3;

    #[cfg(all(target_feature = "avx"))]
    #[inline(always)]
    fn mul(self, rhs: Vec3) -> Self::Output {

    }

    #[cfg(all(target_feature = "sse"))]
    #[inline(always)]
    fn mul(self, rhs: Vec3) -> Self::Output {
        use std::arch::x86_64::{_mm_add_ps, _mm_mul_ps, _mm_shuffle_ps};

        unsafe {
            let v = rhs.0.simd;

            let v_x = _mm_shuffle_ps(v, v, 0b11_00_00_00);
            let mut out = _mm_mul_ps(self.0.sse[0], v_x);

            let v_y = _mm_shuffle_ps(v, v, 0b11_01_01_01);
            out = _mm_add_ps(out, _mm_mul_ps(self.0.sse[1], v_y));

            let v_z = _mm_shuffle_ps(v, v, 0b11_10_10_10);
            out = _mm_add_ps(out, _mm_mul_ps(self.0.sse[2], v_z));

            Vec3(f32x4 { simd: out })
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn mul(self, rhs: Vec3) -> Self::Output {
        unsafe {
            let m = &self.0.data;
            let v = &rhs.0.data;
            Vec3(f32x4 { data: [
                m[0*4+0]*v[0] + m[1*4+0]*v[1] + m[2*4+0]*v[2],
                m[0*4+1]*v[0] + m[1*4+1]*v[1] + m[2*4+1]*v[2],
                m[0*4+2]*v[0] + m[1*4+2]*v[1] + m[2*4+2]*v[2],
                0.0,
            ]})
        }
    }
}

impl Mul for Mat4 {
    type Output = Self;

    /*
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        use std::arch::x86_64::{_mm512_add_ps, _mm512_mul_ps, _mm512_shuffle_f32x4, _mm512_shuffle_ps};

        unsafe {
            let a = self.0.avx512;
            let b = rhs.0.avx512;

            let a0 = _mm512_shuffle_f32x4(a, a, 0x00);
            let a1 = _mm512_shuffle_f32x4(a, a, 0x55);
            let a2 = _mm512_shuffle_f32x4(a, a, 0xAA);
            let a3 = _mm512_shuffle_f32x4(a, a, 0xFF);

            let mut out = _mm512_mul_ps(a0, _mm512_shuffle_ps(b, b, 0x00));
            out = _mm512_add_ps(_mm512_mul_ps(a1, _mm512_shuffle_ps(b, b, 0x55)), out);
            out = _mm512_add_ps(_mm512_mul_ps(a2, _mm512_shuffle_ps(b, b, 0xAA)), out);
            out = _mm512_add_ps(_mm512_mul_ps(a3, _mm512_shuffle_ps(b, b, 0xFF)), out);

            Mat4(f32x16 { avx512: out })
        }
    }
     */

    #[cfg(all(target_feature = "avx"))]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        use std::arch::x86_64::{_mm256_mul_ps, _mm256_add_ps, _mm256_permute2f128_ps, _mm256_permute_ps};

        unsafe {
            let mut result = Mat4(f32x16 { data: [0.0; 16] });

            let a0_a0 = _mm256_permute2f128_ps(self.0.avx[0], self.0.avx[0], 0x00);
            let a1_a1 = _mm256_permute2f128_ps(self.0.avx[0], self.0.avx[0], 0x11);

            let a2_a2 = _mm256_permute2f128_ps(self.0.avx[1], self.0.avx[1], 0x00);
            let a3_a3 = _mm256_permute2f128_ps(self.0.avx[1], self.0.avx[1], 0x11);

            for i in 0..2 {
                let b = rhs.0.avx[i];

                result.0.avx[i] = _mm256_mul_ps(a0_a0, _mm256_permute_ps(b, 0x00));
                result.0.avx[i] = _mm256_add_ps(_mm256_mul_ps(a1_a1, _mm256_permute_ps(b, 0x55)), result.0.avx[i]);
                result.0.avx[i] = _mm256_add_ps(_mm256_mul_ps(a2_a2, _mm256_permute_ps(b, 0xAA)), result.0.avx[i]);
                result.0.avx[i] = _mm256_add_ps(_mm256_mul_ps(a3_a3, _mm256_permute_ps(b, 0xFF)), result.0.avx[i]);
            }

            result
        }
    }

    #[cfg(all(target_feature = "sse", not(any(target_feature = "avx"))))]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {

        use std::arch::x86_64::{_mm_setzero_ps, _mm_shuffle_ps, _mm_mul_ps, _mm_add_ps};

        unsafe {
            let mut result = Mat4(f32x16 { sse: [_mm_setzero_ps(); 4] });

            for i in 0..4 {
                let b_col = rhs.0.sse[i];

                let b_x = _mm_shuffle_ps(b_col, b_col, 0b00_00_00_00);
                result.0.sse[i] = _mm_mul_ps(self.0.sse[0], b_x);

                let b_y = _mm_shuffle_ps(b_col, b_col, 0b01_01_01_01);
                result.0.sse[i] = _mm_add_ps(result.0.sse[i], _mm_mul_ps(self.0.sse[1], b_y));

                let b_z = _mm_shuffle_ps(b_col, b_col, 0b10_10_10_10);
                result.0.sse[i] = _mm_add_ps(result.0.sse[i], _mm_mul_ps(self.0.sse[2], b_z));

                let b_w = _mm_shuffle_ps(b_col, b_col, 0b11_11_11_11);
                result.0.sse[i] = _mm_add_ps(result.0.sse[i], _mm_mul_ps(self.0.sse[3], b_w));
            }

            result
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        unsafe {
            let a = &self.0.data;
            let b = &rhs.0.data;
            let mut out = [0.0f32; 16];
            for col in 0..4 {
                for row in 0..4 {
                    out[col*4 + row] = a[0*4+row]*b[col*4+0] + a[1*4+row]*b[col*4+1]
                                     + a[2*4+row]*b[col*4+2] + a[3*4+row]*b[col*4+3];
                }
            }
            Mat4(f32x16 { data: out })
        }
    }
}

impl MulAssign for Mat4 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Mul<Vec4> for Mat4 {
    type Output = Vec4;

    #[cfg(all(target_feature = "sse"))]
    #[inline(always)]
    fn mul(self, rhs: Vec4) -> Self::Output {
        unsafe {

            use std::arch::x86_64::{_mm_shuffle_ps, _mm_mul_ps, _mm_add_ps};

            let v = rhs.0.simd;

            let v_x = _mm_shuffle_ps(v, v, 0b00_00_00_00);
            let mut out = _mm_mul_ps(self.0.sse[0], v_x);

            let v_y = _mm_shuffle_ps(v, v, 0b01_01_01_01);
            out = _mm_add_ps(out, _mm_mul_ps(self.0.sse[1], v_y));

            let v_z = _mm_shuffle_ps(v, v, 0b10_10_10_10);
            out = _mm_add_ps(out, _mm_mul_ps(self.0.sse[2], v_z));

            let v_w = _mm_shuffle_ps(v, v, 0b11_11_11_11);
            out = _mm_add_ps(out, _mm_mul_ps(self.0.sse[3], v_w));

            Vec4 ( f32x4 { simd: out } )
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn mul(self, rhs: Vec4) -> Self::Output {
        unsafe {
            let m = &self.0.data;
            let v = &rhs.0.data;
            Vec4(f32x4 { data: [
                m[0*4+0]*v[0] + m[1*4+0]*v[1] + m[2*4+0]*v[2] + m[3*4+0]*v[3],
                m[0*4+1]*v[0] + m[1*4+1]*v[1] + m[2*4+1]*v[2] + m[3*4+1]*v[3],
                m[0*4+2]*v[0] + m[1*4+2]*v[1] + m[2*4+2]*v[2] + m[3*4+2]*v[3],
                m[0*4+3]*v[0] + m[1*4+3]*v[1] + m[2*4+3]*v[2] + m[3*4+3]*v[3],
            ]})
        }
    }
}

impl Mat3 {

    pub fn from_column_major(data: [f32; 9]) -> Self {
        Self( f32x16 { data:
                [
                    data[0], data[1], data[2], 0.0,
                    data[3], data[4], data[5], 0.0,
                    data[6], data[7], data[8], 0.0,
                    0.0, 0.0, 0.0, 0.0
                ]
            }
        )
    }

    pub fn new(data: [[f32; 3]; 3]) -> Self {
        Self( f32x16 { data:
                [
                    data[0][0], data[0][1], data[0][2], 0.0,
                    data[1][0], data[1][1], data[1][2], 0.0,
                    data[2][0], data[2][1], data[2][2], 0.0,
                    0.0, 0.0, 0.0, 0.0
                ]
            }
        )
    }

    #[inline(always)]
    pub const fn eye() -> Self {
        let data = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0
        ];

        Self( f32x16 { data } )
    }

    #[inline(always)]
    pub const fn zero() -> Self {
        let data = [
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0
        ];

        Self( f32x16 { data } )
    }

    #[inline(always)]
    pub fn determinant(&self) -> f32 {
        let c0 = self[0];
        let c1 = self[1];
        let c2 = self[2];

        c0.dot(c1.cross(c2))
    }

    #[cfg(target_feature = "avx")]
    #[inline(always)]
    pub fn inverse(&self) -> Self {
        use std::arch::x86_64::{
            _mm256_mul_ps, _mm256_set1_ps, _mm256_set_m128, _mm_setzero_ps
        };

        let c0 = self[0];
        let c1 = self[1];
        let c2 = self[2];

        let cross01 = c0.cross(c1);
        let cross12 = c1.cross(c2);
        let cross20 = c2.cross(c0);

        let det = c0.dot(cross12);

        unsafe {
            let inv_det_simd = _mm256_set1_ps(1.0 / det);

            let row01 = _mm256_set_m128(cross20.0.simd, cross12.0.simd);
            let row23 = _mm256_set_m128(_mm_setzero_ps(), cross01.0.simd);

            let mut res = Mat3(f32x16 { avx: [
                _mm256_mul_ps(row01, inv_det_simd),
                _mm256_mul_ps(row23, inv_det_simd),
            ]});

            res.transpose()
        }
    }

    #[cfg(all(target_feature = "sse", not(target_feature = "avx")))]
    #[inline(always)]
    pub fn inverse(&self) -> Self {
        use std::arch::x86_64::{_mm_mul_ps, _mm_set1_ps, _mm_setzero_ps};

        let c0 = self[0];
        let c1 = self[1];
        let c2 = self[2];

        let cross01 = c0.cross(c1);
        let cross12 = c1.cross(c2);
        let cross20 = c2.cross(c0);

        let det = c0.dot(cross12);

        unsafe {
            let inv_det_simd = _mm_set1_ps(1.0 / det);

            let res = Mat3(f32x16 { sse: [
                _mm_mul_ps(cross12.0.simd, inv_det_simd),
                _mm_mul_ps(cross20.0.simd, inv_det_simd),
                _mm_mul_ps(cross01.0.simd, inv_det_simd),
                _mm_setzero_ps(),
            ]});

            res.transpose()
        }
    }

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        use std::arch::x86_64::{_mm512_maskz_permutexvar_ps, _mm512_set_epi32};

        unsafe {
            let indices = _mm512_set_epi32(
                0, 0, 0, 0,       // Col 3: Crushed to 0.0 by mask
                0, 10, 6, 2,      // Col 2: [m02, m12, m22] -> mapped from 2, 6, 10
                0, 9, 5, 1,       // Col 1: [m01, m11, m21] -> mapped from 1, 5, 9
                0, 8, 4, 0        // Col 0: [m00, m10, m20] -> mapped from 0, 4, 8
            );

            // 0x0777 is 0b0000_0111_0111_0111 (Keeps X,Y,Z of cols 0,1,2. Zeroes the rest)
            let transposed = _mm512_maskz_permutexvar_ps(0x0777, indices, self.0.avx512);

            Mat3(f32x16 { avx512: transposed })
        }
    }

    #[cfg(all(target_feature = "avx2", not(target_feature = "avx512f")))]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        // AVX2 vpermps can permute across 128-bit lanes within a __m256.
        // Layout: avx[0] = [c0₀ c0₁ c0₂ 0 | c1₀ c1₁ c1₂ 0]  (indices 0-7)
        //         avx[1] = [c2₀ c2₁ c2₂ 0 | 0   0   0   0]
        // Want:   avx[0] = [c0₀ c1₀ c2₀ 0 | c0₁ c1₁ c2₁ 0]  (rows 0,1)
        //         avx[1] = [c0₂ c1₂ c2₂ 0 | 0   0   0   0]  (row 2)
        use std::arch::x86_64::{_mm256_permutevar8x32_ps, _mm256_blend_ps, _mm256_set_epi32};

        unsafe {
            // Permute avx[0]: place col0/col1 elements into row positions.
            // Index 3 and 7 hold 0.0 padding — reuse them for zero lanes.
            // Correction: set_epi32 is (e7,e6,e5,e4,e3,e2,e1,e0)
            // Want result[0]=c0₀=idx0, [1]=c1₀=idx4, [2]=X, [3]=0=idx3,
            //      result[4]=c0₁=idx1, [5]=c1₁=idx5, [6]=X, [7]=0=idx7
            let t0 = _mm256_permutevar8x32_ps(self.0.avx[0],
                _mm256_set_epi32(7, 3, 5, 1, 3, 3, 4, 0));

            // Permute avx[1]: place c2 elements at positions 2 and 6.
            // avx[1] = [c2₀(0), c2₁(1), c2₂(2), 0(3), ...]
            let t1 = _mm256_permutevar8x32_ps(self.0.avx[1],
                _mm256_set_epi32(3, 1, 3, 3, 3, 0, 3, 3));

            // Blend: take positions 2 and 6 from t1, rest from t0.
            let r0 = _mm256_blend_ps(t0, t1, 0b01000100);

            // Row 2: [c0₂, c1₂, c2₂, 0, 0, 0, 0, 0]
            // c0₂=avx0[2], c1₂=avx0[6], rest=0=avx0[3]
            let t2 = _mm256_permutevar8x32_ps(self.0.avx[0],
                _mm256_set_epi32(3, 3, 3, 3, 3, 3, 6, 2));

            // c2₂=avx1[2]
            let t3 = _mm256_permutevar8x32_ps(self.0.avx[1],
                _mm256_set_epi32(3, 3, 3, 3, 3, 2, 3, 3));

            let r1 = _mm256_blend_ps(t2, t3, 0b00000100);

            Mat3(f32x16 { avx: [r0, r1] })
        }
    }

    #[cfg(all(target_feature = "avx", not(any(target_feature = "avx2", target_feature = "avx512f"))))]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        use std::arch::x86_64::{
            _mm256_and_ps, _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_extractf128_ps,
            _mm256_set_epi32, _mm256_set_m128, _mm_movehl_ps, _mm_movelh_ps, _mm_setzero_ps,
            _mm_shuffle_ps, _mm_unpackhi_ps, _mm_unpacklo_ps
        };

        unsafe {
            let r01 = self.0.avx[0];
            let r23 = self.0.avx[1];

            // 1. Extract the 3 columns into 128-bit registers
            let c0 = _mm256_castps256_ps128(r01);      // [m00, m01, m02, _]
            let c1 = _mm256_extractf128_ps(r01, 1);    // [m10, m11, m12, _]
            let c2 = _mm256_castps256_ps128(r23);      // [m20, m21, m22, _]

            // 2. Standard 3x3 SSE Transpose
            let tmp0 = _mm_unpacklo_ps(c0, c1);                 // [m00, m10, m01, m11]
            let tmp1 = _mm_unpackhi_ps(c0, c1);                 // [m02, m12, _, _]
            let tmp2 = _mm_unpacklo_ps(c2, _mm_setzero_ps());   // [m20, 0, m21, 0]

            let row0 = _mm_movelh_ps(tmp0, tmp2);               // [m00, m10, m20, 0]
            let row1 = _mm_movehl_ps(tmp2, tmp0);               // [m01, m11, m21, 0]
            let row2 = _mm_shuffle_ps(tmp1, c2, 0b11_10_01_00); // [m02, m12, m22, _]

            // 3. Re-pack directly into 256-bit AVX registers
            // Note: _mm256_set_m128 takes (hi, lo) arguments
            let mut res = Mat3(f32x16 {
                avx: [
                    _mm256_set_m128(row1, row0),
                    _mm256_set_m128(_mm_setzero_ps(), row2)
                ]
            });

            // 4. Preserve your strict padding masks
            let mask = _mm256_castsi256_ps(_mm256_set_epi32(0, -1, -1, -1, 0, -1, -1, -1));
            res.0.avx[0] = _mm256_and_ps(res.0.avx[0], mask);

            let mask_col2 = _mm256_castsi256_ps(_mm256_set_epi32(0, 0, 0, 0, 0, -1, -1, -1));
            res.0.avx[1] = _mm256_and_ps(res.0.avx[1], mask_col2);

            res
        }
    }

    #[cfg(all(target_feature = "sse", not(any(target_feature = "avx", target_feature = "avx2", target_feature = "avx512f"))))]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        use std::arch::x86_64::{_mm_and_ps, _mm_castsi128_ps, _mm_movehl_ps, _mm_movelh_ps, _mm_set_epi32, _mm_setzero_ps, _mm_unpackhi_ps, _mm_unpacklo_ps};

        unsafe {
            let r0 = self.0.sse[0];
            let r1 = self.0.sse[1];
            let r2 = self.0.sse[2];
            let r3 = _mm_setzero_ps();

            let tmp0 = _mm_unpacklo_ps(r0, r1);
            let tmp2 = _mm_unpacklo_ps(r2, r3);
            let tmp1 = _mm_unpackhi_ps(r0, r1);
            let tmp3 = _mm_unpackhi_ps(r2, r3);

            let mut res = Mat3(f32x16 { sse: [
                _mm_movelh_ps(tmp0, tmp2),
                _mm_movehl_ps(tmp2, tmp0),
                _mm_movelh_ps(tmp1, tmp3),
                _mm_setzero_ps(),
            ]});

            let mask = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));
            res.0.sse[0] = _mm_and_ps(res.0.sse[0], mask);
            res.0.sse[1] = _mm_and_ps(res.0.sse[1], mask);
            res.0.sse[2] = _mm_and_ps(res.0.sse[2], mask);

            res
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn inverse(&self) -> Mat3 {
        let det = self.determinant();
        let inv_det = 1.0 / det;
        unsafe {
            let d = &self.0.data;
            // Cofactor / det, transposed
            let c00 =  (d[4+1]*d[8+2] - d[4+2]*d[8+1]) * inv_det;
            let c01 = -(d[0+1]*d[8+2] - d[0+2]*d[8+1]) * inv_det;
            let c02 =  (d[0+1]*d[4+2] - d[0+2]*d[4+1]) * inv_det;
            let c10 = -(d[4+0]*d[8+2] - d[4+2]*d[8+0]) * inv_det;
            let c11 =  (d[0+0]*d[8+2] - d[0+2]*d[8+0]) * inv_det;
            let c12 = -(d[0+0]*d[4+2] - d[0+2]*d[4+0]) * inv_det;
            let c20 =  (d[4+0]*d[8+1] - d[4+1]*d[8+0]) * inv_det;
            let c21 = -(d[0+0]*d[8+1] - d[0+1]*d[8+0]) * inv_det;
            let c22 =  (d[0+0]*d[4+1] - d[0+1]*d[4+0]) * inv_det;
            Mat3(f32x16 { data: [
                c00, c01, c02, 0.0,
                c10, c11, c12, 0.0,
                c20, c21, c22, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ]})
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        unsafe {
            let d = &self.0.data;
            Mat3(f32x16 { data: [
                d[0], d[4], d[8], 0.0,
                d[1], d[5], d[9], 0.0,
                d[2], d[6], d[10], 0.0,
                0.0, 0.0, 0.0, 0.0,
            ]})
        }
    }
}

impl Mat4 {
    pub fn from_column_major(data: [f32; 16]) -> Self {
        Self( f32x16 { data } )
    }

    pub fn new(data: [[f32; 4]; 4]) -> Self {
        Self( f32x16 { data:
                [
                    data[0][0], data[0][1], data[0][2], data[0][3],
                    data[1][0], data[1][1], data[1][2], data[1][3],
                    data[2][0], data[2][1], data[2][2], data[2][3],
                    data[3][0], data[3][1], data[3][2], data[3][3],
                ]
            }
        )
    }

    pub const fn eye() -> Self {
        let data = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0
        ];

        Self( f32x16 { data } )
    }

    pub const fn zero() -> Self {
        let data = [
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0
        ];

        Self( f32x16 { data } )
    }

    #[cfg(target_feature = "sse")]
    #[inline(always)]
    pub fn determinant(&self) -> f32 {
        use std::arch::x86_64::*;

        unsafe {
            let c0 = self.0.sse[0];
            let c1 = self.0.sse[1];
            let c2 = self.0.sse[2];
            let c3 = self.0.sse[3];

            let c1_a = _mm_shuffle_ps(c1, c1, 0b00_00_00_01);
            let c2_a = _mm_shuffle_ps(c2, c2, 0b00_00_00_01);
            let c3_a = _mm_shuffle_ps(c3, c3, 0b00_00_00_01);

            let c1_b = _mm_shuffle_ps(c1, c1, 0b01_01_10_10);
            let c2_b = _mm_shuffle_ps(c2, c2, 0b01_01_10_10);
            let c3_b = _mm_shuffle_ps(c3, c3, 0b01_01_10_10);

            let c1_c = _mm_shuffle_ps(c1, c1, 0b10_11_11_11);
            let c2_c = _mm_shuffle_ps(c2, c2, 0b10_11_11_11);
            let c3_c = _mm_shuffle_ps(c3, c3, 0b10_11_11_11);

            let t1 = _mm_mul_ps(c1_a, _mm_mul_ps(c2_b, c3_c));
            let t2 = _mm_mul_ps(c1_a, _mm_mul_ps(c2_c, c3_b));
            let t3 = _mm_mul_ps(c1_b, _mm_mul_ps(c2_a, c3_c));
            let t4 = _mm_mul_ps(c1_b, _mm_mul_ps(c2_c, c3_a));
            let t5 = _mm_mul_ps(c1_c, _mm_mul_ps(c2_a, c3_b));
            let t6 = _mm_mul_ps(c1_c, _mm_mul_ps(c2_b, c3_a));

            let mut fac = _mm_sub_ps(t1, t2);
            fac = _mm_sub_ps(fac, t3);
            fac = _mm_add_ps(fac, t4);
            fac = _mm_add_ps(fac, t5);
            fac = _mm_sub_ps(fac, t6);

            let sign_mask = _mm_castsi128_ps(_mm_set_epi32(
                0x80000000_u32 as i32, 0,
                0x80000000_u32 as i32, 0
            ));
            let signed_fac = _mm_xor_ps(fac, sign_mask);

            let dot = _mm_mul_ps(c0, signed_fac);

            let swap1 = _mm_shuffle_ps(dot, dot, 0b01_00_11_10);
            let sum1 = _mm_add_ps(dot, swap1);
            let swap2 = _mm_shuffle_ps(sum1, sum1, 0b10_11_00_01);
            let final_sum = _mm_add_ps(sum1, swap2);

            _mm_cvtss_f32(final_sum)
        }
    }

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        use std::arch::x86_64::{_mm512_permutexvar_ps, _mm512_set_epi32};

        unsafe {
            let indices = _mm512_set_epi32(
                15, 11, 7, 3,  // Row 3 maps to Col 3
                14, 10, 6, 2,  // Row 2 maps to Col 2
                13,  9, 5, 1,  // Row 1 maps to Col 1
                12,  8, 4, 0   // Row 0 maps to Col 0
            );

            let transposed = _mm512_permutexvar_ps(indices, self.0.avx512);
            Mat4(f32x16 { avx512: transposed })
        }
    }

    #[cfg(all(target_feature = "avx2", not(target_feature = "avx512f")))]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        // Mat4 layout: avx[0] = [c0₀ c0₁ c0₂ c0₃ | c1₀ c1₁ c1₂ c1₃]
        //              avx[1] = [c2₀ c2₁ c2₂ c2₃ | c3₀ c3₁ c3₂ c3₃]
        // Goal rows:   res[0] = [c0₀ c1₀ c2₀ c3₀ | c0₁ c1₁ c2₁ c3₁] (Rows 0, 1)
        //              res[1] = [c0₂ c1₂ c2₂ c3₂ | c0₃ c1₃ c2₃ c3₃] (Rows 2, 3)
        use std::arch::x86_64::{_mm256_permutevar8x32_ps, _mm256_blend_ps, _mm256_set_epi32};

        unsafe {
            // Indices for Row 0/1: [idx5, idx1, idx5, idx1, idx4, idx0, idx4, idx0]
            let idx01 = _mm256_set_epi32(5, 1, 5, 1, 4, 0, 4, 0);
            let t0 = _mm256_permutevar8x32_ps(self.0.avx[0], idx01);
            let t1 = _mm256_permutevar8x32_ps(self.0.avx[1], idx01);
            let res01 = _mm256_blend_ps(t0, t1, 0b11001100);

            // Indices for Row 2/3: [idx7, idx3, idx7, idx3, idx6, idx2, idx6, idx2]
            let idx23 = _mm256_set_epi32(7, 3, 7, 3, 6, 2, 6, 2);
            let t2 = _mm256_permutevar8x32_ps(self.0.avx[0], idx23);
            let t3 = _mm256_permutevar8x32_ps(self.0.avx[1], idx23);
            let res23 = _mm256_blend_ps(t2, t3, 0b11001100);

            Mat4(f32x16 { avx: [res01, res23] })
        }
    }

    #[cfg(all(target_feature = "avx", not(any(target_feature = "avx2", target_feature = "avx512f"))))]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        use std::arch::x86_64::{_mm256_castps128_ps256, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_insertf128_ps, _mm_movehl_ps, _mm_movelh_ps, _mm_unpackhi_ps, _mm_unpacklo_ps};

        unsafe {
            let r01 = self.0.avx[0];
            let r23 = self.0.avx[1];

            let c0 = _mm256_castps256_ps128(r01);
            let c1 = _mm256_extractf128_ps(r01, 1);
            let c2 = _mm256_castps256_ps128(r23);
            let c3 = _mm256_extractf128_ps(r23, 1);

            let tmp0 = _mm_unpacklo_ps(c0, c1);
            let tmp2 = _mm_unpacklo_ps(c2, c3);
            let tmp1 = _mm_unpackhi_ps(c0, c1);
            let tmp3 = _mm_unpackhi_ps(c2, c3);

            let res0 = _mm_movelh_ps(tmp0, tmp2);
            let res1 = _mm_movehl_ps(tmp2, tmp0);
            let res2 = _mm_movelh_ps(tmp1, tmp3);
            let res3 = _mm_movehl_ps(tmp3, tmp1);

            let out01 = _mm256_insertf128_ps(_mm256_castps128_ps256(res0), res1, 1);
            let out23 = _mm256_insertf128_ps(_mm256_castps128_ps256(res2), res3, 1);

            Mat4(f32x16 { avx: [out01, out23] })
        }
    }


    #[cfg(all(target_feature = "sse", not(any(target_feature = "avx", target_feature = "avx2", target_feature = "avx512f"))))]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        use std::arch::x86_64::{_mm_movehl_ps, _mm_movelh_ps, _mm_unpackhi_ps, _mm_unpacklo_ps};

        unsafe {
            let c0 = self.0.sse[0];
            let c1 = self.0.sse[1];
            let c2 = self.0.sse[2];
            let c3 = self.0.sse[3];

            let tmp0 = _mm_unpacklo_ps(c0, c1);
            let tmp2 = _mm_unpacklo_ps(c2, c3);

            let tmp1 = _mm_unpackhi_ps(c0, c1);
            let tmp3 = _mm_unpackhi_ps(c2, c3);

            Mat4(f32x16 { sse: [
                _mm_movelh_ps(tmp0, tmp2),
                _mm_movehl_ps(tmp2, tmp0),
                _mm_movelh_ps(tmp1, tmp3),
                _mm_movehl_ps(tmp3, tmp1),
            ]})
        }
    }

    #[cfg(all(target_feature = "avx"))]
    #[inline(always)]
    pub fn inverse(&self) -> Self {

        use std::arch::x86_64::{_mm256_permute2f128_ps, _mm256_permute_ps, _mm256_set_epi32, _mm256_set_ps, _mm256_set1_ps, _mm256_permutevar_ps, _mm256_mul_ps, _mm256_div_ps, _mm256_xor_ps, _mm256_dp_ps, _mm256_sub_ps, _mm256_add_ps, _mm256_shuffle_ps};

        unsafe {
            let y0 = self.0.avx[0];
            let y1 = self.0.avx[1];

            let y2 = _mm256_permute2f128_ps(y1, y1, 0x00);
            let y3 = _mm256_permute2f128_ps(y1, y1, 0x11);
            let y4 = _mm256_permute2f128_ps(y0, y0, 0x03);
            let y13 = _mm256_permute2f128_ps(y4, y4, 0x00);

            let yi1 = _mm256_set_epi32(0, 0, 0, 0, 0, 1, 1, 2);
            let yi2 = _mm256_set_epi32(1, 1, 1, 2, 3, 2, 3, 3);
            let flpsign = _mm256_set_ps(0f32, -0f32, 0f32, -0f32, -0f32, 0f32, -0f32, 0f32);

            let y5 = _mm256_permutevar_ps(y2, yi1);
            let y6 = _mm256_permutevar_ps(y3, yi2);
            let y7 = _mm256_permutevar_ps(y3, yi1);
            let y8 = _mm256_permutevar_ps(y2, yi2);
            let y2 = _mm256_permutevar_ps(y13, yi1);
            let y3 = _mm256_permutevar_ps(y13, yi2);

            let yi1 = _mm256_set_epi32(2, 1, 0, 0, 2, 1, 0, 0);
            let yi2 = _mm256_set_epi32(2, 1, 1, 0, 2, 1, 1, 0);
            let yi3 = _mm256_set_epi32(3, 3, 2, 0, 3, 3, 2, 0);

            let yt0 = _mm256_sub_ps(_mm256_mul_ps(y5, y6), _mm256_mul_ps(y7, y8));
            let yt1 = _mm256_sub_ps(_mm256_mul_ps(y2, y6), _mm256_mul_ps(y7, y3));
            let yt2 = _mm256_sub_ps(_mm256_mul_ps(y2, y8), _mm256_mul_ps(y5, y3));

            let mut y9 = _mm256_permute2f128_ps(yt0, yt0, 0x00);
            let mut y10 = _mm256_permute2f128_ps(yt0, yt0, 0x11);

            let mut t0 = _mm256_permutevar_ps(y9, yi1);

            let mut y11 = _mm256_shuffle_ps(y9, y10, 0x4D);
            let mut y12 = _mm256_permutevar_ps(y11, yi2);
            let mut t1 = _mm256_permute2f128_ps(y12, y9, 0x00);

            let y11 = _mm256_shuffle_ps(y9, y10, 0x4A);
            let y12 = _mm256_permutevar_ps(y11, yi3);
            let mut t2 = _mm256_permute2f128_ps(y12, y12, 0x00);

            let y9 = _mm256_permute_ps(y4, 0x01);
            let y10 = _mm256_permute_ps(y4, 0x5A);
            let y11 = _mm256_permute_ps(y4, 0xBF);

            let mut r1 = _mm256_xor_ps(_mm256_add_ps(_mm256_sub_ps(_mm256_mul_ps(y9, t0), _mm256_mul_ps(y10, t1)), _mm256_mul_ps(y11, t2)), flpsign);

            let y2 = _mm256_permute2f128_ps(y0, y0, 0x0);

            let y3 = _mm256_permutevar_ps(y2, _mm256_set_epi32(0, 0, 0, 1, 0, 0, 0, 1));
            let y4 = _mm256_permutevar_ps(y2, _mm256_set_epi32(1, 1, 2, 2, 1, 1, 2, 2));
            let y5 = _mm256_permutevar_ps(y2, _mm256_set_epi32(2, 3, 3, 3, 2, 3, 3, 3));

            let y6 = _mm256_permute2f128_ps(yt1, yt2, 0x20);
            let y7 = _mm256_permute2f128_ps(yt1, yt2, 0x31);

            let t0 = _mm256_permutevar_ps(y6, yi1);

            let y11 = _mm256_shuffle_ps(y6, y7, 0x4D);
            let t1 = _mm256_permutevar_ps(y11, yi2);


            let y11 = _mm256_shuffle_ps(y6, y7, 0x4A);
            let t2 = _mm256_permutevar_ps(y11, yi3);

            let r2 = _mm256_xor_ps(_mm256_add_ps(_mm256_sub_ps(_mm256_mul_ps(y3, t0), _mm256_mul_ps(y4, t1)), _mm256_mul_ps(y5, t2)), flpsign);

            let y4 = _mm256_dp_ps(y0, r1, 0xff);
            let y4 = _mm256_permute2f128_ps(y4, y4, 0x00);

            let y5 = _mm256_div_ps(_mm256_set1_ps(1f32), y4);
            let r1 = _mm256_mul_ps(r1, y5);
            let r2 = _mm256_mul_ps(r2, y5);

            let y0 = _mm256_permute2f128_ps(r1, r1, 0x03);
            let y1 = _mm256_permute2f128_ps(r2, r2, 0x03);

            let y2 = _mm256_shuffle_ps(r1, y0, 0x44);
            let y3 = _mm256_shuffle_ps(r2, y1, 0x44);
            let y4 = _mm256_shuffle_ps(y2, y3, 0x88);
            let y5 = _mm256_shuffle_ps(y2, y3, 0xDD);
            let y6 = _mm256_permute2f128_ps(y4, y5, 0x20);

            let y2 = _mm256_shuffle_ps(r1, y0, 0xEE);
            let y3 = _mm256_shuffle_ps(r2, y1, 0xEE);
            let y4 = _mm256_shuffle_ps(y2, y3, 0x88);
            let y5 = _mm256_shuffle_ps(y2, y3, 0xDD);
            let y7 = _mm256_permute2f128_ps(y4, y5, 0x20);

            Mat4( f32x16 { avx: [y6, y7] } )
        }
    }

    #[cfg(all(target_feature = "sse", not(all(target_feature = "avx"))))]
    #[inline(always)]
    pub fn inverse(&self) -> Self {
        use std::arch::x86_64::*;

        unsafe {
            let c0 = self.0.sse[0];
            let c1 = self.0.sse[1];
            let c2 = self.0.sse[2];
            let c3 = self.0.sse[3];

            // GLM-style: compute 6 factor vectors using cross-column shuffles.

            // Fac0: row-pair (2,3) sub-dets
            let swp0a = _mm_shuffle_ps(c3, c2, 0xFF);
            let swp0b = _mm_shuffle_ps(c3, c2, 0xAA);
            let swp00 = _mm_shuffle_ps(c2, c1, 0xAA);
            let swp01 = _mm_shuffle_ps(swp0a, swp0a, 0x80);
            let swp02 = _mm_shuffle_ps(swp0b, swp0b, 0x80);
            let swp03 = _mm_shuffle_ps(c2, c1, 0xFF);
            let fac0 = _mm_sub_ps(_mm_mul_ps(swp00, swp01), _mm_mul_ps(swp02, swp03));

            // Fac1: row-pair (1,3) sub-dets
            let swp0a = _mm_shuffle_ps(c3, c2, 0xFF);
            let swp0b = _mm_shuffle_ps(c3, c2, 0x55);
            let swp00 = _mm_shuffle_ps(c2, c1, 0x55);
            let swp01 = _mm_shuffle_ps(swp0a, swp0a, 0x80);
            let swp02 = _mm_shuffle_ps(swp0b, swp0b, 0x80);
            let swp03 = _mm_shuffle_ps(c2, c1, 0xFF);
            let fac1 = _mm_sub_ps(_mm_mul_ps(swp00, swp01), _mm_mul_ps(swp02, swp03));

            // Fac2: row-pair (1,2) sub-dets
            let swp0a = _mm_shuffle_ps(c3, c2, 0xAA);
            let swp0b = _mm_shuffle_ps(c3, c2, 0x55);
            let swp00 = _mm_shuffle_ps(c2, c1, 0x55);
            let swp01 = _mm_shuffle_ps(swp0a, swp0a, 0x80);
            let swp02 = _mm_shuffle_ps(swp0b, swp0b, 0x80);
            let swp03 = _mm_shuffle_ps(c2, c1, 0xAA);
            let fac2 = _mm_sub_ps(_mm_mul_ps(swp00, swp01), _mm_mul_ps(swp02, swp03));

            // Fac3: row-pair (0,3) sub-dets
            let swp0a = _mm_shuffle_ps(c3, c2, 0xFF);
            let swp0b = _mm_shuffle_ps(c3, c2, 0x00);
            let swp00 = _mm_shuffle_ps(c2, c1, 0x00);
            let swp01 = _mm_shuffle_ps(swp0a, swp0a, 0x80);
            let swp02 = _mm_shuffle_ps(swp0b, swp0b, 0x80);
            let swp03 = _mm_shuffle_ps(c2, c1, 0xFF);
            let fac3 = _mm_sub_ps(_mm_mul_ps(swp00, swp01), _mm_mul_ps(swp02, swp03));

            // Fac4: row-pair (0,2) sub-dets
            let swp0a = _mm_shuffle_ps(c3, c2, 0xAA);
            let swp0b = _mm_shuffle_ps(c3, c2, 0x00);
            let swp00 = _mm_shuffle_ps(c2, c1, 0x00);
            let swp01 = _mm_shuffle_ps(swp0a, swp0a, 0x80);
            let swp02 = _mm_shuffle_ps(swp0b, swp0b, 0x80);
            let swp03 = _mm_shuffle_ps(c2, c1, 0xAA);
            let fac4 = _mm_sub_ps(_mm_mul_ps(swp00, swp01), _mm_mul_ps(swp02, swp03));

            // Fac5: row-pair (0,1) sub-dets
            let swp0a = _mm_shuffle_ps(c3, c2, 0x55);
            let swp0b = _mm_shuffle_ps(c3, c2, 0x00);
            let swp00 = _mm_shuffle_ps(c2, c1, 0x00);
            let swp01 = _mm_shuffle_ps(swp0a, swp0a, 0x80);
            let swp02 = _mm_shuffle_ps(swp0b, swp0b, 0x80);
            let swp03 = _mm_shuffle_ps(c2, c1, 0x55);
            let fac5 = _mm_sub_ps(_mm_mul_ps(swp00, swp01), _mm_mul_ps(swp02, swp03));

            // Vec0..3: blend c1 and c0 elements [c1[i], c0[i], c0[i], c0[i]]
            let vec0 = _mm_shuffle_ps(c1, c0, 0x00);
            let vec0 = _mm_shuffle_ps(vec0, vec0, 0xA8);
            let vec1 = _mm_shuffle_ps(c1, c0, 0x55);
            let vec1 = _mm_shuffle_ps(vec1, vec1, 0xA8);
            let vec2 = _mm_shuffle_ps(c1, c0, 0xAA);
            let vec2 = _mm_shuffle_ps(vec2, vec2, 0xA8);
            let vec3 = _mm_shuffle_ps(c1, c0, 0xFF);
            let vec3 = _mm_shuffle_ps(vec3, vec3, 0xA8);

            // Inverse columns: Inv = Vec_a * Fac_x - Vec_b * Fac_y + Vec_c * Fac_z
            let inv0 = _mm_add_ps(
                _mm_sub_ps(_mm_mul_ps(vec1, fac0), _mm_mul_ps(vec2, fac1)),
                _mm_mul_ps(vec3, fac2)
            );
            let inv1 = _mm_add_ps(
                _mm_sub_ps(_mm_mul_ps(vec0, fac0), _mm_mul_ps(vec2, fac3)),
                _mm_mul_ps(vec3, fac4)
            );
            let inv2 = _mm_add_ps(
                _mm_sub_ps(_mm_mul_ps(vec0, fac1), _mm_mul_ps(vec1, fac3)),
                _mm_mul_ps(vec3, fac5)
            );
            let inv3 = _mm_add_ps(
                _mm_sub_ps(_mm_mul_ps(vec0, fac2), _mm_mul_ps(vec1, fac4)),
                _mm_mul_ps(vec2, fac5)
            );

            // Apply cofactor signs
            let sign_a = _mm_castsi128_ps(_mm_set_epi32(0x80000000_u32 as i32, 0, 0x80000000_u32 as i32, 0));
            let sign_b = _mm_castsi128_ps(_mm_set_epi32(0, 0x80000000_u32 as i32, 0, 0x80000000_u32 as i32));
            let inv0 = _mm_xor_ps(inv0, sign_a);
            let inv1 = _mm_xor_ps(inv1, sign_b);
            let inv2 = _mm_xor_ps(inv2, sign_a);
            let inv3 = _mm_xor_ps(inv3, sign_b);

            // Determinant: dot(c0, Row0)
            let row0 = _mm_shuffle_ps(
                _mm_shuffle_ps(inv0, inv1, 0x00),
                _mm_shuffle_ps(inv2, inv3, 0x00),
                0x88
            );
            let dot = _mm_mul_ps(c0, row0);
            let sum1 = _mm_add_ps(dot, _mm_shuffle_ps(dot, dot, 0b01_00_11_10));
            let det = _mm_add_ps(sum1, _mm_shuffle_ps(sum1, sum1, 0b10_11_00_01));

            let inv_det = _mm_div_ps(_mm_set1_ps(1.0), det);

            Mat4(f32x16 { sse: [
                _mm_mul_ps(inv0, inv_det),
                _mm_mul_ps(inv1, inv_det),
                _mm_mul_ps(inv2, inv_det),
                _mm_mul_ps(inv3, inv_det),
            ]})
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn determinant(&self) -> f32 {
        unsafe {
            let d = &self.0.data;
            // Column-major: col c, row r -> d[c*4 + r]
            let c0 = &d[0..4];
            let c1 = &d[4..8];
            let c2 = &d[8..12];
            let c3 = &d[12..16];

            // Laplace expansion along first column
            let sub0 = c1[1]*(c2[2]*c3[3]-c2[3]*c3[2]) - c1[2]*(c2[1]*c3[3]-c2[3]*c3[1]) + c1[3]*(c2[1]*c3[2]-c2[2]*c3[1]);
            let sub1 = c1[0]*(c2[2]*c3[3]-c2[3]*c3[2]) - c1[2]*(c2[0]*c3[3]-c2[3]*c3[0]) + c1[3]*(c2[0]*c3[2]-c2[2]*c3[0]);
            let sub2 = c1[0]*(c2[1]*c3[3]-c2[3]*c3[1]) - c1[1]*(c2[0]*c3[3]-c2[3]*c3[0]) + c1[3]*(c2[0]*c3[1]-c2[1]*c3[0]);
            let sub3 = c1[0]*(c2[1]*c3[2]-c2[2]*c3[1]) - c1[1]*(c2[0]*c3[2]-c2[2]*c3[0]) + c1[2]*(c2[0]*c3[1]-c2[1]*c3[0]);

            c0[0]*sub0 - c0[1]*sub1 + c0[2]*sub2 - c0[3]*sub3
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        unsafe {
            let d = &self.0.data;
            Mat4(f32x16 { data: [
                d[0], d[4], d[8],  d[12],
                d[1], d[5], d[9],  d[13],
                d[2], d[6], d[10], d[14],
                d[3], d[7], d[11], d[15],
            ]})
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub fn inverse(&self) -> Self {
        // Compute via cofactor/adjugate matrix divided by determinant.
        // Use the transpose so we can reuse the same determinant code structure.
        let t = self.transpose();
        unsafe {
            let m = &t.0.data; // m is now row-major: m[row*4+col]

            // 2x2 sub-determinants
            let s0 = m[0]*m[5]  - m[1]*m[4];
            let s1 = m[0]*m[6]  - m[2]*m[4];
            let s2 = m[0]*m[7]  - m[3]*m[4];
            let s3 = m[1]*m[6]  - m[2]*m[5];
            let s4 = m[1]*m[7]  - m[3]*m[5];
            let s5 = m[2]*m[7]  - m[3]*m[6];

            let c5 = m[10]*m[15] - m[11]*m[14];
            let c4 = m[9]*m[15]  - m[11]*m[13];
            let c3 = m[9]*m[14]  - m[10]*m[13];
            let c2 = m[8]*m[15]  - m[11]*m[12];
            let c1 = m[8]*m[14]  - m[10]*m[12];
            let c0 = m[8]*m[13]  - m[9]*m[12];

            let inv_det = 1.0 / (s0*c5 - s1*c4 + s2*c3 + s3*c2 - s4*c1 + s5*c0);

            // Adjugate (transposed cofactor), scaled by inv_det
            // Result is column-major
            Mat4(f32x16 { data: [
                ( m[5]*c5 - m[6]*c4 + m[7]*c3) * inv_det,
                (-m[1]*c5 + m[2]*c4 - m[3]*c3) * inv_det,
                ( m[13]*s5 - m[14]*s4 + m[15]*s3) * inv_det,
                (-m[9]*s5 + m[10]*s4 - m[11]*s3) * inv_det,

                (-m[4]*c5 + m[6]*c2 - m[7]*c1) * inv_det,
                ( m[0]*c5 - m[2]*c2 + m[3]*c1) * inv_det,
                (-m[12]*s5 + m[14]*s2 - m[15]*s1) * inv_det,
                ( m[8]*s5 - m[10]*s2 + m[11]*s1) * inv_det,

                ( m[4]*c4 - m[5]*c2 + m[7]*c0) * inv_det,
                (-m[0]*c4 + m[1]*c2 - m[3]*c0) * inv_det,
                ( m[12]*s4 - m[13]*s2 + m[15]*s0) * inv_det,
                (-m[8]*s4 + m[9]*s2 - m[11]*s0) * inv_det,

                (-m[4]*c3 + m[5]*c1 - m[6]*c0) * inv_det,
                ( m[0]*c3 - m[1]*c1 + m[2]*c0) * inv_det,
                (-m[12]*s3 + m[13]*s1 - m[14]*s0) * inv_det,
                ( m[8]*s3 - m[9]*s1 + m[10]*s0) * inv_det,
            ]})
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    // ────────────────────────── Vec3 ──────────────────────────

    #[test]
    fn vec3_new_and_index() {
        let v = Vec3::new([1.0, 2.0, 3.0]);
        assert!(approx(v[0], 1.0));
        assert!(approx(v[1], 2.0));
        assert!(approx(v[2], 3.0));
    }

    #[test]
    fn vec3_index_mut() {
        let mut v = Vec3::new([0.0, 0.0, 0.0]);
        v[0] = 5.0;
        v[1] = 6.0;
        v[2] = 7.0;
        assert!(approx(v[0], 5.0));
        assert!(approx(v[1], 6.0));
        assert!(approx(v[2], 7.0));
    }

    #[test]
    #[should_panic(expected = "Index out of bounds for Vec3")]
    fn vec3_index_oob() {
        let v = Vec3::new([1.0, 2.0, 3.0]);
        let _ = v[3];
    }

    #[test]
    fn vec3_add() {
        let a = Vec3::new([1.0, 2.0, 3.0]);
        let b = Vec3::new([4.0, 5.0, 6.0]);
        let c = a + b;
        assert!(approx(c[0], 5.0));
        assert!(approx(c[1], 7.0));
        assert!(approx(c[2], 9.0));
    }

    #[test]
    fn vec3_add_assign() {
        let mut a = Vec3::new([1.0, 2.0, 3.0]);
        a += Vec3::new([10.0, 20.0, 30.0]);
        assert!(approx(a[0], 11.0));
        assert!(approx(a[1], 22.0));
        assert!(approx(a[2], 33.0));
    }

    #[test]
    fn vec3_sub() {
        let a = Vec3::new([10.0, 20.0, 30.0]);
        let b = Vec3::new([1.0, 2.0, 3.0]);
        let c = a - b;
        assert!(approx(c[0], 9.0));
        assert!(approx(c[1], 18.0));
        assert!(approx(c[2], 27.0));
    }

    #[test]
    fn vec3_sub_assign() {
        let mut a = Vec3::new([10.0, 20.0, 30.0]);
        a -= Vec3::new([1.0, 2.0, 3.0]);
        assert!(approx(a[0], 9.0));
        assert!(approx(a[1], 18.0));
        assert!(approx(a[2], 27.0));
    }

    #[test]
    fn vec3_mul_elementwise() {
        let a = Vec3::new([2.0, 3.0, 4.0]);
        let b = Vec3::new([5.0, 6.0, 7.0]);
        let c = a * b;
        assert!(approx(c[0], 10.0));
        assert!(approx(c[1], 18.0));
        assert!(approx(c[2], 28.0));
    }

    #[test]
    fn vec3_mul_assign() {
        let mut a = Vec3::new([2.0, 3.0, 4.0]);
        a *= Vec3::new([5.0, 6.0, 7.0]);
        assert!(approx(a[0], 10.0));
        assert!(approx(a[1], 18.0));
        assert!(approx(a[2], 28.0));
    }

    #[test]
    fn vec3_div_elementwise() {
        let a = Vec3::new([10.0, 18.0, 28.0]);
        let b = Vec3::new([5.0, 6.0, 7.0]);
        let c = a / b;
        assert!(approx(c[0], 2.0));
        assert!(approx(c[1], 3.0));
        assert!(approx(c[2], 4.0));
    }

    #[test]
    fn vec3_div_assign() {
        let mut a = Vec3::new([10.0, 18.0, 28.0]);
        a /= Vec3::new([5.0, 6.0, 7.0]);
        assert!(approx(a[0], 2.0));
        assert!(approx(a[1], 3.0));
        assert!(approx(a[2], 4.0));
    }

    #[test]
    fn vec3_dot() {
        let a = Vec3::new([1.0, 2.0, 3.0]);
        let b = Vec3::new([4.0, 5.0, 6.0]);
        // 1*4 + 2*5 + 3*6 = 32
        assert!(approx(a.dot(b), 32.0));
    }

    #[test]
    fn vec3_dot_orthogonal() {
        let a = Vec3::new([1.0, 0.0, 0.0]);
        let b = Vec3::new([0.0, 1.0, 0.0]);
        assert!(approx(a.dot(b), 0.0));
    }

    #[test]
    fn vec3_cross_basis_vectors() {
        let x = Vec3::new([1.0, 0.0, 0.0]);
        let y = Vec3::new([0.0, 1.0, 0.0]);
        let z = x.cross(y);
        assert!(approx(z[0], 0.0));
        assert!(approx(z[1], 0.0));
        assert!(approx(z[2], 1.0));
    }

    #[test]
    fn vec3_cross_anticommutative() {
        let a = Vec3::new([1.0, 2.0, 3.0]);
        let b = Vec3::new([4.0, 5.0, 6.0]);
        let ab = a.cross(b);
        let ba = b.cross(a);
        assert!(approx(ab[0], -ba[0]));
        assert!(approx(ab[1], -ba[1]));
        assert!(approx(ab[2], -ba[2]));
    }

    #[test]
    fn vec3_cross_perpendicular() {
        let a = Vec3::new([1.0, 2.0, 3.0]);
        let b = Vec3::new([4.0, 5.0, 6.0]);
        let c = a.cross(b);
        assert!(approx(a.dot(c), 0.0));
        assert!(approx(b.dot(c), 0.0));
    }

    #[test]
    fn vec3_cross_explicit() {
        let a = Vec3::new([1.0, 2.0, 3.0]);
        let b = Vec3::new([4.0, 5.0, 6.0]);
        let c = a.cross(b);
        // (2*6 - 3*5, 3*4 - 1*6, 1*5 - 2*4) = (-3, 6, -3)
        assert!(approx(c[0], -3.0));
        assert!(approx(c[1], 6.0));
        assert!(approx(c[2], -3.0));
    }

    #[test]
    fn vec3_debug_format() {
        let v = Vec3::new([1.0, 2.0, 3.0]);
        let s = format!("{:?}", v);
        assert!(s.contains("Vec3"));
        assert!(s.contains("x"));
        assert!(s.contains("y"));
        assert!(s.contains("z"));
    }

    // _mm_rsqrt_ps is a ~12-bit approximation, so normalize needs wider tolerance
    fn approx_rsqrt(a: f32, b: f32) -> bool { (a - b).abs() < 2e-3 }

    #[test]
    fn vec3_normalize_unit() {
        let mut v = Vec3::new([3.0, 4.0, 0.0]);
        v.normalize();
        let len = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]).sqrt();
        assert!(approx_rsqrt(len, 1.0), "length after normalize = {}", len);
        assert!(approx_rsqrt(v[0], 0.6));
        assert!(approx_rsqrt(v[1], 0.8));
        assert!(approx_rsqrt(v[2], 0.0));
    }

    #[test]
    fn vec3_normalize_axis() {
        let mut v = Vec3::new([0.0, 0.0, 5.0]);
        v.normalize();
        assert!(approx_rsqrt(v[0], 0.0));
        assert!(approx_rsqrt(v[1], 0.0));
        assert!(approx_rsqrt(v[2], 1.0));
    }

    #[test]
    fn vec3_normalize_already_unit() {
        let mut v = Vec3::new([1.0, 0.0, 0.0]);
        v.normalize();
        assert!(approx_rsqrt(v[0], 1.0));
        assert!(approx_rsqrt(v[1], 0.0));
        assert!(approx_rsqrt(v[2], 0.0));
    }

    #[test]
    fn vec3_normalize_diagonal() {
        let s = 1.0 / (3.0f32).sqrt();
        let mut v = Vec3::new([7.0, 7.0, 7.0]);
        v.normalize();
        assert!(approx_rsqrt(v[0], s));
        assert!(approx_rsqrt(v[1], s));
        assert!(approx_rsqrt(v[2], s));
    }

    // ────────────────────────── Vec4 ──────────────────────────

    #[test]
    fn vec4_new_and_index() {
        let v = Vec4::new([1.0, 2.0, 3.0, 4.0]);
        assert!(approx(v[0], 1.0));
        assert!(approx(v[1], 2.0));
        assert!(approx(v[2], 3.0));
        assert!(approx(v[3], 4.0));
    }

    #[test]
    fn vec4_index_mut() {
        let mut v = Vec4::new([0.0; 4]);
        v[0] = 10.0;
        v[3] = 40.0;
        assert!(approx(v[0], 10.0));
        assert!(approx(v[3], 40.0));
    }

    #[test]
    fn vec4_add() {
        let a = Vec4::new([1.0, 2.0, 3.0, 4.0]);
        let b = Vec4::new([5.0, 6.0, 7.0, 8.0]);
        let c = a + b;
        assert!(approx(c[0], 6.0));
        assert!(approx(c[1], 8.0));
        assert!(approx(c[2], 10.0));
        assert!(approx(c[3], 12.0));
    }

    #[test]
    fn vec4_add_assign() {
        let mut a = Vec4::new([1.0, 2.0, 3.0, 4.0]);
        a += Vec4::new([10.0, 20.0, 30.0, 40.0]);
        assert!(approx(a[0], 11.0));
        assert!(approx(a[1], 22.0));
        assert!(approx(a[2], 33.0));
        assert!(approx(a[3], 44.0));
    }

    #[test]
    fn vec4_sub() {
        let a = Vec4::new([10.0, 20.0, 30.0, 40.0]);
        let b = Vec4::new([1.0, 2.0, 3.0, 4.0]);
        let c = a - b;
        assert!(approx(c[0], 9.0));
        assert!(approx(c[1], 18.0));
        assert!(approx(c[2], 27.0));
        assert!(approx(c[3], 36.0));
    }

    #[test]
    fn vec4_sub_assign() {
        let mut a = Vec4::new([10.0, 20.0, 30.0, 40.0]);
        a -= Vec4::new([1.0, 2.0, 3.0, 4.0]);
        assert!(approx(a[0], 9.0));
        assert!(approx(a[1], 18.0));
        assert!(approx(a[2], 27.0));
        assert!(approx(a[3], 36.0));
    }

    #[test]
    fn vec4_mul_elementwise() {
        let a = Vec4::new([2.0, 3.0, 4.0, 5.0]);
        let b = Vec4::new([6.0, 7.0, 8.0, 9.0]);
        let c = a * b;
        assert!(approx(c[0], 12.0));
        assert!(approx(c[1], 21.0));
        assert!(approx(c[2], 32.0));
        assert!(approx(c[3], 45.0));
    }

    #[test]
    fn vec4_mul_assign() {
        let mut a = Vec4::new([2.0, 3.0, 4.0, 5.0]);
        a *= Vec4::new([6.0, 7.0, 8.0, 9.0]);
        assert!(approx(a[0], 12.0));
        assert!(approx(a[1], 21.0));
        assert!(approx(a[2], 32.0));
        assert!(approx(a[3], 45.0));
    }

    #[test]
    fn vec4_div_elementwise() {
        let a = Vec4::new([12.0, 21.0, 32.0, 45.0]);
        let b = Vec4::new([6.0, 7.0, 8.0, 9.0]);
        let c = a / b;
        assert!(approx(c[0], 2.0));
        assert!(approx(c[1], 3.0));
        assert!(approx(c[2], 4.0));
        assert!(approx(c[3], 5.0));
    }

    #[test]
    fn vec4_div_assign() {
        let mut a = Vec4::new([12.0, 21.0, 32.0, 45.0]);
        a /= Vec4::new([6.0, 7.0, 8.0, 9.0]);
        assert!(approx(a[0], 2.0));
        assert!(approx(a[1], 3.0));
        assert!(approx(a[2], 4.0));
        assert!(approx(a[3], 5.0));
    }

    #[test]
    fn vec4_dot() {
        let a = Vec4::new([1.0, 2.0, 3.0, 4.0]);
        let b = Vec4::new([5.0, 6.0, 7.0, 8.0]);
        // 1*5 + 2*6 + 3*7 + 4*8 = 70
        assert!(approx(a.dot(b), 70.0));
    }

    #[test]
    fn vec4_dot_self_is_length_sq() {
        let v = Vec4::new([3.0, 4.0, 0.0, 0.0]);
        assert!(approx(v.dot(v), 25.0));
    }

    #[test]
    fn vec4_xyz() {
        let v = Vec4::new([1.0, 2.0, 3.0, 99.0]);
        let v3 = v.xyz();
        assert!(approx(v3[0], 1.0));
        assert!(approx(v3[1], 2.0));
        assert!(approx(v3[2], 3.0));
    }

    #[test]
    fn vec4_debug_format() {
        let v = Vec4::new([1.0, 2.0, 3.0, 4.0]);
        let s = format!("{:?}", v);
        assert!(s.contains("Vec4"));
        assert!(s.contains("w"));
    }

    #[test]
    fn vec4_splat() {
        let v = Vec4::splat(3.14);
        for i in 0..4 {
            assert!(approx(v[i], 3.14), "splat[{}] = {}", i, v[i]);
        }
    }

    #[test]
    fn vec4_normalize_unit() {
        let mut v = Vec4::new([3.0, 4.0, 0.0, 0.0]);
        v.normalize();
        let len = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]).sqrt();
        assert!(approx_rsqrt(len, 1.0), "length after normalize = {}", len);
        assert!(approx_rsqrt(v[0], 0.6));
        assert!(approx_rsqrt(v[1], 0.8));
        assert!(approx_rsqrt(v[2], 0.0));
        assert!(approx_rsqrt(v[3], 0.0));
    }

    #[test]
    fn vec4_normalize_axis() {
        let mut v = Vec4::new([0.0, 0.0, 0.0, 9.0]);
        v.normalize();
        assert!(approx_rsqrt(v[0], 0.0));
        assert!(approx_rsqrt(v[1], 0.0));
        assert!(approx_rsqrt(v[2], 0.0));
        assert!(approx_rsqrt(v[3], 1.0));
    }

    #[test]
    fn vec4_normalize_already_unit() {
        let mut v = Vec4::new([0.0, 1.0, 0.0, 0.0]);
        v.normalize();
        assert!(approx_rsqrt(v[0], 0.0));
        assert!(approx_rsqrt(v[1], 1.0));
        assert!(approx_rsqrt(v[2], 0.0));
        assert!(approx_rsqrt(v[3], 0.0));
    }

    #[test]
    fn vec4_normalize_diagonal() {
        let s = 1.0 / 2.0; // sqrt(4) = 2, each comp = 1/2
        let mut v = Vec4::new([5.0, 5.0, 5.0, 5.0]);
        v.normalize();
        assert!(approx_rsqrt(v[0], s));
        assert!(approx_rsqrt(v[1], s));
        assert!(approx_rsqrt(v[2], s));
        assert!(approx_rsqrt(v[3], s));
    }

    // ────────────────────────── Mat3 ──────────────────────────

    #[test]
    fn mat3_eye() {
        let m = Mat3::eye();
        for c in 0..3 {
            for r in 0..3 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(approx(m[c][r], expected), "m[{}][{}] = {} expected {}", c, r, m[c][r], expected);
            }
        }
    }

    #[test]
    fn mat3_new_column_major() {
        // new() takes columns: [[col0], [col1], [col2]]
        let m = Mat3::new([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]);
        assert!(approx(m[0][0], 1.0));
        assert!(approx(m[0][1], 2.0));
        assert!(approx(m[0][2], 3.0));
        assert!(approx(m[1][0], 4.0));
        assert!(approx(m[2][2], 9.0));
    }

    #[test]
    fn mat3_from_column_major() {
        let m = Mat3::from_column_major([
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,
        ]);
        assert!(approx(m[0][0], 1.0));
        assert!(approx(m[0][1], 2.0));
        assert!(approx(m[0][2], 3.0));
        assert!(approx(m[1][0], 4.0));
        assert!(approx(m[2][2], 9.0));
    }

    #[test]
    fn mat3_index_mut() {
        let mut m = Mat3::eye();
        m[1][0] = 42.0;
        assert!(approx(m[1][0], 42.0));
    }

    #[test]
    fn mat3_add() {
        let a = Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let b = Mat3::new([[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]);
        let c = a + b;
        assert!(approx(c[0][0], 10.0));
        assert!(approx(c[1][1], 10.0));
        assert!(approx(c[2][2], 10.0));
    }

    #[test]
    fn mat3_add_assign() {
        let mut a = Mat3::eye();
        a += Mat3::eye();
        assert!(approx(a[0][0], 2.0));
        assert!(approx(a[1][1], 2.0));
        assert!(approx(a[2][2], 2.0));
        assert!(approx(a[0][1], 0.0));
    }

    #[test]
    fn mat3_sub() {
        let a = Mat3::new([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0], [70.0, 80.0, 90.0]]);
        let b = Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let c = a - b;
        assert!(approx(c[0][0], 9.0));
        assert!(approx(c[1][1], 45.0));
        assert!(approx(c[2][2], 81.0));
    }

    #[test]
    fn mat3_sub_assign() {
        let mut a = Mat3::new([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0], [70.0, 80.0, 90.0]]);
        a -= Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        assert!(approx(a[0][0], 9.0));
        assert!(approx(a[1][1], 45.0));
        assert!(approx(a[2][2], 81.0));
    }

    #[test]
    fn mat3_mul_identity() {
        let m = Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let r = m * Mat3::eye();
        for c in 0..3 {
            for r_idx in 0..3 {
                assert!(approx(r[c][r_idx], m[c][r_idx]), "col={} row={}", c, r_idx);
            }
        }
    }

    #[test]
    fn mat3_mul_identity_left() {
        let m = Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let r = Mat3::eye() * m;
        for c in 0..3 {
            for r_idx in 0..3 {
                assert!(approx(r[c][r_idx], m[c][r_idx]), "col={} row={}", c, r_idx);
            }
        }
    }

    #[test]
    fn mat3_mul_explicit() {
        // A = [[1,0,0],[0,2,0],[0,0,3]] (diagonal, stored as columns)
        let a = Mat3::new([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]);
        // B = [[1,2,3],[4,5,6],[7,8,9]]
        let b = Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        // A*B: column j of result = A * column j of B
        // col0: [1*1, 2*2, 3*3] = [1, 4, 9]
        // col1: [1*4, 2*5, 3*6] = [4, 10, 18]
        // col2: [1*7, 2*8, 3*9] = [7, 16, 27]
        let c = a * b;
        assert!(approx(c[0][0], 1.0));
        assert!(approx(c[0][1], 4.0));
        assert!(approx(c[0][2], 9.0));
        assert!(approx(c[1][0], 4.0));
        assert!(approx(c[1][1], 10.0));
        assert!(approx(c[1][2], 18.0));
        assert!(approx(c[2][0], 7.0));
        assert!(approx(c[2][1], 16.0));
        assert!(approx(c[2][2], 27.0));
    }

    #[test]
    fn mat3_mul_assign() {
        let mut a = Mat3::new([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]);
        let b = Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        a *= b;
        assert!(approx(a[0][0], 1.0));
        assert!(approx(a[0][1], 4.0));
        assert!(approx(a[0][2], 9.0));
    }

    #[test]
    fn mat3_mul_vec3() {
        // Identity * v = v
        let v = Vec3::new([1.0, 2.0, 3.0]);
        let r = Mat3::eye() * v;
        assert!(approx(r[0], 1.0));
        assert!(approx(r[1], 2.0));
        assert!(approx(r[2], 3.0));
    }

    #[test]
    fn mat3_mul_vec3_scaling() {
        let s = Mat3::new([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]);
        let v = Vec3::new([1.0, 1.0, 1.0]);
        let r = s * v;
        assert!(approx(r[0], 2.0));
        assert!(approx(r[1], 3.0));
        assert!(approx(r[2], 4.0));
    }

    #[test]
    fn mat3_transpose_identity() {
        let m = Mat3::eye();
        let t = m.transpose();
        for c in 0..3 {
            for r in 0..3 {
                assert!(approx(t[c][r], m[c][r]));
            }
        }
    }

    #[test]
    fn mat3_transpose() {
        // col-major: col0=[1,2,3], col1=[4,5,6], col2=[7,8,9]
        // row-major view:
        //   1 4 7
        //   2 5 8
        //   3 6 9
        // transpose row-major:
        //   1 2 3
        //   4 5 6
        //   7 8 9
        // = col0=[1,4,7], col1=[2,5,8], col2=[3,6,9]
        let m = Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let t = m.transpose();
        assert!(approx(t[0][0], 1.0));
        assert!(approx(t[0][1], 4.0));
        assert!(approx(t[0][2], 7.0));
        assert!(approx(t[1][0], 2.0));
        assert!(approx(t[1][1], 5.0));
        assert!(approx(t[1][2], 8.0));
        assert!(approx(t[2][0], 3.0));
        assert!(approx(t[2][1], 6.0));
        assert!(approx(t[2][2], 9.0));
    }

    #[test]
    fn mat3_transpose_double_is_original() {
        let m = Mat3::new([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let tt = m.transpose().transpose();
        for c in 0..3 {
            for r in 0..3 {
                assert!(approx(tt[c][r], m[c][r]), "col={} row={}", c, r);
            }
        }
    }

    #[test]
    fn mat3_determinant_identity() {
        assert!(approx(Mat3::eye().determinant(), 1.0));
    }

    #[test]
    fn mat3_determinant_diagonal() {
        let m = Mat3::new([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]);
        assert!(approx(m.determinant(), 24.0));
    }

    #[test]
    fn mat3_determinant_general() {
        // col0=[1,4,7], col1=[2,5,8], col2=[3,6,9]
        // Row-major view: [[1,2,3],[4,5,6],[7,8,9]], det = 0
        let m = Mat3::new([[1.0, 4.0, 7.0], [2.0, 5.0, 8.0], [3.0, 6.0, 9.0]]);
        assert!(approx(m.determinant(), 0.0));
    }

    #[test]
    fn mat3_inverse_identity() {
        let inv = Mat3::eye().inverse();
        for c in 0..3 {
            for r in 0..3 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(approx(inv[c][r], expected), "col={} row={}", c, r);
            }
        }
    }

    #[test]
    fn mat3_inverse_diagonal() {
        let m = Mat3::new([[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]);
        let inv = m.inverse();
        assert!(approx(inv[0][0], 0.5));
        assert!(approx(inv[1][1], 0.25));
        assert!(approx(inv[2][2], 0.2));
        assert!(approx(inv[0][1], 0.0));
    }

    #[test]
    fn mat3_inverse_roundtrip() {
        let m = Mat3::new([[1.0, 0.0, 5.0], [2.0, 1.0, 6.0], [3.0, 4.0, 0.0]]);
        let id = m * m.inverse();
        for c in 0..3 {
            for r in 0..3 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(approx(id[c][r], expected), "M*M^-1 [{},{}] = {} expected {}", c, r, id[c][r], expected);
            }
        }
    }

    // ────────────────────────── Mat4 ──────────────────────────

    #[test]
    fn mat4_eye() {
        let m = Mat4::eye();
        for c in 0..4 {
            for r in 0..4 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(approx(m[c][r], expected));
            }
        }
    }

    #[test]
    fn mat4_new_and_index() {
        let m = Mat4::new([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]);
        assert!(approx(m[0][0], 1.0));
        assert!(approx(m[0][3], 4.0));
        assert!(approx(m[3][3], 16.0));
    }

    #[test]
    fn mat4_from_column_major() {
        let m = Mat4::from_column_major([
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ]);
        assert!(approx(m[0][0], 1.0));
        assert!(approx(m[1][0], 5.0));
        assert!(approx(m[3][3], 16.0));
    }

    #[test]
    fn mat4_index_mut() {
        let mut m = Mat4::eye();
        m[2][1] = 99.0;
        assert!(approx(m[2][1], 99.0));
    }

    #[test]
    fn mat4_add() {
        let a = Mat4::eye();
        let b = Mat4::eye();
        let c = a + b;
        assert!(approx(c[0][0], 2.0));
        assert!(approx(c[1][1], 2.0));
        assert!(approx(c[0][1], 0.0));
    }

    #[test]
    fn mat4_add_assign() {
        let mut a = Mat4::eye();
        a += Mat4::eye();
        assert!(approx(a[0][0], 2.0));
        assert!(approx(a[3][3], 2.0));
    }

    #[test]
    fn mat4_sub() {
        let a = Mat4::new([
            [10.0, 20.0, 30.0, 40.0],
            [50.0, 60.0, 70.0, 80.0],
            [90.0, 100.0, 110.0, 120.0],
            [130.0, 140.0, 150.0, 160.0],
        ]);
        let b = Mat4::new([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]);
        let c = a - b;
        assert!(approx(c[0][0], 9.0));
        assert!(approx(c[1][1], 54.0));
        assert!(approx(c[3][3], 144.0));
    }

    #[test]
    fn mat4_sub_assign() {
        let mut a = Mat4::new([
            [10.0, 20.0, 30.0, 40.0],
            [50.0, 60.0, 70.0, 80.0],
            [90.0, 100.0, 110.0, 120.0],
            [130.0, 140.0, 150.0, 160.0],
        ]);
        a -= Mat4::eye();
        assert!(approx(a[0][0], 9.0));
        assert!(approx(a[1][1], 59.0));
    }

    #[test]
    fn mat4_mul_identity() {
        let m = Mat4::new([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]);
        let r = m * Mat4::eye();
        for c in 0..4 {
            for ri in 0..4 {
                assert!(approx(r[c][ri], m[c][ri]), "col={} row={}", c, ri);
            }
        }
    }

    #[test]
    fn mat4_mul_identity_left() {
        let m = Mat4::new([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]);
        let r = Mat4::eye() * m;
        for c in 0..4 {
            for ri in 0..4 {
                assert!(approx(r[c][ri], m[c][ri]), "col={} row={}", c, ri);
            }
        }
    }

    #[test]
    fn mat4_mul_diagonal() {
        let a = Mat4::new([
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ]);
        let b = Mat4::new([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]);
        let c = a * b;
        // col0 of result = A * col0 of B = [2*1, 3*2, 4*3, 5*4] = [2, 6, 12, 20]
        assert!(approx(c[0][0], 2.0));
        assert!(approx(c[0][1], 6.0));
        assert!(approx(c[0][2], 12.0));
        assert!(approx(c[0][3], 20.0));
    }

    #[test]
    fn mat4_mul_assign() {
        let mut a = Mat4::eye();
        let b = Mat4::new([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]);
        a *= b;
        for c in 0..4 {
            for ri in 0..4 {
                assert!(approx(a[c][ri], b[c][ri]));
            }
        }
    }

    #[test]
    fn mat4_mul_vec4_identity() {
        let v = Vec4::new([1.0, 2.0, 3.0, 4.0]);
        let r = Mat4::eye() * v;
        assert!(approx(r[0], 1.0));
        assert!(approx(r[1], 2.0));
        assert!(approx(r[2], 3.0));
        assert!(approx(r[3], 4.0));
    }

    #[test]
    fn mat4_mul_vec4_scaling() {
        let s = Mat4::new([
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ]);
        let v = Vec4::new([1.0, 1.0, 1.0, 1.0]);
        let r = s * v;
        assert!(approx(r[0], 2.0));
        assert!(approx(r[1], 3.0));
        assert!(approx(r[2], 4.0));
        assert!(approx(r[3], 5.0));
    }

    #[test]
    fn mat4_mul_vec4_translation() {
        // Translation matrix (column-major): translate by (10, 20, 30)
        let t = Mat4::new([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [10.0, 20.0, 30.0, 1.0],
        ]);
        let v = Vec4::new([1.0, 2.0, 3.0, 1.0]);
        let r = t * v;
        assert!(approx(r[0], 11.0));
        assert!(approx(r[1], 22.0));
        assert!(approx(r[2], 33.0));
        assert!(approx(r[3], 1.0));
    }

    #[test]
    fn mat4_transpose_identity() {
        let m = Mat4::eye();
        let t = m.transpose();
        for c in 0..4 {
            for r in 0..4 {
                assert!(approx(t[c][r], m[c][r]));
            }
        }
    }

    #[test]
    fn mat4_transpose() {
        let m = Mat4::new([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]);
        let t = m.transpose();
        // t[c][r] == m[r][c] (swapped columns <-> rows)
        for c in 0..4 {
            for r in 0..4 {
                assert!(approx(t[c][r], m[r][c]), "t[{}][{}]={} expected m[{}][{}]={}", c, r, t[c][r], r, c, m[r][c]);
            }
        }
    }

    #[test]
    fn mat4_transpose_double_is_original() {
        let m = Mat4::new([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]);
        let tt = m.transpose().transpose();
        for c in 0..4 {
            for r in 0..4 {
                assert!(approx(tt[c][r], m[c][r]));
            }
        }
    }

    #[test]
    fn mat4_determinant_identity() {
        assert!(approx(Mat4::eye().determinant(), 1.0));
    }

    #[test]
    fn mat4_determinant_diagonal() {
        let m = Mat4::new([
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ]);
        assert!(approx(m.determinant(), 120.0));
    }

    #[test]
    fn mat4_determinant_singular() {
        // All rows identical in row-major => det = 0
        let m = Mat4::new([
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ]);
        assert!(approx(m.determinant(), 0.0));
    }

    #[test]
    fn mat4_determinant_known() {
        // col0=[1,0,0,0], col1=[0,2,0,0], col2=[0,0,3,0], col3=[1,2,3,1]
        // Translation matrix with scale, det = 1 * 2 * 3 * 1 = 6
        let m = Mat4::new([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [1.0, 2.0, 3.0, 1.0],
        ]);
        assert!(approx(m.determinant(), 6.0));
    }

    #[test]
    fn mat4_inverse_identity() {
        let inv = Mat4::eye().inverse();
        for c in 0..4 {
            for r in 0..4 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(approx(inv[c][r], expected));
            }
        }
    }

    #[test]
    fn mat4_inverse_diagonal() {
        let m = Mat4::new([
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 8.0],
        ]);
        let inv = m.inverse();
        assert!(approx(inv[0][0], 0.5));
        assert!(approx(inv[1][1], 0.25));
        assert!(approx(inv[2][2], 0.2));
        assert!(approx(inv[3][3], 0.125));
        assert!(approx(inv[0][1], 0.0));
    }

    #[test]
    fn mat4_inverse_translation() {
        let t = Mat4::new([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [10.0, 20.0, 30.0, 1.0],
        ]);
        let inv = t.inverse();
        assert!(approx(inv[3][0], -10.0));
        assert!(approx(inv[3][1], -20.0));
        assert!(approx(inv[3][2], -30.0));
        assert!(approx(inv[3][3], 1.0));
    }

    #[test]
    fn mat4_inverse_roundtrip() {
        let m = Mat4::new([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [4.0, 5.0, 6.0, 1.0],
        ]);
        let id = m * m.inverse();
        for c in 0..4 {
            for r in 0..4 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(approx(id[c][r], expected), "M*M^-1 [{},{}] = {} expected {}", c, r, id[c][r], expected);
            }
        }
    }

    #[test]
    fn mat4_inverse_roundtrip_general() {
        // A more complex non-trivial matrix
        let m = Mat4::new([
            [1.0, 3.0, 5.0, 9.0],
            [1.0, 3.0, 1.0, 7.0],
            [4.0, 3.0, 9.0, 7.0],
            [5.0, 2.0, 0.0, 9.0],
        ]);
        let inv = m.inverse();
        let id = m * inv;
        for c in 0..4 {
            for r in 0..4 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((id[c][r] - expected).abs() < 1e-3,
                    "M*M^-1 [{},{}] = {} expected {}", c, r, id[c][r], expected);
            }
        }
    }

    // ────────────────────── Cross-type interactions ──────────────────────

    #[test]
    fn mat3_mul_associative() {
        // (A*B)*C == A*(B*C) for mat3
        let a = Mat3::new([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [3.0, 0.0, 1.0]]);
        let b = Mat3::new([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let c = Mat3::new([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]);

        let lhs = (a * b) * c;
        let rhs = a * (b * c);

        for col in 0..3 {
            for row in 0..3 {
                assert!(approx(lhs[col][row], rhs[col][row]),
                    "Associativity failed at [{},{}]: {} vs {}", col, row, lhs[col][row], rhs[col][row]);
            }
        }
    }

    #[test]
    fn mat4_mul_associative() {
        let a = Mat4::new([
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [3.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        let b = Mat4::new([
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        let c = Mat4::new([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 4.0],
        ]);

        let lhs = (a * b) * c;
        let rhs = a * (b * c);

        for col in 0..4 {
            for row in 0..4 {
                assert!(approx(lhs[col][row], rhs[col][row]),
                    "Associativity failed at [{},{}]: {} vs {}", col, row, lhs[col][row], rhs[col][row]);
            }
        }
    }

    #[test]
    fn mat4_transpose_of_product() {
        // (A*B)^T == B^T * A^T
        let a = Mat4::new([
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 1.0, 0.0, 3.0],
            [4.0, 0.0, 1.0, 0.0],
            [0.0, 5.0, 0.0, 1.0],
        ]);
        let b = Mat4::new([
            [0.0, 1.0, 0.0, 2.0],
            [1.0, 0.0, 3.0, 0.0],
            [0.0, 4.0, 1.0, 0.0],
            [5.0, 0.0, 0.0, 1.0],
        ]);

        let lhs = (a * b).transpose();
        let rhs = b.transpose() * a.transpose();

        for col in 0..4 {
            for row in 0..4 {
                assert!(approx(lhs[col][row], rhs[col][row]),
                    "(AB)^T vs B^T*A^T at [{},{}]: {} vs {}", col, row, lhs[col][row], rhs[col][row]);
            }
        }
    }
}