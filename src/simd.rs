//! A small vector layer: one trait, implemented for AVX-512, AVX2 with FMA,
//! NEON, and plain arrays, and a macro that picks an implementation at run
//! time.
//!
//! Kernels are written once as `#[inline(always)]` functions generic over
//! [`Simd`]. [`multiversion!`] wraps each one in a function per instruction
//! set, compiled with that set enabled, and dispatches on [`Isa`]. Results can
//! differ in the last bits between instruction sets, because the wider ones
//! fuse multiply and add and split sums over more lanes. They never depend on
//! the number of threads.

/// Vectors of `f64`.
///
/// # Safety
///
/// Every method needs the CPU features of the implementing type, and the
/// loads and stores need valid pointers. No method assumes alignment.
pub trait Simd: Copy + 'static {
    type V: Copy;
    /// Lanes per vector; divides 8.
    const N: usize;

    unsafe fn splat(x: f64) -> Self::V;
    unsafe fn load(p: *const f64) -> Self::V;
    unsafe fn store(p: *mut f64, v: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
    /// `a * b + c`.
    unsafe fn mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `c - a * b`.
    unsafe fn neg_mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `a` where it is less than `b`, or `b`, also where either is NaN.
    unsafe fn min(a: Self::V, b: Self::V) -> Self::V;
    /// `a` where it is greater than `b`, or `b`, also where either is NaN.
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    /// Lanes of `a` where `flag` is zero, of `b` elsewhere.
    unsafe fn where_zero(flag: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// How many leading lanes are below `bound`, for ascending lanes.
    unsafe fn count_below(v: Self::V, bound: Self::V) -> usize;
    /// Whether any lane is below `bound`.
    unsafe fn any_below(v: Self::V, bound: Self::V) -> bool;
    /// Sum of the lanes.
    unsafe fn sum(v: Self::V) -> f64;

    /// Writes the lane sum of each vector.
    #[inline(always)]
    unsafe fn sum_each<const M: usize>(vectors: &[Self::V; M], out: &mut [f64; M]) {
        for (v, total) in vectors.iter().zip(out) {
            *total = Self::sum(*v);
        }
    }

    /// The first `n < N` values, zeros after them.
    #[inline(always)]
    unsafe fn load_first(p: *const f64, n: usize) -> Self::V {
        let mut lanes = [0.0; 8];
        for (k, lane) in lanes.iter_mut().enumerate().take(n) {
            *lane = *p.add(k);
        }
        Self::load(lanes.as_ptr())
    }

    /// Stores the first `n < N` lanes.
    #[inline(always)]
    unsafe fn store_first(p: *mut f64, v: Self::V, n: usize) {
        let mut lanes = [0.0; 8];
        Self::store(lanes.as_mut_ptr(), v);
        for (k, lane) in lanes.iter().enumerate().take(n) {
            *p.add(k) = *lane;
        }
    }

    /// Ones in the first `n < N` lanes, zeros after them.
    #[inline(always)]
    unsafe fn ones_first(n: usize) -> Self::V {
        static ONES: [f64; 16] = [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        Self::load(ONES.as_ptr().add(8 - n))
    }

    #[inline(always)]
    unsafe fn zero() -> Self::V {
        Self::splat(0.0)
    }

    /// The nearest integer, for `|v| < 2^51`.
    #[inline(always)]
    unsafe fn round(v: Self::V) -> Self::V {
        // At 2^52 + 2^51 consecutive values are 1 apart, so the sum rounds.
        let shift = Self::splat(6_755_399_441_055_744.0);
        Self::sub(Self::add(v, shift), shift)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use core::arch::x86_64::*;

    /// Adds neighboring lanes: `[a0+a1, b0+b1, a2+a3, b2+b3, ..]`.
    #[inline(always)]
    unsafe fn pair(a: __m512d, b: __m512d) -> __m512d {
        _mm512_add_pd(_mm512_unpacklo_pd(a, b), _mm512_unpackhi_pd(a, b))
    }

    /// Adds neighboring lane pairs of `a`, then of `b`.
    #[inline(always)]
    unsafe fn halve(a: __m512d, b: __m512d) -> __m512d {
        _mm512_add_pd(
            _mm512_shuffle_f64x2::<0x88>(a, b),
            _mm512_shuffle_f64x2::<0xDD>(a, b),
        )
    }

    #[derive(Clone, Copy)]
    pub struct Avx512;

    impl Simd for Avx512 {
        type V = __m512d;
        const N: usize = 8;

        #[inline(always)]
        unsafe fn splat(x: f64) -> __m512d {
            _mm512_set1_pd(x)
        }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> __m512d {
            _mm512_loadu_pd(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f64, v: __m512d) {
            _mm512_storeu_pd(p, v)
        }
        #[inline(always)]
        unsafe fn add(a: __m512d, b: __m512d) -> __m512d {
            _mm512_add_pd(a, b)
        }
        #[inline(always)]
        unsafe fn sub(a: __m512d, b: __m512d) -> __m512d {
            _mm512_sub_pd(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: __m512d, b: __m512d) -> __m512d {
            _mm512_mul_pd(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m512d, b: __m512d) -> __m512d {
            _mm512_div_pd(a, b)
        }
        #[inline(always)]
        unsafe fn min(a: __m512d, b: __m512d) -> __m512d {
            _mm512_min_pd(a, b)
        }
        #[inline(always)]
        unsafe fn max(a: __m512d, b: __m512d) -> __m512d {
            _mm512_max_pd(a, b)
        }
        #[inline(always)]
        unsafe fn mul_add(a: __m512d, b: __m512d, c: __m512d) -> __m512d {
            _mm512_fmadd_pd(a, b, c)
        }
        #[inline(always)]
        unsafe fn neg_mul_add(a: __m512d, b: __m512d, c: __m512d) -> __m512d {
            _mm512_fnmadd_pd(a, b, c)
        }
        #[inline(always)]
        unsafe fn where_zero(flag: __m512d, a: __m512d, b: __m512d) -> __m512d {
            let zero = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(flag, _mm512_setzero_pd());
            _mm512_mask_blend_pd(zero, b, a)
        }
        #[inline(always)]
        unsafe fn count_below(v: __m512d, bound: __m512d) -> usize {
            _mm512_cmp_pd_mask::<_CMP_LT_OQ>(v, bound).trailing_ones() as usize
        }
        #[inline(always)]
        unsafe fn any_below(v: __m512d, bound: __m512d) -> bool {
            _mm512_cmp_pd_mask::<_CMP_LT_OQ>(v, bound) != 0
        }
        #[inline(always)]
        unsafe fn sum(v: __m512d) -> f64 {
            _mm512_reduce_add_pd(v)
        }
        /// Eight at a time, by transposing and adding, which takes about a
        /// third of the instructions of eight separate reductions.
        #[inline(always)]
        unsafe fn sum_each<const M: usize>(vectors: &[__m512d; M], out: &mut [f64; M]) {
            let mut at = 0;
            while at < M {
                let mut v = [_mm512_setzero_pd(); 8];
                for (k, value) in v.iter_mut().enumerate() {
                    if at + k < M {
                        *value = vectors[at + k];
                    }
                }
                // Lane pairs of `ab` hold partial sums of v[0] and v[1], and so on.
                let (ab, cd) = (pair(v[0], v[1]), pair(v[2], v[3]));
                let (ef, gh) = (pair(v[4], v[5]), pair(v[6], v[7]));
                let sums = halve(halve(ab, cd), halve(ef, gh));
                if at + 8 <= M {
                    _mm512_storeu_pd(out.as_mut_ptr().add(at), sums);
                } else {
                    Self::store_first(out.as_mut_ptr().add(at), sums, M - at);
                }
                at += 8;
            }
        }
        #[inline(always)]
        unsafe fn load_first(p: *const f64, n: usize) -> __m512d {
            _mm512_maskz_loadu_pd(((1u32 << n) - 1) as __mmask8, p)
        }
        #[inline(always)]
        unsafe fn store_first(p: *mut f64, v: __m512d, n: usize) {
            _mm512_mask_storeu_pd(p, ((1u32 << n) - 1) as __mmask8, v)
        }
    }

    #[derive(Clone, Copy)]
    pub struct Avx2;

    impl Simd for Avx2 {
        type V = __m256d;
        const N: usize = 4;

        #[inline(always)]
        unsafe fn splat(x: f64) -> __m256d {
            _mm256_set1_pd(x)
        }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> __m256d {
            _mm256_loadu_pd(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f64, v: __m256d) {
            _mm256_storeu_pd(p, v)
        }
        #[inline(always)]
        unsafe fn add(a: __m256d, b: __m256d) -> __m256d {
            _mm256_add_pd(a, b)
        }
        #[inline(always)]
        unsafe fn sub(a: __m256d, b: __m256d) -> __m256d {
            _mm256_sub_pd(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: __m256d, b: __m256d) -> __m256d {
            _mm256_mul_pd(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m256d, b: __m256d) -> __m256d {
            _mm256_div_pd(a, b)
        }
        #[inline(always)]
        unsafe fn min(a: __m256d, b: __m256d) -> __m256d {
            _mm256_min_pd(a, b)
        }
        #[inline(always)]
        unsafe fn max(a: __m256d, b: __m256d) -> __m256d {
            _mm256_max_pd(a, b)
        }
        #[inline(always)]
        unsafe fn mul_add(a: __m256d, b: __m256d, c: __m256d) -> __m256d {
            _mm256_fmadd_pd(a, b, c)
        }
        #[inline(always)]
        unsafe fn neg_mul_add(a: __m256d, b: __m256d, c: __m256d) -> __m256d {
            _mm256_fnmadd_pd(a, b, c)
        }
        #[inline(always)]
        unsafe fn where_zero(flag: __m256d, a: __m256d, b: __m256d) -> __m256d {
            let zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(flag, _mm256_setzero_pd());
            _mm256_blendv_pd(b, a, zero)
        }
        #[inline(always)]
        unsafe fn count_below(v: __m256d, bound: __m256d) -> usize {
            let below = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(v, bound));
            (below as u32).trailing_ones() as usize
        }
        #[inline(always)]
        unsafe fn any_below(v: __m256d, bound: __m256d) -> bool {
            _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(v, bound)) != 0
        }
        #[inline(always)]
        unsafe fn sum(v: __m256d) -> f64 {
            let half = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd::<1>(v));
            _mm_cvtsd_f64(_mm_add_sd(half, _mm_unpackhi_pd(half, half)))
        }
        #[inline(always)]
        unsafe fn sum_each<const M: usize>(vectors: &[__m256d; M], out: &mut [f64; M]) {
            let mut at = 0;
            while at + 4 <= M {
                let ab = _mm256_hadd_pd(vectors[at], vectors[at + 1]);
                let cd = _mm256_hadd_pd(vectors[at + 2], vectors[at + 3]);
                let crossed = _mm256_permute2f128_pd::<0x21>(ab, cd);
                let sums = _mm256_add_pd(crossed, _mm256_blend_pd::<0b1100>(ab, cd));
                _mm256_storeu_pd(out.as_mut_ptr().add(at), sums);
                at += 4;
            }
            for k in at..M {
                out[k] = Self::sum(vectors[k]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use core::arch::aarch64::*;

    /// NEON is part of every aarch64 CPU.
    #[derive(Clone, Copy)]
    pub struct Neon;

    impl Simd for Neon {
        type V = float64x2_t;
        const N: usize = 2;

        #[inline(always)]
        unsafe fn splat(x: f64) -> float64x2_t {
            vdupq_n_f64(x)
        }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> float64x2_t {
            vld1q_f64(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f64, v: float64x2_t) {
            vst1q_f64(p, v)
        }
        #[inline(always)]
        unsafe fn add(a: float64x2_t, b: float64x2_t) -> float64x2_t {
            vaddq_f64(a, b)
        }
        #[inline(always)]
        unsafe fn sub(a: float64x2_t, b: float64x2_t) -> float64x2_t {
            vsubq_f64(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: float64x2_t, b: float64x2_t) -> float64x2_t {
            vmulq_f64(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: float64x2_t, b: float64x2_t) -> float64x2_t {
            vdivq_f64(a, b)
        }
        #[inline(always)]
        unsafe fn min(a: float64x2_t, b: float64x2_t) -> float64x2_t {
            // `vminq_f64` would give NaN if `a` is.
            vbslq_f64(vcltq_f64(a, b), a, b)
        }
        #[inline(always)]
        unsafe fn max(a: float64x2_t, b: float64x2_t) -> float64x2_t {
            vbslq_f64(vcgtq_f64(a, b), a, b)
        }
        #[inline(always)]
        unsafe fn mul_add(a: float64x2_t, b: float64x2_t, c: float64x2_t) -> float64x2_t {
            vfmaq_f64(c, a, b)
        }
        #[inline(always)]
        unsafe fn neg_mul_add(a: float64x2_t, b: float64x2_t, c: float64x2_t) -> float64x2_t {
            vfmsq_f64(c, a, b)
        }
        #[inline(always)]
        unsafe fn where_zero(flag: float64x2_t, a: float64x2_t, b: float64x2_t) -> float64x2_t {
            vbslq_f64(vceqzq_f64(flag), a, b)
        }
        #[inline(always)]
        unsafe fn count_below(v: float64x2_t, bound: float64x2_t) -> usize {
            let below = vcltq_f64(v, bound);
            let first = vgetq_lane_u64::<0>(below) != 0;
            let second = vgetq_lane_u64::<1>(below) != 0;
            usize::from(first) + usize::from(first && second)
        }
        #[inline(always)]
        unsafe fn any_below(v: float64x2_t, bound: float64x2_t) -> bool {
            vmaxvq_u32(vreinterpretq_u32_u64(vcltq_f64(v, bound))) != 0
        }
        #[inline(always)]
        unsafe fn sum(v: float64x2_t) -> f64 {
            vaddvq_f64(v)
        }
    }
}

/// Arrays of four values and plain arithmetic, for CPUs without the sets above.
#[derive(Clone, Copy)]
pub struct Portable;

#[inline(always)]
fn lanes(f: impl FnMut(usize) -> f64) -> [f64; 4] {
    core::array::from_fn(f)
}

impl Simd for Portable {
    type V = [f64; 4];
    const N: usize = 4;

    #[inline(always)]
    unsafe fn splat(x: f64) -> [f64; 4] {
        [x; 4]
    }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> [f64; 4] {
        p.cast::<[f64; 4]>().read_unaligned()
    }
    #[inline(always)]
    unsafe fn store(p: *mut f64, v: [f64; 4]) {
        p.cast::<[f64; 4]>().write_unaligned(v)
    }
    #[inline(always)]
    unsafe fn add(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        lanes(|k| a[k] + b[k])
    }
    #[inline(always)]
    unsafe fn sub(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        lanes(|k| a[k] - b[k])
    }
    #[inline(always)]
    unsafe fn mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        lanes(|k| a[k] * b[k])
    }
    #[inline(always)]
    unsafe fn div(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        lanes(|k| a[k] / b[k])
    }
    #[inline(always)]
    unsafe fn min(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        lanes(|k| if a[k] < b[k] { a[k] } else { b[k] })
    }
    #[inline(always)]
    unsafe fn max(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        lanes(|k| if a[k] > b[k] { a[k] } else { b[k] })
    }
    #[inline(always)]
    unsafe fn mul_add(a: [f64; 4], b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
        lanes(|k| a[k] * b[k] + c[k])
    }
    #[inline(always)]
    unsafe fn neg_mul_add(a: [f64; 4], b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
        lanes(|k| c[k] - a[k] * b[k])
    }
    #[inline(always)]
    unsafe fn where_zero(flag: [f64; 4], a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        lanes(|k| if flag[k] == 0.0 { a[k] } else { b[k] })
    }
    #[inline(always)]
    unsafe fn count_below(v: [f64; 4], bound: [f64; 4]) -> usize {
        (0..4).take_while(|&k| v[k] < bound[k]).count()
    }
    #[inline(always)]
    unsafe fn any_below(v: [f64; 4], bound: [f64; 4]) -> bool {
        (0..4).any(|k| v[k] < bound[k])
    }
    #[inline(always)]
    unsafe fn sum(v: [f64; 4]) -> f64 {
        (v[0] + v[2]) + (v[1] + v[3])
    }
}

/// The instruction set the kernels run on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    Portable,
}

impl Isa {
    /// The fastest set this CPU has.
    pub fn detect() -> Isa {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Isa::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Isa::Avx2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Isa::Neon
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Isa::Portable
        }
    }

    /// Every set this CPU has.
    #[cfg(test)]
    pub fn all() -> Vec<Isa> {
        let mut found = vec![Isa::detect(), Isa::Portable];
        #[cfg(target_arch = "x86_64")]
        if Isa::detect() == Isa::Avx512 {
            found.push(Isa::Avx2);
        }
        found.dedup();
        found
    }
}

#[cfg(target_arch = "aarch64")]
pub use arm::Neon;
#[cfg(target_arch = "x86_64")]
pub use x86::{Avx2, Avx512};

/// `multiversion! { pub fn name = body::<..>(arg: Type, ..) -> Ret; }` defines
/// `name(isa, arg, ..)`, which runs `body::<S, ..>` compiled for `isa`.
macro_rules! multiversion {
    ($(
        $(#[$meta:meta])*
        $vis:vis fn $name:ident = $body:ident $(::<$($generic:tt),+>)? ($($arg:ident: $ty:ty),* $(,)?)
            $(-> $ret:ty)?;
    )*) => {$(
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name(isa: $crate::simd::Isa, $($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx512f")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn avx512($($arg: $ty),*) $(-> $ret)? {
                $body::<$crate::simd::Avx512 $($(, $generic)+)?>($($arg),*)
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn avx2($($arg: $ty),*) $(-> $ret)? {
                $body::<$crate::simd::Avx2 $($(, $generic)+)?>($($arg),*)
            }
            // SAFETY: `Isa::detect` only returns sets this CPU has.
            unsafe {
                match isa {
                    #[cfg(target_arch = "x86_64")]
                    $crate::simd::Isa::Avx512 => avx512($($arg),*),
                    #[cfg(target_arch = "x86_64")]
                    $crate::simd::Isa::Avx2 => avx2($($arg),*),
                    #[cfg(target_arch = "aarch64")]
                    $crate::simd::Isa::Neon => {
                        $body::<$crate::simd::Neon $($(, $generic)+)?>($($arg),*)
                    }
                    $crate::simd::Isa::Portable => {
                        $body::<$crate::simd::Portable $($(, $generic)+)?>($($arg),*)
                    }
                }
            }
        }
    )*};
}
pub(crate) use multiversion;
