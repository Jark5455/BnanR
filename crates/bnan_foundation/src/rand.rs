use std::cell::{LazyCell, UnsafeCell};
use std::ffi::c_void;
use std::sync::Mutex;

static MAIN_THREAD_RAND: Mutex<LazyCell<UnsafeCell<Rand>>> = Mutex::new(LazyCell::new(|| UnsafeCell::new(seed_rand())));

thread_local! {
    pub static THREAD_LOCAL_RENDER_RAND: LazyCell<UnsafeCell<Rand>> = LazyCell::new(|| UnsafeCell::new(init_thread_rand()));
}

#[inline(always)]
pub fn render_random<T: Randomizable>() -> T {
    THREAD_LOCAL_RENDER_RAND.with(|rng| unsafe {
        T::random(&mut *rng.get())
    })
}

fn init_thread_rand() -> Rand {

    // ensure rand ranges for multiple threads do not overlap

    let mut main_thread_rand = MAIN_THREAD_RAND.lock().unwrap();
    let main_thread_rand = main_thread_rand.get_mut();
    main_thread_rand.jump();

    main_thread_rand.clone()
}

#[cfg(unix)]
fn seed_rand() -> Rand {
    use libc::getrandom;

    let mut seed = [0u64; 4];
    unsafe { getrandom(&mut seed as *mut u64 as *mut c_void, size_of::<u64>() * 4, 0) };

    Rand(seed)
}

#[cfg(windows)]
fn seed_rand() -> Rand {
    use libc::BCryptGenRandom;

    use std::ptr::null_mut;
    use libc::{BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG, NTSTATUS};

    let mut seed = [0u64; 4];
    let cb_buffer = (std::mem::size_of::<u64>() * 4) as u32;

    unsafe {
        let status: NTSTATUS = BCryptGenRandom(
            null_mut(),
            seed.as_mut_ptr() as *mut u8,
            cb_buffer,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        );

        if status != 0 {
            panic!("BCryptGenRandom failed with status: 0x{:X}", status);
        }
    }

    Rand(seed)
}

#[derive(Clone)]
pub struct Rand([u64; 4]);

// xoshiro256++
// https://prng.di.unimi.it/xoshiro256plusplus.c

impl Rand {

    #[inline(always)]
    pub fn rotl(x: u64, k: i32) -> u64 {
        (x << k) | (x >> (64 - k))
    }

    #[inline(always)]
    pub fn next(&mut self) -> u64 {
        let result = Self::rotl(self.0[0] + self.0[3], 23) + self.0[0];
        let t = self.0[1] << 17;

        self.0[2] ^= self.0[0];
        self.0[3] ^= self.0[1];
        self.0[1] ^= self.0[2];
        self.0[0] ^= self.0[3];

        self.0[2] ^= t;

        self.0[3] = Self::rotl(self.0[3], 45);

        result
    }

    pub fn jump(&mut self) {

        const JUMP: [u64; 4] = [0x180ec6d33cfd0aba, 0xd5a61266f0c9392c, 0xa9582618e03fc9aa, 0x39abdc4529b1661c];

        let mut s0 = 0;
        let mut s1 = 0;
        let mut s2 = 0;
        let mut s3 = 0;

        for i in 0..4 {
            for b in 0..64 {
                if (JUMP[i] & (1 << b)) != 0 {
                    s0 ^= self.0[0];
                    s1 ^= self.0[1];
                    s2 ^= self.0[2];
                    s3 ^= self.0[3];
                }
                self.next();
            }
        }

        self.0[0] = s0;
        self.0[1] = s1;
        self.0[2] = s2;
        self.0[3] = s3;
    }
}

pub trait Randomizable {
    fn random(rng: &mut Rand) -> Self;
}

impl<T: Randomizable, const N: usize> Randomizable for [T; N] {
    fn random(rng: &mut Rand) -> Self {
        std::array::from_fn(|_| T::random(rng))
    }
}

impl Randomizable for u64 {
    fn random(rng: &mut Rand) -> Self {
        rng.next()
    }
}

impl Randomizable for usize {
    fn random(rng: &mut Rand) -> Self {
        rng.next() as usize
    }
}

impl Randomizable for u32 {
    fn random(rng: &mut Rand) -> Self {
        (rng.next() >> 32) as u32
    }
}

impl Randomizable for u16 {
    fn random(rng: &mut Rand) -> Self {
        (rng.next() >> 48) as u16
    }
}

impl Randomizable for u8 {
    fn random(rng: &mut Rand) -> Self {
        (rng.next() >> 56) as u8
    }
}

impl Randomizable for i64 {
    fn random(rng: &mut Rand) -> Self {
        rng.next() as i64
    }
}

impl Randomizable for isize {
    fn random(rng: &mut Rand) -> Self {
        rng.next() as isize
    }
}

impl Randomizable for i32 {
    fn random(rng: &mut Rand) -> Self {
        (rng.next() >> 32) as i32
    }
}

impl Randomizable for i16 {
    fn random(rng: &mut Rand) -> Self {
        (rng.next() >> 48) as i16
    }
}

impl Randomizable for i8 {
    fn random(rng: &mut Rand) -> Self {
        (rng.next() >> 56) as i8
    }
}

impl Randomizable for bool {
    fn random(rng: &mut Rand) -> Self {
        (rng.next() & 1) == 1
    }
}

impl Randomizable for f64 {
    fn random(rng: &mut Rand) -> Self {
        const MANTISSA_MAX: u64 = 1 << 53;
        (rng.next() >> 11) as f64 / (MANTISSA_MAX as f64)
    }
}

impl Randomizable for f32 {
    fn random(rng: &mut Rand) -> Self {
        const MANTISSA_MAX: u32 = 1 << 24;
        (rng.next() >> 40) as f32 / (MANTISSA_MAX as f32)
    }
}