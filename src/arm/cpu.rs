use super::generated::{COMBINED, Feature, IMPLIED, OFFSETS, WORDS};

/// A set of hardware capabilities shared by the Arm backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Profile {
    present: [u64; WORDS],
    other: Option<bool>,
}

impl Profile {
    const fn contains(&self, feature: Feature) -> bool {
        let i = feature.0 as usize;
        self.present[i / 64] & (1 << (i % 64)) != 0
    }

    const fn insert(&mut self, feature: Feature) {
        let i = feature.0 as usize;
        let mut j = OFFSETS[i] as usize;
        while j < OFFSETS[i + 1] as usize {
            let k = IMPLIED[j].0 as usize;
            self.present[k / 64] |= 1 << (k % 64);
            j += 1;
        }
    }

    const fn declared(mut features: &[Feature], other: Option<bool>) -> Self {
        let mut profile = Self {
            present: [0; WORDS],
            other,
        };
        while let Some((&f, rest)) = features.split_first() {
            profile.insert(f);
            features = rest;
        }
        loop {
            let mut changed = false;
            let mut rules = COMBINED;
            while let Some((&(mut required, implied), rest)) = rules.split_first() {
                rules = rest;
                if profile.contains(implied) {
                    continue;
                }
                while let Some((&f, tail)) = required.split_first()
                    && profile.contains(f)
                {
                    required = tail;
                }
                if required.is_empty() {
                    profile.insert(implied);
                    changed = true;
                }
            }
            if !changed {
                return profile;
            }
        }
    }

    pub fn feature(&self, f: Feature) -> Option<bool> {
        if self.contains(f) {
            Some(true)
        } else {
            self.other.or_else(|| {
                f.excludes()
                    .iter()
                    .any(|&other| self.contains(other))
                    .then_some(false)
            })
        }
    }
}

/// A minimum feature set, including implied capabilities and exclusions.
pub const fn baseline(features: &[Feature]) -> Profile {
    Profile::declared(features, None)
}

/// A closed feature set. Only the supplied capabilities and their dependencies are present.
pub const fn exact(features: &[Feature]) -> Profile {
    Profile::declared(features, Some(false))
}

/// A target with a system register inventory.
#[derive(Clone, Copy)]
pub struct Resources<T, F>(pub(crate) T, pub(crate) F);

/// A target with a hardware configuration register reader.
#[derive(Clone, Copy)]
pub struct Registers<T, F>(pub(crate) T, pub(crate) F);

#[derive(Clone, Copy, Debug)]
pub struct Features<F>(pub(crate) F);

/// Uses the supplied answers directly, including unknown features.
pub const fn features<F: Fn(Feature) -> Option<bool>>(read: F) -> Features<F> {
    Features(read)
}

macro_rules! target {
    () => {
        pub use $crate::arm::cpu::{
            Features, Profile, Registers, Resources, baseline, exact, features,
        };

        /// Hardware capabilities, independent of the current execution context.
        pub trait Target {
            fn feature(&self, feature: Feature) -> Option<bool>;

            /// Implementation of a particular system register transfer, including its width and direction.
            fn resource(&self, _code: Code, _register: SysReg) -> Option<bool> {
                None
            }

            /// A hardware configuration register, as returned by the target.
            fn register(&self, _register: SysReg) -> Option<u64> {
                None
            }
        }

        impl Target for Profile {
            fn feature(&self, feature: Feature) -> Option<bool> {
                self.feature(feature)
            }
        }

        impl<T: Target + ?Sized> Target for &T {
            fn feature(&self, f: Feature) -> Option<bool> {
                T::feature(*self, f)
            }
            fn register(&self, r: SysReg) -> Option<u64> {
                T::register(*self, r)
            }
            fn resource(&self, c: Code, r: SysReg) -> Option<bool> {
                T::resource(*self, c, r)
            }
        }
        impl<F: Fn(Feature) -> Option<bool>> Target for Features<F> {
            fn feature(&self, feature: Feature) -> Option<bool> {
                (self.0)(feature)
            }
        }

        impl<T: Target, F: Fn(Code, SysReg) -> Option<bool>> Target for Resources<T, F> {
            fn feature(&self, f: Feature) -> Option<bool> {
                self.0.feature(f)
            }
            fn resource(&self, c: Code, r: SysReg) -> Option<bool> {
                (self.1)(c, r)
            }
            fn register(&self, r: SysReg) -> Option<u64> {
                self.0.register(r)
            }
        }

        /// Resolve implementation-dependent accesses from a register inventory.
        pub fn with_resources<T: Target, F: Fn(Code, SysReg) -> Option<bool>>(
            target: T,
            read: F,
        ) -> Resources<T, F> {
            Resources(target, read)
        }

        impl<T: Target, F: Fn(SysReg) -> Option<u64>> Target for Registers<T, F> {
            fn feature(&self, f: Feature) -> Option<bool> {
                self.0.feature(f)
            }
            fn resource(&self, c: Code, r: SysReg) -> Option<bool> {
                self.0.resource(c, r)
            }
            fn register(&self, r: SysReg) -> Option<u64> {
                (self.1)(r)
            }
        }

        /// Resolve resource counts and capabilities from hardware identification registers.
        pub fn with_registers<T: Target, F: Fn(SysReg) -> Option<u64>>(
            target: T,
            read: F,
        ) -> Registers<T, F> {
            Registers(target, read)
        }
    };
}
pub(crate) use target;

/// Target facts shared between alternative encodings and execution checks.
pub(crate) struct Inputs<const N: usize, K = Feature, V = bool>([Option<(K, Option<V>)>; N]);

impl<const N: usize, K: Copy, V: Copy> Default for Inputs<N, K, V> {
    fn default() -> Self {
        Self([None; N])
    }
}

impl<const N: usize, K: Copy + Eq, V: Copy> Inputs<N, K, V> {
    pub fn get(&self, key: K) -> Option<Option<V>> {
        self.0
            .iter()
            .flatten()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
    }

    pub(crate) fn read(&mut self, key: K, read: impl FnOnce() -> Option<V>) -> Option<V> {
        for slot in &mut self.0 {
            match *slot {
                Some((k, v)) if k == key => return v,
                Some(_) => continue,
                None => return slot.insert((key, read())).1,
            }
        }
        unreachable!()
    }
}
