use super::{Access, Bitness, Effects, ExecutionMode, Mnemonic, Mode};

/// The code segment selected by a call gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateCode {
    Conforming,
    NonConforming { dpl: u8 },
}

/// Descriptor selected by a far call or jump. The gate and its destination can be known independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FarTarget {
    Code,
    CallGate {
        width: Option<Bitness>,
        code: Option<GateCode>,
        /// The five-bit count of parameters copied from the caller's stack.
        parameters: Option<u8>,
    },
    TaskGate,
    Tss,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Transfer {
    Unknown,
    Near(u8),
    Far(FarTarget),
}

impl<V> Effects<'_, V> {
    /// Supplies the descriptor facts for this far CALL or JMP.
    pub const fn with_far_target(mut self, target: FarTarget) -> Self {
        if matches!(
            self.instruction.code().mnemonic(),
            Mnemonic::CALL_FAR | Mnemonic::JMP_FAR
        ) {
            self.transfer = Transfer::Far(target);
        }
        self
    }
}

/// The common prefix and the possible extent of a field or stack frame.
#[derive(Clone, Copy, Default)]
pub(super) struct Extent {
    pub min: u8,
    pub max: u8,
}

impl Extent {
    fn include(&mut self, first: bool, low: u8, high: u8) {
        self.min = if first { low } else { self.min.min(low) };
        self.max = self.max.max(high);
    }

    pub fn read(self) -> Access {
        if self.min == 0 {
            Access::ConditionalRead
        } else {
            Access::Read
        }
    }

    pub fn write(self) -> Access {
        if self.min == 0 {
            Access::ConditionalWrite
        } else {
            Access::Write
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Far {
    pub descriptor: Extent,
    pub indirect: Extent,
    pub task: Extent,
    pub ip: Extent,
    pub frame: Extent,
    pub parameters: Extent,
    pub switched: Extent,
    pub tss: u32,
    pub possible_tss: u32,
    pub selectors: u32,
    pub stack_descriptor: Extent,
    pub shadow: Shadow,
}

/// Shadow-stack operations common to every path and possible on any path.
#[derive(Clone, Copy, Default)]
pub(super) struct Shadow {
    required: u16,
    possible: u16,
}

impl Shadow {
    pub const READ: u16 = 1;
    pub const WRITE: u16 = 2;
    pub const CURRENT: u16 = 4;
    pub const SAVE_USER: u16 = 8;
    pub const TOKEN: u16 = 16;
    pub const FRAME: u16 = Self::TOKEN << 3;
    const RETURN: u16 = Self::CURRENT | Self::FRAME | (Self::FRAME << 1) | (Self::FRAME << 2);

    pub fn levels(self) -> u8 {
        ((self.possible / Self::TOKEN) & 7) as u8
    }

    pub fn effect(self, bit: u16) -> Extent {
        Extent {
            min: u8::from(self.required & bit != 0),
            max: u8::from(self.possible & bit != 0),
        }
    }

    fn include(&mut self, first: bool, other: Self) {
        self.required = if first {
            other.required
        } else {
            self.required & other.required
        };
        self.possible |= other.possible;
    }

    fn enable(&mut self, enabled: Option<bool>, bits: u16) {
        if enabled == Some(true) {
            self.required |= bits;
        }
        if enabled != Some(false) {
            self.possible |= bits;
        }
    }

    // Intel SDM, CALL: only a supervisor caller pushes a frame on the new shadow stack.
    fn call(mode: Mode, dpl: Option<u8>, switch: Option<u8>) -> Self {
        let stacks = mode.shadow_stacks;
        let user = mode.cpl.map(|c| c == 3).or_else(|| match switch {
            None => dpl.map(|c| c == 3),
            Some(2) => Some(true),
            _ => None,
        });
        let source = |from_user| {
            let mut path = Self::default();
            let current = if from_user {
                stacks.user
            } else {
                stacks.supervisor
            };
            if let Some(level) = switch {
                if from_user {
                    path.enable(current, Self::SAVE_USER | Self::READ);
                } else {
                    path.enable(current, Self::READ | (Self::FRAME << level));
                }
                path.enable(stacks.supervisor, Self::WRITE | (Self::TOKEN << level));
            } else {
                path.enable(current, Self::READ | Self::WRITE | Self::CURRENT);
            }
            path
        };
        if let Some(user) = user {
            return source(user);
        }
        let mut result = source(false);
        result.include(false, source(true));
        result
    }
}

pub(super) const PL0_SSP: u32 = 0x6a4;

#[derive(Clone, Copy, Default)]
struct Stack {
    level: u8,
    bytes: u32,
    selector: u32,
    copied: Extent,
}

impl Stack {
    // Intel SDM, CALL, MORE-PRIVILEGE: TR selects the layout, not the gate.
    fn new(format: Bitness, level: u8, word: u8, parameters: Option<u8>) -> Self {
        let (start, len) = match format {
            Bitness::Bits16 => (level * 4 + 2, 4),
            Bitness::Bits32 => (level * 8 + 4, 6),
            Bitness::Bits64 => (level * 8 + 4, 8),
        };
        Self {
            level,
            bytes: ((1u32 << len) - 1) << start,
            selector: if format == Bitness::Bits64 {
                0
            } else {
                3 << (start + len - 2)
            },
            copied: if format == Bitness::Bits64 {
                Extent::default()
            } else {
                Extent {
                    min: word * (parameters.unwrap_or(0) & 31),
                    max: word * (parameters.unwrap_or(31) & 31),
                }
            },
        }
    }
}

impl Effects<'_> {
    pub(super) fn far_mode(self) -> Mode {
        let mut mode = self.mode;
        if mode.execution.is_none()
            && mode.code != Bitness::Bits64
            && (mode.tss == Some(Bitness::Bits64)
                || matches!(
                    self.transfer,
                    Transfer::Far(FarTarget::CallGate {
                        width: Some(Bitness::Bits64),
                        ..
                    })
                ))
        {
            mode.execution = Some(ExecutionMode::Compatibility);
        }
        mode
    }

    // A zero return word denotes a jump. All byte ranges describe normal completion.
    pub(super) fn far(self) -> Far {
        use Bitness::*;
        use FarTarget::*;
        let mode = self.far_mode();
        let word = match super::generated::stack_rule(self) {
            super::stack::StackRule::Far(bytes) => bytes.unsigned_abs() / 2,
            _ => 0,
        };
        let target = match self.transfer {
            Transfer::Far(target) => Some(target),
            _ => None,
        };
        let (width, code, parameters) = match target {
            Some(CallGate {
                width,
                code,
                parameters,
            }) => (width, code, parameters),
            _ => (None, None, None),
        };
        let dpl = match code {
            Some(GateCode::NonConforming { dpl }) => Some(dpl),
            _ => None,
        };
        let mut result = Far::default();
        let mut first = true;
        let mut path = |descriptor: u8,
                        indirect: bool,
                        task: bool,
                        size: u8,
                        stack: Option<Stack>| {
            let frame = if task || stack.is_some() { 0 } else { 2 * size };
            let switched = if stack.is_some() { 4 * size } else { 0 };
            let shadow =
                if descriptor != 0 && !task && word != 0 && mode.shadow_stacks != false.into() {
                    Shadow::call(mode, dpl, stack.map(|s| s.level))
                } else {
                    Shadow::default()
                };
            result.shadow.include(first, shadow);
            // A shadow frame saves the linear return address even for a 16-bit call.
            let full = shadow.effect(Shadow::RETURN);
            let ip = if mode.code == Bits64 { 8 } else { 4 };
            result
                .ip
                .include(first, size.max(full.min * ip), size.max(full.max * ip));
            let stack = stack.unwrap_or_default();
            let copied = stack.copied;
            result.parameters.include(first, copied.min, copied.max);
            result
                .switched
                .include(first, switched + copied.min, switched + copied.max);
            for (range, value) in [
                (&mut result.descriptor, descriptor),
                (&mut result.indirect, u8::from(indirect)),
                (&mut result.task, u8::from(task)),
                (&mut result.frame, frame),
                (&mut result.stack_descriptor, u8::from(stack.selector != 0)),
            ] {
                range.include(first, value, value);
            }
            result.tss = if first {
                stack.bytes
            } else {
                result.tss & stack.bytes
            };
            result.possible_tss |= stack.bytes;
            result.selectors |= stack.selector;
            first = false;
        };
        let real = mode.real_segments();
        if real == Some(true) || (real.is_none() && target.is_none()) {
            path(0, false, false, word, None);
        }
        if real == Some(true) {
            return result;
        }
        if matches!(target, None | Some(Code)) {
            path(8, false, false, word, None);
            if target == Some(Code) {
                return result;
            }
        }
        let ia32e =
            mode.execution_is(|m| matches!(m, ExecutionMode::Compatibility | ExecutionMode::Long));
        for format in [Bits16, Bits32, Bits64] {
            let long = format == Bits64;
            if mode.tss.is_some_and(|t| t != format) || ia32e == Some(!long) {
                continue;
            }
            if !long {
                for kind in [Tss, TaskGate] {
                    if target.is_none_or(|t| t == kind) {
                        path(8, kind == TaskGate, true, format.bits() / 8, None);
                    }
                }
            }
            if !matches!(target, None | Some(CallGate { .. })) || mode.fred_enabled() == Some(true)
            {
                continue;
            }
            let descriptor = if long { 16 } else { 8 };
            for gate in [Bits16, Bits32, Bits64] {
                if (gate == Bits64) != long || width.is_some_and(|w| w != gate) {
                    continue;
                }
                let size = if word == 0 { 0 } else { gate.bits() / 8 };
                if dpl.zip(mode.cpl).is_none_or(|(d, c)| d == c) {
                    path(descriptor, true, false, size, None);
                }
                if word == 0 || code == Some(GateCode::Conforming) {
                    continue;
                }
                for level in 0..3 {
                    if mode.cpl.is_some_and(|cpl| level >= cpl) || dpl.is_some_and(|d| d != level) {
                        continue;
                    }
                    let stack = Stack::new(format, level, size, parameters);
                    path(descriptor, true, false, size, Some(stack));
                }
            }
        }
        result
    }
}
