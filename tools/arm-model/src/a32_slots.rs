use crate::a32_vector as vector;
use crate::model::{Encoding, Form, Wire};
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Writeback {
    None,
    Pre,
    Post,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    Add,
    Sub,
    Bit(u32),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexShift {
    Arm,
    Thumb,
    Rrx,
    Fixed(u8),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Structure {
    Whole,
    Broadcast,
    Lane(u32),
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Address {
    Register(IndexShift, Direction),
    Immediate(Wire, u8, Direction),
    Indexed,
    Stack,
    Scaled(u8),
    Structure {
        mask: u32,
        alignments: Vec<(u32, u32)>,
        transfer: bool,
    },
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Slot {
    Reg(Wire),
    Fixed(&'static str),
    Imm(Wire, u8),
    Modified,
    Target,
    Base(&'static str),
    Vector(char, Wire),
    Vectors(char, Wire, Wire, u8),
    Lane(char, Wire, Wire),
    Structure(Structure, u32, u32),
    Memory(Address, Writeback),
    Constant(u32),
    Fraction(Wire, u32),
    Angle(Wire),
    Float(Wire),
    Byte(Wire),
    ByteMask(Wire),
    FlagsOrReg,
    System(bool),
    Fp(Wire),
    UserList(Wire),
    Registers(u32),
    ExceptionReturn,
    StackList(u8),
    Banked(Wire),
    Psr(u32, Option<u32>),
    Barrier(bool),
    It,
    Interrupts(u32),
    Endian(u32),
    Variable(u32, u32),
    RegShift(&'static str),
    Rotate(u32),
    FixedShift(&'static str, Wire),
    Shift(u32, Wire),
    Saturation(Wire, u8),
    Bits(Wire, u32, bool),
}
use Slot::*;
impl std::fmt::Display for Slot {
    fn fmt(&self, o: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        o.write_str("Slot::")?;
        match self {
            Target => o.write_str("Address"),
            Fixed(r) => write!(o, "Fixed(Register::{r})"),
            Base(b) => write!(o, "Base(Base::{b})"),
            Vector(k, w) => write!(o, "Vector(VReg::{k}0,&{w:?})"),
            Vectors(k, w, n, b) => write!(
                o,
                "Vectors{{base:VReg::{k}0,first:&{w:?},count:&{n:?},bias:{b}}}"
            ),
            Lane(k, r, i) => write!(o, "Lane(VReg::{k}0,&{r:?},&{i:?})"),
            Structure(s, n, i) => write!(o, "Structure(Structure::{s:?},{n},{i})"),
            Memory(a, w) => {
                o.write_str("Memory(AddressForm::")?;
                match a {
                    Address::Register(s, d) => {
                        write!(o, "Register(IndexShift::{s:?},Direction::{d:?})")
                    }
                    Address::Immediate(w, s, d) => {
                        write!(o, "Immediate(&{w:?},{s},Direction::{d:?})")
                    }
                    Address::Structure {
                        mask,
                        alignments,
                        transfer,
                    } => write!(
                        o,
                        "Structure{{mask:{mask},alignments:&{alignments:?},transfer:{transfer}}}"
                    ),
                    _ => write!(o, "{a:?}"),
                }?;
                write!(o, ",Writeback::{w:?})")
            }
            System(pair) => write!(
                o,
                "System(CP_FIELDS[{}],SysReg::{})",
                usize::from(*pair),
                if *pair { "PAIR" } else { "SINGLE" }
            ),
            Fp(w) => write!(o, "System(&{w:?},SysReg::FP)"),
            Bits(w, e, v) => write!(o, "Bits{{lsb:&{w:?},end:{e},width:{v}}}"),
            FixedShift(k, w) => write!(o, "FixedShift(ShiftKind::{k},&{w:?})"),
            RegShift(k) => write!(o, "RegShift(ShiftKind::{k})"),
            Reg(w) => write!(o, "Reg(&{w:?})"),
            Imm(w, s) => write!(o, "Imm(&{w:?},{s})"),
            Shift(k, w) => write!(o, "Shift({k},&{w:?})"),
            Saturation(w, b) => write!(o, "Saturation(&{w:?},{b})"),
            Fraction(w, n) => write!(o, "Fraction(&{w:?},{n})"),
            Banked(w) => write!(o, "Banked(&{w:?})"),
            UserList(w) => write!(o, "UserList(&{w:?})"),
            Angle(w) => write!(o, "Angle(&{w:?})"),
            Float(w) => write!(o, "Float(&{w:?})"),
            Byte(w) => write!(o, "Byte(&{w:?})"),
            ByteMask(w) => write!(o, "ByteMask(&{w:?})"),
            _ => write!(o, "{self:?}"),
        }
    }
}
pub fn writeback(f: &Form, e: &Encoding) -> Writeback {
    if matches!(f.group, "ldstreg" | "ldstxreg" | "ldstimm" | "ldstximm") && f.read(e, "P") == 0 {
        Writeback::Post
    } else if !e.mnemonic.starts_with("PL") && f.has("P") && f.has("W") && f.read(e, "W") == 1 {
        if f.read(e, "P") == 1 {
            Writeback::Pre
        } else {
            Writeback::Post
        }
    } else {
        Writeback::None
    }
}
fn structure(f: &Form, e: &mut Encoding) -> Vec<Slot> {
    let size: u32 = e.types[0].bits / 8;
    let n = (f.mnemonic.as_bytes()[3] - b'0') as u32;
    let mut mask = 0xf0 & !e.mask;
    let (kind, count, stride) = if f.has("align") {
        let count = match f.read(e, "itype") {
            0..=3 => 4,
            4..=6 => 3,
            7 => 1,
            8..=10 => 2,
            _ => unreachable!(),
        };
        (Structure::Whole, count, (1 << f.pos("itype")) & !e.mask)
    } else if f.has("T") {
        (Structure::Broadcast, n, 1 << f.pos("T"))
    } else {
        let lane = 5 + size.ilog2();
        mask &= (1 << lane) - 1;
        (
            Structure::Lane(lane),
            n,
            if size > 1 && n > 1 {
                1 << (lane - 1)
            } else {
                0
            },
        )
    };
    mask &= !stride;
    let mut align = vec![(0, 0)];
    if f.has("align") {
        for b in 1..=count.trailing_zeros() + 1 {
            align.push((b << 4, 4 << b));
        }
    } else if n == 4 && size == 4 {
        align.extend([(16, 8), (mask & !16 | if f.has("T") { 16 } else { 0 }, 16)]);
    } else if n != 3 && n * size > 1 {
        align.push((
            if !f.has("T") && n == 1 && size == 4 {
                48
            } else {
                16
            },
            n * size,
        ));
    }
    for bits in (16..=mask).step_by(16) {
        if bits & !mask == 0 && !align.iter().any(|&(b, _)| b == bits) {
            e.excluded.push((mask, bits))
        }
    }
    let transfer = f.read(e, "Rm") == 13;
    let wb = if f.read(e, "Rm") == 15 {
        Writeback::None
    } else {
        Writeback::Post
    };
    vec![
        Slot::Structure(kind, count, stride),
        Memory(
            Address::Structure {
                mask,
                alignments: align,
                transfer,
            },
            wb,
        ),
    ]
}
fn register(f: &Form, key: &str) -> Slot {
    Reg(f.wire(&[key]))
}
fn imm(f: &Form, keys: &[&str], shift: u8) -> Slot {
    Imm(f.wire(keys), shift)
}
fn memory(f: &Form, e: &Encoding) -> Slot {
    let direction = match f.selected(e, "U") {
        Some(0) => Direction::Sub,
        None if f.has("U") => Direction::Bit(f.pos("U")),
        _ => Direction::Add,
    };
    let kind = if f.has("Rm") {
        let shift = if f.has("imm5") {
            if e.mask & 0xfe0 == 0xfe0 {
                IndexShift::Rrx
            } else {
                IndexShift::Arm
            }
        } else if f.has("imm2") {
            IndexShift::Thumb
        } else {
            IndexShift::Fixed(u8::from(f.mnemonic == "TBH"))
        };
        Address::Register(shift, direction)
    } else {
        let scale = match f.group {
            "ldstsimdfp" | "simdfp_ldst" if f.read(e, "size") == 1 => 1,
            "ldstsimdfp" | "simdfp_ldst" | "ldstcp" | "cp_ldst" | "ldstex" | "ldstd_post"
            | "ldstd_pre" | "ldstd_imm" => 2,
            _ => 0,
        };
        Address::Immediate(f.wire(&f.imm()), scale, direction)
    };
    Memory(kind, writeback(f, e))
}
pub fn operands(f: &Form, e: &mut Encoding) -> Vec<Slot> {
    let m = e.mnemonic.as_str();
    let g = f.group;
    let reg = |key| register(f, key);
    let var = |key| f.has(key) && f.mask(key) & (e.mask | e.should) == 0;
    let literal = f.bindings.contains_key("label") || f.selected(e, "Rn") == Some(15);
    let address = || if literal { Target } else { memory(f, e) };
    let mut out = Vec::new();
    match g {
        "ldstv_ms" | "ldstv_ssone" | "ldv_ssall" | "asimldstms" | "asimldstss" | "asimldall" => {
            return structure(f, e);
        }
        "simd3reg_tbl" | "simd_tbl" => {
            return vec![
                Vector('D', f.wire(&["D", "Vd"])),
                Vectors('D', f.wire(&["N", "Vn"]), f.wire(&["len"]), 1),
                Vector('D', f.wire(&["M", "Vm"])),
            ];
        }
        "ldstsimdfp" | "simdfp_ldst" => {
            let kind = if f.read(e, "size") == 3 { 'D' } else { 'S' };
            let first = vector::reg(f, kind, 'd');
            if m.starts_with("VLDM")
                || m.starts_with("VSTM")
                || m.starts_with("FSTM")
                || m.starts_with("FLDM")
            {
                let base = if literal {
                    Target
                } else if f.read(e, "W") == 1 {
                    Base("Updated")
                } else {
                    Base("Register")
                };
                let count = if kind == 'D' {
                    vec![(1, 7)]
                } else {
                    f.wire(&["imm8"])
                };
                return vec![base, Vectors(kind, first, count, 0)];
            }
            return vec![Vector(kind, first), address()];
        }
        "movfpsr" | "fp_msr" => {
            let sys = Fp(f.wire(&["reg"]));
            return if m == "VMRS" {
                vec![FlagsOrReg, sys]
            } else {
                vec![sys, reg("Rt")]
            };
        }
        "ldstcp" | "cp_ldst" => {
            if f.read(e, "P") == 0 && f.read(e, "W") == 0 {
                let base = if literal {
                    Target
                } else {
                    Memory(
                        Address::Immediate(vec![], 0, Direction::Add),
                        Writeback::None,
                    )
                };
                return vec![base, imm(f, &["imm8"], 0)];
            }
            return vec![address()];
        }
        "movcpgp32" | "cp_mov32" | "movcpgp64" | "cp_mov64" => {
            out.push(if m == "MRC" { FlagsOrReg } else { reg("Rt") });
            let pair = f.has("Rt2");
            if pair {
                out.push(reg("Rt2"))
            }
            out.insert(
                if f.read(e, "L") == 0 { 0 } else { out.len() },
                System(pair),
            );
        }
        "ldstm" | "ldstexcept" => {
            if m.starts_with("SRS") {
                return vec![Base("Stack"), imm(f, &["mode"], 0)];
            }
            if f.args.contains(&"^") && e.value & 0x8000 == 0 {
                return vec![reg("Rn"), UserList(f.wire(&["register_list"]))];
            }
            out.push(Base("Register"));
            if f.args.contains(&"^") {
                out.push(ExceptionReturn)
            } else if f.has("register_list") && !m.starts_with("RFE") {
                out.push(Registers(65535 & !e.should))
            }
        }
        "ldstm16" => {
            return vec![
                Base(if m == "STM" { "Always" } else { "UnlessListed" }),
                Registers(255),
            ];
        }
        "pushpop16" => out.push(StackList(if m == "POP" { 15 } else { 14 })),
        "ldst16_sp" | "ldst16_imm" | "ldsth16_imm" | "ldst16_reg" => {
            let offset = if f.has("Rm") {
                Address::Indexed
            } else if !f.has("Rn") {
                Address::Stack
            } else {
                Address::Scaled(if m.ends_with('B') {
                    0
                } else if m.ends_with('H') {
                    1
                } else {
                    2
                })
            };
            return vec![reg("Rt"), Memory(offset, Writeback::None)];
        }
        "ldst_excl" | "ldstex" | "ldstex_bhd" | "ldastl" | "tblbr" | "preload_reg"
        | "preload_imm" | "lddlit" => {
            out.extend(
                ["Rd", "Rt", "Rt2"]
                    .into_iter()
                    .filter(|key| var(key))
                    .map(reg),
            );
            out.push(address());
        }
        _ if (g.starts_with("ldst") || g.starts_with("ldlit")) && f.width == 32 => {
            out.extend(["Rt", "Rt2"].into_iter().filter(|key| var(key)).map(reg));
            out.push(address());
        }
        _ if f.has("Vd") || f.has("Vm") || f.has("Vn") => return vector::operands(f, e),
        _ if matches!(m, "MRS" | "MSR") => {
            let target = if f.has("M1") {
                Banked(f.wire(&["R", "M", "M1"]))
            } else {
                Psr(f.pos("R"), (m == "MSR").then(|| f.pos("mask")))
            };
            return if m == "MRS" {
                vec![reg("Rd"), target]
            } else {
                vec![target, if f.has("imm12") { Modified } else { reg("Rn") }]
            };
        }
        "barriers" | "system" if var("option") => out.push(Barrier(m == "ISB")),
        "hints" | "movsr_hint_imm" | "dcps" if var("option") => out.push(imm(f, &["option"], 0)),
        "it16" => out.push(It),
        "cps" | "cps16" => {
            if m == "SETEND" {
                out.push(Endian(f.pos("E")))
            } else {
                if f.has("F") && e.should & f.mask("F") == 0 {
                    out.push(Interrupts(f.pos("F")))
                }
                if f.has("mode") && e.should & f.mask("mode") == 0 {
                    out.push(imm(f, &["mode"], 0))
                }
            }
        }
        "b_imm" | "b" | "b16" | "bcond" | "bcond16" | "bl" | "blx" | "cbznz16" => {
            if f.has("Rn") {
                out.push(reg("Rn"))
            }
            out.push(Target)
        }
        "setpan" | "setpan16" | "hlt16" | "bkpt16" | "except16" | "except" | "svc" | "udf" => {
            out.push(imm(f, &f.imm(), 0))
        }
        "dpint_immm" | "intdp2reg_imm" | "intdp1reg_imm" | "log2reg_imm" | "movw"
        | "dpint_imms" | "adjsp16" | "addpcsp16" | "ldlit16" | "addsub16_1l_imm"
        | "addsub16_2l_imm" => {
            out.extend(
                ["Rd", "Rdn", "Rt", "Rn"]
                    .into_iter()
                    .filter(|key| var(key))
                    .map(reg),
            );
            if m == "ADR" || g == "ldlit16" {
                out.push(Target)
            } else {
                let sp = matches!(g, "adjsp16" | "addpcsp16");
                if sp || f.selected(e, "Rn") == Some(13) {
                    out.push(Fixed("SP"))
                }
                if matches!(
                    g,
                    "dpint_immm" | "intdp2reg_imm" | "intdp1reg_imm" | "log2reg_imm"
                ) {
                    out.push(Modified)
                } else {
                    let keys: Vec<_> = ["imm4", "i", "imm3", "imm8", "imm12", "imm7"]
                        .into_iter()
                        .filter(|k| f.has(k))
                        .collect();
                    out.push(imm(f, &keys, if sp { 2 } else { 0 }))
                }
            }
        }
        "eret" if m == "SUBS" => return vec![Fixed("PC"), reg("Rn"), imm(f, &["imm8"], 0)],
        _ => {
            for &a in &f.args {
                let slot = match a {
                    "rm_choice" => reg("Rm"),
                    "SP" => Fixed("SP"),
                    "Rs" if f.has("stype") => Variable(f.pos("stype"), f.pos("Rs")),
                    "Rs" => RegShift(
                        f.args
                            .iter()
                            .find_map(|s| match *s {
                                "ASR" => Some("Asr"),
                                "LSR" => Some("Lsr"),
                                "LSL" => Some("Lsl"),
                                "ROR" => Some("Ror"),
                                _ => None,
                            })
                            .unwrap(),
                    ),
                    a if a.starts_with('R') && f.has(a) => {
                        if a == "Rdm" && f.has("DM") {
                            Reg(f.wire(&["DM", "Rdm"]))
                        } else {
                            Reg(f.bound(a))
                        }
                    }
                    "0" => imm(f, &[], 0),
                    _ => continue,
                };
                if !out.contains(&slot) {
                    out.push(slot)
                }
            }
            if f.has("sat_imm") {
                out.insert(
                    1,
                    Saturation(f.wire(&["sat_imm"]), u8::from(m.starts_with('S'))),
                )
            }
            let amount = || {
                if f.has("imm5") {
                    f.wire(&["imm5"])
                } else {
                    f.wire(&["imm3", "imm2"])
                }
            };
            if f.has("msb") || f.has("widthm1") {
                let width = f.has("widthm1");
                let end = f.pos(if width { "widthm1" } else { "msb" });
                let lsb = if f.has("lsb") {
                    f.wire(&["lsb"])
                } else {
                    amount()
                };
                out.push(Bits(lsb, end, width))
            } else if f.has("rotate") {
                out.push(Rotate(f.pos("rotate")))
            } else if f.has("imm5") || (g == "dpint_shiftr" || var("imm3")) && f.has("imm2") {
                if f.has("sh") || f.has("tb") {
                    let k = if f.read(e, if f.has("sh") { "sh" } else { "tb" }) == 1 {
                        "Asr"
                    } else {
                        "Lsl"
                    };
                    out.push(FixedShift(k, amount()))
                } else {
                    out.push(Shift(
                        f.fields
                            .get("stype")
                            .map_or(if g == "shift16_imm" { 11 } else { 4 }, |x| x.start.into()),
                        amount(),
                    ))
                }
            }
        }
    }
    out
}
