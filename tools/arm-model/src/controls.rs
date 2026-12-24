use crate::model::{Floating, Operation};

use std::collections::BTreeSet;

#[derive(Default, PartialEq)]
pub struct Controls {
    pub kind: &'static str,
    pub read: BTreeSet<&'static str>,
    pub conditional: BTreeSet<&'static str>,
    pub status: BTreeSet<&'static str>,
}

impl Controls {
    fn exception(&mut self, enable: &'static str, cumulative: &'static str) {
        self.conditional.insert(enable);
        self.status.insert(cumulative);
    }
}

pub fn controls(op: &Floating, half_format: bool) -> Controls {
    use Operation::*;
    let mut c = Controls::default();
    let kind = op.operation;
    match kind {
        Suppressed | FromFixed => return c,
        Abs => {
            c.read.insert("AH");
            return c;
        }
        CompareTotal | CompareMagnitude => {
            c.kind = if kind == CompareTotal {
                "CompareTotal"
            } else {
                "CompareMagnitude"
            };
            return c;
        }
        FromFp8 | Fp8ToBfloat | ToFp8 => {
            c.kind = "Fixed";
            c.conditional.insert("AH");
            c.exception("IOE", "IOC");
            if kind != Fp8ToBfloat {
                c.exception("UFE", "UFC");
                c.exception("IXE", "IXC");
            }
            if kind == ToFp8 {
                c.exception("OFE", "OFC");
            }
            return c;
        }
        _ => {}
    }

    // BF16 inputs are unpacked as FP32. Only IEEE half uses FZ16.
    let half = half_format && !op.narrow && !op.bfloat;
    c.read.insert("AH");
    c.conditional.insert("DN");
    c.exception("IOE", "IOC");
    if half {
        c.read.insert("FZ16");
    } else {
        c.read.extend(["FZ", "FIZ"]);
        if kind != AbsoluteMax {
            c.exception("IDE", "IDC");
        }
    }
    c.kind = match kind {
        Reciprocal | Rsqrt | Exponent | ReciprocalStep => {
            if matches!(kind, Reciprocal | Rsqrt) {
                c.exception("DZE", "DZC");
            }
            if matches!(kind, Reciprocal | ReciprocalStep) {
                c.exception("OFE", "OFC");
                c.exception("IXE", "IXC");
                if kind == ReciprocalStep {
                    c.read.insert("RMode");
                    if half {
                        c.conditional.insert("UFE");
                    }
                } else {
                    c.conditional.insert("RMode");
                }
            }
            if kind == Exponent {
                c.read.remove("FZ16");
            }
            if kind == Reciprocal {
                "Reciprocal"
            } else {
                "Estimate"
            }
        }
        Add | Multiply | Divide | Widening | BfloatProduct | ToBfloat | Convert | ConvertSve => {
            let converting = matches!(kind, Convert | ConvertSve);
            if !converting || op.narrow {
                if !op.odd {
                    c.read.insert("RMode");
                }
                c.exception("UFE", "UFC");
                c.exception("OFE", "OFC");
                c.exception("IXE", "IXC");
            }
            if kind == Widening {
                c.read.insert("FZ16");
            }
            if kind == Divide {
                c.exception("DZE", "DZC");
            }
            if converting {
                c.read.remove("FZ16");
                if kind == Convert && half_format {
                    c.read.insert("AHP");
                }
            }
            match kind {
                Add | Widening => "Add",
                BfloatProduct => "BfloatProduct",
                ToBfloat => "ToBfloat",
                Convert | ConvertSve if !half_format => "Convert",
                Convert | ConvertSve if op.narrow => "ToHalf",
                Convert | ConvertSve => "FromHalf",
                _ => "Arithmetic",
            }
        }
        Sqrt => {
            c.read.insert("RMode");
            c.exception("IXE", "IXC");
            "Compare"
        }
        Compare | LogB | ToFixed | Round | RoundFixed => {
            if kind != Round {
                c.conditional.remove("DN");
            }
            if half {
                c.read.remove("AH");
                if kind == Round {
                    c.conditional.insert("AH");
                }
            }
            if op.rounding {
                c.read.insert("RMode");
            }
            if matches!(kind, ToFixed | RoundFixed) || op.inexact {
                c.exception("IXE", "IXC");
            }
            match kind {
                Round | RoundFixed => "Round",
                ToFixed => "ToFixed",
                _ => "Compare",
            }
        }
        Max | Number => {
            c.conditional.insert("UFE");
            if !half && kind == Number {
                c.exception("IXE", "IXC");
                c.status.insert("UFC");
            }
            if kind == Number { "Number" } else { "Extremum" }
        }
        AbsoluteMax => {
            c.read.clear();
            "Fixed"
        }
        Suppressed | FromFixed | Abs | CompareTotal | CompareMagnitude | FromFp8 | Fp8ToBfloat
        | ToFp8 => unreachable!(),
    };
    if op.atomic {
        c.kind = "Fixed";
        c.read.remove("AH");
        c.conditional.clear();
        c.status.clear();
    }
    c
}
