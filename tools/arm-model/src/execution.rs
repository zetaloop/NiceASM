use crate::{
    a64::Code, a64_slots::Slot, hardware, layout::Layouts, model::Form, output::Arms,
    requirements::Term,
};
use std::fmt::Write;
impl Code<'_> {
    pub fn fault(&self) -> bool {
        matches!(
            self.form.group,
            "compfault_regs" | "compfault_imm" | "testfault"
        ) || self.mnemonic == "FLT"
    }
    pub fn transition(&self) -> Option<&'static str> {
        Some(match self.mnemonic.as_str() {
            "TENTER" => "Enter",
            "TEXIT" => "Exit",
            "TCHANGEB" | "TCHANGEF" => {
                if self.form.has("imm7") {
                    "Immediate"
                } else {
                    "Register"
                }
            }
            _ => return None,
        })
    }
    fn entry(&self) -> bool {
        matches!(self.mnemonic.as_str(), "SVC" | "HVC" | "SMC" | "BRK")
    }
    pub fn gcs(&self) -> Option<&'static str> {
        match self.form.group {
            "branch_reg" | "branch_imm" | "miscbranch" if self.mnemonic.starts_with("BL") => {
                Some("Call")
            }
            "branch_reg" | "miscbranch" if self.mnemonic.starts_with("RET") => Some("Return"),
            _ => None,
        }
    }
    pub fn mops(&self) -> Option<(&'static str, &'static str)> {
        if !matches!(self.form.group, "memcms" | "memset_go") {
            return None;
        }
        let (n, kind) = [
            ("CPYF", "Cpyf"),
            ("CPY", "Cpy"),
            ("SETGO", "Setgo"),
            ("SETG", "Setg"),
            ("SET", "Set"),
        ]
        .into_iter()
        .find(|(n, _)| self.mnemonic.starts_with(n))
        .unwrap();
        let stage = match self.mnemonic.as_bytes()[n.len()] {
            b'P' => "Prologue",
            b'M' => "Main",
            b'E' => "Epilogue",
            _ => unreachable!(),
        };
        Some((kind, stage))
    }
    fn state(&self) -> Option<&'static str> {
        Some(match self.mnemonic.as_str() {
            "WFE" | "WFET" => "Wait",
            "SEV" => "Broadcast",
            "SEVL" => "Signal",
            "CLREX" => "Clear",
            "DRPS" => "DebugReturn",
            "ERET" | "ERETAA" | "ERETAB" | "TEXIT" => "Return",
            m if self.form.group.starts_with("ldstexcl") => {
                if m.starts_with("LD") {
                    "Load"
                } else {
                    "Store"
                }
            }
            _ => return None,
        })
    }
    fn barrier(&self) -> Option<&'static str> {
        Some(match self.mnemonic.as_str() {
            "ISB" | "DRPS" => "Fixed(B::Context)",
            "SB" => "Fixed(B::Speculation)",
            "DMB" => "Dmb",
            "DSB" if self.form.has("imm2") => "Nxs",
            "DSB" => "Dsb",
            "ESB" => "Fixed(B::Error)",
            "GCSB" => "Fixed(B::Gcs)",
            "CSDB" => "Fixed(B::Consumption)",
            "PSB" => "Fixed(B::Profiling)",
            "TSB" => "Fixed(B::Trace)",
            "DCPS1" | "DCPS2" | "DCPS3" => "Debug",
            "ERET" | "ERETAA" | "ERETAB" => "Return",
            "SYSL" => "System",
            _ if self.entry() => "Entry",
            _ if self.fault() => "Fault",
            _ if self.transition().is_some() => "Transition",
            _ => return None,
        })
    }
    fn flags(&self, layouts: &mut Layouts) -> Option<String> {
        let m = self.mnemonic.as_str();
        let g = self.form.group;
        Some(
            match m {
                "RMIF" => "F::masks(0,(inst.fields&15)as u8)",
                "CFINV" => "F::masks(2,2)",
                "AXFLAG" => "F::masks(7,15)",
                "XAFLAG" => "F::masks(6,15)",
                "SETF8" | "SETF16" => "F::masks(0,13)",
                "ADC" | "SBC" => "F::masks(2,0)",
                "ADCS" | "SBCS" => "F::masks(2,15)",
                "MRS" => "F::system(inst.fields,5,false)",
                "MSR" if g == "systemmove" => "F::system(inst.fields,5,true)",
                "CTERMEQ" | "CTERMNE" => {
                    return Some(format!("F::terminate({})", self.taken(layouts)));
                }
                "FLT" => "F::fault_condition(inst,taken)",
                _ if self.fault() => "F::save(taken)",
                _ if self.entry() || matches!(m, "HLT" | "TENTER") => "F::masks(15,0)",
                _ if matches!(g, "condcmp_imm" | "condcmp_reg" | "floatccmp") => {
                    "F::condition(inst,15)"
                }
                _ if matches!(g, "condbranch" | "condsel" | "floatsel") => "F::condition(inst,0)",
                "ADDS" | "ANDS" | "BICS" | "BRKAS" | "BRKBS" | "BRKNS" | "BRKPAS" | "BRKPBS"
                | "CMPEQ" | "CMPGE" | "CMPGT" | "CMPHI" | "CMPHS" | "CMPLE" | "CMPLO" | "CMPLS"
                | "CMPLT" | "CMPNE" | "DRPS" | "EORS" | "ERET" | "ERETAA" | "ERETAB" | "FCMP"
                | "FCMPE" | "FJCVTZS" | "MATCH" | "NANDS" | "NMATCH" | "NORS" | "ORNS" | "ORRS"
                | "PFIRST" | "PNEXT" | "PTEST" | "PTRUES" | "RDFFRS" | "SUBPS" | "SUBS"
                | "TEXIT" => "F::masks(0,15)",
                _ if m.starts_with("WHILE") || m.starts_with("RCW") || g == "floatcmp" => {
                    "F::masks(0,15)"
                }
                _ => return None,
            }
            .into(),
        )
    }
    fn taken(&self, layouts: &mut Layouts) -> String {
        let f = self.form;
        let m = f.mnemonic;
        if m == "FLT" || f.group == "condbranch" {
            return "input::condition(values,inst.condition().unwrap())".into();
        }
        if matches!(m, "PACIASP" | "PACIBSP") {
            return "None".into();
        }
        if matches!(m, "PACIA" | "PACIB") {
            return format!("(inst.fields&{0}!={0}).then_some(false)", f.mask("Rn"));
        }
        if !self.fault()
            && !f.group.starts_with("compbranch")
            && !matches!(f.group, "testbranch" | "sve_int_cterm")
        {
            return "Some(true)".into();
        }
        let i = usize::from(self.fault());
        let left = layouts.slot(&self.slots[i]);
        let right = layouts.slot(&self.slots[i + 1]);
        if matches!(f.group, "testbranch" | "testfault") {
            return format!(
                "input::test_bit(values,{left}.read(inst),{right}.read(inst),{})",
                m.ends_with("NZ")
            );
        }
        let right = if f.group == "compbranch" {
            "Operand::Immediate(0)".into()
        } else {
            format!("{right}.read(inst)")
        };
        let width = if f.has("H") {
            8 << f.fixed("H")
        } else if f.has("sf") && f.group != "compbranch" {
            32 << f.fixed("sf")
        } else {
            64
        };
        let cc = match &m[m.len() - 2..] {
            "EQ" | "BZ" => "Eq",
            "NE" | "NZ" => "Ne",
            "GE" => "Ge",
            "GT" => "Gt",
            "HI" => "Hi",
            "HS" => "Cs",
            "LO" => "Cc",
            "LT" => "Lt",
            _ => panic!("{}", f.name),
        };
        format!("input::compare(values,{left}.read(inst),{right},{width},Condition::{cc})")
    }
    fn pc(&self) -> Option<(Option<u32>, bool)> {
        let f = self.form;
        let m = f.mnemonic;
        if self.relative().is_some() {
            return Some((
                Some(if m == "ADRP" { 12 } else { 0 }),
                !matches!(f.group, "pcreladdr" | "loadlit" | "dp_1src_imm"),
            ));
        }
        if f.group == "branch_reg" && m != "DRPS" {
            return Some(((self.gcs() == Some("Call")).then_some(0), true));
        }
        if self.entry() || self.fault() || m == "TENTER" {
            return Some((Some(0), true));
        }
        matches!(
            m,
            "PACIA"
                | "PACIB"
                | "PACIASP"
                | "PACIBSP"
                | "PACIASPPC"
                | "PACIBSPPC"
                | "PACNBIASPPC"
                | "PACNBIBSPPC"
                | "HLT"
        )
        .then_some((Some(0), false))
    }
    fn choice(&self, layouts: &mut Layouts) -> Option<String> {
        let f = self.form;
        let g = f.group;
        let m = f.mnemonic;
        let mut val = |i: usize| format!("const{{{}}}.read(inst)", layouts.slot(&self.slots[i]));
        if matches!(g, "condsel" | "floatsel") || m == "SEL" {
            let order = if m == "SEL" {
                [0, 2, 3, 1]
            } else {
                [0, 1, 2, 3]
            };
            return Some(format!("Choice::new({})", order.map(val).join(",")));
        }
        let accumulate = g.starts_with("sve_int_bin_pred_arit")
            || g.starts_with("sve_intx_pred_arith_binary")
            || matches!(g, "sve_int_bin_pred_log" | "sve_int_bin_pred_div");
        let constant = matches!(g, "sve_int_dup_fpimm_pred" | "sve_int_dup_imm_pred");
        if !(accumulate
            || constant
            || matches!(
                g,
                "sve_int_movprfx_pred"
                    | "sve_int_perm_cpy_r"
                    | "sve_int_perm_cpy_v"
                    | "sve_int_perm_rev"
                    | "sve_int_perm_revd"
                    | "sve_int_un_pred_arit_0"
                    | "sve_int_un_pred_arit_1"
                    | "sve_intx_pred_arith_unary"
            ) && matches!(
                m,
                "ABS"
                    | "CLS"
                    | "CLZ"
                    | "CNOT"
                    | "CNT"
                    | "CPY"
                    | "MOVPRFX"
                    | "NEG"
                    | "NOT"
                    | "RBIT"
                    | "REVB"
                    | "REVD"
                    | "REVH"
                    | "REVW"
                    | "SQABS"
                    | "SQNEG"
            ))
        {
            return None;
        }
        let source = if constant {
            "None".into()
        } else {
            format!("Some({})", val(2))
        };
        Some(format!(
            "Choice::copy({},{},{source},{accumulate})",
            val(0),
            val(1)
        ))
    }
}
fn full_sve(f: &Form) -> bool {
    let m = f.mnemonic;
    let g = f.group;
    if g.starts_with("sve_mem_") {
        return match g {
            "sve_mem_ldqr_si" | "sve_mem_ldqr_ss" => m.starts_with("LD1RO"),
            "sve_mem_cst_si" | "sve_mem_cst_ss" => f.args.contains(&".Q"),
            "sve_mem_32b_fill" | "sve_mem_32b_pfill" | "sve_mem_cld_si" | "sve_mem_cld_ss"
            | "sve_mem_cldnt_si" | "sve_mem_cldnt_ss" | "sve_mem_cstnt_si" | "sve_mem_cstnt_ss"
            | "sve_mem_eld_si" | "sve_mem_eld_ss" | "sve_mem_eldq_si" | "sve_mem_eldq_ss"
            | "sve_mem_est_si" | "sve_mem_est_ss" | "sve_mem_estq_si" | "sve_mem_estq_ss"
            | "sve_mem_ld_dup" | "sve_mem_prfm_si" | "sve_mem_prfm_ss" | "sve_mem_pspill"
            | "sve_mem_spill" => false,
            _ => true,
        };
    }
    g == "sve_intx_lut6_8"
        || matches!(
            m,
            "ADDPT"
                | "ADR"
                | "BFMMLA"
                | "FADDA"
                | "FMMLA"
                | "FTMAD"
                | "FTSMUL"
                | "FTSSEL"
                | "HISTCNT"
                | "HISTSEG"
                | "MADPT"
                | "MATCH"
                | "MLAPT"
                | "NMATCH"
                | "RDFFR"
                | "RDFFRS"
                | "SETFFR"
                | "SM4E"
                | "SM4EKEY"
                | "SMMLA"
                | "SUBPT"
                | "UMMLA"
                | "USMMLA"
                | "WRFFR"
        )
}
fn execution(r: &Code, fp: bool) -> String {
    let f = r.form;
    let m = f.mnemonic;
    let g = f.group;
    let mut props = vec![];
    let mut flag = |key: &str| props.push(format!("{key}:true"));
    if matches!(m, "STGM" | "LDGM" | "STZGM") {
        flag("gm")
    }
    if matches!(
        m,
        "ERET" | "ERETAA" | "ERETAB" | "HVC" | "SMC" | "TENTER" | "TEXIT" | "DRPS"
    ) {
        flag("privileged")
    }
    if g != "memop" && !matches!(m, "FCMTL" | "FCMTLMG") && fp {
        flag("fpcr")
    }
    let mut normal = None;
    let mut restricted = None;
    if g.starts_with("sve_") || g.starts_with("mortlach_") {
        let (req, _) = hardware::requirements(r);
        let has = |feat: &str| {
            req.0
                .iter()
                .flatten()
                .any(|v| matches!(v,Term::Feature(name,true)if feat==name))
        };
        if r.slots.iter().any(|s| matches!(s, Slot::Matrix(_))) {
            flag("za");
            if f.args.iter().any(|s| s.starts_with("ZT0")) {
                flag("zt0")
            }
        }
        if has("SVE2P1")
            && has("SME2")
            && (g.starts_with("mortlach_")
                || matches!(
                    g,
                    "sve_int_ctr_to_mask"
                        | "sve_int_while_rr_pn"
                        | "sve_int_pcount_pn"
                        | "sve_int_pn_ptrue"
                ))
        {
            flag("sve");
            normal = Some("SVE2P1")
        } else if g.starts_with("mortlach_") {
            if !matches!(
                g,
                "mortlach_ctxt_ldst"
                    | "mortlach_zero"
                    | "mortlach_extract_zt"
                    | "mortlach_insert_zt"
                    | "mortlach_zero_zt"
                    | "mortlach_zt_ldst"
            ) {
                flag("streaming")
            }
        } else if !matches!(m, "ADDSPL" | "ADDSVL" | "RDSVL") {
            flag("sve");
            if full_sve(f) {
                flag("full")
            } else {
                for (base, feature) in [
                    ("SVE_AES", "SSVE_AES"),
                    ("SVE_AES2", "SSVE_AES"),
                    ("SVE_PMULL128", "SSVE_AES"),
                    ("SVE_BITPERM", "SSVE_BITPERM"),
                    ("SVE_B16B16", "SME2"),
                    ("SVE_BFSCALE", "SME2"),
                    ("SVE_PERM256", "SVE_PERM256"),
                    ("SSVE_FEXPA", "SSVE_FEXPA"),
                    ("SSVE_FP8FMA", "SSVE_FP8FMA"),
                    ("SSVE_FP8DOT2", "SSVE_FP8DOT2"),
                    ("SSVE_FP8DOT4", "SSVE_FP8DOT4"),
                ] {
                    if has(base) {
                        restricted = Some(feature);
                        if feature.starts_with("SSVE_FP8") {
                            normal = feature.strip_prefix("SSVE_")
                        }
                    }
                }
                if matches!(m, "COMPACT" | "EXPAND") {
                    restricted = Some("SME2P2")
                } else if m == "RAX1" {
                    restricted = Some("SME2P1")
                } else if has("SME2") && (has("FP8") || has("LUT") || has("FAMINMAX")) {
                    restricted = Some("SME2")
                }
            }
        }
    } else if g.starts_with("asim")
        || g.starts_with("asis")
        || g.starts_with("crypto")
        || g == "ldapstl_simd"
        || m == "FJCVTZS"
    {
        if matches!(m, "SMOV" | "UMOV") {
            props.push(format!(
                "full:!(inst.fields>>{}&31).is_power_of_two()",
                f.pos("imm5")
            ))
        } else if g.starts_with("asisdmisc")
            && (m.starts_with("FCVT") && m != "FCVTXN" || matches!(m, "SCVTF" | "UCVTF"))
        {
            restricted = Some("FPRCVT")
        } else if !matches!(
            g,
            "asisdmisc" | "asisdmiscfp16" | "asisdsame" | "asisdsamefp16"
        ) || !matches!(
            m,
            "FRECPE" | "FRECPX" | "FRSQRTE" | "FMULX" | "FRECPS" | "FRSQRTS"
        ) {
            flag("full")
        }
    }
    if let Some(n) = normal {
        props.push(format!("normal_requires:Some(Feature::{n})"))
    }
    if let Some(n) = restricted {
        props.push(format!("restricted_requires:Some(Feature::{n})"))
    }
    if let Some(rest) = m.strip_prefix("RCW") {
        let wide = matches!(g, "memop_128" | "rcwcomswappr");
        let soft = rest.starts_with('S') && !rest.starts_with("SET") && !rest.starts_with("SWP");
        let name = &rest[soft as usize..];
        let op = if name.starts_with("CAS") {
            "Cas"
        } else if name.starts_with("SET") {
            "Orr"
        } else if name.starts_with("CLR") {
            "Bic"
        } else {
            "Swp"
        };
        props.push(format!(
            "rcw:Some(Rcw{{operation:Operation::{op},wide:{wide},soft:{soft}}})"
        ))
    }
    if let Some(transfer) = r.transition() {
        props.push(format!(
            "transition:Some(super::effects::transition::Transition::{transfer})"
        ))
    }
    if let Some(gcs) = r.gcs() {
        props.push(format!("gcs:Some(super::effects::gcs::Gcs::{gcs})"))
    }
    if let Some((kind, stage)) = r.mops() {
        props.push(format!(
            "mops:Some(Mops{{kind:Kind::{kind},stage:Stage::{stage}}})"
        ))
    }
    props.join(",")
}
pub fn generate(
    rows: &[Code],
    layouts: &mut Layouts,
    facts: &mut [crate::plans::Facts],
) -> (String, String) {
    let mut state = Arms::default();
    let mut barrier = Arms::default();
    let mut flags = Arms::default();
    let mut control = Arms::default();
    let mut execution_rules = Arms::default();
    let mut faults = vec![];
    let mut choices = Arms::default();
    let mut bits = vec![0u64; rows.len().div_ceil(64)];
    for (i, r) in rows.iter().enumerate() {
        let name = &r.name;
        let info = &mut facts[i];
        let path = execution(r, info.product || info.floating.is_some());
        if !path.is_empty() {
            execution_rules.add(name, format!("Execution{{{path},..Execution::default()}}"))
        }
        if let Some(act) = r.state() {
            state.add(name, format!("Action::{act}"))
        }
        if let Some(act) = r.barrier() {
            barrier.add(name, format!("Action::{act}"))
        }
        if let Some(choice) = r.choice(layouts) {
            info.choice = true;
            choices.add(name, choice)
        }
        let nzcv = r.flags(layouts);
        if nzcv.is_some() || r.mops().is_some() {
            bits[i / 64] |= 1 << (i % 64)
        }
        info.control = r.pc().is_some() || r.mops().is_some() || nzcv.is_some() && !info.choice;
        if let Some((first, write)) = r.pc() {
            let rule = nzcv.as_deref().unwrap_or("F::default()");
            let taken = r.taken(layouts);
            control.add(name,format!("{{let taken={taken};Control{{flags:{rule},first:{first:?},write:{write},taken}}}}"));
        }
        if let Some(expr) = nzcv {
            if r.fault() {
                faults.push(format!("Code::{name}"));
                flags.add(name, format!("{{let taken={};{expr}}}", r.taken(layouts)))
            } else {
                flags.add(name, expr)
            }
        }
    }
    let mut out = format!("pub(super)static FLAG_CODES:[u64;{}]={bits:?};", bits.len());
    for (module, arms, imports) in [
        ("state", state, ""),
        ("barrier", barrier, "use super::BarrierKind as B;"),
    ] {
        write!(out,"pub(super)fn {module}(code:Code)->Option<super::effects::{module}::Action>{{use super::effects::{module}::Action;{imports}Some(match code{{{}_=>return None}})}}",arms.emit("Code")).unwrap()
    }
    write!(out,"pub(super)fn execution(inst:&Instruction)->super::effects::Execution{{use super::{{Feature,effects::{{Execution,rcw::{{Rcw,Operation}},mops::{{Mops,Kind,MopsStage as Stage}}}}}};match inst.code{{{}_=>Execution::default()}}}}pub(super)fn flag_effects(inst:&Instruction,values:&impl super::RegisterValues)->super::FlagEffects{{use super::{{Condition,FlagEffects as F,effects::input}};match inst.code{{{}_=>F::default()}}}}",execution_rules.emit("Code"),flags.emit("Code")).unwrap();
    let reg = format!(
        "use super::*;use crate::aarch64::{{Condition,FlagEffects as F,RegisterValues,effects::{{input,ranges::Control,select::Choice}}}};pub(in crate::aarch64)const LENGTHS:[u32;5]=[16,32,64,128,256];pub(in crate::aarch64)fn choice(inst:&Instruction)->Option<Choice>{{Some(match inst.code(){{{}_=>return None}})}}pub(in crate::aarch64)fn control(inst:&Instruction,values:&impl RegisterValues)->Control{{match inst.code(){{{}_=>Control{{flags:flag_effects(inst,values),..Control::default()}}}}}}pub(in crate::aarch64)fn fault(code:Code)->bool{{matches!(code,{})}}",
        choices.emit("Code"),
        control.emit("Code"),
        faults.join("|")
    );
    (out, reg)
}
