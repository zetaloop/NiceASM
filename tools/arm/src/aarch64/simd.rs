use super::{encoding::Code, operand::Slot};

pub fn fixed(r: &Code) -> String {
    let f = r.form;
    let m = f.mnemonic;
    let g = f.group;
    if g == "asimdperm" {
        return format!(
            "{}({})",
            if m.starts_with("ZIP") {
                "Half"
            } else {
                "Alternate"
            },
            m.ends_with('2')
        );
    }
    if matches!(m, "BIF" | "BIT" | "BSL") {
        return format!("Select{{mask_dest:{},invert:{}}}", m == "BSL", m == "BIF");
    }
    if m == "EXT" {
        return "Extract".into();
    }
    let saturated = m.starts_with("SQ") || m.starts_with("UQ") || matches!(m, "SUQADD" | "USQADD");
    if m.ends_with("SHL") {
        return format!(
            "Shift{{signed:{},rounded:{},saturate:{saturated}}}",
            m.starts_with('S'),
            m.contains('R')
        );
    }
    let whole = "Whole";
    let mut inputs = ["None"; 4];
    for (i, k) in ["Rd", "Rn", "Rm", "Ra"].iter().enumerate().skip(1) {
        if f.has(k) {
            inputs[i] = whole
        }
    }
    if matches!(
        m,
        "AESD"
            | "AESE"
            | "SADALP"
            | "UADALP"
            | "SM4E"
            | "SUQADD"
            | "USQADD"
            | "SABA"
            | "UABA"
            | "MLA"
            | "MLS"
            | "SQRDMLAH"
            | "SQRDMLSH"
            | "SABAL"
            | "UABAL"
            | "SMLAL"
            | "UMLAL"
            | "SMLSL"
            | "UMLSL"
            | "SQDMLAL"
            | "SQDMLSL"
    ) || m.ends_with("DOT")
        || m.ends_with("MMLA")
        || g.starts_with("cryptosha") && m.starts_with("SHA") && m != "SHA1H"
        || m.starts_with("SM3") && m != "SM3SS1"
        || g == "asimdimm" && matches!(m, "BIC" | "ORR")
    {
        inputs[0] = whole
    }
    if g == "asimddiff" {
        if m.ends_with("HN") {
            inputs[0] = "Retain"
        } else {
            inputs[2] = "Half";
            if !m.ends_with('W') {
                inputs[1] = "Half"
            }
        }
    }
    if g == "asimdelem" && m.ends_with('L') && m != "MUL" || m == "SHLL" {
        inputs[1] = "Half"
    }
    match m {
        "XTN" => {
            inputs[0] = "Retain";
            inputs[1] = "Narrow"
        }
        "SQXTN" | "SQXTUN" | "UQXTN" if g == "asimdmisc" => inputs[0] = "Retain",
        "URECPE" | "URSQRTE" => inputs[1] = "Estimate",
        "SHA1SU0" | "SHA512H2" | "SHA512SU0" => inputs[1] = "Words(3)",
        "SHA1SU1" => inputs[1] = "Words(14)",
        "SHA256SU0" => inputs[1] = "Words(1)",
        "SHA256SU1" => {
            inputs[1] = "Words(14)";
            inputs[2] = "Words(13)"
        }
        "SM3PARTW1" => inputs[2] = "Words(14)",
        "SM3SS1" => inputs[1..].fill("Words(8)"),
        _ if m.starts_with("SM3TT") => inputs[1] = "Words(8)",
        _ => (),
    }
    format!("Read([Input::{}],{saturated})", inputs.join(",Input::"))
}
pub fn segment(r: &Code) -> String {
    let f = r.form;
    let g = f.group;
    let m = f.mnemonic;
    if g.starts_with("mortlach_") {
        if g.ends_with("qrshr") {
            return "GroupNarrow".into();
        }
        if m.ends_with("RSHL") {
            return format!("GroupShift({})", m.starts_with('S'));
        }
        let zip = matches!(m, "ZIP" | "UZP");
        let retain = !zip && !g.ends_with("wide_int") && !g.ends_with("narrow_int_cvrt");
        return format!("Group{{retain:{retain},zip:{zip}}}");
    }
    if g.starts_with("sve_crypto_binary_multi") {
        return "Key".into();
    }
    if matches!(m, "BSL" | "BSL1N" | "BSL2N" | "NBSL") {
        return "Blend".into();
    }
    if g.contains("_shift") && g != "sve_intx_shift_long" || g == "sve_intx_sra" {
        let sat = m.contains('Q');
        let signed = m.starts_with("ASR")
            || m.starts_with('S') && !matches!(m, "SLI" | "SRI" | "SHRNB" | "SHRNT");
        let rounded = m.contains("RSH") || m.contains("RSRA");
        let reverse = m.ends_with("LR") || matches!(m, "ASRR" | "LSRR");
        let shift = if g.ends_with("narrow") {
            format!("Narrow{{retain:{},saturate:{sat}}}", m.ends_with('T'))
        } else if g.ends_with("insert") {
            format!("Insert({})", m == "SLI")
        } else if g.ends_with("sat_round") {
            format!("Variable({sat})")
        } else if m == "ASRD" {
            "Divide".into()
        } else if m.contains("SHL") || m.starts_with("LSL") {
            format!("Left({sat})")
        } else {
            format!("Right({})", m.ends_with("SRA"))
        };
        return format!(
            "Scalable{{shift:Shift::{shift},signed:{signed},rounded:{rounded},reverse:{reverse}}}"
        );
    }
    let mut dst =
        if f.has("Zdn") || f.has("Zda") || f.has("Zdm") || matches!(m, "SCLAMP" | "UCLAMP") {
            "All"
        } else {
            "None"
        };
    let mut a = "All";
    let mut b = "All";
    let part = if m.ends_with('T') { "Odd" } else { "Even" };
    match g {
        "sve_intx_adc_long" => {
            dst = "Even";
            a = part;
            b = "Carry"
        }
        "sve_intx_clong" => {
            a = if m.ends_with("BT") { "Even" } else { "Odd" };
            b = part
        }
        "sve_intx_cons_arith_wide" => b = part,
        "sve_intx_shift_long" => a = part,
        "sve_intx_arith_narrow" | "sve_intx_extract_narrow" if m.ends_with('T') => dst = "Even",
        _ if matches!(m, "CMLA" | "SQRDCMLAH") => a = "Rotated",
        _ if matches!(m, "EORBT" | "EORTB") => {
            dst = part;
            a = if part == "Even" { "Odd" } else { "Even" };
            b = part
        }
        _ if m.ends_with("BT") || m.ends_with("TB") => {
            a = if part == "Even" { "Odd" } else { "Even" };
            b = part
        }
        _ if (m.ends_with("LB") || m.ends_with("LT")) && m != "HISTSEG" => {
            a = part;
            b = part
        }
        _ => (),
    }
    if g.ends_with("by_indexed_elem") {
        let bytes = |i: usize| {
            let Slot::Vector(v) = &r.slots[i] else {
                unreachable!()
            };
            v.elements[0].arrangement.unwrap().bytes
        };
        let count = if m.ends_with("DOT") {
            bytes(0) / bytes(1)
        } else if a == "Rotated" {
            2
        } else {
            1
        };
        return format!("Segment([Segment::{dst},Segment::{a},Segment::Indexed({count})])");
    }
    format!("Segment([Segment::{dst},Segment::{a},Segment::{b}])")
}
pub fn shift(r: &Code) -> String {
    let m = r.form.mnemonic;
    let scalar = r.form.group == "asisdshf";
    let total = if scalar { "width" } else { "64<<(word>>30&1)" };
    let wide = m.ends_with("HLL");
    let narrow = m.contains("SHRN") || m.contains("SHRUN");
    let right = m == "SRI" || m.ends_with("SRA") || m.contains("SHR");
    let sat = m.contains('Q');
    let rounded = m.contains("RSH") || m.contains("RSRA");
    let signed = m.starts_with('S') && m != "SRI";
    let source = if right {
        let first = if rounded {
            "amount-1"
        } else if signed && !narrow {
            "amount.min(width-1)"
        } else {
            "amount"
        };
        let end = if narrow {
            if sat { "2*width" } else { "amount+width" }
        } else if signed && rounded {
            " if amount==width{amount-1}else{width}"
        } else {
            "width"
        };
        let (step, span) = if narrow {
            ("2*width", if scalar { "2*width" } else { "128" })
        } else {
            ("width", total)
        };
        format!("lanes({first},{end},{step},{span})")
    } else if wide {
        "range(64*(word>>30&1),64)".into()
    } else if sat {
        format!("range(0,{total})")
    } else {
        format!("lanes(0,width-amount,width,{total})")
    };
    let dest = match m {
        "SRI" => format!("lanes(width-amount,width,width,{total})"),
        "SLI" => format!("lanes(0,amount,width,{total})"),
        _ if m.ends_with("SRA") => format!("range(0,{total})"),
        _ if narrow && !scalar => "range(0,64*(word>>30&1))".into(),
        _ => "default()".into(),
    };
    let qc = if !sat {
        "false"
    } else if m == "SQSHLU" || m == "SQSHRUN" || rounded {
        "true"
    } else if narrow {
        "amount<width"
    } else {
        "amount!=0"
    };
    let mut decl = String::new();
    if !wide && (m != "SQSHLU" || scalar) {
        decl = format!(
            "let imm=(word>>{})&127;let width=1u32<<imm.ilog2();",
            r.form.pos("immb")
        );
        if m != "SQSHLU" {
            decl.push_str(if right {
                "let amount=2*width-imm;"
            } else {
                "let amount=imm-width;"
            })
        }
    }
    format!("{{{decl}(Coverage::{dest},Coverage::{source},{qc})}}")
}
pub fn region(r: &Code) -> Option<String> {
    let m = r.form.mnemonic;
    let pred = matches!(&r.slots[0],Slot::Vector(v)if matches!(v.class,super::operand::Class::P));
    let hi = m.ends_with('2') || m.ends_with("HI");
    Some(match r.form.group {
        "sve_int_perm_dupq_i" => {
            "SegmentLane{index:source.index()?,element:source.arrangement()?}".into()
        }
        "sve_int_perm_dup_i" => {
            "VectorLane{index:source.index()?,element:source.arrangement()?}".into()
        }
        "sve_int_perm_reverse_p" => "PredicateBits{first:0,stride:1}".into(),
        "sve_int_perm_reverse_z" => "VectorTail{first:0}".into(),
        "sve_int_perm_binquads" if m.starts_with("ZIP") => format!(
            "Elements{{first:{},size:64,stride:128}}",
            if hi { 64 } else { 0 }
        ),
        "sve_int_perm_punpk"
        | "sve_int_perm_unpk"
        | "sve_int_perm_bin_perm_pp"
        | "sve_int_perm_bin_perm_zz"
        | "sve_int_perm_bin_long_perm_zz"
        | "sve_int_perm_binquads" => {
            let kind = if m.starts_with("ZIP") || m.contains("UNPK") {
                "VectorHalf{upper"
            } else {
                "Alternating{odd"
            };
            format!("{kind}:{hi},predicate:{pred},element:source.arrangement()?}}")
        }
        _ => return None,
    })
}
