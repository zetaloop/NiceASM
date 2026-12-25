//! ETMv4 system register view (IHI 0064H.b, tables 7-1 and 7-5).
use crate::requirements::{Field, Requirement as R};
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum Width {
    Mask(u64),
    Address,
    Attributes(usize),
    Data,
    Context,
    Vmid,
    Broadcast,
    QFilter,
    IncludeExclude,
    StartStop,
    PeStartStop,
    SingleShot,
    PeInputs,
    ContextMask(usize),
    VmidMask(usize),
}
pub struct Trace {
    pub number: usize,
    pub name: String,
    pub width: Width,
    pub required: R,
}
impl Trace {
    pub fn selector(&self) -> usize {
        let n = self.number;
        0x8800 | (n & 0x380) | ((n & 15) << 3) | ((n >> 4) & 7)
    }
    pub fn allows(&self, write: bool) -> bool {
        match self.number {
            3 | 96..=101 | 120..=127 | 193 | 1006 | 1007 | 1010 => !write,
            192 => write,
            _ => true,
        }
    }
    pub fn optional(&self, write: bool) -> bool {
        matches!(self.number, 113..=119) || write && !matches!(self.number, 1 | 192 | 1000 | 1001)
    }
    pub fn width(&self, write: bool) -> Width {
        match (self.number, write) {
            (112, true) => Width::Mask(0xf0),
            (168..=175, true) => Width::Mask(1 << 31),
            _ => self.width,
        }
    }
    pub fn requirement(&self, write: bool) -> R {
        if !self.allows(write) {
            return R::default();
        }
        let req = if self.number == 13 && write {
            R::test("TRCIDR3", "SYNCPR", "==", 0)
        } else {
            self.required.clone()
        };
        R::feature("ETMV4").and(R::feature("TRC_SR")).and(req)
    }
}
pub fn registers() -> Vec<Trace> {
    use Width::*;
    let mut result = vec![];
    let mut add = |number, name: &str, width, required| {
        result.push(Trace {
            number,
            name: format!("TRC{name}"),
            width,
            required,
        })
    };
    let test = |n, field, op, v| R::test(&format!("TRCIDR{n}"), field, op, v);
    let count = |field, i| test(4, field, ">", i);
    let pair = |i| count("NUMACPAIRS", i);
    for (n, name, mask) in [
        (1, "PRGCTLR", 1),
        (3, "STATR", 3),
        (4, "CONFIGR", 0xffd8),
        (6, "AUXCTLR", 0xffffffff),
        (9, "EVENTCTL1R", 0x180f),
        (13, "SYNCPR", 31),
        (16, "TRACEIDR", 127),
        (32, "VICTLR", 0x7f0e9f),
        (112, "IMSPEC0", 255),
        (192, "OSLAR", 1),
        (193, "OSLSR", 11),
        (1000, "CLAIMSET", 255),
        (1001, "CLAIMCLR", 255),
        (1006, "AUTHSTATUS", 0xfff),
        (1007, "DEVARCH", 0xffffffff),
        (1010, "DEVID", 0),
    ] {
        add(n, name, Mask(mask), R::yes())
    }
    add(2, "PROCSELR", Mask(31), test(3, "NUMPROC", "!=", 0));
    add(
        8,
        "EVENTCTL0R",
        Mask(0x9f9f9f9f),
        test(1, "TRCARCHMIN", "<", 3).or(count("NUMRSPAIR", 0)),
    );
    add(11, "STALLCTLR", Mask(0x210f), test(3, "STALLCTL", "==", 1));
    add(12, "TSCTLR", Mask(0x9f), test(0, "TSSIZE", "!=", 0));
    add(14, "CCCTLR", Mask(0xfff), test(0, "TRCCCI", "==", 1));
    add(
        15,
        "BBCTLR",
        Broadcast,
        test(0, "TRCBB", "==", 1).and(pair(0)),
    );
    add(17, "QCTLR", QFilter, test(0, "QFILT", "==", 1));
    add(33, "VIIECTLR", IncludeExclude, pair(0));
    add(34, "VISSCTLR", StartStop, pair(0));
    add(35, "VIPCSSCTLR", PeStartStop, count("NUMPC", 0));
    // A-profile does not implement the ViewData stream.
    for (i, n) in ["VDCTLR", "VDSACCTLR", "VDARCCTLR"].iter().enumerate() {
        add(40 + i, n, Mask(0), R::default())
    }
    let seq = test(5, "NUMSEQSTATE", "!=", 0);
    for i in 0..3 {
        add(64 + i, &format!("SEQEVR{i}"), Mask(0x9f9f), seq.clone())
    }
    add(70, "SEQRSTEVR", Mask(0x9f), seq.clone());
    add(71, "SEQSTR", Mask(3), seq);
    add(
        72,
        "EXTINSELR",
        Mask(0xffffffff),
        test(5, "NUMEXTINSEL", ">", 0),
    );
    // ETMv4 TRCIDR5 differs from ETE at bit 31 (IHI 0064H.b §7.3.37).
    const REDFUNCNTR: Field = Field::Mask(1 << 31);
    for i in 0..4 {
        let n = test(5, "NUMCNTR", ">", i);
        add(80 + i, &format!("CNTRLDVR{i}"), Mask(65535), n.clone());
        let c = if i == 0 {
            n.and(R::test("TRCIDR5", REDFUNCNTR, "==", 0))
        } else {
            n
        };
        add(
            84 + i,
            &format!("CNTCTLR{i}"),
            Mask(if i % 2 == 0 { 0x19f9f } else { 0x39f9f }),
            c.clone(),
        );
        add(88 + i, &format!("CNTVR{i}"), Mask(65535), c)
    }
    for i in 0..6 {
        add(96 + i, &format!("IDR{}", i + 8), Mask(0xffffffff), R::yes())
    }
    for i in 1..8 {
        add(
            112 + i,
            &format!("IMSPEC{i}"),
            Mask(0xffffffff),
            R::resource(),
        )
    }
    for (i, m) in [
        0x3f8dfee0, 0xff000fff, 0xffffffff, 0xff7f3fff, 0xfffff1ff, 0xfeff0fff, 0, 0,
    ]
    .into_iter()
    .enumerate()
    {
        add(120 + i, &format!("IDR{i}"), Mask(m), R::yes())
    }
    for i in 2..32 {
        add(
            128 + i,
            &format!("RSCTLR{i}"),
            Mask(if i % 2 == 0 { 0x3fffff } else { 0x1fffff }),
            count("NUMRSPAIR", i / 2 - 1),
        )
    }
    for i in 0..8 {
        let ss = count("NUMSSCC", i);
        add(160 + i, &format!("SSCCR{i}"), SingleShot, ss.clone());
        add(168 + i, &format!("SSCSR{i}"), Mask(0x8000000f), ss.clone());
        add(
            176 + i,
            &format!("SSPCICR{i}"),
            PeInputs,
            ss.and(count("NUMPC", 0))
                .and(R::test(&format!("TRCSSCSR{i}"), "PC", "==", 1)),
        )
    }
    for i in 0..16 {
        add(256 + 2 * i, &format!("ACVR{i}"), Address, pair(i / 2));
        add(
            288 + 2 * i,
            &format!("ACATR{i}"),
            Attributes(i),
            pair(i / 2),
        )
    }
    for i in 0..8 {
        add(320 + 4 * i, &format!("DVCVR{i}"), Data, count("NUMDVC", i));
        add(352 + 4 * i, &format!("DVCMR{i}"), Data, count("NUMDVC", i));
        add(
            384 + 2 * i,
            &format!("CIDCVR{i}"),
            Context,
            count("NUMCIDC", i),
        );
        add(
            400 + 2 * i,
            &format!("VMIDCVR{i}"),
            Vmid,
            count("NUMVMIDC", i),
        )
    }
    for i in 0..2 {
        add(
            416 + i,
            &format!("CIDCCTLR{i}"),
            ContextMask(4 * i),
            test(2, "CIDSIZE", ">", 0).and(count("NUMCIDC", 4 * i)),
        );
        add(
            418 + i,
            &format!("VMIDCCTLR{i}"),
            VmidMask(4 * i),
            test(2, "VMIDSIZE", ">", 1).and(count("NUMVMIDC", 4 * i)),
        )
    }
    result
}
