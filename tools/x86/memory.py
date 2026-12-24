from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import leaves
from .effects import ACCESS, SAVE, effect_ids, mask_width, shadow_path
from .encoding import Encodings

if TYPE_CHECKING:
    from .forms import Definition


def generate(
    agi: Any,
    enc: Encodings,
    variants: dict,
    specs: dict,
    codes: dict[str, Definition],
    names: list[str],
    checks: dict[str, str],
    output: Path,
) -> dict[tuple[int, int, int], tuple[str, int | None]]:
    widths = {
        w.name.lower(): tuple(int(v) // 8 for v in w.widths) for w in agi.widths_list
    }
    plans: dict[tuple, int] = {(): 0}
    predicates = {}
    cases = defaultdict(dict)

    def describe(p: Any, mode: int, eosz: int, name: str) -> tuple[tuple, tuple]:
        r = p.ii
        op = r.iclass.removesuffix("_LOCK")
        attrs = set(r.attributes or ())
        args = specs[r.inum]
        mem = next((j for j, x in enumerate(args) if x.name in {"MEM0", "AGEN"}), None)
        repeat = r.inum in enc.repeated
        d = codes[name]
        uses: list[tuple[str, str, str, str, tuple[str, ...]]] = []

        def add(
            loc: str,
            action: str,
            extent: str | int,
            space: str = "Linear",
            *,
            when: tuple[str, ...] = (),
        ) -> int:
            size = f"Bytes({extent})" if isinstance(extent, int) else extent
            uses.append((loc, ACCESS[action], size, space, when))
            return len(uses) - 1

        def dependent(source: int, action: str, extent: str | int) -> int:
            return add(f"FromRead({source})", action, extent, when=uses[source][4])

        def elements(mask: str, elem: int, count: int, layout: str) -> str:
            if not elem or not count:
                raise ValueError(f"Empty masked extent: {name}")
            return f"Elements(P::{mask},{elem},{count},M::{layout})"

        def explicit(slot: int) -> None:
            o = args[slot]
            if (
                o.name == "AGEN"
                or "NOP" in attrs
                or ("PREFETCH" in attrs and not attrs & {"GATHER", "SCATTER"})
                or o.oc2 == "mprefetch"
                or op in {"UD0", "UD1", "CLDEMOTE", "INVLPG"}
            ):
                return
            f = d.operands[slot].memory or d.operands[slot]
            size, elem = f.bits // 8, f.element_bits // 8
            loc, act, extent = f"Operand({slot})", o.rw, "Operand"
            predicate = None
            slot_mask = None
            if "INDEX_REG_IS_POINTER" in attrs:
                word = 8 if mode == 2 else 4
                first = add(f"Bounds({slot})", "r", word)
                dependent(first, "cw" if act == "w" else "cr", 3 * word)
                return
            if op in {"CMPXCHG", "CMPXCHG8B", "CMPXCHG16B"}:
                act = "rw"
            elif op in {"LWPINS", "LWPVAL"}:
                act = "cr"
            elif op.startswith("CFCMOV"):
                act = "cr" if act == "r" else "cw"
                predicate = "Conditional"
            elif op in {"BT", "BTS", "BTR", "BTC"} and args[1].name.startswith("REG"):
                loc = f"BitString({slot},1,{size})"
            elif o.oc2 == "ptr" and any(x.oc2 == "tv" for x in args):
                tile = next(j for j, x in enumerate(args) if x.oc2 == "tv")
                extent = f"Tile({tile})"
            elif o.oc2 == "mxsave":
                mask = SAVE[op.removesuffix("64")][0]
                extent = f"ExtendedState(C::{mask})"
            elif o.oc2 == "mfpxenv":
                extent = "Within(512)"
            elif attrs & {"GATHER", "SCATTER"} or (
                "MASKOP" in attrs and "MASKOP_EVEX" not in attrs
            ):
                mask = "Opmask"
                if "MASKOP_EVEX" not in attrs:
                    (slot_mask,) = (
                        j
                        for j, x in enumerate(args)
                        if (x.lookupfn_name or "").endswith("_N")
                    )
                    mask = f"Operand({slot_mask})"
                if attrs & {"GATHER", "SCATTER"}:
                    predicate = elements(mask, size, mask_width(p, d), "Indexed")
                else:
                    predicate = elements(mask, elem, size // elem, "Lanes")
            elif "MASKOP_EVEX" in attrs:
                lanes = mask_width(p, d)
                if "MASK_VARIABLE_MEMOP" in attrs:
                    predicate = elements("Opmask", elem, lanes, "Packed")
                elif (
                    elem
                    and (
                        act == "w"
                        or op
                        in {
                            "VMOVDQA32",
                            "VMOVDQA64",
                            "VMOVDQU8",
                            "VMOVDQU16",
                            "VMOVDQU32",
                            "VMOVDQU64",
                            "VMOVAPS",
                            "VMOVAPD",
                            "VMOVUPS",
                            "VMOVUPD",
                        }
                    )
                    and size >= elem
                ):
                    predicate = elements("Opmask", elem, lanes, "Lanes")
                elif "MEMORY_FAULT_SUPPRESSION" in attrs:
                    predicate = f"Predicated({lanes})"
            if predicate:
                predicates[r.inum, mode, eosz] = predicate, slot_mask
            if "PREFETCH" not in attrs:
                add(loc, act, predicate or extent)

        def hidden(o: Any) -> None:
            b = next(x for x in r.operands if x.name == "BASE" + o.name[-1])
            base = b.lookupfn_name
            width = widths[o.oc2.lower()][eosz]
            if base == "SrSP":
                if op in {
                    "IRET",
                    "IRETD",
                    "IRETQ",
                    "CALL_FAR",
                    "RET_FAR",
                    "ERETS",
                    "ERETU",
                    "UIRET",
                }:
                    return
                if op == "ENTER":
                    add(f"Frame({-width})", "r", f"EnterFrame({width})")
                    add(f"Stack({-width})", "w", f"EnterStack({width})")
                elif op in {"POPA", "POPAD"}:
                    word = width // 8
                    add("Stack(0)", "r", f"Sequence({word},3,{word})")
                    add(f"Stack({4 * word})", "r", f"Sequence({word},4,{word})")
                elif op in {"PUSHA", "PUSHAD", "PUSH2", "PUSH2P", "POP2", "POP2P"}:
                    count = 8 if op in {"PUSHA", "PUSHAD"} else 2
                    word = width // count
                    push = op.startswith("PUSH")
                    add(
                        f"Stack({-word if push else 0})",
                        o.rw,
                        f"Sequence({word},{count},{-word if push else word})",
                    )
                else:
                    push = "STACKPUSH" + o.name[-1] in attrs
                    extent = (
                        "Within(4)"
                        if push
                        and width == 4
                        and any(
                            x.bits
                            in {
                                "XED_REG_CS",
                                "XED_REG_DS",
                                "XED_REG_ES",
                                "XED_REG_SS",
                                "XED_REG_FS",
                                "XED_REG_GS",
                            }
                            for x in args
                            if x.type == "reg"
                        )
                        else width
                    )
                    add(f"Stack({-width if push else 0})", o.rw, extent)
                return
            if base == "ArBP":
                add("Frame(0)", o.rw, width)
            elif base == "ArBX":
                add("Xlat", o.rw, width)
            elif base == "A_GPR_R":
                add(
                    f"Destination({next(j for j, x in enumerate(args) if x.lookupfn_name == base)},R::ES)",
                    o.rw,
                    width,
                )
            else:
                reg = {"ArSI": "SI", "ArDI": "DI", "ArCX": "CX"}[base]
                seg = next(x for x in r.operands if x.name == "SEG" + o.name[-1])
                seg = (
                    "ES"
                    if (seg.lookupfn_name or "").startswith("FINAL_ESEG")
                    or seg.bits == "XED_REG_ES"
                    else "DS"
                )
                loc = f"String(R::{reg},R::{seg})"
                if r.category == "VIA_PADLOCK":
                    if op.startswith("REP_XCRYPT"):
                        add(loc, "cr" if reg == "SI" else "cw", "Counted(16)")
                    elif op == "SM4":
                        add(loc, o.rw, "Cipher")
                    elif op.startswith("REP_XSHA") or op == "SM3":
                        if reg == "SI":
                            add(loc, "cr", "Message")
                        else:
                            size = {"PHE2": 64, "CCS": 32}.get(r.extension, 128)
                            add(loc, "cr", f"Digest({size})")
                            add(loc, "cw", f"Digest({size})")
                    elif op == "REP_MONTMUL":
                        ctx = add(loc, "r", width)
                        dependent(ctx, "cr", "Dynamic")
                        dependent(ctx, "cw", "Dynamic")
                    elif op == "XSTORE":
                        add(loc, "cw", "Within(16)")
                    elif op in {"REP_XSTORE", "REP_XRNG2"}:
                        add(loc, "cw", "Random")
                        if op == "REP_XSTORE":
                            add(loc, "cw", "RandomTail")
                    else:
                        raise ValueError(f"Unknown PadLock transfer: {op}")
                elif "MASKOP" in attrs:
                    predicate = elements("Operand(1)", 1, width, "Lanes")
                    predicates[r.inum, mode, eosz] = predicate, 1
                    add(loc, o.rw, predicate)
                elif repeat:
                    condition = (
                        "Some(Condition::Equal)"
                        if op.startswith("REPE_")
                        else "Some(Condition::NotEqual)"
                        if op.startswith("REPNE_")
                        else "None"
                    )
                    add(loc, o.rw, f"String({width},{condition})")
                else:
                    add(loc, o.rw, width)

        def descriptor(slot: int, size: str | int = 8) -> int:
            loc = "FromRead(0)" if slot == mem else f"Descriptor({slot})"
            return add(loc, "cr", size, when=("Descriptors",))

        def fred_frame(vector: int | None) -> None:
            # Intel SDM vol. 3A, FRED event delivery: ring 3 enters stack level zero.
            vec = "None" if vector is None else f"Some({vector})"
            act = "cw" if op == "INTO" else "w"
            add("Msr(0x1cc,-64)", act, 64, when=("Fred(true)", "User(true)"))
            kernel = ("Fred(true)", "User(false)")
            add(f"FredStack({vec},-64,false)", act, 64, when=kernel)
            for off, n in [(-4, 4), (-24, 24)]:
                add(
                    f"FredStack({vec},{off},true)",
                    act,
                    n,
                    when=(*kernel, "SupervisorShadow"),
                )

        def transfers() -> None:
            long = mode == 2
            word = 1 << eosz
            shadow = 8 if long else 4
            if op in {"CALL_NEAR", "RET_NEAR"}:
                add(
                    f"Register(R::SSP,{-shadow if op == 'CALL_NEAR' else 0})",
                    "w" if op == "CALL_NEAR" else "r",
                    shadow,
                    when=shadow_path(r, mode, eosz),
                )
            elif op in {"CALL_FAR", "JMP_FAR"}:
                add("Far", "r", "Dynamic")
            elif op in {"RET_FAR", "IRET", "IRETD", "IRETQ"}:
                base = 2 if op == "RET_FAR" else 5 if long else 3
                frame = add("Stack(0)", "r", base * word)
                protected = (
                    ("RealSegments(false)",) if op == "RET_FAR" else ("Descriptors",)
                )
                add(f"FromRead({frame})", "cr", 8, when=protected)
                if op == "RET_FAR" or not long:
                    add(f"Stack({base * word})", "cr", "Dynamic", when=protected)
                add(
                    "Register(R::SSP,0)",
                    "cr",
                    "Within(24)",
                    when=(*protected, "Shadow") if op == "RET_FAR" else ("Shadow",),
                )
            elif op in {"INT", "INT1", "INT3", "INTO"}:
                vector = {
                    "INT": "None",
                    "INT1": "Some(1)",
                    "INT3": "Some(3)",
                    "INTO": "Some(4)",
                }[op]
                conditional = op == "INTO"
                rd = "cr" if conditional else "r"
                wr = "cw" if conditional else "w"
                if not long:
                    add(f"InterruptGate({vector},4)", rd, 4, when=("Real",))
                    add("Stack(-6)", wr, 6, when=("Real",))
                    if op == "INT":
                        io = add("TaskMap", "cr", 2, when=("Virtual8086",))
                        dependent(io, "cr", 1)
                        add("VirtualVector", "cr", 4, when=("Virtual8086",))
                        add("Stack(-6)", "cw", 6, when=("Virtual8086",))
                for ia32e, domain in (
                    (False, f"ProtectedIdt({str(op == 'INT').lower()})"),
                    (True, "LongIdt"),
                ):
                    if long and not ia32e:
                        continue
                    width = 16 if ia32e else 8
                    gate = add(
                        f"InterruptGate({vector},{width})", rd, width, when=(domain,)
                    )
                    desc = dependent(gate, "cr", 8)
                    task = dependent(desc, "cr", 8 if ia32e else "Dynamic")
                    dependent(task, "cw", 40 if ia32e else "Dynamic")
                    if ia32e:
                        add("AlignedStack(16,-40)", "cw", 40, when=(domain,))
                    else:
                        add("Stack(-6)", "cw", 6, when=(domain,))
                        add("Stack(-12)", "cw", 12, when=(domain,))
                    add(
                        "Register(R::SSP,-24)",
                        "cw",
                        "Within(24)",
                        when=(domain, "Shadow"),
                    )
                fred_frame({"INT1": 1, "INT3": 3, "INTO": 4}.get(op))
            elif op in {"SYSCALL", "SYSENTER"}:
                fred_frame(None)
            elif op in {"UIRET", "ERETS", "ERETU"}:
                if op == "UIRET":
                    add("Stack(0)", "r", 24)
                    add("Register(R::SSP,0)", "r", 8, when=("Shadow",))
                else:
                    add("Stack(8)", "r", 40)
                    if op == "ERETS":
                        add("Register(R::SSP,0)", "r", 24, when=("SupervisorShadow",))

        operands = [x for x in r.operands if x.name.startswith("MEM")]
        if op in {"POP", "POPP"} or r.category == "STRINGOP":
            operands.sort(key=lambda x: x.rw not in {"r", "cr"})
        for o in operands:
            if o in args:
                explicit(args.index(o))
            else:
                hidden(o)
        if op in {"ENQCMD", "ENQCMDS"}:
            add("Destination(0,R::ES)", "cw", 64)
        elif op == "SM4":
            add("String(R::BX,R::ES)", "r", "Cipher")
            add("String(R::DX,R::ES)", "r", "Cipher")
            add("String(R::DX,R::ES)", "cw", "Cipher")
        elif r.extension == "RSA":
            for reg in ("AX", "BX", "DX"):
                add(f"String(R::{reg},R::ES)", "r", "Integer")
            add("String(R::SI,R::ES)", "rw", "Dynamic")
            add("String(R::DI,R::ES)", "w", "Integer")
        elif op.startswith("REP_XCRYPT"):
            # VIA PadLock Programming Guide, ACE: saved keys, control word and optional unaligned scratch.
            add("String(R::DX,R::ES)", "cr", "Within(128)")
            add("String(R::DX,R::ES)", "cw", "Within(128)")
            add("String(R::BX,R::ES)", "cr", "Dynamic")
            if op != "REP_XCRYPTECB":
                add("String(R::AX,R::ES)", "cr", 16)
                add("String(R::AX,R::ES)", "cw", 16)
        elif op in {"LLWPCB", "SLWPCB", "LWPINS", "LWPVAL"}:
            if op in {"LWPINS", "LWPVAL"}:
                add("Msr(0xc0000106,0)", "cr", "Dynamic")
            add("Msr(0xc0000106,0)", "cw", "Dynamic")
            if op == "LLWPCB":
                add("Destination(0,R::DS)", "cr", "Dynamic")
                add("Destination(0,R::DS)", "cw", "Dynamic")
            # AMD APM vol. 2, LWP: the active ring pointer is cached in component 62.
            add("FromState(S::Component(62))", "cw", "Dynamic")
        elif op in {"VMPTRLD", "VMXON", "VMCLEAR"}:
            if op == "VMCLEAR":
                add("FromRead(0)", "cw", "Within(4096)", "Physical")
            else:
                add("FromRead(0)", "cr", 4, "Physical")
        elif op in {"VMLOAD", "VMSAVE", "VMRUN"}:
            add(
                "String(R::AX,R::INVALID)",
                "w" if op == "VMSAVE" else "r",
                "Within(4096)",
                "Physical",
            )
            if op == "VMRUN":
                add("Msr(0xc0010117,0)", "cw", "Within(4096)", "Physical")
        elif op == "PBNDKB":
            add("Register(R::RBX,0)", "r", 256)
            add("Register(R::RCX,0)", "cw", 256)
        elif op == "SENDUIPI":
            target = add("InterruptTarget(0)", "r", 16)
            dependent(target, "cr", 16)
            dependent(target, "cw", 16)
        elif op == "CLZERO":
            add("String(R::AX,R::DS)", "w", "CacheLine")
        elif op == "SAVEPREVSSP":
            token = add("Register(R::SSP,0)", "r", 8)
            if mode != 2:
                add("Register(R::SSP,8)", "cr", 4)
            dependent(token, "cw", 4)
            dependent(token, "cw", 8)
        elif op == "SETSSBSY":
            add("Msr(0x6a4,0)", "rw", 8)
        elif op in {"INCSSPD", "INCSSPQ"}:
            word = 4 if op == "INCSSPD" else 8
            add("Register(R::SSP,0)", "r", word)
            add(f"ShadowEnd({word})", "cr", word)
        elif op in {"RDMSRLIST", "WRMSRLIST"}:
            extent = elements("Register(R::RCX)", 8, 64, "Lanes")
            add("Register(R::RSI,0)", "cr", extent)
            add("Register(R::RDI,0)", "cw" if op == "RDMSRLIST" else "cr", extent)
        elif op in {
            "LAR",
            "LSL",
            "VERR",
            "VERW",
            "LLDT",
            "LTR",
            "LDS",
            "LES",
            "LFS",
            "LGS",
            "LSS",
            "LKGS",
        }:
            n = len(args) - 1
            selector = descriptor(n, "Within(16)" if mode == 2 else 8)
            if op == "LTR":
                loc, _, size, space, when = uses[selector]
                add(loc, "cw", size, space, when=when)
        transfers()
        (prefix,) = p.constraints["REP"] if repeat else (0,)
        if r.isa_set == "MPX":
            uses = [
                (loc, a, size, space, (*when, "Mpx"))
                for loc, a, size, space, when in uses
            ]
        return (mode, int(mem is not None), prefix), tuple(uses)

    def leaf_plan(op: str, mode: int) -> str:
        def encode(group, possible):
            terms: dict[tuple, int] = {}
            for leaf in group:
                indices = {}
                for n, m in enumerate(leaf.memory):
                    if isinstance(m.source, int):
                        loc = f"FromRead({indices[m.source]})"
                    elif m.source == "Enclave":
                        loc = "FromState(S::Enclave)"
                    elif op == "SM2":
                        loc = f"String(R::{m.source},R::ES)"
                    else:
                        seg = (
                            "INVALID"
                            if m.space == "Physical"
                            or op == "SEAMOPS"
                            or (op == "PCONFIG" and leaf.selector)
                            else "DS"
                        )
                        loc = f"Pointer(R::{leaves.register(m.source, mode)},R::{seg})"
                    actions = (
                        ("cr", "cw") if possible and m.action == "rw" else (m.action,)
                    )
                    for action in actions:
                        a = ACCESS[
                            {"r": "cr", "w": "cw"}.get(action, action)
                            if possible
                            else action
                        ]
                        s = (
                            f"Bytes({m.extent})"
                            if isinstance(m.extent, int)
                            else m.extent
                        )
                        idx = terms.setdefault((loc, a, s, m.space, ()), len(terms))
                        indices.setdefault(n, idx)
            if op == "SM2" and possible:
                # One pointer can denote objects of different sizes across operations.
                spans = {}
                for loc, action, size, _, _ in terms:
                    key = loc, action
                    if spans.setdefault(key, size) != size:
                        spans[key] = "Dynamic"
                return plans.setdefault(
                    tuple(
                        (loc, action, size, "Linear", ())
                        for (loc, action), size in spans.items()
                    ),
                    len(plans),
                )
            return plans.setdefault(tuple(terms), len(plans))

        return leaves.dispatch(op, mode, encode)

    for p in enc.patterns:
        for (mode, eosz), name in variants[p.ii.inum].items():
            key, uses = describe(p, mode, eosz, name)
            if leaves.rows(p.ii.iclass, mode):
                assert not uses
                plan = leaf_plan(p.ii.iclass, mode)
            else:
                plan = plans.setdefault(uses, len(plans))
            sizes = set(p.constraints.get("EASZ", (1, 2, 3))) & (
                {2, 3} if mode == 2 else {1, 2}
            )
            for easz in sorted(sizes):
                if cases[name].setdefault((*key, easz), plan) != plan:
                    raise ValueError(
                        f"Conflicting memory effects: {name} {key} {easz} {uses}"
                    )

    slots = {
        name: n
        for name in cases
        for n, op in enumerate(codes[name].operands)
        if op.memory
    }

    def axes(name: str):
        return (
            "e.env.code as u8",
            f"u8::from(e.instruction.memory_operand({slots.get(name, 0)}))",
            "e.instruction.repeat_prefix()",
            "e.address_size() as u8 + 1",
        )

    lookups = leaves.lookups(
        (
            table
            for name, table in cases.items()
            if leaves.rows(codes[name].mnemonic, 2)
        ),
        len(plans),
    )
    # A single memory plan and an empty register alternative need only the r/m slot.
    shift = max(slots.values()).bit_length()
    optional = {}
    for name, slot in slots.items():
        if name in checks:
            continue
        alternatives = set(), set()
        for (_, memory, _, _), plan in cases[name].items():
            alternatives[memory].add(plan)
        reg, mem = alternatives
        if reg == {0} and len(mem) == 1 and 0 not in mem:
            (plan,) = mem
            assert isinstance(plan, int) and plan < len(plans)
            optional[name] = (plan << shift) | slot
            del cases[name]

    count = len(plans) + len(lookups)
    ids, selectors = effect_ids(names, count, cases, axes, checks)
    start = count + len(selectors)
    for index, name in enumerate(names):
        if name in optional:
            ids[index] = start + optional[name]
    entries = []
    slices = []
    guarded = {}
    for plan in plans:
        slices.append(f"({len(entries)},{len(plan)})")
        for loc, a, s, space, when in plan:
            if when:
                index = guarded.setdefault((loc, when), len(guarded))
                loc = f"When({index})"
            entries.append(f"Use(L::{loc},A::{a},E::{s},Space::{space})")
    arms = "".join(f"{n}=>{expr}," for expr, n in selectors.items())
    output.write_text(
        "use crate::x86::{Access as A,AddressState as S,ComponentMask as C,Condition,Effects,MaskLayout as M,MemorySpace as Space,Register as R,environment::When as W,memory::{Extent as E,Location as L,Predicate as P,Use}};\n"
        f"pub(crate) static GUARDED:[(L,&[W]);{len(guarded)}]=["
        + ",".join(
            f"(L::{loc},&[{','.join('W::' + a for a in when)}])"
            for loc, when in guarded
        )
        + "];\n"
        f"static USES:[Use;{len(entries)}]=[{','.join(entries)}];\n"
        f"static SPANS:[(u16,u8);{len(slices)}]=[{','.join(slices)}];\n"
        f"static RULES:[u{8 if max(ids) < 256 else 16};{len(ids)}]={ids};\n"
        + leaves.emit(lookups)
        + f"fn plan(e:Effects<'_>,id:u16,input:Option<u64>)->usize{{let id=match id{{{arms}v=>usize::from(v)}};if id<{len(plans)}{{id}}else{{selected(id,input,e.env)}}}}\n"
        "#[inline]pub(crate) fn uses<V:crate::x86::RegisterValues>(e:&Effects<'_,V>)->&'static [Use]{"
        f"let rule=RULES[e.instruction.code().0 as usize];let id=if rule>={start}{{let value=rule-{start};"
        f"if !e.instruction.memory_operand(usize::from(value&{(1 << shift) - 1})){{return &[];}}usize::from(value>>{shift})"
        f"}}else if rule<{len(plans)}{{usize::from(rule)}}else{{plan(e.context(),rule,e.values.selector())}};"
        "let (s,n)=SPANS[id];&USES[usize::from(s)..usize::from(s)+usize::from(n)]}"
    )
    return predicates
