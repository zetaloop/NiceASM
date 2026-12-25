use crate::json::{digits, number, pattern};
use crate::model::{Form, Span};
use serde_json::Value;
impl Form<'_> {
    pub fn field_range(&self, x: &Value) -> Span {
        if x["_type"] != "AST.SquareOp" {
            return self.fields[x["value"].as_str().unwrap()].range();
        }
        let (start, width) = self.fields[x["var"]["value"].as_str().unwrap()].range();
        let [index] = x["arguments"].as_array().unwrap().as_slice() else {
            panic!("{}: expected one field index", self.name)
        };
        let bit = |v: &Value| number(&v["value"]);
        let (high, low) = if index["_type"] == "AST.Slice" {
            (bit(&index["left"]), bit(&index["right"]))
        } else {
            let i = bit(index);
            (i, i)
        };
        assert!(low <= high && high < width, "{}: {x}", self.name);
        (start + low, high - low + 1)
    }
    pub fn field_pattern(&self, x: &Value, value: &Value) -> Span {
        let (pos, width) = self.field_range(x);
        let bits = digits(value);
        assert_eq!(bits.len(), width as usize, "{}: {x}", self.name);
        pattern(pos, bits)
    }
    pub fn condition(&self, x: &Value, out: &mut Vec<Span>) {
        let l = &x["left"];
        let r = &x["right"];
        match x["_type"].as_str().unwrap() {
            "AST.Bool" => assert_eq!(x["value"], true),
            "AST.Function" => assert_eq!(x["name"], "IsFeatureImplemented"),
            "AST.BinaryOp" if x["op"] == "&&" => {
                self.condition(l, out);
                self.condition(r, out)
            }
            "AST.BinaryOp" if x["op"] == "!=" => out.extend(self.patterns(x)),
            "AST.BinaryOp" if x["op"] == "||" => {}
            "AST.UnaryOp" if x["op"] == "!" => out.extend(self.patterns(&x["expr"])),
            // VMOVL's three permitted high bits are fixed by the element-size projection.
            "AST.BinaryOp" if x["op"] == "IN" && l["value"] == "imm3H" => {}
            _ => panic!("{}: {x}", self.name),
        }
    }
    fn patterns(&self, x: &Value) -> Vec<Span> {
        let l = &x["left"];
        let r = &x["right"];
        if x["op"] == "&&" {
            let right = self.patterns(r);
            return self
                .patterns(l)
                .into_iter()
                .flat_map(|(a, b)| right.iter().map(move |&(c, d)| (a | c, b | d)))
                .collect();
        }
        if x["op"] == "IN" {
            return r["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| self.field_pattern(l, v))
                .collect();
        }
        assert!(x["op"] == "==" || x["op"] == "!=");
        vec![self.field_pattern(l, r)]
    }
}
