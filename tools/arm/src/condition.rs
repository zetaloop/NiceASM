use crate::json::{digits, pattern};
use crate::model::{Form, Span};
use serde_json::Value;
impl Form<'_> {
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
            let pos = self.pos(l["value"].as_str().unwrap());
            return r["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| pattern(pos, digits(v)))
                .collect();
        }
        assert!(x["op"] == "==" || x["op"] == "!=");
        let pos = if l["_type"] == "AST.SquareOp" {
            assert!(self.has("imm6"));
            self.pos("imm6") + 3
        } else {
            self.pos(l["value"].as_str().unwrap())
        };
        vec![pattern(pos, digits(r))]
    }
}
