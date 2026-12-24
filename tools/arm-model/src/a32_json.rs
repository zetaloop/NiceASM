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
            "AST.BinaryOp" if x["op"] == "!=" => out.push(self.test(x)),
            "AST.UnaryOp" if x["op"] == "!" => {
                let t = &x["expr"];
                if t["op"] == "IN" {
                    for v in t["right"]["values"].as_array().unwrap() {
                        out.push(pattern(
                            self.pos(t["left"]["value"].as_str().unwrap()),
                            digits(v),
                        ))
                    }
                } else {
                    out.push(self.test(t))
                }
            }
            // VMOVL's three permitted high bits are fixed by the element-size projection.
            "AST.BinaryOp" if x["op"] == "IN" && l["value"] == "imm3H" => {}
            _ => panic!("{}: {x}", self.name),
        }
    }
    fn test(&self, x: &Value) -> Span {
        let l = &x["left"];
        let r = &x["right"];
        if x["op"] == "&&" {
            let (a, b) = self.test(l);
            let (c, d) = self.test(r);
            return (a | c, b | d);
        }
        assert!(x["op"] == "==" || x["op"] == "!=");
        let pos = if l["_type"] == "AST.SquareOp" {
            assert!(self.has("imm6"));
            self.pos("imm6") + 3
        } else {
            self.pos(l["value"].as_str().unwrap())
        };
        pattern(pos, digits(r))
    }
}
