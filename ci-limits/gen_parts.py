"""gen_parts.py (in a checkout, check only): adds __parts() to a few structs, which drops them field by
field and says what each field gave back."""
import re


def fields(path, name):
    s = open(path, encoding="utf-8").read()
    m = re.search(r"^pub(?:\(crate\))? struct " + name + r" \{\n(.*?)^\}", s, re.M | re.S)
    body = re.sub(r"//[^\n]*", "", m[1])
    body = re.sub(r"#\[[^\]]*\]", "", body)
    out, depth, part = [], 0, ""
    for c in body:
        depth += c in "<([{"
        depth -= c in ">)]}"
        if c == "," and depth == 0:
            out.append(part)
            part = ""
        else:
            part += c
    if part.strip():
        out.append(part)
    return [re.match(r"\s*(?:pub(?:\([a-z() ]+\))?\s+)?(\w+)\s*:", f)[1] for f in out if f.strip()]


def add(path, name, inner):
    names = fields(path, name)
    code = f"\n#[doc(hidden)]\n#[allow(warnings)]\nimpl {name} {{\n    pub fn __parts(self, now: &dyn Fn() -> isize, out: &mut Vec<(String, isize)>) {{\n"
    code += f"        let {name} {{ {', '.join(names)} }} = self;\n        let mut last = now();\n"
    for f in names:
        code += "        " + inner.get(f, f"{{ let _moved = {f}; }}") + "\n"
        code += f"        {{ let n = now(); out.push((\"{name}.{f}\".to_owned(), last - n)); last = n; }}\n"
    code += "        let _ = last;\n    }\n}\n"
    with open(path, "a", encoding="utf-8", newline="") as file:
        file.write(code)
    print(name, len(names))


def append(path, code):
    with open(path, "a", encoding="utf-8", newline="") as file:
        file.write(code)


add("crates/glrmask-lexer/src/automata/lexer/tokenizer.rs", "Tokenizer", {})
add("crates/glrmask-glr/src/glr/table/mod.rs", "GLRTable", {})
add("src/runtime/artifact.rs", "DynamicMaskVocab", {
    "mask_tokenizer": "if let Some(Ok(t)) = mask_tokenizer.map(std::sync::Arc::try_unwrap) { t.__parts(now, out); last = now(); }",
})
add("src/runtime/artifact.rs", "ConstraintData", {
    "tokenizer": "if let Ok(t) = std::sync::Arc::try_unwrap(tokenizer) { t.__parts(now, out); last = now(); } else { out.push((\"-- tokenizer is shared\".into(), 1)); }",
    "dynamic_mask_vocab": "dynamic_mask_vocab.__parts(now, out); last = now();",
    "table": "table.__parts(now, out); last = now();",
})
append("src/runtime/parser_backend.rs", """
impl ParserTableStorage {
    pub fn __parts(self, now: &dyn Fn() -> isize, out: &mut Vec<(String, isize)>) { if let Some(t) = self.0 { t.__parts(now, out); } }
}
""")
append("src/constraint_handle.rs", """
impl Constraint {
    #[doc(hidden)]
    pub fn __parts(self, now: &dyn Fn() -> isize, out: &mut Vec<(String, isize)>) {
        match std::sync::Arc::try_unwrap(self.inner.data) { Ok(data) => data.__parts(now, out), Err(_) => out.push(("the constraint is shared".into(), 1)) }
    }
}
""")
