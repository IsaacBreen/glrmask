//! A parsed Lark document retains vocabulary atoms and schema source spans.
//! The host compiler resolves them through the same component/event IR as GLRM.
use super::*;
use std::collections::BTreeSet;
use crate::source::SourceSpanExt as _;
use std::ops::Range;

/// A declaration written in a Lark source.
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct LarkExtern {
    /// Declared name.
    pub name:String,
    /// Declared kind.
    pub kind:LarkExternKind,
}

/// The kind of a Lark declaration.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum LarkExternKind {
    /// A token extern, written as a named special-token atom.
    Token,
    /// A grammar extern, written with `@name`.
    Grammar,
}

#[derive(Debug,Clone,PartialEq,Eq)]
pub enum LarkTokenSet {
    Named(String),
}
#[derive(Debug,Clone)]
pub struct LarkDocument {
    pub grammar:NamedGrammar,
    pub additional_ignores:Vec<String>,
    pub imports:BTreeSet<String>,
    pub events:Vec<(String,LarkTokenSet)>,
    pub schemas:Vec<(String,Range<usize>)>,
    /// Extern declarations in source order.
    pub externs:Vec<LarkExtern>,
    /// Original atom/declaration spans; repeated @imports retain their first use.
    pub source_spans:BTreeMap<String,SourceSpan>,
}

pub fn parse_lark_document(input:&str)->Result<LarkDocument,GlrMaskError> {
    let mut lexer=Lexer::new(input);
    let tokens=lexer.tokenize().map_err(|e|e.at(SourceSpan::at(input,lexer.current_start,lexer.pos)))?;
    let mut spans=SourceSpan::tokens(input,&lexer.offsets);
    spans.push(SourceSpan::at(input,input.len(),input.len()));
    let mut parser=Parser::new(tokens);parser.spans=spans;
    let grammar=parser.parse_grammar().map_err(|e|parser.locate(e,parser.pos))?;
    let externs=parser.events.iter().map(|(name,_)|name.clone())
        .chain(parser.schemas.iter().map(|(name,_)|name.clone()))
        .chain(parser.imports.iter().map(|name|format!("@{name}"))).collect::<HashSet<_>>();
    let mut additional_ignores=parser.ignored.iter().skip(1).cloned().collect::<Vec<_>>();
    let mut grammar=normalize_lark_named_with_externals(grammar,&externs,&additional_ignores)?;
    if externs.is_empty(){merge_ignored_terminals(&mut grammar,&mut additional_ignores)?;}
    Ok(LarkDocument{grammar,additional_ignores,imports:parser.imports,events:parser.events,schemas:parser.schemas,externs:parser.externs,source_spans:parser.source_spans})
}

impl LarkDocument {
    /// Named token slots and child composition require the host frontend.
    pub fn into_plain_grammar(self)->Result<NamedGrammar,GlrMaskError> {
        if !self.imports.is_empty() || !self.schemas.is_empty() || !self.events.is_empty(){
            return Err(GlrMaskError::GrammarParse("this Lark document requires the component-aware Grammar frontend".into()));
        }
        let grammar=self.grammar;
        if !self.additional_ignores.is_empty(){
            return crate::grammar::glrm::ParsedComponent::from_named_with_ignores(grammar,&[],&self.additional_ignores)?.lower_closed();
        }
        Ok(grammar)
    }

    /// Return an AST whose ordinary rule names cannot collide with external
    /// @names. The '$' prefix cannot be authored as a source identifier.
    pub fn resolved_additional_ignores(&self)->Vec<String> {
        self.additional_ignores.iter().map(|name|format!("$lark_rule_{name}")).collect()
    }

    pub fn resolve_events(&self,values:&HashMap<String,GrammarExpr>)->NamedGrammar {
        let mut grammar=self.grammar.clone();
        let local_names=grammar.rules.iter().map(|r|r.name.clone()).collect::<HashSet<_>>();
        for rule in &mut grammar.rules {
            rewrite(&mut rule.expr,&mut |name| {
                if let Some(value)=values.get(name){return Some(value.clone());}
                if let Some(external)=name.strip_prefix('@'){return Some(GrammarExpr::Ref(external.to_owned()));}
                local_names.contains(name).then(||GrammarExpr::Ref(format!("$lark_rule_{name}")))
            });
            rule.name=format!("$lark_rule_{}",rule.name);
        }
        grammar.start=format!("$lark_rule_{}",grammar.start);
        grammar.ignore=grammar.ignore.map(|name|format!("$lark_rule_{name}"));
        grammar.lexer_partitions=grammar.lexer_partitions.into_iter().map(|(name,part)|(format!("$lark_rule_{name}"),part)).collect();
        // A component-aware frontend must retain the same safe local regular
        // compression as the plain Lark importer. Calls and multiple independent
        // ignore identities are deliberately not flattened by this pass.
        if self.imports.is_empty() && self.schemas.is_empty() && self.additional_ignores.is_empty() {
            super::optimize_lark_grammar(&mut grammar);
        }
        grammar
    }
}

fn rewrite(expr:&mut GrammarExpr,reference:&mut impl FnMut(&str)->Option<GrammarExpr>) {
    match expr {
        GrammarExpr::Ref(name)=>{if let Some(value)=reference(name){*expr=value;}},
        GrammarExpr::Grouped(inner)|GrammarExpr::Shortest(inner)|GrammarExpr::Quantified(inner,_)=>rewrite(inner,reference),
        GrammarExpr::Sequence(parts)|GrammarExpr::Choice(parts)=>{for part in parts{rewrite(part,reference);}},
        GrammarExpr::Exclude{expr,exclude}|GrammarExpr::Intersect{expr,intersect:exclude}=>{rewrite(expr,reference);rewrite(exclude,reference);},
        GrammarExpr::SeparatedSequence{items,separator,..}=>{for (item,_) in items{rewrite(item,reference);}rewrite(separator,reference);},
        GrammarExpr::ExprNFA(nfa)=>{for symbol in &mut nfa.symbols{rewrite(symbol,reference);}},
        _=>{},
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opaque_atoms_are_explicit() {
        let source=r#"start: <|finish|> @payload %json {"type":"string","description":"}"}"#;
        let doc=parse_lark_document(source).unwrap();
        assert_eq!(doc.events.len(),1);assert_eq!(doc.schemas.len(),1);
        assert!(doc.imports.contains("payload"));
        assert_eq!(&source[doc.schemas[0].1.clone()],r#"{"type":"string","description":"}"}"#);
    }
    #[test]
    fn ignored_terminals_merge_unless_one_starts_another() {
        for (ignored,left) in [
            (&["/[ \\n]+/","/\\/\\/[^\\n]*/","/\\/\\*[^*]*\\*\\//"][..],0),
            (&["\"a\"","\"ab\""],1),(&["\"ab\"","\"a\""],1),(&["\"a\"","/b*/"],1),
        ] {
            let lines=ignored.iter().map(|text|format!("%ignore {text}\n")).collect::<String>();
            let doc=parse_lark_document(&format!("{lines}start: \"x\"")).unwrap();
            assert_eq!(doc.additional_ignores.len(),left,"{lines}");
        }
    }
    #[test]
    fn invalid_event_atoms_and_contexts_fail_closed() {
        for s in ["start: <[1]>", "start: <[1,3-8]>", "start: <[]>", "start: <[^2]>", "start: <[*]>", "start: @token(7)", "start: <[8-3]>","start: <[1,]>","start: <[^*]>","start: <[4294967296]>",
                  "start: A\nA: <|event|>","start: A\nA: @child","start: A\nA: %json {}",
                  "start: item\nitem[lazy]: @child","start: <|event|>\n%ignore <|event|>"] {
            assert!(parse_lark_document(s).is_err(),"{s}");
        }
    }
    #[test]
    fn same_rule_and_external_name_have_separate_coordinates() {
        let doc=parse_lark_document("start: payload @payload\npayload: \"x\"").unwrap();
        let grammar=doc.resolve_events(&HashMap::new());
        assert_eq!(grammar.rules[0].expr,GrammarExpr::Sequence(vec![GrammarExpr::Ref("$lark_rule_payload".into()),GrammarExpr::Ref("payload".into())]));
    }
}
