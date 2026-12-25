//! Expression operators have no source, lexical scope or path segment of their own.
use super::*;
use super::module::{CompiledPart, Binding};

/// Begins the names of the externs that stand for the parts of an expression. Users never see them.
const PART: &str = "glrmask_expr_part_";
pub(crate) fn is_part(name: &str) -> bool { name.starts_with(PART) }

/// A grammar expression.
#[derive(Debug, Clone)]
pub struct Expr(pub(crate) Arc<ExprNode>);

#[derive(Debug, Clone)]
pub(crate) enum ExprLeaf {
    Grammar(Grammar),
    Module(Module),
    Constraint(CompiledPart),
    TokenSet(TokenSet),
}

#[derive(Debug, Clone)]
pub(crate) enum ExprNode {
    Leaf(ExprLeaf),
    Literal(Vec<u8>),
    Choice(Vec<Expr>),
    Sequence(Vec<Expr>),
}

impl From<&Expr> for Expr {
    fn from(e: &Expr) -> Self { e.clone() }
}
impl From<Module> for Expr {
    fn from(m: Module) -> Self {
        Expr(Arc::new(ExprNode::Leaf(ExprLeaf::Module(m))))
    }
}
impl From<&Module> for Expr {
    fn from(m: &Module) -> Self {
        Expr(Arc::new(ExprNode::Leaf(ExprLeaf::Module(m.clone()))))
    }
}
impl From<Constraint> for Expr {
    fn from(c: Constraint) -> Self { Self(Arc::new(ExprNode::Leaf(ExprLeaf::Constraint(c.into())))) }
}
impl From<&Constraint> for Expr {
    fn from(c: &Constraint) -> Self { Self::from(c.clone()) }
}
impl From<Grammar> for Expr {
    fn from(g: Grammar) -> Self {
        Expr(Arc::new(ExprNode::Leaf(ExprLeaf::Grammar(g))))
    }
}
impl From<&Grammar> for Expr {
    fn from(g: &Grammar) -> Self {
        Expr::from(g.clone())
    }
}
impl From<TokenSet> for Expr {
    fn from(t: TokenSet) -> Self {
        Expr(Arc::new(ExprNode::Leaf(ExprLeaf::TokenSet(t))))
    }
}
impl From<&TokenSet> for Expr {
    fn from(t: &TokenSet) -> Self {
        Expr(Arc::new(ExprNode::Leaf(ExprLeaf::TokenSet(t.clone()))))
    }
}

impl Expr {
    /// Matches `bytes` exactly.
    pub fn literal(bytes: impl AsRef<[u8]>) -> Self {
        Self(Arc::new(ExprNode::Literal(bytes.as_ref().to_vec())))
    }

    /// Matches `parts` in order.
    pub fn sequence(parts: impl IntoIterator<Item = Expr>) -> Self {
        Self(Arc::new(ExprNode::Sequence(parts.into_iter().collect())))
    }

    /// Matches any one of `parts`.
    pub fn choice(parts: impl IntoIterator<Item = Expr>) -> Self {
        let list: Vec<Expr> = parts.into_iter().collect();
        if list.len() == 1 {
            list.into_iter().next().unwrap()
        } else {
            Self(Arc::new(ExprNode::Choice(list)))
        }
    }

    pub(super) fn skeleton(&self, allow_modules: bool) -> Result<(Grammar, Vec<(String, Binding)>)> {
        fn walk(
            expr: &Expr,
            leaves: &mut Vec<(String, Binding)>,
            externs: &mut Vec<(String, ExternKind)>,
            depth: usize,
            count: &mut usize,
            allow_modules: bool,
        ) -> Result<crate::grammar::ast::GrammarExpr> {
            *count += 1;
            if depth > graph::MAX_DEPTH || *count > graph::MAX_NODES {
                return Err(Error::ResourceLimit("the expression is too large or too deeply nested".into()));
            }
            Ok(match expr.0.as_ref() {
                ExprNode::Leaf(leaf) => {
                    let name = format!("{PART}{}", leaves.len());
                    let (kind, binding) = match leaf {
                        ExprLeaf::Grammar(g) => (ExternKind::Grammar, Binding::Grammar(g.clone())),
                        ExprLeaf::Module(m) => {
                            if !allow_modules {
                                return Err(Error::InvalidInput("a Grammar expression cannot contain a Module".into()));
                            }
                            (ExternKind::Grammar, Binding::Module(m.clone()))
                        },
                        ExprLeaf::Constraint(c) => {
                            if !allow_modules { return Err(Error::InvalidInput("a Grammar expression cannot contain a Constraint".into())); }
                            (ExternKind::Grammar, Binding::Constraint(c.clone()))
                        },
                        ExprLeaf::TokenSet(t) => {
                            if !allow_modules {
                                return Err(Error::InvalidInput("a Grammar expression cannot contain a TokenSet".into()));
                            }
                            (ExternKind::Token, Binding::TokenSet(t.clone()))
                        },
                    };
                    externs.push((name.clone(), kind));
                    leaves.push((name.clone(), binding));
                    crate::grammar::ast::GrammarExpr::Ref(name)
                }
                ExprNode::Literal(bytes) => {
                    crate::grammar::ast::GrammarExpr::Literal(bytes.clone())
                }
                ExprNode::Choice(parts) => {
                    if parts.is_empty() {
                        crate::grammar::ast::GrammarExpr::Choice(Vec::new())
                    } else if parts.len() == 1 {
                        walk(&parts[0], leaves, externs, depth + 1, count, allow_modules)?
                    } else {
                        let walked = parts.iter().map(|p| walk(p, leaves, externs, depth + 1, count, allow_modules)).collect::<Result<Vec<_>>>()?;
                        crate::grammar::ast::GrammarExpr::Choice(walked)
                    }
                }
                ExprNode::Sequence(parts) => {
                    if parts.is_empty() {
                        crate::grammar::ast::GrammarExpr::Epsilon
                    } else if parts.len() == 1 {
                        walk(&parts[0], leaves, externs, depth + 1, count, allow_modules)?
                    } else {
                        let walked = parts.iter().map(|p| walk(p, leaves, externs, depth + 1, count, allow_modules)).collect::<Result<Vec<_>>>()?;
                        crate::grammar::ast::GrammarExpr::Sequence(walked)
                    }
                }
            })
        }
        let mut leaves = Vec::new();
        let mut externs = Vec::new();
        let body = walk(self, &mut leaves, &mut externs, 0, &mut 0, allow_modules)?;
        let named = crate::grammar::ast::NamedGrammar {
            start: "expr_root".into(),
            rules: vec![crate::grammar::ast::NamedRule {
                name: "expr_root".into(),
                expr: body,
                is_terminal: false,
                is_internal: false,
            }],
            ignore: None,
            lexer_partitions: BTreeMap::new(),
            lexer_literal_partitions: BTreeMap::new(),
            default_lexer_partition: None,
        };
        let grammar = Grammar::new(GrammarSource::Constructed);
        let _ = grammar.parsed_component.set(ParsedComponent::from_named(named, &externs).map_err(crate::error::from_grammar));
        grammar.component()?;
        Ok((grammar, leaves))
    }
}

impl Drop for ExprNode {
    /// Without recursion, since a program can nest expressions as deep as it likes.
    fn drop(&mut self) {
        fn take_parts(node: &mut ExprNode) -> Vec<Expr> {
            match node {
                ExprNode::Choice(parts) | ExprNode::Sequence(parts) => std::mem::take(parts),
                ExprNode::Leaf(_) | ExprNode::Literal(_) => Vec::new(),
            }
        }
        let mut parts = take_parts(self);
        while let Some(part) = parts.pop() {
            if let Some(mut node) = Arc::into_inner(part.0) {
                parts.append(&mut take_parts(&mut node));
            }
        }
    }
}

/// The unbound externs of all parts. Each part once and without recursion: the
/// limits of an expression are checked later.
pub(crate) fn check_expr_unbound(expr: &Expr) -> Vec<String> {
    let mut unbound = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut todo = vec![expr];
    while let Some(expr) = todo.pop() {
        if !seen.insert(Arc::as_ptr(&expr.0)) {
            continue;
        }
        let externs = match expr.0.as_ref() {
            ExprNode::Leaf(ExprLeaf::Grammar(grammar)) => grammar.externs(),
            ExprNode::Leaf(ExprLeaf::Module(module)) => module.externs(),
            ExprNode::Choice(parts) | ExprNode::Sequence(parts) => {
                todo.extend(parts.iter().rev());
                continue;
            }
            _ => continue,
        };
        unbound.extend(externs.unbound().iter().map(|unbound| unbound.name().to_string()));
    }
    unbound
}
