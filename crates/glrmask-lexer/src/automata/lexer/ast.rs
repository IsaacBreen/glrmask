//! Regex AST and constructor surface.
//!
//! These constructors form the public "builder" API for regex expressions.
//! Even if some (like `seq`, `star`, `opt`) have no in-tree callers right now,
//! they are retained deliberately: every `Expr` variant should have a
//! corresponding named constructor so the API surface stays coherent and
//! usable for tests, downstream crate consumers, and future grammar work.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use glrmask_invariant::build_limits::{check_build_time, stage};
use serde::{Deserialize, Serialize};

use super::dfa::DFA;
use crate::ds::u8set::U8Set;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Expr {
    U8Seq(Vec<u8>),
    U8Class(U8Set),
    Dfa(Arc<DFA>),
    Intersect {
        expr: Box<Expr>,
        intersect: Box<Expr>,
    },
    Seq(Vec<Expr>),
    Choice(Vec<Expr>),
    Exclude {
        expr: Box<Expr>,
        exclude: Box<Expr>,
    },
    Repeat {
        expr: Box<Expr>,
        min: usize,
        max: Option<usize>,
    },
    Shared(Arc<Expr>),
    Epsilon,
}

impl Hash for Expr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::U8Seq(bytes) => bytes.hash(state),
            Self::U8Class(set) => set.hash(state),
            Self::Dfa(dfa) => dfa.hash(state),
            Self::Intersect { expr, intersect: other } | Self::Exclude { expr, exclude: other } => {
                expr.hash(state);
                other.hash(state);
            }
            Self::Seq(parts) | Self::Choice(parts) => parts.hash(state),
            Self::Repeat { expr, min, max } => {
                expr.hash(state);
                min.hash(state);
                max.hash(state);
            }
            Self::Shared(expr) => {
                // It's read again in each place, so a few can take very long.
                check_build_time(stage::GRAMMAR);
                expr.hash(state);
            }
            Self::Epsilon => {}
        }
    }
}

glrmask_invariant::heap_size!(match Expr {
    Self::U8Seq(bytes) => [bytes],
    Self::Dfa(dfa) => [dfa],
    Self::Intersect { expr, intersect: other } | Self::Exclude { expr, exclude: other } => [expr, other],
    Self::Seq(parts) | Self::Choice(parts) => [parts],
    Self::Repeat { expr, .. } => [expr],
    Self::Shared(expr) => [expr],
    Self::U8Class(_) | Self::Epsilon => [],
});

pub fn byte(b: u8) -> Expr {
    Expr::U8Seq(vec![b])
}

pub fn bytes(bs: &[u8]) -> Expr {
    Expr::U8Seq(bs.to_vec())
}

pub fn class(set: U8Set) -> Expr {
    Expr::U8Class(set)
}

pub fn dfa(dfa: DFA) -> Expr {
    Expr::Dfa(Arc::new(dfa))
}

pub fn seq(exprs: Vec<Expr>) -> Expr {
    Expr::Seq(exprs)
}

pub fn choice(exprs: Vec<Expr>) -> Expr {
    Expr::Choice(exprs)
}

pub fn exclude(expr: impl Into<Expr>, excluded: impl Into<Expr>) -> Expr {
    Expr::Exclude {
        expr: Box::new(expr.into()),
        exclude: Box::new(excluded.into()),
    }
}

pub fn intersect(expr: impl Into<Expr>, other: impl Into<Expr>) -> Expr {
    Expr::Intersect {
        expr: Box::new(expr.into()),
        intersect: Box::new(other.into()),
    }
}

pub fn repeat(expr: impl Into<Expr>, min: usize, max: Option<usize>) -> Expr {
    Expr::Repeat {
        expr: Box::new(expr.into()),
        min,
        max,
    }
}

pub fn plus(expr: impl Into<Expr>) -> Expr {
    repeat(expr, 1, None)
}

pub fn star(expr: impl Into<Expr>) -> Expr {
    repeat(expr, 0, None)
}

pub fn opt(expr: impl Into<Expr>) -> Expr {
    repeat(expr, 0, Some(1))
}

/// Prefix-minimal sublanguage: discard every word having a strictly shorter
/// accepted prefix. This is a regular-language operation, not a runtime matching
/// preference. Nullable input yields epsilon; other terminals are unaffected.
pub fn shortest(expr: impl Into<Expr>) -> Expr {
    let shared = Arc::new(expr.into());
    Expr::Exclude {
        expr: Box::new(Expr::Shared(shared.clone())),
        exclude: Box::new(Expr::Seq(vec![
            Expr::Shared(shared),
            Expr::Repeat { expr: Box::new(Expr::U8Class(U8Set::all())), min: 1, max: None },
        ])),
    }
}

pub fn eps() -> Expr {
    Expr::Epsilon
}

fn optimize_repeat_expr(expr: Expr, min: usize, max: Option<usize>) -> Expr {
    match (min, max) {
        (0, Some(0)) => Expr::Epsilon,
        (1, Some(1)) => expr,
        _ => Expr::Repeat {
            expr: Box::new(expr),
            min,
            max,
        },
    }
}

fn flatten_sequence_parts(exprs: Vec<Expr>) -> Vec<Expr> {
    let mut flat = Vec::with_capacity(exprs.len());
    for expr in exprs {
        match expr {
            Expr::Seq(children) => flat.extend(children),
            Expr::Epsilon => {}
            other => flat.push(other),
        }
    }
    flat
}

fn simplify_single_byte_classes(exprs: &mut [Expr]) {
    for expr in exprs {
        if let Expr::U8Class(set) = expr
            && set.len() == 1 {
                let byte = set.iter().next().unwrap();
                *expr = Expr::U8Seq(vec![byte]);
            }
    }
}

fn merge_adjacent_byte_sequences(exprs: Vec<Expr>) -> Vec<Expr> {
    let mut merged = Vec::with_capacity(exprs.len());
    for expr in exprs {
        match expr {
            Expr::U8Seq(mut current) => {
                if let Some(Expr::U8Seq(previous)) = merged.last_mut() {
                    previous.append(&mut current);
                } else {
                    merged.push(Expr::U8Seq(current));
                }
            }
            other => merged.push(other),
        }
    }
    merged
}

fn flatten_choice_parts(exprs: Vec<Expr>) -> Vec<Expr> {
    let mut worklist = exprs;
    let mut flat = Vec::with_capacity(worklist.len());
    while let Some(expr) = worklist.pop() {
        match expr {
            Expr::Choice(children) => worklist.extend(children),
            other => flat.push(other),
        }
    }
    flat
}

fn fold_choice_byte_classes(exprs: Vec<Expr>) -> Vec<Expr> {
    let mut classes = U8Set::empty();
    let mut complex = Vec::with_capacity(exprs.len());
    for expr in exprs {
        match expr {
            Expr::U8Class(set) => classes |= set,
            Expr::U8Seq(bytes) if bytes.len() == 1 => {
                classes.insert(bytes[0]);
            }
            other => complex.push(other),
        }
    }

    if !classes.is_empty() {
        complex.push(Expr::U8Class(classes));
    }

    complex
}

impl Expr {
    pub fn is_nullable(&self) -> bool {
        match self {
            Expr::U8Seq(bytes) => bytes.is_empty(),
            Expr::U8Class(_) => false,
            Expr::Dfa(dfa) => !dfa.finalizers(0).is_empty(),
            Expr::Intersect { expr, intersect } => expr.is_nullable() && intersect.is_nullable(),
            Expr::Seq(parts) => parts.iter().all(Expr::is_nullable),
            Expr::Choice(options) => options.iter().any(Expr::is_nullable),
            Expr::Exclude { expr, exclude } => expr.is_nullable() && !exclude.is_nullable(),
            Expr::Repeat { expr, min, .. } => *min == 0 || expr.is_nullable(),
            Expr::Shared(expr) => expr.is_nullable(),
            Expr::Epsilon => true,
        }
    }

    pub fn optimize(self) -> Self {
        match self {
            Expr::Seq(parts) => Expr::make_seq(parts.into_iter().map(Expr::optimize).collect()),
            Expr::Choice(options) => {
                Expr::make_choice(options.into_iter().map(Expr::optimize).collect())
            }
            Expr::Intersect { expr, intersect } => Expr::Intersect {
                expr: Box::new(expr.optimize()),
                intersect: Box::new(intersect.optimize()),
            },
            Expr::Exclude { expr, exclude } => Expr::Exclude {
                expr: Box::new(expr.optimize()),
                exclude: Box::new(exclude.optimize()),
            },
            Expr::Repeat { expr, min, max } => {
                let child = expr.optimize();
                optimize_repeat_expr(child, min, max)
            }
            Expr::Dfa(dfa) => Expr::Dfa(dfa),
            Expr::Shared(inner) => Expr::Shared(Arc::new(inner.as_ref().clone().optimize())),
            leaf => leaf,
        }
    }

    pub fn strip_prefix(&self, prefix: &Expr) -> Option<Expr> {
        if self == prefix {
            return Some(Expr::Epsilon);
        }

        match self {
            Expr::Seq(exprs) => {
                if exprs.is_empty() {
                    return None;
                }
                if &exprs[0] == prefix {
                    return Some(Expr::make_seq(exprs[1..].to_vec()));
                }
                None
            }
            Expr::Dfa(_) => None,
            Expr::Intersect { .. } => None,
            Expr::Exclude { .. } => None,
            Expr::Shared(inner) => inner.strip_prefix(prefix),
            _ => None,
        }
    }

    pub fn make_seq(exprs: Vec<Expr>) -> Expr {
        let mut flat = flatten_sequence_parts(exprs);

        if flat.is_empty() {
            return Expr::Epsilon;
        }

        simplify_single_byte_classes(&mut flat);
        let mut merged = merge_adjacent_byte_sequences(flat);

        if merged.len() == 1 {
            merged.pop().unwrap()
        } else {
            Expr::Seq(merged)
        }
    }

    pub fn make_choice(exprs: Vec<Expr>) -> Expr {
        let mut flat = flatten_choice_parts(exprs);

        if flat.is_empty() {
            return Expr::Choice(vec![]);
        }
        if flat.len() == 1 {
            return flat.pop().unwrap();
        }

        let mut complex = fold_choice_byte_classes(flat);

        if complex.len() == 1 {
            complex.pop().unwrap()
        } else {
            Expr::Choice(complex)
        }
    }
}

impl From<&str> for Expr {
    fn from(s: &str) -> Self {
        Expr::U8Seq(s.as_bytes().to_vec())
    }
}
