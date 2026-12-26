//! Owned assembly snapshots. Local compilation is independent of occurrence bindings.
#[cfg(test)]
use crate::test_modes::MaskMode;
use super::*;
use super::expr::{check_expr_unbound, ExprNode, ExprLeaf};
use std::collections::{HashMap, BTreeMap, BTreeSet};
mod artifact;
#[cfg(test)]
mod mixed_validation;
#[cfg(test)]
thread_local! { static BIND_WORK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }


/// Options for compiling a grammar or module.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct CompileOptions {
    mask_strategy: MaskStrategy,
    internal_mask: Option<InternalMaskStrategy>,
    internal_boundary: Option<InternalBoundaryMaskStrategy>,
}

impl CompileOptions {

    /// Defaults to `MaskStrategy::AUTO`.
    pub fn mask_strategy(mut self, strategy: MaskStrategy) -> Self {
        self.mask_strategy = strategy;
        self.internal_mask = None;
        self
    }

    #[cfg(any(test, feature = "internal-api"))]
    #[doc(hidden)]
    pub fn internal_mask_strategy(mut self, strategy: impl Into<InternalMaskStrategy>) -> Self {
        self.internal_mask = Some(strategy.into());
        self
    }

    #[cfg(any(test, feature = "internal-api"))]
    #[doc(hidden)]
    pub fn internal_boundary_mask_strategy(mut self, strategy: InternalBoundaryMaskStrategy) -> Self {
        self.internal_boundary = Some(strategy);
        self
    }

    fn selected_strategy(&self) -> InternalMaskStrategy {
        self.internal_mask.unwrap_or_else(|| self.mask_strategy.clone().into())
    }

    fn selected_boundary(&self) -> InternalBoundaryMaskStrategy {
        self.internal_boundary.unwrap_or_else(|| {
            if self.internal_mask.is_none() {
                match self.selected_strategy() {
                    InternalMaskStrategy::ParserDwa => InternalBoundaryMaskStrategy::ParserDwa,
                    InternalMaskStrategy::TokenTrie(_) => InternalBoundaryMaskStrategy::TokenTrie,
                    InternalMaskStrategy::Auto => InternalBoundaryMaskStrategy::Auto,
                }
            } else {
                InternalBoundaryMaskStrategy::Auto
            }
        })
    }

    fn can_fallback(&self, error: &Error) -> bool {
        if self.soft() { crate::error::is_soft_strategy_decline(error) }
        else { error.is_strategy_decline() }
    }
    fn soft(&self) -> bool { self.internal_mask.is_none() }
    /// `AUTO` and `FAST_MASKS` both ask for static masking.
    fn public_static(&self) -> bool {
        self.soft()
            && (self.mask_strategy == MaskStrategy::AUTO || self.mask_strategy == MaskStrategy::FAST_MASKS)
    }
    fn strict_public_static(&self) -> bool {
        self.public_static() && self.internal_boundary.is_none()
    }
    /// Points a public static decline at `FAST_COMPILE`.
    fn hint(&self, error: Error) -> Error {
        if self.public_static() { crate::error::with_fast_compile_hint(error) } else { error }
    }
    /// The internal engine for these options.
    pub(crate) fn engine(&self) -> Result<Engine> {
        Ok(engine_for(self.selected_strategy()))
    }

    pub(crate) fn parser_backend(&self) -> ParserBackend {
        self.selected_strategy().token_trie_backend()
    }

    pub(crate) fn merge_equivalent_tokens(&self) -> bool {
        self.selected_strategy().merges_tokens()
    }

    /// The TokenTrie parser backend for these options.
    fn token_trie_backend(&self) -> crate::runtime::parser_backend::DynamicParserBackend {
        token_trie_backend(self.selected_strategy().token_trie_backend())
    }
}

impl InternalMaskStrategy {
    pub(crate) fn token_trie_backend(self) -> ParserBackend {
        match self {
            Self::TokenTrie(settings) => settings.backend(),
            _ => ParserBackend::LrTable,
        }
    }

    pub(crate) fn merges_tokens(self) -> bool {
        match self {
            Self::TokenTrie(settings) => settings.merges(),
            _ => false,
        }
    }
}

pub(super) enum Binding {
    Module(Module),
    Constraint(CompiledPart),
    Grammar(Grammar),
    Expr(Expr),
    TokenSet(TokenSet),
}

#[derive(Debug, Clone)]
pub(crate) enum BoundValue {
    Module(Module),
    Compiled(CompiledPart),
    TokenSet(TokenSet),
}

#[derive(Debug, Clone)]
pub enum CompiledPart {
    Ready(Arc<dyn RetainedConstraint>),
    Deferred { bytes: Arc<[u8]>, fingerprint: [u8; 32], decoded: DecodedOnce<dyn RetainedConstraint> },
}

/// Saved bytes decoded once, for the one vocabulary they record. Clones share the result.
pub struct DecodedOnce<T: ?Sized> {
    slot: Arc<std::sync::Mutex<Option<Arc<T>>>>,
    #[cfg(test)]
    decodes: Arc<std::sync::atomic::AtomicUsize>,
}
impl<T: ?Sized> Clone for DecodedOnce<T> {
    fn clone(&self) -> Self {
        Self {
            slot: Arc::clone(&self.slot),
            #[cfg(test)]
            decodes: Arc::clone(&self.decodes),
        }
    }
}
impl<T: ?Sized> Default for DecodedOnce<T> {
    fn default() -> Self {
        Self {
            slot: Arc::new(std::sync::Mutex::new(None)),
            #[cfg(test)]
            decodes: Arc::default(),
        }
    }
}
impl<T: ?Sized> std::fmt::Debug for DecodedOnce<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DecodedOnce")
    }
}
impl<T: ?Sized> DecodedOnce<T> {
    /// Returns the kept value, or runs `decode` and keeps its value. A failed decode is not kept.
    fn get_or_decode(&self, decode: impl FnOnce() -> Result<Arc<T>>) -> Result<Arc<T>> {
        let mut slot = self.slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(value) = slot.as_ref() {
            return Ok(Arc::clone(value));
        }
        #[cfg(test)]
        self.decodes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let value = decode()?;
        *slot = Some(Arc::clone(&value));
        Ok(value)
    }
    #[cfg(test)]
    fn decodes(&self) -> usize { self.decodes.load(std::sync::atomic::Ordering::SeqCst) }
}
// Hide recursive GSS internals from downstream auto-trait resolution, just
// as RetainedPreparation does. The compiler checks Send + Sync here once.
pub trait RetainedConstraint: Send + Sync + std::fmt::Debug {
    fn constraint(&self) -> &Constraint;
}
impl RetainedConstraint for Constraint {
    fn constraint(&self) -> &Constraint { self }
}
impl From<Constraint> for CompiledPart {
    fn from(value: Constraint) -> Self { Self::Ready(Arc::new(value)) }
}
impl CompiledPart {
    fn fingerprint(&self) -> [u8; 32] {
        match self {
            Self::Ready(c) => c.constraint().runtime().vocab_fingerprint(),
            Self::Deferred { fingerprint, .. } => *fingerprint,
        }
    }
    fn save(&self) -> Vec<u8> {
        match self {
            Self::Ready(c) => c.constraint().save(),
            Self::Deferred { bytes, .. } => bytes.to_vec(),
        }
    }
    /// The bound constraint for `vocab`. Saved bytes are decoded at most once.
    fn ready(&self, vocab: &Vocab) -> Result<Arc<dyn RetainedConstraint>> {
        match self {
            Self::Ready(c) => Ok(Arc::clone(c)),
            Self::Deferred { bytes, fingerprint, decoded } => {
                if *fingerprint != crate::compiler::compile::vocab_fingerprint(vocab) {
                    return Err(Error::VocabMismatch("a bound constraint was compiled for a different vocabulary".to_owned()));
                }
                decoded.get_or_decode(|| Ok(Arc::new(Constraint::load(bytes, vocab)?) as Arc<dyn RetainedConstraint>))
            }
        }
    }
    fn materialize(&self, vocab: &Vocab, boundary_strategy: InternalBoundaryMaskStrategy) -> Result<RuntimeConstraint> {
        let mut child = self.ready(vocab)?.constraint().runtime().clone();
        child.materialize_composition_link_metadata_for_compilation().map_err(Error::Compilation)?;
        if !child.has_template_parser() {
            child.install_template_parser()?;
        }
        // A top-level Dynamic compile defers its boundary token set to here.
        if child.boundary_trigger.is_none() {
            child.build_boundary_trigger(target_boundary()).map_err(Error::Compilation)?;
        }
        if child.end_tokens.is_empty() { return Ok(child); }
        // Root end-token policy originated from an explicit trailing TokenSet.
        // At an embedded boundary it must consume that token before returning.
        let ids = child.end_tokens.to_vec();
        child = child.with_end_tokens(&[])?;
        let grammar = Grammar::from_glrm("extern grammar BODY extern token END start root nt root = BODY END")?;
        let wrapper = Module::new(&grammar)
            .bound("BODY", Binding::Constraint(Constraint::from_runtime(child).into()))?
            .bound("END", Binding::TokenSet(TokenSet::new(ids)))?;
        // The synthetic END wrapper is new work, not a retained engine.
        // It must follow the requested composition strategy.
        let options = CompileOptions::default().mask_strategy(match boundary_strategy {
            InternalBoundaryMaskStrategy::ParserDwa => MaskStrategy::FAST_MASKS,
            InternalBoundaryMaskStrategy::Auto => MaskStrategy::AUTO,
            InternalBoundaryMaskStrategy::TokenTrie => MaskStrategy::FAST_COMPILE,
        });
        let mut wrapper = wrapper;
        wrapper.precompile_for_compile(vocab, &options)?;
        wrapper.materialize(vocab, &mut HashMap::new(), boundary_strategy)
    }
}

/// A partially compiled grammar.
#[derive(Debug, Clone)]
pub struct Module {
    pub(crate) node: Arc<Node>,
}

#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) source: Arc<Grammar>,
    pub(crate) prepared: BTreeMap<u8, Arc<dyn RetainedPreparation>>,
    // The vocabulary identity survives even a precompile that retains no body.
    pub(crate) precompiled_vocab: Option<[u8; 32]>,
    pub(crate) bindings: OrdMap<String, BoundValue>,
    pub(crate) certificate: Arc<OnceLock<Result<Arc<Certificate>>>>,
    #[cfg(test)]
    pub(crate) force_boundary_dwa_decline: std::sync::Arc<std::sync::atomic::AtomicBool>,
    #[cfg(test)]
    pub(crate) force_parser_dwa_decline: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

pub(crate) trait RetainedPreparation: Send + Sync + std::fmt::Debug {
    fn prepared(&self) -> &PreparedGrammar;
    /// Rehydrates a vocabulary-free retained body, or returns an equivalent
    /// already-bound preparation.
    fn rehydrate_vocab(&self, vocab: &Vocab) -> Result<Arc<dyn RetainedPreparation>>;
    #[cfg(test)]
    fn decodes(&self) -> Option<usize> { None }
}
impl RetainedPreparation for PreparedGrammar {
    fn prepared(&self) -> &PreparedGrammar { self }
    fn rehydrate_vocab(&self, vocab: &Vocab) -> Result<Arc<dyn RetainedPreparation>> {
        let Some(wire) = self.retained_artifact.as_ref() else {
            return Ok(Arc::new(self.clone()));
        };
        if self.retained_vocab_fingerprint != Some(crate::compiler::compile::vocab_fingerprint(vocab)) {
            return Err(Error::VocabMismatch("the module was precompiled for a different vocabulary".to_owned()));
        }
        prepared_artifact::load(wire.as_ref(), Some(vocab))
            .map(|prepared| Arc::new(prepared) as Arc<dyn RetainedPreparation>)
    }
}
impl std::ops::Deref for dyn RetainedPreparation {
    type Target = PreparedGrammar;
    fn deref(&self) -> &Self::Target { self.prepared() }
}
pub(crate) fn retain_local(prepared: PreparedGrammar) -> Arc<dyn RetainedPreparation> {
    Arc::new(prepared)
}

/// A retained body loaded without its vocabulary. The first use with the
/// vocabulary decodes it, and later uses reuse that result.
#[derive(Debug)]
pub(crate) struct LoadedPreparation {
    prepared: PreparedGrammar,
    decoded: DecodedOnce<dyn RetainedPreparation>,
}
impl RetainedPreparation for LoadedPreparation {
    fn prepared(&self) -> &PreparedGrammar { &self.prepared }
    fn rehydrate_vocab(&self, vocab: &Vocab) -> Result<Arc<dyn RetainedPreparation>> {
        if self.prepared.retained_vocab_fingerprint != Some(crate::compiler::compile::vocab_fingerprint(vocab)) {
            return Err(Error::VocabMismatch("the module was precompiled for a different vocabulary".to_owned()));
        }
        self.decoded.get_or_decode(|| self.prepared.rehydrate_vocab(vocab))
    }
    #[cfg(test)]
    fn decodes(&self) -> Option<usize> { Some(self.decoded.decodes()) }
}
/// Retains a loaded body. One that still needs its vocabulary is decoded at most once.
pub(crate) fn retain_loaded(prepared: PreparedGrammar) -> Arc<dyn RetainedPreparation> {
    if prepared.retained_artifact.is_none() {
        return retain_local(prepared);
    }
    Arc::new(LoadedPreparation { prepared, decoded: DecodedOnce::default() })
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Certificate {
    height: usize,
    instances: u128,
    ports: u128,
    target: Option<[u8; 32]>,
    pending_sets: Vec<TokenSet>,
}
impl Certificate {
    fn target(&mut self, vocab: &Vocab) -> Result<()> {
        let fingerprint = crate::compiler::compile::vocab_fingerprint(vocab);
        if self.target.is_some_and(|v| v != fingerprint) {
            return Err(Error::VocabMismatch(
                "the module belongs to a different vocabulary, set by precompile or by a bound constraint or precompiled module".to_owned(),
            ));
        }
        self.target_fingerprint(fingerprint)
    }
    fn target_fingerprint(&mut self, fingerprint: [u8; 32]) -> Result<()> {
        if self.target.is_some_and(|v| v != fingerprint) {
            return Err(Error::VocabMismatch("parts of the module belong to different vocabularies".to_owned()));
        }
        if self.target.is_none() {
            // The first supplied vocabulary must validate every pending token
            // set. Set the target first so `tokens` checks rather than requeues.
            self.target = Some(fingerprint);
            for set in std::mem::take(&mut self.pending_sets) {
                self.tokens(&set)?;
            }
        }
        Ok(())
    }
    fn tokens(&mut self, _set: &TokenSet) -> Result<()> {
        Ok(())
    }
    fn value(&mut self, value: &BoundValue) -> Result<()> {
        match value {
            BoundValue::TokenSet(set) => self.tokens(set)?,
            BoundValue::Compiled(c) => self.target_fingerprint(c.fingerprint())?,
            BoundValue::Module(m) => {
                let child = m.certificate()?;
                self.height = self.height.max(child.height + 1);
                if let Some(v) = child.target { self.target_fingerprint(v)?; }
                for set in &child.pending_sets { self.tokens(set)?; }
            }
        }
        Ok(())
    }
}

fn error(message: impl Into<String>) -> Error { Error::Compilation(message.into()) }
fn invalid(message: impl Into<String>) -> Error { Error::InvalidInput(message.into()) }
fn resource_limit(message: impl Into<String>) -> Error { Error::ResourceLimit(message.into()) }

fn own_local(grammar: &Grammar) -> Grammar {
    Grammar {
        source: grammar.source.clone(),
        module_snapshot: Arc::new(OnceLock::new()),
        bindings: OrdMap::new(),
        declarations_cache: grammar.declarations_cache.clone(),
        analysis: graph::empty_cache(),
        parsed_component: grammar.parsed_component.clone(),
        exact_value: grammar.exact_value.clone(),
        lark_document: grammar.lark_document.clone(),
        finish_check: grammar.finish_check.clone(),
        validated_json_schema: grammar.validated_json_schema.clone(),
    }
}

/// The best retained preparation, in mask-speed order: `ParserDwa` (key 1),
/// merged `TokenTrie` (key 3), then a retained template-DFA `TokenTrie` shell
/// (key 2).
fn best_retained(prepared: &BTreeMap<u8, Arc<dyn RetainedPreparation>>) -> Option<Engine> {
    if prepared.contains_key(&Engine::ParserDwa.key()) {
        Some(Engine::ParserDwa)
    } else if prepared.contains_key(&Engine::MergedTokenTrie.key()) {
        Some(Engine::MergedTokenTrie)
    } else if prepared.contains_key(&Engine::TokenTrie.key()) {
        Some(Engine::TokenTrie)
    } else {
        None
    }
}

/// Compare reusable preparations by the same strength ordering as best_retained.
fn preparation_strength(engine: Engine) -> u8 {
    match engine {
        Engine::Auto => 0,
        Engine::TokenTrie => 1,
        Engine::MergedTokenTrie => 2,
        Engine::ParserDwa => 3,
    }
}

/// Source-local work is shared between occurrences. It never depends on what is
/// bound: every declared extern stays open until `Module::materialize`.
fn local_preparation_key(module: &Module) -> usize {
    Arc::as_ptr(&module.node.source.parsed_component) as usize
}

/// How one node is compiled by the current call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NodePlan {
    /// The engine preparation this node uses or builds.
    engine: Engine,
    /// The parser backend for a `TokenTrie` build.
    backend: ParserBackend,
}

/// Resolve one node's plan. `any_retained` is true when any node in the graph
/// already owns compiled machinery; a `TokenTrie` built in that graph must be
/// template-backed because it will be linked with template parts.
fn plan_node(
    requested: Engine,
    prepared: &BTreeMap<u8, Arc<dyn RetainedPreparation>>,
    any_retained: bool,
    requested_backend: ParserBackend,
) -> NodePlan {
    let retained = best_retained(prepared);
    match requested {
        Engine::Auto => NodePlan {
            engine: retained.unwrap_or(Engine::ParserDwa),
            backend: ParserBackend::TemplateDfa,
        },
        Engine::ParserDwa => NodePlan {
            engine: Engine::ParserDwa,
            backend: ParserBackend::TemplateDfa,
        },
        Engine::MergedTokenTrie => NodePlan {
            engine: match retained {
                Some(Engine::ParserDwa) | Some(Engine::MergedTokenTrie) => retained.unwrap(),
                _ => Engine::MergedTokenTrie,
            },
            backend: if any_retained {
                ParserBackend::TemplateDfa
            } else {
                requested_backend
            },
        },
        Engine::TokenTrie => match retained {
            Some(engine) => NodePlan {
                engine,
                backend: ParserBackend::TemplateDfa,
            },
            None => NodePlan {
                engine: Engine::TokenTrie,
                backend: if any_retained {
                    ParserBackend::TemplateDfa
                } else {
                    requested_backend
                },
            },
        },
    }
}

/// A node plan with an LR-table TokenTrie body retains nothing: an LR merged
/// body is not kept either, exactly like an unmerged LR TokenTrie build.
fn retains_nothing(plan: NodePlan) -> bool {
    plan.backend == ParserBackend::LrTable
        && matches!(plan.engine, Engine::TokenTrie | Engine::MergedTokenTrie)
}

pub(crate) fn target_boundary() -> BoundaryTriggerDetail {
    // The public boundary trigger is always the LLM token set. InternalBoundaryMaskStrategy
    // selects the boundary-parser wiring only.
    BoundaryTriggerDetail::TokenSet
}

impl Module {
    #[cfg(test)]
    pub(crate) fn force_boundary_dwa_decline(&mut self) {
        Arc::make_mut(&mut self.node)
            .force_boundary_dwa_decline
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn force_parser_dwa_decline(&mut self) {
        Arc::make_mut(&mut self.node)
            .force_parser_dwa_decline
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Grammar {
    pub(crate) fn module(&self) -> Module { Module::new(self) }
}

impl Module {

    /// Creates a module from a grammar, with all its externs unbound.
    pub fn new(grammar: &Grammar) -> Self {
        fn convert(grammar: &Grammar, cache: &mut HashMap<usize, Module>) -> Module {
            if let Some(module) = grammar.module_snapshot.get() { return module.clone(); }
            let id = graph::source_identity(grammar);
            if let Some(module) = cache.get(&id) { return module.clone(); }
            let mut bindings = OrdMap::new();
            for (name, value) in &grammar.bindings {
                let value = match value {
                    GrammarValue::Source(child) => BoundValue::Module(convert(child, cache)),
                    GrammarValue::TokenSet(t) => BoundValue::TokenSet(t.clone()),
                };
                bindings.insert(name.clone(), value);
            }
            let module = Module {
                node: Arc::new(Node {
                    source: Arc::new(own_local(grammar)),
                    prepared: BTreeMap::new(),
                    precompiled_vocab: None,
                    bindings,
                    certificate: Arc::new(OnceLock::new()),
                    #[cfg(test)]
                    force_boundary_dwa_decline: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    #[cfg(test)]
                    force_parser_dwa_decline: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                }),
            };
            let _ = grammar.module_snapshot.set(module.clone());
            let module = grammar.module_snapshot.get().cloned().unwrap_or(module);
            cache.insert(id, module.clone());
            module
        }
        convert(grammar, &mut HashMap::new())
    }

    /// Binds an extern by name.
    pub fn bind(&mut self, name: &str, value: impl Into<Expr>) -> Result<()> {
        let expr = value.into();
        let mut leaf = &expr;
        while let ExprNode::Sequence(parts) = leaf.0.as_ref() {
            if parts.len() != 1 { break; }
            leaf = &parts[0];
        }
        let binding = match leaf.0.as_ref() {
            ExprNode::Leaf(ExprLeaf::Grammar(g)) => Binding::Grammar(g.clone()),
            ExprNode::Leaf(ExprLeaf::Module(m)) => Binding::Module(m.clone()),
            ExprNode::Leaf(ExprLeaf::Constraint(c)) => Binding::Constraint(c.clone()),
            ExprNode::Leaf(ExprLeaf::TokenSet(t)) => Binding::TokenSet(t.clone()),
            _ => Binding::Expr(expr),
        };
        let next = self.bound(name, binding)?;
        *self = next;
        Ok(())
    }

    // Lets bindings surface a parse error where the Rust view must stay infallible.
    #[cfg(any(test, feature = "internal-api"))]
    #[doc(hidden)]
    pub fn check_source(&self) -> Result<()> {
        self.node.source.declarations().map(|_| ())
    }

    /// All extern declarations, including bound externs.
    pub fn externs(&self) -> Externs { Externs::snapshot(ExternsSource::Module(self)) }

    fn bound_module(
        name: &str,
        kind: ExternKind,
        declared: &GlrmExternalDeclarations,
        child: Module,
    ) -> Result<BoundValue> {
        check_binding_kind(name, kind, true)
            .map_err(|e| e.with_source_span(declared.spans.get(name).copied()))?;
        let unbound = child.externs().unbound();
        if !unbound.is_empty() {
            let names: Vec<String> = unbound.iter().map(|e| e.name().to_string()).collect();
            return Err(invalid(format!("cannot bind {name:?} to a value with unbound externs: {}", names.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", "))));
        }
        Ok(BoundValue::Module(child))
    }

    fn bound(&self, name: &str, binding: Binding) -> Result<Self> {
        if name.contains("::") {
            return Err(invalid(format!("there is no extern named {name:?}")));
        }
        let declared = self.node.source.declarations()?;
        let Some(&kind) = declared.kinds.get(name) else {
            return Err(invalid(format!("there is no extern named {name:?}")));
        };
        if self.node.bindings.contains_key(name) {
            return Err(invalid(format!("extern \"{name}\" is already bound")));
        }
        let value = match binding {
            Binding::Grammar(grammar) => {
                Self::bound_module(name, kind, declared, Module::new(&grammar))?
            }
            Binding::Module(child) => Self::bound_module(name, kind, declared, child)?,
            Binding::Constraint(c) => {
                check_binding_kind(name, kind, true).map_err(|e| e.with_source_span(declared.spans.get(name).copied()))?;
                BoundValue::Compiled(c)
            }
            Binding::Expr(expr) => {
                check_binding_kind(name, kind, true)
                    .map_err(|e| e.with_source_span(declared.spans.get(name).copied()))?;
                let unbound = check_expr_unbound(&expr);
                if !unbound.is_empty() {
                    return Err(invalid(format!("cannot bind {name:?} to a value with unbound externs: {}", unbound.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", "))));
                }
                let child = Module::from_expr(&expr, true)?;
                BoundValue::Module(child)
            }
            Binding::TokenSet(tokens) => {
                crate::error::check_token_set(&tokens)?;
                check_binding_kind(name, kind, false)
                    .map_err(|e| e.with_source_span(declared.spans.get(name).copied()))?;
                BoundValue::TokenSet(tokens)
            }
        };

        let previous = self.certificate()?;
        let mut certificate = previous.as_ref().clone();
        certificate.value(&value).map_err(|error| {
            if error.kind() == crate::ErrorKind::VocabMismatch {
                Error::VocabMismatch(format!("the value bound to extern {name:?} belongs to a different vocabulary than the module"))
            } else {
                error
            }
        })?;
        let counts = |v: Option<&BoundValue>| -> Result<(u128, u128)> {
            if let Some(BoundValue::Module(m)) = v {
                let c = m.certificate()?;
                Ok((c.instances, c.ports))
            } else {
                Ok((0, 0))
            }
        };
        let old = self.node.bindings.get(name);
        let (old_nodes, old_ports) = counts(old)?;
        let (new_nodes, new_ports) = counts(Some(&value))?;
        certificate.instances = if certificate.instances == u128::MAX { u128::MAX } else { certificate.instances.saturating_sub(old_nodes).saturating_add(new_nodes) };
        certificate.ports = if certificate.ports == u128::MAX { u128::MAX } else { certificate.ports.saturating_sub(old_ports).saturating_add(new_ports).saturating_add(u128::from(old.is_none())) };
        let mut next = self.clone();
        let node = Arc::make_mut(&mut next.node);
        node.bindings.insert(name.to_owned(), value);
        node.certificate = Arc::new(OnceLock::from(Ok(Arc::new(certificate))));
        next.check_limits()?;
        Ok(next)
    }

    pub(crate) fn from_expr(expr: &Expr, allow_modules: bool) -> Result<Self> {
        let (grammar, leaves) = expr.skeleton(allow_modules)?;
        let mut module = Module::new(&grammar);
        for (name, leaf) in leaves {
            module = module.bound(&name, leaf)?;
        }
        Ok(module)
    }

    pub(crate) fn certificate(&self) -> Result<Arc<Certificate>> {
        self.node.certificate.get_or_init(|| {
            #[cfg(test)]
            BIND_WORK.with(|c| c.set(c.get() + 1));
            let mut c = Certificate { instances: 1, ports: self.node.bindings.len() as u128, ..Certificate::default() };
            if let Some(fingerprint) = self.node.precompiled_vocab {
                c.target_fingerprint(fingerprint)?;
            }
            for p in self.node.prepared.values() {
                // A loaded retained body may not have its vocabulary bytes yet.
                c.target_fingerprint(p.retained_vocab_fingerprint
                    .unwrap_or_else(|| p.inner.vocab_fingerprint()))?;
            }
            if let Some(t) = &self.node.source.exact_value { c.tokens(t)?; }
            for value in self.node.bindings.values() {
                c.value(value)?;
                if let BoundValue::Module(m) = value {
                    let child = m.certificate()?;
                    c.instances = c.instances.saturating_add(child.instances);
                    c.ports = c.ports.saturating_add(child.ports);
                }
            }
            if c.height > graph::MAX_DEPTH { return Err(resource_limit("grammars are nested more than 64 levels deep")); }
            Ok(Arc::new(c))
        }).clone()
    }

    fn check_limits(&self) -> Result<()> {
        let c = self.certificate()?;
        if c.height > graph::MAX_DEPTH { return Err(resource_limit("grammars are nested more than 64 levels deep")); }
        if c.instances > graph::MAX_NODES as u128 || c.ports > 1_048_576 { self.index()?; }
        Ok(())
    }

    pub(crate) fn index(&self) -> Result<Vec<Module>> {
        fn visit(module: &Module, active: &mut BTreeSet<usize>, done: &mut BTreeSet<usize>, out: &mut Vec<Module>, depth: usize) -> Result<()> {
            if depth > graph::MAX_DEPTH { return Err(resource_limit("grammars are nested more than 64 levels deep")); }
            #[cfg(test)]
            BIND_WORK.with(|c| c.set(c.get() + 1));
            let id = Arc::as_ptr(&module.node) as usize;
            if active.contains(&id) { return Err(invalid("a module is bound inside itself")); }
            if done.contains(&id) { return Ok(()); }
            active.insert(id);
            for value in module.node.bindings.values() {
                if let BoundValue::Module(child) = value { visit(child, active, done, out, depth + 1)?; }
            }
            active.remove(&id);
            done.insert(id);
            out.push(module.clone());
            if out.len() > graph::MAX_NODES { return Err(resource_limit("the composition has too many parts")); }
            Ok(())
        }
        let mut out = Vec::new();
        visit(self, &mut BTreeSet::new(), &mut BTreeSet::new(), &mut out, 0)?;
        let mut summaries = HashMap::<usize, (usize, usize)>::new();
        let mut ports = 0usize;
        for module in &out {
            let mut height = 0;
            let mut expanded = 1usize;
            ports = ports.saturating_add(module.node.bindings.len());
            if ports > 1_048_576 { return Err(resource_limit("the composition has too many externs")); }
            for value in module.node.bindings.values() {
                if let BoundValue::Module(child) = value {
                    let (h, e) = summaries[&(Arc::as_ptr(&child.node) as usize)];
                    height = height.max(h + 1);
                    expanded = expanded.saturating_add(e);
                }
            }
            if height > graph::MAX_DEPTH { return Err(resource_limit("grammars are nested more than 64 levels deep")); }
            summaries.insert(Arc::as_ptr(&module.node) as usize, (height, expanded));
        }
        Ok(out)
    }

    /// Applies `Grammar::check_finishable` to every grammar in the composition.
    fn check_finishable(&self, vocab: &Vocab) -> Result<()> {
        for module in self.index()? {
            module.node.source.check_finishable(vocab)?;
        }
        Ok(())
    }

    pub(crate) fn validate_targets(&self, supplied: Option<&Vocab>) -> Result<()> {
        let mut c = self.certificate()?.as_ref().clone();
        if let Some(v) = supplied { c.target(v)?; }
        Ok(())
    }

    /// Retained precompiled work is vocabulary-specific. Verify it against the
    /// vocabulary of the compile or precompile call that will use it.
    fn validate_retained_vocab(&self, vocab: &Vocab) -> Result<()> {
        let expected = crate::compiler::compile::vocab_fingerprint(vocab);
        for module in &self.index()? {
            for prepared in module.node.prepared.values() {
                let prepared = prepared.prepared();
                let recorded = prepared
                    .retained_vocab_fingerprint
                    .unwrap_or_else(|| prepared.inner.vocab_fingerprint());
                if recorded != expected {
                    return Err(Error::VocabMismatch("the module was precompiled for a different vocabulary".to_owned()));
                }
            }
        }
        Ok(())
    }

    /// Compiles as much of the module as possible and ties it to `vocab`. Later `precompile` and `compile` calls must use the same `vocab`.
    pub fn precompile(&mut self, vocab: &Vocab) -> Result<()> {
        self.precompile_with(vocab, CompileOptions::default())
    }

    /// Like `precompile()`, with `options`.
    pub fn precompile_with(&mut self, vocab: &Vocab, options: CompileOptions) -> Result<()> {
        self.check_finishable(vocab)?;
        with_deep_stack(|| {
            let run = |opts: &CompileOptions| -> Result<Module> {
                let mut candidate = self.clone();
                // Preserve the existing internal benchmark path. Public
                // preparation has the same bounded attempt as final compile.
                if opts.soft() && !opts.engine()?.is_token_trie() {
                    let budget = crate::compiler::build_budget::BuildBudgetScope::enter();
                    budget.install(|| crate::error::catch_template_attempt(|| {
                        candidate.precompile_on_stack(vocab, opts, true)
                    }))?;
                } else {
                    candidate.precompile_on_stack(vocab, opts, true)?;
                }
                Ok(candidate)
            };
            let result = run(&options).map_err(|error| options.hint(error))?;
            *self = result;
            Ok(())
        })
    }

    /// Rehydrates vocabulary-free retained work loaded from a Module artifact.
    ///
    /// Deferred bodies are decoded once here, against the vocabulary that
    /// `validate_retained_vocab` has already checked.
    fn rehydrate_retained(&self, vocab: &Vocab) -> Result<Module> {
        let modules = self.index()?;
        let mut instances = HashMap::<usize, Module>::new();
        for m in modules {
            let mut next = m.clone();
            let mut c = m.certificate()?.as_ref().clone();
            c.target(vocab)?;
            let node = Arc::make_mut(&mut next.node);
            for (&engine, prepared) in &m.node.prepared {
                node.prepared.insert(engine, prepared.rehydrate_vocab(vocab)?);
            }
            node.certificate = Arc::new(OnceLock::from(Ok(Arc::new(c))));
            for (name, value) in &m.node.bindings {
                if let BoundValue::Module(child) = value {
                    node.bindings.insert(
                        name.clone(),
                        BoundValue::Module(instances[&(Arc::as_ptr(&child.node) as usize)].clone()),
                    );
                }
            }
            instances.insert(Arc::as_ptr(&m.node) as usize, next);
        }
        instances
            .remove(&(Arc::as_ptr(&self.node) as usize))
            .ok_or_else(|| error("missing rehydrated Module root"))
    }

    /// Internal compile preparation: retain compilation artifacts and the
    /// default boundary token set.
    fn precompile_for_compile(&mut self, vocab: &Vocab, options: &CompileOptions) -> Result<()> {
        with_deep_stack(|| self.precompile_on_stack(vocab, options, true))
    }

    fn precompile_on_stack(&mut self, vocab: &Vocab, options: &CompileOptions, build_boundary: bool) -> Result<()> {
        crate::error::check_vocab_token_ids(vocab)?;
        self.validate_targets(Some(vocab))?;
        self.validate_retained_vocab(vocab)?;
        if self.index()?.iter().any(|module| module.node.prepared.values().any(|prepared| {
            prepared.prepared().retained_artifact.is_some()
        })) {
            *self = self.rehydrate_retained(vocab)?;
        }
        // Saved constraints are decoded here once, and every later compile reuses them.
        for module in self.index()? {
            for value in module.node.bindings.values() {
                if let BoundValue::Compiled(part) = value {
                    part.ready(vocab)?;
                }
            }
        }
        let modules = self.index()?;
        let requested = options.engine()?;
        let any_retained = modules.iter().any(|m| best_retained(&m.node.prepared).is_some() || m.node.bindings.values().any(|v| matches!(v, BoundValue::Compiled(_))));
        let target_b = target_boundary();
        let plan_of = |m: &Module| plan_node(requested, &m.node.prepared, any_retained, options.parser_backend());
        let backend_of = |plan: NodePlan| token_trie_backend(plan.backend);

        // A source can occur in several module snapshots with different retained
        // engines. Reuse the strongest compatible local work; a weaker
        // occurrence must not hide it or suppress a requested upgrade.
        let mut locals: HashMap<usize, (Engine, Arc<dyn RetainedPreparation>)> = HashMap::new();

        for m in &modules {
            let Some(engine) = best_retained(&m.node.prepared) else { continue; };
            let p = &m.node.prepared[&engine.key()];
            let source = local_preparation_key(m);
            if p.prepared().boundary_trigger >= target_b
                && locals.get(&source).is_none_or(|(old, _)| preparation_strength(engine) > preparation_strength(*old))
            {
                locals.insert(source, (engine, p.clone()));
            }
        }

        // Keep source traversal order and build at most one missing strongest
        // preparation per compatible source.
        let mut job_indices = HashMap::<usize, usize>::new();
        let mut jobs: Vec<(&Module, NodePlan)> = Vec::new();
        for m in &modules {
            let plan = plan_of(m);
            if retains_nothing(plan) { continue; }
            let source = local_preparation_key(m);
            if locals.get(&source).is_some_and(|(engine, _)| preparation_strength(*engine) >= preparation_strength(plan.engine)) {
                continue;
            }
            if let Some(&index) = job_indices.get(&source) {
                if preparation_strength(plan.engine) > preparation_strength(jobs[index].1.engine) {
                    jobs[index] = (m, plan);
                }
            } else {
                job_indices.insert(source, jobs.len());
                jobs.push((m, plan));
            }
        }

        let results = jobs.par_iter().map(|&(m, plan)| {
            #[cfg(test)]
            let _probe = preparation_probe::enter(m);
            let source = local_preparation_key(m);
            let (engine, prepared) = match m.prepare_local_for(vocab, plan.engine, target_b, build_boundary, backend_of(plan)) {
                Ok(p) => (plan.engine, retain_local(p)),
                Err(error) => return Err(error),
            };
            Ok((source, engine, prepared))
        }).collect::<Result<Vec<_>>>()?;

        for (source, engine, prepared) in results {
            locals.insert(source, (engine, prepared));
        }

        let mut instances = HashMap::<usize, Module>::new();
        let fingerprint = crate::compiler::compile::vocab_fingerprint(vocab);
        for m in modules {
            let mut next = m.clone();
            let mut c = m.certificate()?.as_ref().clone();
            c.target_fingerprint(fingerprint)?;
            let source = local_preparation_key(&m);
            let node = Arc::make_mut(&mut next.node);
            node.precompiled_vocab = Some(fingerprint);
            if let Some((engine, prepared)) = locals.get(&source)
                && node.prepared.get(&engine.key()).is_none_or(|old| old.prepared().boundary_trigger < target_b)
            {
                node.prepared.insert(engine.key(), prepared.clone());
            }
            node.certificate = Arc::new(OnceLock::from(Ok(Arc::new(c))));
            for (name, value) in &m.node.bindings {
                if let BoundValue::Module(child) = value {
                    node.bindings.insert(name.clone(), BoundValue::Module(instances[&(Arc::as_ptr(&child.node) as usize)].clone()));
                }
            }
            instances.insert(Arc::as_ptr(&m.node) as usize, next);
        }
        *self = instances.remove(&(Arc::as_ptr(&self.node) as usize)).unwrap();
        Ok(())
    }

    fn prepare_local_for(
        &self,
        vocab: &Vocab,
        engine: Engine,
        target_b: BoundaryTriggerDetail,
        build_boundary: bool,
        backend: crate::runtime::parser_backend::DynamicParserBackend,
    ) -> Result<PreparedGrammar> {
        if let Some(existing) = self.node.prepared.get(&engine.key()) {
            let mut upgraded = existing.prepared().clone();
            if build_boundary && upgraded.inner.boundary_trigger.detail() < target_b {
                Arc::make_mut(&mut upgraded.inner)
                    .build_boundary_trigger(target_b)
                    .map_err(Error::Compilation)?;
            }
            upgraded.boundary_trigger = target_b;
            return Ok(upgraded);
        }
        #[cfg(test)]
        if matches!(engine, Engine::Auto | Engine::ParserDwa)
            && self.node.force_parser_dwa_decline.load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(Error::ResourceLimit("the grammar is too large to normalize".into()));
        }
        let source = &self.node.source;
        if matches!(source.source, GrammarSource::Lark(_)) {
            // The only bindings here are the grammar's inline schemas. Its declared
            // externs stay open for `materialize`, whatever is bound to them.
            let mut module = Module::new(&source.resolve_lark(vocab)?);
            let mut instances = HashMap::<usize, Module>::new();
            for m in module.index()? {
                let mut next = m.clone();
                let p = m.prepare_local_for(vocab, engine, target_b, build_boundary, backend)?;
                let node = Arc::make_mut(&mut next.node);
                node.prepared.insert(engine.key(), retain_local(p));
                node.certificate = Arc::new(OnceLock::new());
                for (name, value) in &m.node.bindings {
                    if let BoundValue::Module(child) = value {
                        node.bindings.insert(name.clone(), BoundValue::Module(instances[&(Arc::as_ptr(&child.node) as usize)].clone()));
                    }
                }
                instances.insert(Arc::as_ptr(&m.node) as usize, next);
            }
            module = instances.remove(&(Arc::as_ptr(&module.node) as usize)).unwrap();
            let mut local = module.node.prepared.get(&engine.key()).ok_or_else(|| error("module is not prepared"))?.prepared().clone();
            for (name, value) in &module.node.bindings {
                match value {
                    BoundValue::Module(child) => {
                        let child_prep = child.node.prepared.get(&engine.key()).ok_or_else(|| error("child is not prepared"))?.prepared().clone();
                        local.bind(name, child_prep)?;
                    }
                    BoundValue::TokenSet(_) | BoundValue::Compiled(_) => return Err(error("unexpected source binding")),
                }
            }
            #[cfg(test)]
            static_build_probe::record(self, engine);
            return Ok(local);
        }

        let declared = source.declarations()?;
        source.validate_ebnf(vocab)?;
        source.validate_exact_target(vocab)?;
        // A typed template decline must survive so the public boundary can
        // attempt the rescue; only real failures are rewrapped.
        let token_class_error = |e: Error| {
            if e.is_strategy_decline() {
                e
            } else {
                Error::Compilation(format!("cannot merge equivalent tokens for this grammar: {e}"))
            }
        };
        let mut inner = match engine {
            // Only a mixed compile prepares a TOKEN_TRIE module: a dynamic shell
            // on the table-free parser keeps its extern slots, so it composes
            // with retained static components.
            Engine::TokenTrie => crate::import::compile_component_shell_dynamic_with_backend(
                source.component()?,
                vocab,
                backend,
            )?,
            Engine::MergedTokenTrie => match source.source {
                GrammarSource::Glrm(_) | GrammarSource::Constructed | GrammarSource::Ebnf(_) => {
                    if backend == crate::runtime::parser_backend::DynamicParserBackend::LrTable {
                        crate::import::compile_component_shell_balanced_lr(source.component()?, vocab, &[])
                            .map_err(token_class_error)?
                    } else {
                        crate::import::compile_component_shell_balanced(source.component()?, vocab, &[])
                            .map_err(token_class_error)?
                    }
                }
                _ => {
                    let dynamic = if backend == crate::runtime::parser_backend::DynamicParserBackend::LrTable {
                        match &source.source {
                            GrammarSource::Lark(s) => DynamicConstraint::from_lark_with_vocab_partition(s, vocab),
                            GrammarSource::JsonSchema(s) => DynamicConstraint::from_json_schema_with_vocab_partition(s, vocab),
                            _ => unreachable!(),
                        }
                    } else {
                        match &source.source {
                            GrammarSource::Lark(s) => DynamicConstraint::from_lark_with_bounded_template_parser(s, vocab),
                            GrammarSource::JsonSchema(s) => DynamicConstraint::from_json_schema_with_bounded_template_parser(s, vocab),
                            _ => unreachable!(),
                        }
                    }.map_err(token_class_error)?;
                    let mut components = dynamic.into_constraints();
                    if components.len() != 1 {
                        return Err(Error::Compilation("cannot merge equivalent tokens in a grammar made of several parts".into()));
                    }
                    components.pop().unwrap()
                }
            },
            Engine::Auto | Engine::ParserDwa => {
                let mut p = source.prepare_unlinked(vocab, BuildOptions::default())?;
                let inner = Arc::make_mut(&mut p.inner);
                crate::compiler::boundary_candidates::persist_boundary_candidate_summary(inner, vocab);
                let _ = inner.late_bind_vocab.set(vocab.clone());
                inner.install_template_parser_from_compile()?;
                if build_boundary {
                    inner.build_boundary_trigger(target_b).map_err(Error::Compilation)?;
                }
                p.boundary_trigger = target_b;
                #[cfg(test)]
                static_build_probe::record(self, engine);
                return Ok(p);
            }
        };

        let _ = inner.late_bind_vocab.set(vocab.clone());
        if engine == Engine::MergedTokenTrie
            && backend != crate::runtime::parser_backend::DynamicParserBackend::LrTable
        {
            inner.install_template_parser_from_compile()?;
        }
        if build_boundary {
            inner.build_boundary_trigger(target_b).map_err(Error::Compilation)?;
        }
        let prepared = PreparedGrammar {
            inner: Arc::new(inner),
            bindings: OrdMap::new(),
            analysis: graph::empty_cache(),
            event_adapters: Arc::new(event_cache::ExactAdapterCache::default()),
            boundary_trigger: target_b,
            slot_kinds: Arc::new(declared.kinds.clone()),
            slot_spans: Arc::new(declared.spans.clone()),
            retained_artifact: None,
            retained_vocab_fingerprint: None,
        };
        prepared.validate_local_slot_manifest(vocab)?;
        prepared.validate_slot_manifest()?;
        #[cfg(test)]
        static_build_probe::record(self, engine);
        Ok(prepared)
    }

    /// Recognizes the root shorthand `Sequence([body, end-token set])` and
    /// returns the body module with the sorted end-token IDs.
    fn end_token_root(&self) -> Result<Option<(Module, Vec<u32>)>> {
        self.end_token_root_at(0)
    }

    fn end_token_root_at(&self, depth: usize) -> Result<Option<(Module, Vec<u32>)>> {
        // Both shapes below need a bound ref. Without bindings, skip the source
        // parse (about 65 ms of throwaway lowering on a large JSON Schema).
        if depth > 8 || self.node.bindings.is_empty() {
            return Ok(None);
        }
        let Some(body) = self.node.source.single_rule_body() else {
            return Ok(None);
        };
        match body {
            crate::grammar::ast::GrammarExpr::Sequence(parts) if parts.len() == 2 => {
                let (crate::grammar::ast::GrammarExpr::Ref(a), crate::grammar::ast::GrammarExpr::Ref(b)) =
                    (&parts[0], &parts[1])
                else {
                    return Ok(None);
                };
                let (Some(BoundValue::Module(body)), Some(BoundValue::TokenSet(tokens))) =
                    (self.node.bindings.get(a), self.node.bindings.get(b))
                else {
                    return Ok(None);
                };
                let mut ids: Vec<u32> = tokens
                    .range_pairs()
                    .iter()
                    .flat_map(|&(start, end)| start..=end)
                    .collect();
                ids.sort_unstable();
                if ids.is_empty() {
                    return Ok(None);
                }
                Ok(Some((body.clone(), ids)))
            }
            crate::grammar::ast::GrammarExpr::Ref(name) => {
                match self.node.bindings.get(name) {
                    Some(BoundValue::Module(body)) => body.end_token_root_at(depth + 1),
                    _ => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }

    /// Finishes compiling the module and returns the constraint. A module that isn't tied to a vocabulary stays untied.
    pub fn compile(&self, vocab: &Vocab) -> Result<Constraint> {
        self.compile_with(vocab, CompileOptions::default())
    }

    /// Like `compile()`, with `options`.
    pub fn compile_with(&self, vocab: &Vocab, options: CompileOptions) -> Result<Constraint> {
        self.compile_inner_with(vocab, options).map(Constraint::from_runtime)
    }

    pub(crate) fn compile_inner(&self, vocab: &Vocab) -> Result<RuntimeConstraint> {
        self.compile_inner_with(vocab, CompileOptions::default())
    }

    pub(crate) fn compile_inner_with(&self, vocab: &Vocab, options: CompileOptions) -> Result<RuntimeConstraint> {
        self.check_finishable(vocab)?;
        let strict_static = options.strict_public_static();
        let hint_options = options.clone();
        let mut constraint = with_deep_stack(|| self.compile_with_on_stack(vocab, options, &[]))
            .map_err(|error| hint_options.hint(error))?;
        if strict_static && !constraint.has_local_static_mask_plan() {
            return Err(hint_options.hint(Error::StrategyUnsupported(
                "FAST_MASKS requires static masking for newly compiled components and composition boundaries".into(),
            )));
        }
        constraint.mask_bit_len();
        constraint.rebuild_token_mask_domain();
        constraint.prepare_boundary_mask_vocabularies().map_err(Error::Compilation)?;
        constraint.take_a_step_ahead();
        Ok(constraint)
    }

    fn compile_with_on_stack(&self, vocab: &Vocab, options: CompileOptions, end_tokens: &[u32]) -> Result<RuntimeConstraint> {
        crate::error::check_vocab_token_ids(vocab)?;
        self.validate_targets(Some(vocab))?;
        self.validate_retained_vocab(vocab)?;
        if let Some(slot) = self.externs().unbound().iter().next() {
            return Err(invalid(format!("extern {:?} is unbound; bind it before compiling, or precompile to leave it open", slot.name())));
        }
        if end_tokens.is_empty()
            && let Some((body, ids)) = self.end_token_root()?
        {
            return body.compile_with_on_stack(vocab, options, &ids);
        }
        let modules = self.index()?;
        for module in &modules {
            module.node.source.validate_ebnf(vocab)?;
            module.node.source.validate_exact_target(vocab)?;
        }
        let mut expanded = HashMap::<usize, usize>::new();
        for module in &modules {
            let mut count = 1usize;
            for value in module.node.bindings.values() {
                if let BoundValue::Module(child) = value {
                    count = count.saturating_add(expanded[&(Arc::as_ptr(&child.node) as usize)]);
                }
            }
            expanded.insert(Arc::as_ptr(&module.node) as usize, count);
        }
        if expanded[&(Arc::as_ptr(&self.node) as usize)] > graph::MAX_NODES {
            return Err(resource_limit("the composition expands to too many parts"));
        }
        // TOKEN_TRIE without retained static work compiles the whole
        // composition as one ordinary Dynamic grammar, inlined at source level.
        // Merged requests take the same path so that a merged composition from
        // scratch computes one partition over the flattened grammar.
        // Over retained static work it is mixed: retained parts stay static and
        // every other module is compiled as its own dynamic component.
        let requested = options.engine()?;
        let any_retained = modules.iter().any(|m| best_retained(&m.node.prepared).is_some() || m.node.bindings.values().any(|v| matches!(v, BoundValue::Compiled(_))));
        // The whole-composition flatten path is only valid when the request is
        // a TokenTrie request and no part owns precompiled machinery.
        let whole = requested.is_token_trie() && !any_retained;
        // EXPERIMENT: one route report per top-level Module compile.
        let experiment = crate::compiler::terminal_ended_rescue::RescueExperiment::read();
        if whole {
            // The boundary token set is composition metadata: a top-level
            // compile never reads it. Binding this constraint as a child builds
            // it then (`CompiledPart::materialize`). On kb_1161 it cost 268 ms.
            let result = self.flatten_source()?.compile_requested_token_trie(
                    vocab, BoundaryTriggerDetail::None,
                    options.parser_backend(), options.merge_equivalent_tokens(),
                ).and_then(|c| c.with_end_tokens(end_tokens));
            let result = result?;
            crate::compiler::terminal_ended_rescue::report_route(
                experiment.report_route,
                crate::compiler::terminal_ended_rescue::Route::Normal,
                requested,
                experiment,
                &crate::compiler::terminal_ended_rescue::RescueOutcome::NotTried,
            );
            return Ok(result);
        }
        let te_first = !any_retained && experiment.terminal_ended_rescue
            && experiment.terminal_ended_first
            && self.node.bindings.is_empty()
            && requested == Engine::Auto;
        let mut route = crate::compiler::terminal_ended_rescue::Route::Normal;
        let mut outcome = crate::compiler::terminal_ended_rescue::RescueOutcome::NotTried;
        let result = (|| -> Result<RuntimeConstraint> {
            let try_rescue = || -> Result<RuntimeConstraint> {
                let grammar = self.flatten_source()?;
                let source = grammar.rescue_source_grammar(vocab)?;
                let mut constraint =
                    crate::compiler::terminal_ended_rescue::rescue(&source, vocab)?;
                apply_final_boundary_trigger(&mut constraint, target_boundary())?;
                constraint.with_end_tokens(end_tokens)
            };
            if te_first {
                match try_rescue() {
                    Ok(constraint) => {
                        route = crate::compiler::terminal_ended_rescue::Route::TerminalEnded;
                        outcome = crate::compiler::terminal_ended_rescue::RescueOutcome::Ok;
                        return Ok(constraint);
                    }
                    Err(rescue_error) => {
                        outcome = crate::compiler::terminal_ended_rescue::RescueOutcome::Declined(
                            rescue_error.to_string(),
                        );
                    }
                }
            }
            let build = || {
                let mut prepared = self.clone();
                let budget = crate::compiler::build_budget::BuildBudgetScope::enter();
                let end_tokens = end_tokens.to_vec();
                let compile_options = options.clone();
                budget.install(move || {
                    crate::error::catch_template_attempt(move || -> Result<RuntimeConstraint> {
                        prepared.precompile_for_compile(vocab, &compile_options)?;
                        let constraint = prepared.materialize(
                            vocab,
                            &mut HashMap::new(),
                            compile_options.selected_boundary(),
                        )?;
                        ensure_runnable_constraint(&constraint)?;
                        constraint.with_end_tokens(&end_tokens)
                    })
                })
            };
            let attempt = build();
            match attempt {
                Ok(constraint) => Ok(constraint),
                Err(error) if options.can_fallback(&error) => {
                    // Opt-in experiment: one terminal-ended rescue attempt from
                    // the original flattened source, restricted to plain single
                    // modules. Without the switch, the typed decline is returned
                    // unchanged.
                    if requested == Engine::Auto && !any_retained && experiment.terminal_ended_rescue
                        && self.node.bindings.is_empty()
                        && !te_first
                    {
                        match try_rescue() {
                            Ok(constraint) => {
                                if crate::compiler::compile::compile_profile_enabled() {
                                    eprintln!(
                                        "[glrmask/profile][terminal_ended_rescue] strategy={requested:?} outcome=ok",
                                    );
                                }
                                route =
                                    crate::compiler::terminal_ended_rescue::Route::TerminalEnded;
                                outcome =
                                    crate::compiler::terminal_ended_rescue::RescueOutcome::Ok;
                                return Ok(constraint);
                            }
                            Err(rescue_error) => {
                                if crate::compiler::compile::compile_profile_enabled() {
                                    eprintln!(
                                        "[glrmask/profile][terminal_ended_rescue] strategy={requested:?} outcome=declined reason={rescue_error}",
                                    );
                                }
                                outcome =
                                    crate::compiler::terminal_ended_rescue::RescueOutcome::Declined(
                                        rescue_error.to_string(),
                                    );
                            }
                        }
                    }
                    if crate::compiler::compile::compile_profile_enabled() {
                        eprintln!(
                            "[glrmask/profile][template_decline] strategy={requested:?} stage={} reason={error}",
                            error.decline_stage(),
                        );
                    }
                    // No strategy switches to another engine on a decline.
                    Err(error)
                }
                Err(error) => Err(error),
            }
        })();
        crate::compiler::terminal_ended_rescue::report_route(
            experiment.report_route,
            route,
            requested,
            experiment,
            &outcome,
        );
        result
    }

    fn materialize(
        &self,
        vocab: &Vocab,
        cache: &mut HashMap<usize, RuntimeConstraint>,
        boundary_strategy: InternalBoundaryMaskStrategy,
    ) -> Result<RuntimeConstraint> {
        let id = Arc::as_ptr(&self.node) as usize;
        if let Some(c) = cache.get(&id) { return Ok(c.clone()); }
        let engine = best_retained(&self.node.prepared)
            .ok_or_else(|| error("missing local compilation"))?;
        let local = self.node.prepared.get(&engine.key()).ok_or_else(|| error("missing local compilation"))?;
        // A Lark grammar's inline schemas are bound in its own preparation. If
        // they are all it has, it links by itself. Externs beside them are still
        // open there, so all of its children are composed together below.
        let own_children = if local.slot_kinds.len() > local.bindings.len() {
            local.bindings.iter().map(|(name, binding)| {
                let ModuleBinding::Module(child) = binding else {
                    return Err(error("unexpected binding in a local preparation"));
                };
                Ok((name.clone(), Arc::new(child.link_with(engine.build_options())?)))
            }).collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        // Rebuilding the pre-composition parent is only needed when the rare
        // `Auto` boundary decline has to redo composition, so keep it in a
        // closure instead of snapshotting the composed constraint.
        let build_base = || -> Result<RuntimeConstraint> {
            let mut base = if local.bindings.is_empty() || !own_children.is_empty() {
                local.inner.as_ref().clone()
            } else {
                local.link_with(engine.build_options())?
            };
            base.materialize_composition_link_metadata_for_compilation().map_err(Error::Compilation)?;
            Ok(base)
        };
        let mut parent = build_base()?;
        let active = parent.late_grammar_slots.iter().map(|s| s.name.as_str()).collect::<BTreeSet<_>>();
        let bound = self.node.bindings.iter().filter(|(name, _)| active.contains(name.as_str())).map(|(name, value)| {
            let child = match value {
                BoundValue::Module(child) => child.materialize(vocab, cache, boundary_strategy)?,
                BoundValue::Compiled(c) => c.materialize(vocab, boundary_strategy)?,
                BoundValue::TokenSet(t) => self.event_adapter(t.range_pairs(), vocab, parent.has_template_parser(), engine)?,
            };
            Ok((name.clone(), Arc::new(child)))
        });
        let children = own_children.iter().cloned().map(Ok).chain(bound).collect::<Result<Vec<_>>>()?;
        let linked = !children.is_empty();
        let all_template = parent.has_template_parser()
            && children.iter().all(|(_, child)| child.has_template_parser());
        let mut child_token_union = Vec::new();
        for (_, child) in &children {
            if let crate::runtime::BoundaryTrigger::TokenSet(child_tokens) = &child.boundary_trigger {
                child_token_union.extend_from_slice(child_tokens);
            }
        }
        if linked {
            // As in `compile`: no scan of the shared weights while the link adds to them.
            let _interner_cleanup = crate::ds::weight::defer_weight_interner_cleanup();
            // Composition consumes the pre-composition parent. Factor it into
            // a closure so the rare `Auto` decline can redo composition from
            // the same inputs without a full `Constraint` snapshot per build.
            let want_static_boundary = boundary_strategy == InternalBoundaryMaskStrategy::ParserDwa
                || (boundary_strategy == InternalBoundaryMaskStrategy::Auto
                    && all_template && matches!(engine, Engine::ParserDwa | Engine::Auto));
            let compose = |parent: RuntimeConstraint, static_boundary: bool| -> Result<RuntimeConstraint> {
                let composed = if all_template {
                    crate::error::catch_internal_invariant(|| {
                        if static_boundary {
                            crate::runtime::parser_backend::link::compose_owned_for_static(parent, children.clone(), vocab)
                        } else {
                            crate::runtime::parser_backend::link::compose_owned(parent, children.clone(), vocab)
                        }
                    })??
                } else {
                    crate::error::catch_internal_invariant(|| {
                        compose_named_children(parent, &children, vocab, SegmentedBoundaryBackend::Dynamic)
                    })??
                };
                Ok(composed)
            };
            // Reject an incompatible explicit static request before constructing
            // any dynamic coordinator. Retained parts keep their machinery.
            if boundary_strategy == InternalBoundaryMaskStrategy::ParserDwa && !all_template {
                return Err(Error::StrategyUnsupported(
                    "static boundary masking requires table-free parser components".into(),
                ));
            }
            parent = compose(parent, want_static_boundary)?;
            if want_static_boundary {
                // A static boundary parser that declines on budget fails the build.
                let declined = {
                    #[cfg(test)]
                    let forced_decline = self
                        .node
                        .force_boundary_dwa_decline
                        .load(std::sync::atomic::Ordering::Relaxed);
                    #[cfg(not(test))]
                    let forced_decline = false;
                    if forced_decline {
                        true
                    } else {
                        match crate::compiler::template_boundary::install(&mut parent, vocab) {
                            Ok(()) => false,
                            Err(error) if crate::compiler::template_boundary::is_template_budget_decline(&error) => true,
                            Err(error) => return Err(error),
                        }
                    }
                };
                if declined {
                    return Err(Error::ResourceLimit(
                        crate::error::BOUNDARY_DWA_DECLINE.into(),
                    ));
                }
            }
            let target_b = target_boundary();
            apply_final_boundary_trigger(&mut parent, target_b)?;
            // A composed trigger is the union of the parent's own set and the
            // precomputed sets of its children. Sorted merge keeps this cheap.
            let mut tokens = parent
                .boundary_trigger
                .token_summary()
                .map(|tokens| tokens.to_vec())
                .unwrap_or_else(|| child_token_union.clone());
            tokens.extend_from_slice(&child_token_union);
            tokens.sort_unstable();
            tokens.dedup();
            parent.boundary_trigger = crate::runtime::BoundaryTrigger::TokenSet(Arc::from(
                tokens.into_boxed_slice(),
            ));
        }
        cache.insert(id, parent.clone());
        Ok(parent)
    }

    fn event_adapter(&self, ranges: &[(u32, u32)], vocab: &Vocab, native: bool, engine: Engine) -> Result<RuntimeConstraint> {
        let local = self.node.prepared.get(&engine.key()).ok_or_else(|| error("missing prepared event owner"))?;
        let leaf = local.event_adapters.leaf(ranges)?;
        Ok(leaf.compiled_for_representation(vocab, native)?.as_ref().clone())
    }

    pub(super) fn to_source(&self) -> Result<Grammar> {
        if !self.node.prepared.is_empty() {
            return Err(error("a Grammar expression cannot contain a Module"));
        }
        self.flatten_source()
    }

    // The whole composition as one source Grammar, with every bound child
    // inlined as a scoped source body. Retained work and settings are ignored.
    fn flatten_source(&self) -> Result<Grammar> {
        let mut grammar = self.node.source.as_ref().clone();
        for (name, value) in &self.node.bindings {
            let value = match value {
                BoundValue::Module(child) => GrammarValue::Source(Arc::new(child.flatten_source()?)),
                BoundValue::Compiled(_) => return Err(error("a compiled constraint cannot be flattened into source")),
                BoundValue::TokenSet(t) => GrammarValue::TokenSet(t.clone()),
            };
            grammar = grammar.bind_value(name, value)?;
        }
        Ok(grammar)
    }

    /// Serializes the module, including any precompiled work.
    pub fn save(&self) -> Vec<u8> {
        let body = with_deep_stack(|| artifact::save(self));
        crate::artifact_load::seal(crate::artifact_load::ArtifactKind::Module, &body)
    }
    /// Loads a saved module. May fail if saved by a different GLRMask version.
    pub fn load(bytes: &[u8]) -> Result<Self> {
        let body = crate::artifact_load::open(crate::artifact_load::ArtifactKind::Module, bytes)?;
        crate::artifact_load::guard(|| with_deep_stack(|| artifact::load(body, None)))
    }
}

#[cfg(test)]
pub(crate) mod static_build_probe {
    use super::*;
    use std::sync::Mutex;
    // Each count keeps a liveness check for its grammar, because a dropped
    // grammar's address can be reused by a grammar in a parallel test.
    type Key = (usize, u8);
    type Entry = (Box<dyn Fn() -> bool + Send>, usize);
    fn counts() -> &'static Mutex<HashMap<Key, Entry>> {
        static COUNTS: OnceLock<Mutex<HashMap<Key, Entry>>> = OnceLock::new();
        COUNTS.get_or_init(|| Mutex::new(HashMap::new()))
    }
    fn key(m: &Module) -> usize { Arc::as_ptr(&m.node.source.parsed_component) as usize }
    pub(crate) fn record(m: &Module, engine: Engine) {
        let mut counts = counts().lock().unwrap();
        let entry = counts.entry((key(m), engine.key())).or_insert_with(|| (Box::new(|| false), 0));
        if !(entry.0)() {
            let weak = Arc::downgrade(&m.node.source.parsed_component);
            *entry = (Box::new(move || weak.strong_count() > 0), 0);
        }
        entry.1 += 1;
    }
    /// Static preparations (ParserDwa and merged) built so far for this
    /// module's grammar.
    pub(crate) fn builds(m: &Module) -> usize {
        let source = key(m);
        counts().lock().unwrap().iter().filter(|((candidate, engine), entry)| {
            *candidate == source && (*engine == 1 || *engine == 3) && (entry.0)()
        }).map(|(_, entry)| entry.1).sum()
    }
    /// Preparations built for one exact engine.
    pub(crate) fn builds_for(m: &Module, engine: Engine) -> usize {
        counts().lock().unwrap().get(&(key(m), engine.key())).filter(|e| (e.0)()).map_or(0, |e| e.1)
    }
}

/// Records mixed-compile fallbacks on the calling test thread.
///
/// `build(mixed)` is matched on the caller, so a thread-local log attributes a
/// fallback to the compile that triggered it even when test threads run in
/// parallel.
#[cfg(test)]
pub(crate) mod mixed_compile_probe {
    use super::*;
    thread_local! {
        static FALLBACKS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    pub(crate) fn record(error: &Error) {
        FALLBACKS.with(|log| log.borrow_mut().push(error.to_string()));
    }
    /// Drains the fallback reasons recorded since the last call.
    pub(crate) fn take() -> Vec<String> {
        FALLBACKS.with(|log| std::mem::take(&mut *log.borrow_mut()))
    }
}

#[cfg(test)]
mod preparation_probe {
    use super::*;
    use std::sync::{Mutex, Condvar};
    use std::sync::atomic::{AtomicUsize, Ordering};
    pub(super) struct Probe {
        pub active: AtomicUsize,
        pub max: AtomicUsize,
        pub tasks: AtomicUsize,
        pub workers: usize,
        pub arrivals: Mutex<usize>,
        pub ready: Condvar,
        pub thread_ids: Mutex<BTreeSet<usize>>,
        pub pool_sizes: Mutex<BTreeSet<usize>>,
    }
    pub(super) fn registry() -> &'static Mutex<HashMap<usize, Arc<Probe>>> {
        static REGISTRY: OnceLock<Mutex<HashMap<usize, Arc<Probe>>>> = OnceLock::new();
        REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
    }
    pub(super) struct Guard(Option<Arc<Probe>>);
    pub(super) fn enter(m: &Module) -> Guard {
        let probe = registry().lock().unwrap().get(&(Arc::as_ptr(&m.node.source.parsed_component) as usize)).cloned();
        if let Some(p) = &probe {
            p.tasks.fetch_add(1, Ordering::SeqCst);
            let active = p.active.fetch_add(1, Ordering::SeqCst) + 1;
            p.max.fetch_max(active, Ordering::SeqCst);
            p.thread_ids.lock().unwrap().insert(rayon::current_thread_index().unwrap());
            p.pool_sizes.lock().unwrap().insert(rayon::current_num_threads());
            let mut arrivals = p.arrivals.lock().unwrap();
            *arrivals += 1;
            p.ready.notify_all();
            let (_arrivals, timeout) = p.ready.wait_timeout_while(arrivals, std::time::Duration::from_secs(10), |n| *n < p.workers).unwrap();
            assert!(!timeout.timed_out(), "independent definition tasks failed to enter concurrently");
        }
        Guard(probe)
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if let Some(p) = &self.0 {
                p.active.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }
}

#[cfg(test)]
mod precompile_boundary_tests {
    use super::*;
    use crate::__private::VocabExt as _;

    fn vocab() -> Vocab {
        let vocab = Vocab::from_entries_unchecked(vec![
            (0, b"x".to_vec()),
            (1, b"y".to_vec()),
            (2, b"xy".to_vec()),
        ]);
        vocab.prepare_for_compile();
        vocab
    }

    fn tokens(constraint: &RuntimeConstraint) -> Option<Arc<[u32]>> {
        match &constraint.boundary_trigger {
            crate::runtime::BoundaryTrigger::TokenSet(tokens) => Some(Arc::clone(tokens)),
            _ => None,
        }
    }

    fn decode_counts(module: &Module) -> Vec<usize> {
        let mut counts = Vec::new();
        for m in module.index().unwrap() {
            counts.extend(m.node.prepared.values().filter_map(|p| p.decodes()));
            for value in m.node.bindings.values() {
                if let BoundValue::Compiled(CompiledPart::Deferred { decoded, .. }) = value {
                    counts.push(decoded.decodes());
                }
            }
        }
        counts
    }

    #[test]
    fn a_loaded_module_decodes_its_saved_work_once() {
        let vocab = vocab();
        let child = Grammar::from_glrm(r#"start root; nt root = "x";"#).unwrap().compile(&vocab).unwrap();
        let mut parent = Module::new(&Grammar::from_glrm("extern grammar child start root nt root = child").unwrap());
        parent.precompile(&vocab).unwrap();
        parent.bind("child", Expr::from(&child)).unwrap();
        let bytes = parent.save();
        let run = |module: &Module| {
            let mut state = module.compile(&vocab).unwrap().start();
            assert!(state.commit_token(0));
            assert!(state.is_accepting());
        };

        // Without precompile, the first compile decodes each saved part and keeps it.
        let loaded = Module::load(&bytes).unwrap();
        assert!(matches!(loaded.node.bindings.get("child"), Some(BoundValue::Compiled(CompiledPart::Deferred { .. }))));
        let counts = decode_counts(&loaded);
        assert!(!counts.is_empty() && counts.iter().all(|&n| n == 0), "{counts:?}");
        for _ in 0..3 {
            run(&loaded);
        }
        let counts = decode_counts(&loaded);
        assert!(counts.iter().all(|&n| n == 1), "{counts:?}");

        // precompile decodes everything, bound constraints included; compile then decodes nothing.
        let mut loaded = Module::load(&bytes).unwrap();
        let before = loaded.clone();
        loaded.precompile(&vocab).unwrap();
        let counts = decode_counts(&before);
        assert!(!counts.is_empty() && counts.iter().all(|&n| n == 1), "{counts:?}");
        for _ in 0..3 {
            run(&loaded);
        }
        assert_eq!(decode_counts(&before), counts);
    }

    #[test]
    fn vocabulary_mismatch_messages_name_the_cause() {
        let vocab = vocab();
        let other = Vocab::from_entries_unchecked(vec![(0, b"x".to_vec()), (1, b"z".to_vec())]);
        other.prepare_for_compile();
        let foreign = Grammar::from_glrm(r#"start root; nt root = "x";"#).unwrap().compile(&other).unwrap();
        let mut parent = Module::new(&Grammar::from_glrm("extern grammar child start root nt root = child").unwrap());
        parent.precompile(&vocab).unwrap();
        let error = parent.clone().bind("child", Expr::from(&foreign)).expect_err("a constraint for another vocabulary");
        assert_eq!(error.kind(), crate::ErrorKind::VocabMismatch);
        let message = error.to_string();
        assert!(message.contains("child") && message.contains("belongs to a different vocabulary than the module"), "{message}");
        let error = parent.compile(&other).expect_err("compile for another vocabulary");
        assert_eq!(error.kind(), crate::ErrorKind::VocabMismatch);
        assert!(error.to_string().contains("the module belongs to a different vocabulary"), "{error}");
    }

    #[test]
    fn compiled_leaf_binding_does_not_prepare_a_wrapper() {
        let vocab = vocab();
        let child = Grammar::from_glrm(r#"start root; nt root = "x";"#).unwrap().compile(&vocab).unwrap();
        let mut parent = Module::new(&Grammar::from_glrm("extern grammar child start root nt root = child").unwrap());
        parent.precompile(&vocab).unwrap();
        let before = static_build_probe::builds(&parent);
        for expr in [Expr::from(&child), Expr::sequence([Expr::from(&child)])] {
            let mut request = parent.clone();
            request.bind("child", expr).unwrap();
            assert!(matches!(request.node.bindings.get("child"), Some(BoundValue::Compiled(_))));
            // The preparation traversal sees only the already-prepared parent.
            assert_eq!(request.index().unwrap().len(), 1);
            let result = request.compile(&vocab).unwrap();
            let mut state = result.start();
            assert!(state.commit_token(0));
            assert!(state.is_accepting());
            assert_eq!(static_build_probe::builds(&request), before);
        }
    }

    #[test]
    fn precompile_builds_tokens_and_compile_reuses_the_same_arc() {
        let vocab = vocab();
        let grammar = Grammar::from_ebnf(r#"start ::= "x" "y" | "xy""#).unwrap();

        let mut module = Module::new(&grammar);
        module.precompile(&vocab).expect("precompile");
        let prepared_trigger = module
            .node
            .prepared
            .values()
            .next()
            .and_then(|prepared| tokens(&prepared.prepared().inner))
            .expect("precompiled Module must carry a Tokens trigger");
        let compiled = module
            .compile_inner_with(&vocab, CompileOptions::default())
            .expect("compile after precompile");
        let compiled_trigger = tokens(&compiled).expect("compiled Module must carry Tokens");
        assert!(
            Arc::ptr_eq(&prepared_trigger, &compiled_trigger),
            "compile_with must reuse the precompiled Tokens Arc"
        );
        assert_eq!(prepared_trigger.as_ref(), compiled_trigger.as_ref());

        let plain = Module::new(&grammar)
            .compile_inner_with(&vocab, CompileOptions::default())
            .expect("plain compile");
        assert!(tokens(&plain).is_some(), "plain compile must build the default trigger");

        let bytes = module.save();
        let loaded = Module::load(&bytes).expect("Module artifact round-trip");
        let loaded_trigger = loaded
            .node
            .prepared
            .values()
            .next()
            .and_then(|prepared| tokens(&prepared.prepared().inner))
            .expect("loaded Module must keep its TokenSet");
        assert_eq!(loaded_trigger.as_ref(), prepared_trigger.as_ref());

        let constraint_bytes = compiled.save();
        let mut loaded_constraint = RuntimeConstraint::load(&constraint_bytes, &vocab).expect("Constraint round-trip");
        loaded_constraint
            .materialize_composition_metadata_for_compilation()
            .expect("materialize loaded metadata");
        let loaded_constraint_trigger = tokens(&loaded_constraint).expect("loaded Constraint must keep its TokenSet");
        assert_eq!(loaded_constraint_trigger.as_ref(), prepared_trigger.as_ref());

        let mut old = b"GLRASM01".to_vec();
        old.extend_from_slice(&bytes[8..]);
        let error = Module::load(&old).expect_err("old Module artifact must be rejected");
        assert!(error.to_string().contains("aren't a saved module"), "{error}");
    }

    #[test]
    fn compile_after_precompile_never_downgrades_static_parts() {
        let vocab = vocab();
        let grammar = Grammar::from_ebnf(r#"start ::= "x" "y" | "xy""#).unwrap();
        let mut module = Module::new(&grammar);
        module
            .precompile_with(
                &vocab,
                CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::ParserDwa),
            )
            .expect("precompile with ParserDwa");
        let prepared_trigger = module
            .node
            .prepared
            .get(&Engine::ParserDwa.key())
            .and_then(|prepared| tokens(&prepared.prepared().inner))
            .expect("ParserDwa preparation must carry a Tokens trigger");

        let compiled = module
            .compile_inner_with(
                &vocab,
                CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE),
            )
            .expect("TokenTrie compile after ParserDwa precompile");
        assert!(
            !compiled.uses_dynamic_runtime(),
            "a TokenTrie request must not replace retained static parts with dynamic compilation"
        );
        let compiled_trigger = tokens(&compiled).expect("compiled Module must carry Tokens");
        assert!(
            Arc::ptr_eq(&prepared_trigger, &compiled_trigger),
            "compile must reuse the precompiled Tokens Arc"
        );
        assert!(
            module.node.prepared.contains_key(&Engine::ParserDwa.key()),
            "compile must not discard the retained static part"
        );

        let expected = Module::new(&grammar)
            .compile_inner_with(&vocab, CompileOptions::default())
            .expect("plain ParserDwa compile");
        fn compare(a: &crate::ConstraintState, b: &crate::ConstraintState, depth: usize) {
            assert_eq!(a.mask(), b.mask(), "mask mismatch at depth {depth}");
            assert_eq!(a.is_accepting(), b.is_accepting(), "acceptance mismatch at depth {depth}");
            if depth == 0 { return; }
            for token in a.mask() {
                let mut next_a = a.clone();
                if !next_a.commit_token(token) { continue; }
                let mut next_b = b.clone();
                assert!(next_b.commit_token(token), "same masks accept the same token");
                compare(&next_a, &next_b, depth - 1);
            }
        }
        compare(&compiled.start(), &expected.start(), 3);
    }

    #[test]
    fn strongest_compatible_shared_source_preparation_is_reused() {
        let vocab = vocab();
        let source = Grammar::from_ebnf(r#"start ::= "x" | "xy""#).unwrap();
        let mut strong = Module::new(&source);
        let mut merged = Module::new(&source);
        let fast = CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE);
        let masks = CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS);
        strong.precompile_with(&vocab, masks.clone()).unwrap();
        merged.precompile_with(&vocab, MaskMode::C.compile_options()).unwrap();
        let strong_artifact = strong.node.prepared[&Engine::ParserDwa.key()].clone();
        let merged_artifact = merged.node.prepared[&Engine::MergedTokenTrie.key()].clone();
        let nstrong = static_build_probe::builds_for(&strong, Engine::ParserDwa);
        let nmerged = static_build_probe::builds_for(&merged, Engine::MergedTokenTrie);
        let host = Grammar::from_glrm("extern grammar A extern grammar B start s nt s = A B").unwrap();
        let mut parent = Module::new(&host);
        parent.bind("A", strong.clone()).unwrap();
        parent.bind("B", merged.clone()).unwrap();
        parent.precompile_with(&vocab, fast.clone()).unwrap();
        let BoundValue::Module(a) = parent.node.bindings.get("A").unwrap() else { panic!("A"); };
        let BoundValue::Module(b) = parent.node.bindings.get("B").unwrap() else { panic!("B"); };
        assert!(Arc::ptr_eq(&a.node.prepared[&Engine::ParserDwa.key()], &strong_artifact));
        assert!(Arc::ptr_eq(&b.node.prepared[&Engine::ParserDwa.key()], &strong_artifact));
        assert!(Arc::ptr_eq(&b.node.prepared[&Engine::MergedTokenTrie.key()], &merged_artifact));
        assert_eq!(static_build_probe::builds_for(&strong, Engine::ParserDwa), nstrong);
        assert_eq!(static_build_probe::builds_for(&merged, Engine::MergedTokenTrie), nmerged);
        let actual = parent.compile_inner_with(&vocab, fast).unwrap();
        let mut fresh = Module::new(&host);
        fresh.bind("A", Module::new(&source)).unwrap();
        fresh.bind("B", Module::new(&source)).unwrap();
        let expected = fresh.compile_inner_with(&vocab, masks).unwrap();
        same_language(&actual.start(), &expected.start(), 4);
    }

    #[test]
    fn shared_weak_preparation_does_not_suppress_requested_upgrade() {
        let vocab = vocab();
        let source = Grammar::from_ebnf(r#"start ::= "x" | "xy""#).unwrap();
        let mut child = Module::new(&source);
        child.precompile_with(&vocab, MaskMode::C.compile_options()).unwrap();
        let artifact = child.node.prepared[&Engine::MergedTokenTrie.key()].clone();
        let host = Grammar::from_glrm("extern grammar A extern grammar B start s nt s = A B").unwrap();
        let mut parent = Module::new(&host);
        parent.bind("A", child.clone()).unwrap();
        parent.bind("B", Module::new(&source)).unwrap();
        let before = static_build_probe::builds_for(&child, Engine::ParserDwa);
        parent.precompile_with(&vocab, CompileOptions::default()).unwrap();
        let BoundValue::Module(a) = parent.node.bindings.get("A").unwrap() else { panic!("A"); };
        let BoundValue::Module(b) = parent.node.bindings.get("B").unwrap() else { panic!("B"); };
        assert!(Arc::ptr_eq(&a.node.prepared[&Engine::MergedTokenTrie.key()], &artifact));
        assert!(Arc::ptr_eq(&a.node.prepared[&Engine::ParserDwa.key()], &b.node.prepared[&Engine::ParserDwa.key()]));
        assert_eq!(static_build_probe::builds_for(&child, Engine::ParserDwa), before + 1);
    }

    fn same_language(a: &crate::ConstraintState, b: &crate::ConstraintState, depth: usize) {
        let mask = a.mask();
        assert_eq!(mask, b.mask(), "mask mismatch at depth {depth}");
        assert_eq!(a.is_accepting(), b.is_accepting(), "acceptance mismatch at depth {depth}");
        if depth == 0 { return; }
        let tokens = mask.iter().enumerate().flat_map(|(word, bits)| {
            (0..32).filter(move |bit| bits & (1 << bit) != 0).map(move |bit| (word * 32 + bit) as u32)
        });
        for token in tokens {
            let mut next_a = a.clone();
            assert!(next_a.commit_token(token), "masked token commits");
            let mut next_b = b.clone();
            assert!(next_b.commit_token(token), "same masks accept the same token");
            same_language(&next_a, &next_b, depth - 1);
        }
    }

    const PARENT: &str = r#"glrm 1; start start; extern grammar child; nt start = "x" child | "y" child "x";"#;
    const CHILD: &str = r#"start ::= "y" | "x" "y" | "xy""#;

    fn assembly(precompile_parent: bool, precompile_child: bool) -> (Module, Module, Module) {
        let vocab = vocab();
        let static_options = CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::ParserDwa);
        let mut child = Module::new(&Grammar::from_ebnf(CHILD).unwrap());
        if precompile_child {
            child.precompile_with(&vocab, static_options.clone()).expect("precompile child");
        }
        let mut parent = Module::new(&Grammar::from_glrm(PARENT).unwrap());
        if precompile_parent {
            parent.precompile_with(&vocab, static_options).expect("precompile unbound parent");
        }
        let mut assembly = parent.clone();
        assembly.bind("child", child.clone()).expect("bind child");
        if precompile_parent { (assembly, child, parent) } else { (assembly, parent, child) }
    }

    fn reference(strategy: MaskMode) -> RuntimeConstraint {
        assembly(false, false)
            .0
            .compile_inner_with(&vocab(), strategy.compile_options())
            .expect("reference compile")
    }

    #[test]
    fn token_trie_compile_keeps_a_precompiled_child_static_and_the_parent_dynamic() {
        let vocab = vocab();
        let (module, dynamic_part, static_part) = assembly(false, true);
        let before = static_build_probe::builds(&dynamic_part);
        let static_before = static_build_probe::builds(&static_part);
        let mixed = module
            .compile_inner_with(&vocab, CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE))
            .expect("mixed compile");
        assert_eq!(static_build_probe::builds(&dynamic_part), before, "the non-precompiled part must not be built statically");
        assert_eq!(static_build_probe::builds(&static_part), static_before, "the precompiled part must be reused, not rebuilt");
        same_language(&mixed.start(), &reference(MaskMode::ParserDwa).start(), 4);
        same_language(&mixed.start(), &reference(MaskMode::A).start(), 4);
    }

    #[test]
    fn token_trie_compile_keeps_a_precompiled_parent_static_and_the_child_dynamic() {
        let vocab = vocab();
        let (module, dynamic_part, static_part) = assembly(true, false);
        let before = static_build_probe::builds(&dynamic_part);
        let static_before = static_build_probe::builds(&static_part);
        let mixed = module
            .compile_inner_with(&vocab, CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE))
            .expect("mixed compile");
        assert_eq!(static_build_probe::builds(&dynamic_part), before, "the non-precompiled part must not be built statically");
        assert_eq!(static_build_probe::builds(&static_part), static_before, "the precompiled part must be reused, not rebuilt");
        same_language(&mixed.start(), &reference(MaskMode::ParserDwa).start(), 4);
        same_language(&mixed.start(), &reference(MaskMode::A).start(), 4);
    }
}

#[cfg(test)]
mod b_shell_tests {
    use super::*;

    fn vocab() -> Vocab {
        Vocab::from_entries_unchecked(vec![
            (0, b"x".to_vec()),
            (1, b"a".to_vec()),
            (2, b"b".to_vec()),
            (3, b"y".to_vec()),
            (4, b"xay".to_vec()),
            (5, b"ab".to_vec()),
        ])
    }

    #[test]
    fn b_shell_survives_save_and_is_reused_by_an_lr_request() {
        let vocab = vocab();
        let grammar = Grammar::from_ebnf(r#"start ::= "x" ("a" | "b") "y" | "xay""#).unwrap();
        let mut module = Module::new(&grammar);
        module
            .precompile_with(&vocab, MaskMode::B.compile_options())
            .expect("precompile the B shell");
        assert!(module.node.prepared.contains_key(&Engine::TokenTrie.key()));

        let loaded = Module::load(&module.save()).expect("load the B shell");
        assert!(
            loaded.node.prepared.contains_key(&Engine::TokenTrie.key()),
            "the B shell must survive Module save/load",
        );
        let before = static_build_probe::builds_for(&loaded, Engine::TokenTrie);
        let compiled = loaded
            .compile_inner_with(&vocab, MaskMode::A.compile_options())
            .expect("compile an LR request over a B shell");
        assert!(compiled.uses_dynamic_runtime());
        assert_eq!(
            static_build_probe::builds_for(&loaded, Engine::TokenTrie),
            before,
            "the LR request rebuilt the retained B shell",
        );
        let reference = loaded
            .compile_inner_with(&vocab, MaskMode::ParserDwa.compile_options())
            .expect("ParserDwa reference");
        let mut left = reference.start();
        let mut right = compiled.start();
        assert_eq!(left.mask(), right.mask());
        for token in [0u32, 1, 3, 0] {
            assert_eq!(left.commit_token(token), right.commit_token(token));
            assert_eq!(left.mask(), right.mask());
            assert_eq!(left.is_accepting(), right.is_accepting());
        }
    }
}

#[cfg(test)]
mod module_precompile_tests {
    use super::*;

    fn vocab() -> Vocab {
        Vocab::from_entries_unchecked(vec![
            (0, b"x".to_vec()), (1, b"a".to_vec()), (2, b"b".to_vec()),
            (3, b"y".to_vec()), (4, b"xay".to_vec()), (5, b"ab".to_vec()),
        ])
    }

    const HOST: &str = "glrm 1; start start; extern grammar child; nt start = \"x\" child \"y\";";

    #[test]
    fn module_precompile_retains_its_work() {
        let vocab = vocab();
        let options = CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::ParserDwa);
        let child = Grammar::from_ebnf(r#"start ::= "a""#).unwrap();

        let mut module = Module::new(&child);
        module.precompile_with(&vocab, options).expect("module precompile");
        let builds = static_build_probe::builds(&module);
        assert_eq!(builds, 1, "precompiling the grammar must build and retain one static preparation");

        let compiled = module
            .compile_inner_with(&vocab, CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE))
            .expect("TokenTrie compile after a ParserDwa grammar precompile");
        assert!(!compiled.uses_dynamic_runtime(), "the returned Module must keep its retained static work");
        assert_eq!(static_build_probe::builds(&module), builds, "the static preparation must be reused, not rebuilt");
        assert!(module.node.prepared.contains_key(&Engine::ParserDwa.key()));

        // Composing through the returned Module still matches the explicit
        // Module::new + bind + precompile path.
        let mut parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
        parent.precompile(&vocab).expect("open parent precompile");
        parent.bind("child", module).expect("bind child");
        let composed = parent.compile_inner(&vocab).expect("compile composed modules");
        let mut state = composed.start();
        assert!(state.commit_token(4));
        assert!(state.is_accepting());

        let mut reference_parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
        reference_parent.bind("child", Module::new(&child)).expect("bind reference child");
        reference_parent.precompile(&vocab).expect("precompile reference parent");
        let reference = reference_parent.compile_inner(&vocab).expect("compile reference");
        assert_eq!(composed.start().mask(), reference.start().mask());
        assert_eq!(composed.start().is_accepting(), reference.start().is_accepting());
    }
}

#[cfg(test)]
mod boundary_gate_tests {
    use super::*;
    use crate::__private::VocabExt as _;

    fn vocab() -> Vocab {
        let vocab = Vocab::from_entries_unchecked(
            [b"x".as_slice(), b"y", b"z", b"x!", b"ab!", b"a", b"b", b" "]
                .into_iter()
                .enumerate()
                .map(|(id, bytes)| (id as u32, bytes.to_vec()))
                .collect(),
        );
        vocab.prepare_for_compile();
        vocab
    }

    fn compile_linked(parent: &str, child: Module, vocab: &Vocab) -> RuntimeConstraint {
        let mut module = Module::new(&Grammar::from_glrm(parent).unwrap());
        module.bind("child", child).expect("bind child");
        module
            .compile_inner_with(vocab, CompileOptions::default())
            .expect("compile linked")
    }

    fn walk(
        gated: &mut crate::ConstraintState,
        ungated: &mut crate::ConstraintState,
        depth: usize,
    ) {
        assert_eq!(gated.mask(), ungated.mask(), "mask mismatch at depth {depth}");
        if depth == 0 {
            return;
        }
        let allowed = gated.mask();
        for token in allowed {
            if ungated.mask().binary_search(&token).is_err() {
                continue;
            }
            let mut next_gated = gated.clone();
            let mut next_ungated = ungated.clone();
            if !next_gated.commit_token(token) {
                continue;
            }
            assert!(next_ungated
                .commit_token(token), "ungated commit must accept a gated token");
            walk(&mut next_gated, &mut next_ungated, depth - 1);
        }
    }

    fn assert_gate_agrees(composed: &RuntimeConstraint, label: &str) {
        assert!(
            matches!(composed.boundary_trigger, crate::runtime::BoundaryTrigger::TokenSet(_)),
            "{label}: expected a TokenSet gate"
        );
        let mut ungated = composed.clone();
        ungated.boundary_trigger = crate::runtime::BoundaryTrigger::None;
        let mut gated_state = composed.start();
        let mut ungated_state = ungated.start();
        walk(&mut gated_state, &mut ungated_state, 4);
    }

    /// There is currently no runtime mask path that reads
    /// `BoundaryTrigger::TokenSet`; it is retained composition metadata today.
    /// This guard pins that future consumers never change observable masks.
    #[test]
    fn token_set_gate_never_changes_masks() {
        let vocab = vocab();
        let child = Module::new(&Grammar::from_lark("start: \"y\"?").unwrap());
        let simple = compile_linked(
            r#"glrm 1; start start; extern grammar child; nt start = "x" child;"#,
            child.clone(),
            &vocab,
        );
        assert_gate_agrees(&simple, "nullable child");

        let postamble = compile_linked(
            r#"glrm 1; start start; extern grammar child; nt start = "x" child "y";"#,
            child.clone(),
            &vocab,
        );
        assert_gate_agrees(&postamble, "parent postamble");

        let mid_token = compile_linked(
            r#"glrm 1; start start; extern grammar child; nt start = child;"#,
            Module::new(&Grammar::from_ebnf(r#"start ::= "x""#).unwrap()),
            &vocab,
        );
        assert_gate_agrees(&mid_token, "child ends mid-token");

        let after_prefix = compile_linked(
            r#"glrm 1; start start; extern grammar child; nt start = "a" child;"#,
            Module::new(&Grammar::from_ebnf(r#"start ::= "b""#).unwrap()),
            &vocab,
        );
        assert_gate_agrees(&after_prefix, "bound slot after prefix");

        let recursive = compile_linked(
            r#"glrm 1; start start; extern grammar child; nt start = list; nt list = "x" child list | "z";"#,
            child.clone(),
            &vocab,
        );
        assert_gate_agrees(&recursive, "recursive parent");

        let nested_child = {
            let mut middle = Module::new(&Grammar::from_glrm(
                r#"glrm 1; start start; extern grammar child; nt start = "x" child;"#,
            ).unwrap());
            middle.bind("child", child).unwrap();
            middle
        };
        let nested = compile_linked(
            r#"glrm 1; start start; extern grammar child; nt start = "x" child;"#,
            nested_child,
            &vocab,
        );
        assert_gate_agrees(&nested, "two-level nested");

        let ignored = Grammar::from_lark("start: \"x\" \"y\"\n%ignore WS\nWS: /[ \\t]+/").unwrap()
            .compile_with_build_options(
                &vocab,
                BuildOptions::default().optimization(InternalMaskStrategy::ParserDwa),
            )
            .expect("ignore grammar");
        assert_gate_agrees(&ignored, "ignore/whitespace");
    }
}

#[cfg(test)]
mod boundary_strategy_tests {
    use super::*;
    use crate::__private::VocabExt as _;

    fn vocab() -> Vocab {
        let vocab = Vocab::from_entries_unchecked(vec![
            (0, b"x".to_vec()),
            (1, b"y".to_vec()),
            (2, b"z".to_vec()),
            (3, b"xy".to_vec()),
        ]);
        vocab.prepare_for_compile();
        vocab
    }

    #[test]
    fn token_trie_and_parser_dwa_boundaries_produce_identical_masks() {
        let vocab = vocab();
        let child = Module::new(&Grammar::from_ebnf(r#"start ::= "y" "z""#).unwrap());
        let compile = |strategy| {
            let mut parent = Module::new(&Grammar::from_glrm(
                r#"glrm 1; start start; extern grammar child; nt start = "x" child;"#,
            ).unwrap());
            parent.bind("child", child.clone()).unwrap();
            parent
                .compile_inner_with(
                    &vocab,
                    CompileOptions::default().internal_boundary_mask_strategy(strategy),
                )
                .unwrap()
        };
        let static_boundary = compile(InternalBoundaryMaskStrategy::ParserDwa);
        let token_trie = compile(InternalBoundaryMaskStrategy::TokenTrie);
        for prefix in [&[0u32][..0], &[0][..], &[0, 1][..]] {
            let mut a = static_boundary.start();
            let mut b = token_trie.start();
            for &token in prefix {
                assert!(a.commit_token(token));
                assert!(b.commit_token(token));
            }
            assert_eq!(a.mask(), b.mask(), "mask mismatch after {prefix:?}");
        }
    }
}

#[cfg(test)]
mod boundary_error_tests {
    use super::*;
    use crate::__private::VocabExt as _;

    #[test]
    fn parser_dwa_budget_decline_is_typed_and_token_trie_succeeds() {
        let vocab = {
            let vocab = Vocab::from_entries_unchecked(vec![(0, b"x".to_vec()), (1, b"y".to_vec())]);
            vocab.prepare_for_compile();
            vocab
        };
        let compile = |strategy| {
            let mut parent = Module::new(&Grammar::from_glrm(
                r#"glrm 1; start start; extern grammar child; nt start = "x" child;"#,
            ).unwrap());
            parent
                .bind("child", Module::new(&Grammar::from_ebnf(r#"start ::= "y""#).unwrap()))
                .unwrap();
            parent.force_boundary_dwa_decline();
            parent.compile_inner_with(
                &vocab,
                CompileOptions::default().internal_boundary_mask_strategy(strategy),
            )
        };
        let error = compile(InternalBoundaryMaskStrategy::ParserDwa).unwrap_err();
        match (error.kind(), error.message()) {
            (crate::ErrorKind::ResourceLimit, message) => {
                assert_eq!(message, crate::error::BOUNDARY_DWA_DECLINE);
                assert!(message.contains("FAST_COMPILE"));
            }
            other => panic!("expected ResourceLimit, got {other:?}"),
        }
        compile(InternalBoundaryMaskStrategy::TokenTrie).expect("TokenTrie must bypass the static boundary parser");
    }

    #[test]
    fn internal_auto_boundary_reports_the_static_decline() {
        let vocab = {
            let vocab = Vocab::from_entries_unchecked(vec![(0, b"x".to_vec()), (1, b"y".to_vec())]);
            vocab.prepare_for_compile();
            vocab
        };
        let compile = |strategy| {
            let mut parent = Module::new(&Grammar::from_glrm(
                r#"glrm 1; start start; extern grammar child; nt start = "x" child;"#,
            ).unwrap());
            parent
                .bind("child", Module::new(&Grammar::from_ebnf(r#"start ::= "y""#).unwrap()))
                .unwrap();
            parent.force_boundary_dwa_decline();
            parent.compile_inner_with(
                &vocab,
                CompileOptions::default().internal_boundary_mask_strategy(strategy),
            )
        };
        for strategy in [InternalBoundaryMaskStrategy::ParserDwa, InternalBoundaryMaskStrategy::Auto] {
            let error = compile(strategy).expect_err("a static boundary decline must fail the build");
            assert_eq!(error.kind(), crate::ErrorKind::ResourceLimit);
            assert_eq!(error.message(), crate::error::BOUNDARY_DWA_DECLINE);
        }
        compile(InternalBoundaryMaskStrategy::TokenTrie).expect("TokenTrie must build without the static boundary");
    }
}

#[cfg(test)]
mod public_preference_tests {
    use super::*;

    fn assert_static_without_dynamic_execution(c: &RuntimeConstraint) {
        assert!(c.has_local_static_mask_plan());
        assert!(!c.dynamic_mask_vocab.is_initialized());
        assert!(c.prepared_dynamic_execution_vocab.get().is_none());
        if let Some(overlay) = &c.static_dynamic_overlay {
            for component in &overlay.segmented_parser_components {
                assert_static_without_dynamic_execution(&component.constraint);
                if let Some(shard) = &component.boundary {
                    assert!(shard.mask_vocabulary.get().is_none());
                }
            }
        }
    }

    #[test]
    fn explicit_public_static_build_and_load_have_no_dynamic_execution_vocabulary() {
        let vocab = Vocab::new(vec![
            (0, b"x".to_vec()), (1, b"a".to_vec()), (2, b"y".to_vec()),
            (6, b"xay".to_vec()), (31, b"aa".to_vec()), (4096, b"a".to_vec()),
        ]).unwrap();
        let host = Grammar::from_glrm("extern grammar CHILD start root nt root = 'x' CHILD 'y'").unwrap();
        let child = Grammar::from_glrm("start item t A = 'a'+ nt item = A").unwrap();
        let mut parent = Module::new(&host);
        parent.bind("CHILD", Module::new(&child)).unwrap();
        let static_opts = CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS);
        let dynamic_opts = CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE);
        let compiled = parent.compile_inner_with(&vocab, static_opts).unwrap();
        let dynamic = parent.compile_inner_with(&vocab, dynamic_opts).unwrap();
        assert!(dynamic.uses_dynamic_runtime());
        assert_static_without_dynamic_execution(&compiled);
        let loaded = RuntimeConstraint::load(compiled.save(), &vocab).unwrap();
        for c in [&compiled, &loaded] {
            assert_static_without_dynamic_execution(c);
            let mut a = c.start();
            let mut b = dynamic.start();
            for token in [0, 1, 31, 2] {
                assert_eq!(a.mask(), b.mask());
                assert_eq!(a.commit_token(token), b.commit_token(token));
            }
            assert_eq!(a.mask(), b.mask());
            assert!(a.is_accepting() && b.is_accepting());
            assert_static_without_dynamic_execution(c);
        }
    }

    #[test]
    fn public_static_and_auto_do_not_retry_a_declined_boundary() {
        let vocab = Vocab::new(vec![
            (0, b"x".to_vec()), (1, b"y".to_vec()), (2, b"xy".to_vec()),
        ]).unwrap();
        let mut parent = Module::new(&Grammar::from_glrm(
            "extern grammar CHILD start root nt root = 'x' CHILD",
        ).unwrap());
        parent.bind("CHILD", Module::new(&Grammar::from_glrm(
            "start child nt child = 'y'",
        ).unwrap())).unwrap();
        parent.force_boundary_dwa_decline();
        for options in [CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS), CompileOptions::default()] {
            let error = parent.compile_inner_with(&vocab, options).unwrap_err();
            assert_eq!(error.kind(), crate::ErrorKind::ResourceLimit);
            assert!(error.message().contains("MaskStrategy::FAST_COMPILE"), "{error}");
        }
        parent.compile_inner_with(&vocab,
            CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE)).unwrap();
    }

    #[test]
    fn explicit_dynamic_composition_retains_static_children_without_preparing_them_dynamically() {
        let vocab = Vocab::new(vec![
            (0, b"x".to_vec()), (1, b"a".to_vec()), (2, b"y".to_vec()),
            (3, b"xay".to_vec()),
        ]).unwrap();
        let mut child = Module::new(&Grammar::from_glrm("start child nt child = 'a'").unwrap());
        child.precompile_with(&vocab, CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS)).unwrap();
        let mut parent = Module::new(&Grammar::from_glrm(
            "extern grammar CHILD start root nt root = 'x' CHILD 'y'",
        ).unwrap());
        parent.bind("CHILD", child).unwrap();
        let compiled = parent.compile_inner_with(&vocab,
            CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE)).unwrap();
        assert!(compiled.uses_dynamic_runtime());
        let overlay = compiled.static_dynamic_overlay.as_ref().unwrap();
        assert!(overlay.segmented_parser_components.iter().all(|part|
            part.boundary.as_ref().is_some_and(|shard| matches!(
                shard.backend, crate::runtime::SegmentedBoundaryShardBackend::DynamicDirect))));
        let retained = &overlay.segmented_parser_components[1].constraint;
        assert_static_without_dynamic_execution(retained);
        let mut state = compiled.start();
        assert!(state.commit_token(3));
        assert!(state.is_accepting());
        assert_static_without_dynamic_execution(retained);
    }

    #[test]
    fn explicit_static_composition_retains_compiled_dynamic_child_with_static_boundaries() {
        let vocab = Vocab::new(vec![
            (0, b"x".to_vec()), (1, b"a".to_vec()), (2, b"y".to_vec()),
            (3, b"xay".to_vec()),
        ]).unwrap();
        let dynamic_options = CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE);
        let static_options = CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS);
        let child = Grammar::from_glrm("start child nt child = 'a'").unwrap()
            .compile_with(&vocab, dynamic_options).unwrap();
        assert!(child.runtime().uses_dynamic_runtime());
        let mut parent = Module::new(&Grammar::from_glrm(
            "extern grammar CHILD start root nt root = 'x' CHILD 'y'",
        ).unwrap());
        parent.bind("CHILD", child).unwrap();
        let compiled = parent.compile_inner_with(&vocab, static_options).unwrap();
        assert!(compiled.has_local_static_mask_plan());
        assert!(!compiled.dynamic_mask_vocab.is_initialized());
        let overlay = compiled.static_dynamic_overlay.as_ref().unwrap();
        assert!(overlay.segmented_parser_components[1].constraint.uses_dynamic_runtime());
        for c in [compiled.clone(), RuntimeConstraint::load(compiled.save(), &vocab).unwrap()] {
            assert!(c.has_local_static_mask_plan());
            assert!(!c.dynamic_mask_vocab.is_initialized());
            let mut state = c.start();
            assert!(state.commit_token(3));
            assert!(state.is_accepting());
        }
    }

    #[test]
    fn auto_reports_a_deterministic_parser_decline_like_fast_masks() {
        let vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b"b".to_vec())]).unwrap();
        let source = Grammar::from_lark("start: \"a\"").unwrap();
        let mut module = Module::new(&source);
        module.force_parser_dwa_decline();
        let preferred = CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS);
        let fast = CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE);
        module.compile_inner_with(&vocab, fast).unwrap();
        for options in [preferred, CompileOptions::default()] {
            let compile = module.compile_inner_with(&vocab, options.clone()).unwrap_err();
            let precompile = module.precompile_with(&vocab, options).unwrap_err();
            for error in [compile, precompile] {
                assert!(error.message().contains("MaskStrategy::FAST_COMPILE"), "{error}");
            }
        }
    }
}
