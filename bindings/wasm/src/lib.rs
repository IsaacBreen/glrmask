#![recursion_limit = "256"]

//! WebAssembly (wasm-bindgen) bindings for GLRMask.
//! Public JS classes live in index.js and mirror bindings/node/index.cjs.

use glrmask_binding_core::{self as core, glrmask as g};
use std::cell::RefCell;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

fn error(e: core::Error) -> JsValue {
    let kind = match e.kind {
        core::ErrorKind::InvalidInput => "invalid_input",
        core::ErrorKind::UnboundExtern => "unbound_extern",
        core::ErrorKind::Compilation => "compilation",
        core::ErrorKind::BufferTooSmall => "buffer_too_small",
        core::ErrorKind::Syntax => "syntax",
        core::ErrorKind::ResourceLimit => "resource_limit",
        core::ErrorKind::StrategyUnsupported => "strategy_unsupported",
        core::ErrorKind::Serialization => "serialization",
        core::ErrorKind::VocabMismatch => "vocab_mismatch",
        core::ErrorKind::Internal => "internal",
    };
    JsError::new(&format!("glrmask:{kind}: {}", e.message)).into()
}

thread_local! {
    static LAST_PANIC: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Records the panic message before the WebAssembly build aborts, so JavaScript
/// can report it as an `internal` GLRMaskError.
fn record_panics() {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            let message = info.to_string();
            LAST_PANIC.with(|last| *last.borrow_mut() = Some(message));
        }));
    });
}

/// The message of the panic that stopped the module, if any.
#[wasm_bindgen(js_name = takePanicMessage)]
pub fn take_panic_message() -> Option<String> {
    LAST_PANIC.with(|last| last.borrow_mut().take())
}

fn call<T>(f: impl FnOnce() -> core::Result<T>) -> Result<T, JsValue> {
    record_panics();
    core::guarded(f).map_err(error)
}

struct Handle<T>(RefCell<Option<T>>);

impl<T> Handle<T> {
    fn new(value: T) -> Self {
        Self(RefCell::new(Some(value)))
    }
    fn close(&self) -> core::Result<()> {
        self.0.borrow_mut().take();
        Ok(())
    }
    fn get(&self) -> core::Result<std::cell::Ref<'_, T>> {
        let borrow = self.0.borrow();
        if borrow.is_none() {
            return Err(core::Error::closed());
        }
        Ok(std::cell::Ref::map(borrow, |opt| {
            opt.as_ref().expect("checked live handle")
        }))
    }
    fn get_mut(&self) -> core::Result<std::cell::RefMut<'_, T>> {
        let borrow = self.0.borrow_mut();
        if borrow.is_none() {
            return Err(core::Error::closed());
        }
        Ok(std::cell::RefMut::map(borrow, |opt| {
            opt.as_mut().expect("checked live handle")
        }))
    }
}

fn uint(value: f64) -> core::Result<u32> {
    if !value.is_finite() || value.fract() != 0.0 || !(0.0..=u32::MAX as f64).contains(&value) {
        return Err(core::Error::invalid("expected an integer from 0 to 4294967295"));
    }
    Ok(value as u32)
}

fn id(value: f64) -> core::Result<u32> {
    if !value.is_finite()
        || value.fract() != 0.0
        || !(0.0..=g::__private::MAX_TOKEN_ID as f64).contains(&value)
    {
        return Err(core::Error::invalid(format!(
            "token IDs must be integers from 0 to {}",
            g::__private::MAX_TOKEN_ID
        )));
    }
    Ok(value as u32)
}

fn externs_to_flat<'a>(values: impl IntoIterator<Item = &'a g::Extern>) -> Vec<String> {
    let mut items: Vec<_> = values
        .into_iter()
        .map(|e| {
            let kind = match e.kind() {
                g::ExternKind::Token => "token",
                g::ExternKind::Grammar => "grammar",
                _ => "unknown",
            };
            (e.name().to_string(), kind.to_string())
        })
        .collect();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Vec::with_capacity(items.len() * 2);
    for (name, kind) in items {
        out.push(name);
        out.push(kind);
    }
    out
}

fn compile_options(mode: f64) -> core::Result<g::CompileOptions> {
    Ok(core::compile_options(core::mask_strategy(uint(mode)?)?))
}

#[wasm_bindgen]
pub struct WasmVocab {
    inner: Handle<g::Vocab>,
}

#[wasm_bindgen]
impl WasmVocab {
    #[wasm_bindgen(js_name = fromFlat)]
    pub fn from_flat(token_ids: &[u32], flat_bytes: &[u8], lengths: &[u32]) -> Result<WasmVocab, JsValue> {
        call(|| {
            if token_ids.len() != lengths.len() {
                return Err(core::Error::invalid(
                    "vocabulary IDs and lengths have different lengths",
                ));
            }
            let mut entries = Vec::with_capacity(token_ids.len());
            let mut offset = 0usize;
            for (&tid, &len) in token_ids.iter().zip(lengths.iter()) {
                let tid = core::token_id(tid)?;
                let end = offset
                    .checked_add(len as usize)
                    .ok_or_else(|| core::Error::invalid("vocabulary byte offset overflow"))?;
                if end > flat_bytes.len() {
                    return Err(core::Error::invalid("vocabulary flat bytes truncated"));
                }
                entries.push((tid, flat_bytes[offset..end].to_vec()));
                offset = end;
            }
            Ok(Self {
                inner: Handle::new(core::vocab(entries)?),
            })
        })
    }

    #[wasm_bindgen(js_name = clone)]
    pub fn clone_handle(&self) -> Result<WasmVocab, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(self.inner.get()?.clone()),
            })
        })
    }

    pub fn dispose(&self) -> Result<(), JsValue> {
        call(|| self.inner.close())
    }
}

#[wasm_bindgen]
pub struct WasmTokenSet {
    inner: Handle<g::TokenSet>,
}

#[wasm_bindgen]
impl WasmTokenSet {
    #[wasm_bindgen(js_name = fromIds)]
    pub fn from_ids(values: &[f64]) -> Result<WasmTokenSet, JsValue> {
        call(|| {
            let parsed = values.iter().copied().map(id).collect::<core::Result<Vec<_>>>()?;
            Ok(Self {
                inner: Handle::new(g::TokenSet::new(parsed)),
            })
        })
    }

    #[wasm_bindgen(js_name = fromRanges)]
    pub fn from_ranges(starts: &[f64], ends: &[f64]) -> Result<WasmTokenSet, JsValue> {
        call(|| {
            if starts.len() != ends.len() {
                return Err(core::Error::invalid("range starts and ends differ in length"));
            }
            let mut out = Vec::new();
            for (&start, &end) in starts.iter().zip(ends.iter()) {
                if !start.is_finite()
                    || start.fract() != 0.0
                    || start < 0.0
                    || start > g::__private::MAX_TOKEN_ID as f64 + 1.0
                    || !end.is_finite()
                    || end.fract() != 0.0
                    || end < 0.0
                    || end > g::__private::MAX_TOKEN_ID as f64 + 1.0
                {
                    return Err(core::Error::invalid(
                        "ranges must have integer endpoints in the supported range, with the end excluded",
                    ));
                }
                if end < start {
                    return Err(core::Error::invalid("range start exceeds end"));
                }
                if end == start {
                    continue;
                }
                out.push(start as u32..end as u32);
            }
            Ok(Self {
                inner: Handle::new(g::TokenSet::from_ranges(out)),
            })
        })
    }

    #[wasm_bindgen(js_name = clone)]
    pub fn clone_handle(&self) -> Result<WasmTokenSet, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(self.inner.get()?.clone()),
            })
        })
    }

    pub fn dispose(&self) -> Result<(), JsValue> {
        call(|| self.inner.close())
    }

    pub fn equals(&self, other: &WasmTokenSet) -> Result<bool, JsValue> {
        call(|| Ok(*self.inner.get()? == *other.inner.get()?))
    }

    #[wasm_bindgen(js_name = toString)]
    pub fn to_string_js(&self) -> Result<String, JsValue> {
        call(|| Ok(format!("{:?}", *self.inner.get()?)))
    }
}

#[wasm_bindgen]
pub struct WasmGrammar {
    inner: Handle<g::Grammar>,
}

#[wasm_bindgen]
impl WasmGrammar {
    #[wasm_bindgen(js_name = fromSource)]
    pub fn from_source(format: &str, source: &str) -> Result<WasmGrammar, JsValue> {
        call(|| {
            let grammar = match format {
                "glrm" => g::Grammar::from_glrm(source)?,
                "json_schema" => g::Grammar::from_json_schema(source)?,
                "lark" => g::Grammar::from_lark(source)?,
                _ => return Err(core::Error::invalid("unknown grammar source format")),
            };
            Ok(Self {
                inner: Handle::new(grammar),
            })
        })
    }

    #[wasm_bindgen(js_name = fromExpr)]
    pub fn from_expr(value: &WasmExpr) -> Result<WasmGrammar, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Grammar::from_expr(&*value.inner.get()?)?),
            })
        })
    }

    pub fn externs(&self) -> Result<Vec<String>, JsValue> {
        call(|| Ok(externs_to_flat(self.inner.get()?.externs().iter())))
    }

    #[wasm_bindgen(js_name = unboundExterns)]
    pub fn unbound_externs(&self) -> Result<Vec<String>, JsValue> {
        call(|| Ok(externs_to_flat(self.inner.get()?.externs().unbound().iter())))
    }

    pub fn compile(&self, vocab: &WasmVocab, mode: f64) -> Result<WasmConstraint, JsValue> {
        call(|| {
            let m = g::Module::new(&*self.inner.get()?);
            let c = m.compile_with(&*vocab.inner.get()?, compile_options(mode)?)?;
            Ok(WasmConstraint {
                inner: Handle::new(Arc::new(c)),
            })
        })
    }

    #[wasm_bindgen(js_name = clone)]
    pub fn clone_handle(&self) -> Result<WasmGrammar, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(self.inner.get()?.clone()),
            })
        })
    }

    pub fn dispose(&self) -> Result<(), JsValue> {
        call(|| self.inner.close())
    }
}

#[wasm_bindgen]
pub struct WasmExpr {
    inner: Handle<g::Expr>,
}

#[wasm_bindgen]
impl WasmExpr {
    #[wasm_bindgen(js_name = fromGrammar)]
    pub fn from_grammar(value: &WasmGrammar) -> Result<WasmExpr, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Expr::from(value.inner.get()?.clone())),
            })
        })
    }

    #[wasm_bindgen(js_name = fromModule)]
    pub fn from_module(value: &WasmModule) -> Result<WasmExpr, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Expr::from(value.inner.get()?.clone())),
            })
        })
    }

    #[wasm_bindgen(js_name = fromConstraint)]
    pub fn from_constraint(value: &WasmConstraint) -> Result<WasmExpr, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Expr::from(value.inner.get()?.as_ref())),
            })
        })
    }

    #[wasm_bindgen(js_name = fromTokenSet)]
    pub fn from_token_set(value: &WasmTokenSet) -> Result<WasmExpr, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Expr::from(value.inner.get()?.clone())),
            })
        })
    }

    pub fn literal(bytes: &[u8]) -> Result<WasmExpr, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Expr::literal(bytes)),
            })
        })
    }

    #[wasm_bindgen(js_name = clone)]
    pub fn clone_handle(&self) -> Result<WasmExpr, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(self.inner.get()?.clone()),
            })
        })
    }

    pub fn dispose(&self) -> Result<(), JsValue> {
        call(|| self.inner.close())
    }
}

#[wasm_bindgen]
pub struct WasmExprBuilder {
    parts: Vec<g::Expr>,
}

impl Default for WasmExprBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl WasmExprBuilder {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self { parts: Vec::new() }
    }

    pub fn push(&mut self, expr: &WasmExpr) -> Result<(), JsValue> {
        call(|| {
            self.parts.push(expr.inner.get()?.clone());
            Ok(())
        })
    }

    #[wasm_bindgen(js_name = finishChoice)]
    pub fn finish_choice(self) -> Result<WasmExpr, JsValue> {
        call(|| {
            Ok(WasmExpr {
                inner: Handle::new(g::Expr::choice(self.parts)),
            })
        })
    }

    #[wasm_bindgen(js_name = finishSequence)]
    pub fn finish_sequence(self) -> Result<WasmExpr, JsValue> {
        call(|| {
            Ok(WasmExpr {
                inner: Handle::new(g::Expr::sequence(self.parts)),
            })
        })
    }
}

#[wasm_bindgen]
pub struct WasmModule {
    inner: Handle<g::Module>,
}

#[wasm_bindgen]
impl WasmModule {
    #[wasm_bindgen(js_name = fromGrammar)]
    pub fn from_grammar(value: &WasmGrammar) -> Result<WasmModule, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Module::new(&*value.inner.get()?)),
            })
        })
    }

    #[wasm_bindgen(js_name = fromExpr)]
    pub fn from_expr(value: &WasmExpr) -> Result<WasmModule, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Module::from_expr(&*value.inner.get()?)?),
            })
        })
    }

    #[wasm_bindgen(js_name = clone)]
    pub fn clone_handle(&self) -> Result<WasmModule, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(self.inner.get()?.clone()),
            })
        })
    }

    pub fn dispose(&self) -> Result<(), JsValue> {
        call(|| self.inner.close())
    }

    #[wasm_bindgen(js_name = bindGrammar)]
    pub fn bind_grammar(&self, name: &str, value: &WasmGrammar) -> Result<WasmModule, JsValue> {
        call(|| {
            let child = value.inner.get()?.clone();
            Ok(Self {
                inner: Handle::new(self.inner.get()?.bind(name, child)?),
            })
        })
    }

    #[wasm_bindgen(js_name = bindModule)]
    pub fn bind_module(&self, name: &str, value: &WasmModule) -> Result<WasmModule, JsValue> {
        call(|| {
            let child = value.inner.get()?.clone();
            Ok(Self {
                inner: Handle::new(self.inner.get()?.bind(name, child)?),
            })
        })
    }

    #[wasm_bindgen(js_name = bindConstraint)]
    pub fn bind_constraint(&self, name: &str, value: &WasmConstraint) -> Result<WasmModule, JsValue> {
        call(|| {
            let child = value.inner.get()?.as_ref().clone();
            Ok(Self {
                inner: Handle::new(self.inner.get()?.bind(name, child)?),
            })
        })
    }

    #[wasm_bindgen(js_name = bindExpr)]
    pub fn bind_expr(&self, name: &str, value: &WasmExpr) -> Result<WasmModule, JsValue> {
        call(|| {
            let child = value.inner.get()?.clone();
            Ok(Self {
                inner: Handle::new(self.inner.get()?.bind(name, child)?),
            })
        })
    }

    #[wasm_bindgen(js_name = bindTokens)]
    pub fn bind_tokens(&self, name: &str, value: &WasmTokenSet) -> Result<WasmModule, JsValue> {
        call(|| {
            let child = value.inner.get()?.clone();
            Ok(Self {
                inner: Handle::new(self.inner.get()?.bind(name, child)?),
            })
        })
    }

    pub fn externs(&self) -> Result<Vec<String>, JsValue> {
        call(|| Ok(externs_to_flat(self.inner.get()?.externs().iter())))
    }

    #[wasm_bindgen(js_name = unboundExterns)]
    pub fn unbound_externs(&self) -> Result<Vec<String>, JsValue> {
        call(|| Ok(externs_to_flat(self.inner.get()?.externs().unbound().iter())))
    }

    pub fn precompile(&self, vocab: &WasmVocab, mode: f64) -> Result<WasmModule, JsValue> {
        call(|| {
            let options = compile_options(mode)?;
            let vocab = vocab.inner.get()?;
            Ok(Self {
                inner: Handle::new(self.inner.get()?.precompile_with(&vocab, options)?),
            })
        })
    }

    pub fn compile(&self, vocab: &WasmVocab, mode: f64) -> Result<WasmConstraint, JsValue> {
        call(|| {
            let options = compile_options(mode)?;
            let vocab = vocab.inner.get()?;
            let c = self.inner.get()?.compile_with(&vocab, options)?;
            Ok(WasmConstraint {
                inner: Handle::new(Arc::new(c)),
            })
        })
    }

    pub fn save(&self) -> Result<Vec<u8>, JsValue> {
        call(|| Ok(self.inner.get()?.save()))
    }

    pub fn load(bytes: &[u8]) -> Result<WasmModule, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Module::load(bytes, None)?),
            })
        })
    }

    #[wasm_bindgen(js_name = loadFor)]
    pub fn load_for(bytes: &[u8], vocab: &WasmVocab) -> Result<WasmModule, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(g::Module::load(bytes, Some(&*vocab.inner.get()?))?),
            })
        })
    }
}

#[wasm_bindgen]
pub struct WasmConstraint {
    inner: Handle<Arc<g::Constraint>>,
}

#[wasm_bindgen]
impl WasmConstraint {
    #[wasm_bindgen(js_name = clone)]
    pub fn clone_handle(&self) -> Result<WasmConstraint, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(self.inner.get()?.clone()),
            })
        })
    }

    pub fn dispose(&self) -> Result<(), JsValue> {
        call(|| self.inner.close())
    }

    pub fn start(&self) -> Result<WasmState, JsValue> {
        call(|| {
            Ok(WasmState {
                inner: Handle::new(core::State::start(self.inner.get()?.clone())?),
            })
        })
    }

    #[wasm_bindgen(getter, js_name = maskBitLen)]
    pub fn mask_bit_len(&self) -> Result<f64, JsValue> {
        call(|| Ok(self.inner.get()?.mask_bit_len() as f64))
    }

    pub fn save(&self) -> Result<Vec<u8>, JsValue> {
        call(|| Ok(self.inner.get()?.save()))
    }

    pub fn load(bytes: &[u8], vocab: &WasmVocab) -> Result<WasmConstraint, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(Arc::new(g::Constraint::load(bytes, &*vocab.inner.get()?)?)),
            })
        })
    }
}

#[wasm_bindgen]
pub struct WasmState {
    inner: Handle<core::State>,
}

#[wasm_bindgen]
impl WasmState {
    #[wasm_bindgen(js_name = clone)]
    pub fn clone_handle(&self) -> Result<WasmState, JsValue> {
        call(|| {
            Ok(Self {
                inner: Handle::new(self.inner.get()?.try_clone()?),
            })
        })
    }

    pub fn dispose(&self) -> Result<(), JsValue> {
        call(|| self.inner.close())
    }

    #[wasm_bindgen(getter, js_name = maskBitLen)]
    pub fn mask_bit_len(&self) -> Result<f64, JsValue> {
        call(|| Ok(self.inner.get()?.mask_bit_len() as f64))
    }

    pub fn mask(&self) -> Result<Vec<u32>, JsValue> {
        call(|| self.inner.get()?.mask())
    }

    #[wasm_bindgen(js_name = fillMask)]
    pub fn fill_mask(&self, output: &mut [u32]) -> Result<(), JsValue> {
        call(|| self.inner.get()?.fill_mask(output))
    }

    #[wasm_bindgen(js_name = commitToken)]
    pub fn commit_token(&self, value: f64) -> Result<bool, JsValue> {
        call(|| {
            let mut state = self.inner.get_mut()?;
            if !value.is_finite()
                || value.fract() != 0.0
                || !(0.0..=u32::MAX as f64).contains(&value)
            {
                return Err(core::Error::invalid("token ID is outside the u32 range"));
            }
            state.commit_token(value as u32)
        })
    }

    #[wasm_bindgen(js_name = commitBytes)]
    pub fn commit_bytes(&self, bytes: &[u8]) -> Result<bool, JsValue> {
        call(|| self.inner.get_mut()?.commit_bytes(bytes))
    }

    #[wasm_bindgen(js_name = isAccepting)]
    pub fn is_accepting(&self) -> Result<bool, JsValue> {
        call(|| self.inner.get()?.is_accepting())
    }

    #[wasm_bindgen(js_name = isTerminated)]
    pub fn is_terminated(&self) -> Result<bool, JsValue> {
        call(|| self.inner.get()?.is_terminated())
    }

    #[wasm_bindgen(js_name = forcedBytes)]
    pub fn forced_bytes(&self) -> Result<Vec<u8>, JsValue> {
        call(|| self.inner.get()?.forced_bytes())
    }
}

#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}
