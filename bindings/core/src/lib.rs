#![recursion_limit = "256"]

//! Private ownership and validation support shared by the C and Node bindings.
//! No language binding reimplements the grammar compiler or decoding engine.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
pub use glrmask;

// C status codes are fixed by glrmask.h; a new kind needs a new status value there.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind { Syntax = 1, InvalidInput = 2, Compilation = 3, ResourceLimit = 4, StrategyUnsupported = 5, Serialization = 6, VocabMismatch = 7, BufferTooSmall = 8, Internal = 9, UnboundExtern = 10 }

#[derive(Debug)]
pub struct Error { pub kind: ErrorKind, pub message: String, panicked: bool }
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self { Self { kind, message: message.into(), panicked: false } }
    pub fn invalid(message: impl Into<String>) -> Self { Self::new(ErrorKind::InvalidInput, message) }
    pub fn closed() -> Self { Self::new(ErrorKind::InvalidInput, "object has been disposed") }
}
impl fmt::Display for Error { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.message) } }
impl std::error::Error for Error {}
impl From<glrmask::Error> for Error {
    fn from(error: glrmask::Error) -> Self {
        let kind = match error.kind() {
            glrmask::ErrorKind::InvalidInput => ErrorKind::InvalidInput,
            glrmask::ErrorKind::UnboundExtern => ErrorKind::UnboundExtern,
            glrmask::ErrorKind::Compilation => ErrorKind::Compilation,
            glrmask::ErrorKind::Syntax => ErrorKind::Syntax,
            glrmask::ErrorKind::ResourceLimit => ErrorKind::ResourceLimit,
            glrmask::ErrorKind::StrategyUnsupported => ErrorKind::StrategyUnsupported,
            glrmask::ErrorKind::Serialization => ErrorKind::Serialization,
            glrmask::ErrorKind::VocabMismatch => ErrorKind::VocabMismatch,
            glrmask::ErrorKind::BufferTooSmall => ErrorKind::BufferTooSmall,
            glrmask::ErrorKind::Internal => ErrorKind::Internal,
            _ => ErrorKind::Compilation,
        };
        Self::new(kind, error.to_string())
    }
}

/// Contain unwinding Rust panics at a foreign-language boundary. This cannot
/// recover process aborts (including allocation failure), or invalid C pointers.
pub fn guarded<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload.downcast_ref::<String>().map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied()).unwrap_or("unknown Rust panic");
            Err(Error { kind: ErrorKind::Internal, message: format!("GLRMask internal panic: {message}"), panicked: true })
        }
    }
}

/// Rejects a token ID above the maximum supported token ID, as the Rust API does.
pub fn token_id(id: u32) -> Result<u32> {
    if id > glrmask::__private::MAX_TOKEN_ID {
        return Err(Error::invalid(format!(
            "token ID {id} is outside the supported range"
        )));
    }
    Ok(id)
}

pub fn vocab(entries: Vec<(u32, Vec<u8>)>) -> Result<glrmask::Vocab> {
    guarded(|| glrmask::Vocab::new(entries).map_err(Into::into))
}

pub fn mask_strategy(val: u32) -> Result<glrmask::MaskStrategy> {
    match val {
        0 => Ok(glrmask::MaskStrategy::AUTO),
        1 => Ok(glrmask::MaskStrategy::FAST_COMPILE),
        2 => Ok(glrmask::MaskStrategy::FAST_MASKS),
        _ => Err(Error::invalid("unknown mask strategy; expected Auto (0), FastCompile (1) or FastMasks (2)")),
    }
}

pub fn compile_options(
    mask_strategy: glrmask::MaskStrategy,
) -> glrmask::CompileOptions {
    glrmask::CompileOptions::default()
        .mask_strategy(mask_strategy)
}

/// `None` is no limit. Zero is an error when the build starts.
pub fn with_limits(
    mut options: glrmask::CompileOptions,
    memory: Option<u64>,
    time: Option<std::time::Duration>,
) -> glrmask::CompileOptions {
    if let Some(bytes) = memory { options = options.memory_limit(bytes); }
    if let Some(time) = time { options = options.time_limit(time); }
    options
}

/// Foreign-language state owns its compiled constraint through the core Arc handle.
/// A panicking operation poisons this state; it must then be discarded.
pub struct State {
    state: glrmask::ConstraintState,
    mask_bit_len: usize,
    poisoned: AtomicBool,
}

impl State {
    pub fn start(owner: Arc<glrmask::Constraint>) -> Result<Self> {
        guarded(|| Ok(Self {
            state: owner.start(),
            mask_bit_len: owner.mask_bit_len(),
            poisoned: AtomicBool::new(false),
        }))
    }
    fn check(&self) -> Result<()> {
        if self.poisoned.load(Ordering::Relaxed) {
            Err(Error::new(ErrorKind::Internal, "state is unusable after an internal panic; discard it"))
        } else { Ok(()) }
    }
    fn read<T>(&self, f: impl FnOnce(&glrmask::ConstraintState) -> Result<T>) -> Result<T> {
        self.check()?;
        let result = guarded(|| f(&self.state));
        if result.as_ref().err().is_some_and(|e| e.panicked) { self.poisoned.store(true, Ordering::Relaxed); }
        result
    }
    fn write<T>(&mut self, f: impl FnOnce(&mut glrmask::ConstraintState) -> Result<T>) -> Result<T> {
        self.check()?;
        let result = guarded(|| f(&mut self.state));
        if result.as_ref().err().is_some_and(|e| e.panicked) { self.poisoned.store(true, Ordering::Relaxed); }
        result
    }
    pub fn try_clone(&self) -> Result<Self> {
        self.check()?;
        guarded(|| Ok(Self {
            state: self.state.clone(),
            mask_bit_len: self.mask_bit_len,
            poisoned: AtomicBool::new(false),
        }))
    }
    pub fn mask_bit_len(&self) -> usize { self.mask_bit_len }
    /// Rejects the state, exactly as a commit of an unknown token ID does.
    pub fn reject(&mut self) -> Result<()> {
        use glrmask::__private::ConstraintStateReject as _;
        self.write(|s| { s.reject(); Ok(()) })
    }
    pub fn mask(&self) -> Result<Vec<u32>> { self.read(|s| Ok(s.mask())) }
    pub fn fill_mask(&self, output: &mut [u32]) -> Result<()> {
        let required = self.mask_bit_len().div_ceil(32);
        if output.len() < required {
            return Err(Error::new(ErrorKind::BufferTooSmall, format!("mask needs at least {required} u32 words")));
        }
        self.read(|s| { s.fill_mask(output); Ok(()) })
    }
    pub fn commit_token(&mut self, id: u32) -> Result<bool> { self.write(|s| Ok(s.commit_token(id))) }
    pub fn commit_bytes(&mut self, bytes: &[u8]) -> Result<bool> { self.write(|s| Ok(s.commit_bytes(bytes))) }
    pub fn is_accepting(&self) -> Result<bool> { self.read(|s| Ok(s.is_accepting())) }
    pub fn is_terminated(&self) -> Result<bool> { self.read(|s| Ok(s.is_terminated())) }
    pub fn forced_bytes(&self) -> Result<Vec<u8>> { self.read(|s| Ok(s.forced_bytes())) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn state_retains_owner_and_clones_independently() {
        let vocab = vocab(vec![(0,b"a".to_vec()), (1,b"b".to_vec()), (31,b"ab".to_vec()), (32,b"a".to_vec()), (65,b"z".to_vec())]).unwrap();
        for mode in [0,1,2] {
            let grammar = glrmask::Grammar::from_lark("start: \"a\" \"b\"").unwrap();
            let module = glrmask::Module::new(&grammar);
            let options = compile_options(
                mask_strategy(mode).unwrap(),
            );
            let c = Arc::new(module.compile_with(&vocab, options).unwrap());
            let expected = c.start().mask();
            let mut a = State::start(c).unwrap();
            assert_eq!(a.mask().unwrap(), expected);
            let b = a.try_clone().unwrap();
            assert!(a.commit_token(31).unwrap());
            assert!(a.is_accepting().unwrap());
            assert!(!b.is_accepting().unwrap());
            let mut words = [u32::MAX;3];
            b.fill_mask(&mut words).unwrap();
            assert_eq!(&words[..expected.len()], expected.as_slice());
            assert!(words[expected.len()..].iter().all(|&w| w == 0));
            assert_eq!(b.fill_mask(&mut []).unwrap_err().kind, ErrorKind::BufferTooSmall);
        }
    }
    #[test]
    fn duplicate_ids_and_panics_are_errors() {
        assert!(vocab(vec![(1,vec![]),(1,vec![1])]).is_err());
        for id in [u32::MAX, 4_000_000_000, glrmask::__private::MAX_TOKEN_ID + 1] {
            assert_eq!(vocab(vec![(id, b"a".to_vec())]).unwrap_err().kind, ErrorKind::InvalidInput);
            assert_eq!(token_id(id).unwrap_err().kind, ErrorKind::InvalidInput);
        }
        assert_eq!(token_id(glrmask::__private::MAX_TOKEN_ID).unwrap(), glrmask::__private::MAX_TOKEN_ID);
        assert_eq!(guarded::<()>(|| panic!("test containment")).unwrap_err().kind, ErrorKind::Internal);
    }
    #[test]
    fn error_categories_match_cross_binding_table() {
        let v1 = glrmask::Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
        let v2 = glrmask::Vocab::new(vec![(0, b"z".to_vec())]).unwrap();
        assert_eq!(glrmask::Grammar::from_glrm("start s nt s = )").unwrap_err().kind(), glrmask::ErrorKind::Syntax);
        let g = glrmask::Grammar::from_glrm("start s extern token E nt s = E").unwrap();
        let mut m = glrmask::Module::new(&g);
        assert_eq!(m.bind("missing", glrmask::TokenSet::new([0])).unwrap_err().kind(), glrmask::ErrorKind::InvalidInput);
        let mut expr = glrmask::Expr::literal(b"a");
        for _ in 0..70 {
            expr = glrmask::Expr::sequence([expr.into()]);
        }
        assert_eq!(glrmask::Grammar::from_expr(&expr).unwrap_err().kind(), glrmask::ErrorKind::ResourceLimit);
        assert_eq!(glrmask::Module::load(b"bad", None).unwrap_err().kind(), glrmask::ErrorKind::Serialization);
        let mut pm = glrmask::Module::new(&glrmask::Grammar::from_lark("start: \"a\"").unwrap());
        pm.precompile(&v1).unwrap();
        assert_eq!(pm.compile(&v2).unwrap_err().kind(), glrmask::ErrorKind::VocabMismatch);
        let s = State::start(Arc::new(pm.compile(&v1).unwrap())).unwrap();
        assert_eq!(s.fill_mask(&mut []).unwrap_err().kind, ErrorKind::BufferTooSmall);
    }
}
