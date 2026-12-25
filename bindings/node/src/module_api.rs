//! Canonical owned Module/Expr surface. No JS callback runs under a native lock.
use super::*;

#[napi]
pub struct NativeExpr { pub(super) inner: Handle<g::Expr> }

#[napi]
impl NativeExpr {
    #[napi(factory)]
    pub fn from_grammar(value: &NativeGrammar) -> napi::Result<Self> {
        call(|| Ok(Self { inner: Handle::new(g::Expr::from(live(&value.inner)?.clone())) }))
    }
    #[napi(factory)]
    pub fn from_module(value: &NativeModule) -> napi::Result<Self> {
        call(|| Ok(Self { inner: Handle::new(g::Expr::from(value.snapshot()?)) }))
    }
    #[napi(factory)]
    pub fn from_constraint(value: &NativeConstraint) -> napi::Result<Self> {
        call(|| Ok(Self { inner: Handle::new(g::Expr::from(live(&value.inner)?.as_ref())) }))
    }
    #[napi(factory)]
    pub fn from_token_set(value: &NativeTokenSet) -> napi::Result<Self> {
        call(|| Ok(Self { inner: Handle::new(g::Expr::from(live(&value.inner)?.clone())) }))
    }
    #[napi(factory)]
    pub fn literal(env: Env, bytes: Unknown<'_>) -> napi::Result<Self> {
        call(|| Ok(Self { inner: Handle::new(g::Expr::literal(arrays::bytes(&env, &bytes)?)) }))
    }
    #[napi(factory)]
    pub fn choice(values: Vec<ClassInstance<'_, NativeExpr>>) -> napi::Result<Self> {
        call(|| {
            let parts = values.iter().map(|v| live(&v.inner).map(|v| v.clone())).collect::<core::Result<Vec<_>>>()?;
            Ok(Self { inner: Handle::new(g::Expr::choice(parts)) })
        })
    }
    #[napi(factory)]
    pub fn sequence(values: Vec<ClassInstance<'_, NativeExpr>>) -> napi::Result<Self> {
        call(|| {
            let parts = values.iter().map(|v| live(&v.inner).map(|v| v.clone())).collect::<core::Result<Vec<_>>>()?;
            Ok(Self { inner: Handle::new(g::Expr::sequence(parts)) })
        })
    }
    #[napi]
    pub fn clone(&self) -> napi::Result<Self> { call(|| Ok(Self { inner: Handle::new(live(&self.inner)?.clone()) })) }
    #[napi]
    pub fn dispose(&self) -> napi::Result<()> { call(|| self.inner.close()) }
}

#[napi]
pub struct NativeModule { inner: Handle<g::Module> }
impl NativeModule {
    pub(super) fn new(module: g::Module) -> Self { Self { inner: Handle::new(module) } }
    pub(super) fn snapshot(&self) -> core::Result<g::Module> { Ok(live(&self.inner)?.clone()) }
    fn bind_value(&self, name: &str, value: impl Into<g::Expr>) -> core::Result<Self> {
        Ok(Self::new(self.snapshot()?.bind(name, value)?))
    }
}

#[napi]
impl NativeModule {
    #[napi(factory)]
    pub fn from_grammar(value: &NativeGrammar) -> napi::Result<Self> {
        call(|| Ok(Self::new(g::Module::new(&*live(&value.inner)?))))
    }
    #[napi(factory)]
    pub fn from_expr(value: &NativeExpr) -> napi::Result<Self> {
        call(|| Ok(Self::new(g::Module::from_expr(&*live(&value.inner)?)?)))
    }
    #[napi]
    pub fn clone(&self) -> napi::Result<Self> { call(|| Ok(Self::new(self.snapshot()?))) }
    #[napi]
    pub fn dispose(&self) -> napi::Result<()> { call(|| self.inner.close()) }

    #[napi]
    pub fn bind_grammar(&self, name: String, value: &NativeGrammar) -> napi::Result<Self> {
        call(|| {
            let child = live(&value.inner)?.clone();
            self.bind_value(&name, child)
        })
    }
    #[napi]
    pub fn bind_module(&self, name: String, value: &NativeModule) -> napi::Result<Self> {
        call(|| {
            let child = value.snapshot()?;
            self.bind_value(&name, child)
        })
    }
    #[napi]
    pub fn bind_constraint(&self, name: String, value: &NativeConstraint) -> napi::Result<Self> {
        call(|| {
            let child = live(&value.inner)?.as_ref().clone();
            self.bind_value(&name, child)
        })
    }
    #[napi]
    pub fn bind_expr(&self, name: String, value: &NativeExpr) -> napi::Result<Self> {
        call(|| {
            let child = live(&value.inner)?.clone();
            self.bind_value(&name, child)
        })
    }
    #[napi]
    pub fn bind_tokens(&self, name: String, value: &NativeTokenSet) -> napi::Result<Self> {
        call(|| {
            let child = live(&value.inner)?.clone();
            self.bind_value(&name, child)
        })
    }

    #[napi]
    pub fn externs(&self) -> napi::Result<Vec<NativeExtern>> {
        call(|| Ok(externs_to_native(self.snapshot()?.externs().iter())))
    }
    #[napi]
    pub fn unbound_externs(&self) -> napi::Result<Vec<NativeExtern>> {
        call(|| Ok(externs_to_native(self.snapshot()?.externs().unbound().iter())))
    }

    fn options(mode: f64) -> core::Result<g::CompileOptions> {
        Ok(core::compile_options(
            core::mask_strategy(uint(mode)?)?,
        ))
    }

    #[napi]
    pub fn precompile(&self, vocab: &NativeVocab, mode: f64) -> napi::Result<AsyncTask<ModulePrecompileTask>> {
        call(|| Ok(AsyncTask::new(ModulePrecompileTask {
            module: self.snapshot()?,
            vocab: live(&vocab.inner)?.clone(),
            options: Self::options(mode)?,
        })))
    }

    #[napi]
    pub fn compile(&self, vocab: &NativeVocab, mode: f64) -> napi::Result<AsyncTask<ModuleCompileTask>> {
        call(|| Ok(AsyncTask::new(ModuleCompileTask {
            module: self.snapshot()?,
            vocab: live(&vocab.inner)?.clone(),
            options: Self::options(mode)?,
        })))
    }

    #[napi]
    pub fn save(&self) -> napi::Result<AsyncTask<SaveTask>> {
        call(|| Ok(AsyncTask::new(SaveTask { object: SaveObject::Module(self.snapshot()?) })))
    }
}

pub struct ModuleCompileTask { module: g::Module, vocab: g::Vocab, options: g::CompileOptions }
#[napi]
impl Task for ModuleCompileTask {
    type Output = Arc<g::Constraint>;
    type JsValue = NativeConstraint;
    fn compute(&mut self) -> napi::Result<Self::Output> { call(|| Ok(Arc::new(self.module.compile_with(&self.vocab, self.options.clone())?))) }
    fn resolve(&mut self, _: Env, value: Self::Output) -> napi::Result<Self::JsValue> { Ok(NativeConstraint { inner: Handle::new(value) }) }
}

pub struct ModulePrecompileTask { module: g::Module, vocab: g::Vocab, options: g::CompileOptions }
#[napi]
impl Task for ModulePrecompileTask {
    type Output = g::Module;
    type JsValue = NativeModule;
    fn compute(&mut self) -> napi::Result<Self::Output> { call(|| Ok(self.module.precompile_with(&self.vocab, self.options.clone())?)) }
    fn resolve(&mut self, _: Env, value: Self::Output) -> napi::Result<NativeModule> { Ok(NativeModule::new(value)) }
}

pub struct LoadModuleTask { bytes: Vec<u8>, vocab: Option<g::Vocab> }
#[napi]
impl Task for LoadModuleTask {
    type Output = g::Module;
    type JsValue = NativeModule;
    fn compute(&mut self) -> napi::Result<Self::Output> {
        call(|| Ok(g::Module::load(self.bytes.as_slice(), self.vocab.as_ref())?))
    }
    fn resolve(&mut self, _: Env, value: Self::Output) -> napi::Result<NativeModule> { Ok(NativeModule::new(value)) }
}

#[napi]
pub fn load_module(env: Env, bytes: Unknown<'_>) -> napi::Result<AsyncTask<LoadModuleTask>> {
    call(|| Ok(AsyncTask::new(LoadModuleTask { bytes: arrays::bytes(&env, &bytes)?, vocab: None })))
}

#[napi]
pub fn load_module_for(env: Env, bytes: Unknown<'_>, vocab: &NativeVocab) -> napi::Result<AsyncTask<LoadModuleTask>> {
    call(|| Ok(AsyncTask::new(LoadModuleTask { bytes: arrays::bytes(&env, &bytes)?, vocab: Some(live(&vocab.inner)?.clone()) })))
}
