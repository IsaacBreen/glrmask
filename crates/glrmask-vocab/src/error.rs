//! GLRMask's public error type. It lives in this crate so that `Vocab::new` can
//! return it; the `glrmask` crate re-exports it as `glrmask::Error`.
use std::fmt;

/// A half-open byte range in the grammar source (empty for a point error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceSpan {
    start: usize,
    end: usize,
    line: usize,
    column: usize,
}

impl SourceSpan {
    /// Zero-based inclusive start byte offset in the grammar source.
    #[must_use]
    pub const fn start(&self) -> usize { self.start }

    /// Zero-based exclusive end byte offset in the grammar source; may equal the start.
    #[must_use]
    pub const fn end(&self) -> usize { self.end }


}

impl fmt::Display for SourceSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}, column {}", self.line, self.column)
    }
}

/// An error from GLRMask.
#[derive(Debug, Clone)]
pub struct Error {
    kind: ErrorKind,
    message: String,
    span: Option<SourceSpan>,
    /// The externs around the part that failed, outermost first.
    part: Option<String>,
}

/// What kind of error happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The grammar source (GLRM or Lark) or JSON Schema is malformed.
    Syntax,
    /// An invalid argument, binding or token ID.
    InvalidInput,
    /// An extern is still unbound.
    UnboundExtern,
    /// A valid grammar that GLRMask can't compile, including unsupported JSON Schema features and rules that can never finish.
    Compilation,
    /// A resource limit, such as a size, memory or work budget, was exceeded.
    ResourceLimit,
    /// The chosen strategy can't handle this grammar; another strategy may work.
    StrategyUnsupported,
    /// Saved bytes are damaged or from another GLRMask version.
    Serialization,
    /// A compiled artifact or module belongs to another vocabulary.
    VocabMismatch,
    /// The supplied output buffer is too small.
    BufferTooSmall,
    /// A bug in GLRMask.
    Internal,
}

impl Error {
    /// The category of this error.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            ErrorKind::Syntax => write!(f, "grammar error: {}", self.message)?,
            ErrorKind::ResourceLimit => write!(f, "resource limit exceeded: {}", self.message)?,
            ErrorKind::StrategyUnsupported => {
                write!(f, "unsupported by the chosen mask strategy: {}", self.message)?
            }
            ErrorKind::Serialization => write!(f, "cannot load saved bytes: {}", self.message)?,
            ErrorKind::Internal => write!(
                f,
                "internal error (a bug in GLRMask; please report it): {}",
                self.message
            )?,
            ErrorKind::InvalidInput | ErrorKind::UnboundExtern | ErrorKind::Compilation | ErrorKind::VocabMismatch | ErrorKind::BufferTooSmall => f.write_str(&self.message)?,
        }
        if let Some(span) = self.span {
            write!(f, " ({span})")?;
        }
        if let Some(part) = &self.part {
            write!(f, " (in the part bound to extern {part})")?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {}

/// Constructors and accessors for the rest of the workspace; not a stable API.
pub(crate) mod internal {
    use super::*;

    pub const fn new_source_span(start: usize, end: usize, line: usize, column: usize) -> SourceSpan {
        SourceSpan { start, end, line, column }
    }

    pub const fn source_span_line_column(span: &SourceSpan) -> (usize, usize) {
        (span.line, span.column)
    }

    /// A new error of `kind` with `message`.
    pub fn new_error(kind: ErrorKind, message: String) -> Error {
        Error { kind, message, span: None, part: None }
    }

    /// The error's message, without the kind prefix or source span.
    pub fn error_message(error: &Error) -> &str {
        &error.message
    }

    /// The same error with another message.
    pub fn with_message(mut error: Error, message: String) -> Error {
        error.message = message;
        error
    }

    /// Says that the error happened in the part bound to extern `name`. Call it from the inside out.
    pub fn in_extern(mut error: Error, name: &str) -> Error {
        error.part = Some(match error.part.take() {
            Some(inner) => format!("{name:?} > {inner}"),
            None => format!("{name:?}"),
        });
        error
    }

    /// Internal diagnostic coordinates, not part of the stable error API.
    pub fn error_source_span(error: &Error) -> Option<SourceSpan> { error.span }

    /// Sets the source span if it isn't set yet.
    pub fn with_source_span(mut error: Error, span: Option<SourceSpan>) -> Error {
        if error.span.is_none() {
            error.span = span;
        }
        error
    }
}
