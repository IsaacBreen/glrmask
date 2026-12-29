#ifndef GLRMASK_H
#define GLRMASK_H

#define GLRMASK_VERSION_STRING "1.0.0-rc.5"

/* GLRMask C API, ABI revision 12.
 *
 * Lengths count elements, except where a name says bytes. Text is UTF-8 and
 * length-delimited; it doesn't need a NUL terminator. Vocabulary bytes may be
 * any bytes, including NUL and partial UTF-8 sequences.
 *
 * Every handle a function returns is yours: free it with the matching _free
 * function. Pass NULL for default compile options. Handles and memory you pass in are used only during the call. A
 * state keeps its constraint alive, so you may free the constraint first. A
 * clone is independent of the original. Pointers from *_data and
 * glrmask_externs_name stay valid until you free the handle they came from;
 * don't free them yourself.
 *
 * Pass live handles of the right type and valid, aligned memory; GLRMask can't
 * detect dangling pointers. A NULL array is allowed only with length 0. Don't
 * use a handle from two threads at once, or bind a grammar while another thread
 * reads it. A constraint can be shared across threads, with one state per
 * thread.
 *
 * Fallible functions (not frees or infallible accessors) return a status and set output handles to NULL on
 * failure. glrmask_error_message() describes the last failure on the current
 * thread.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#if defined(_WIN32) && defined(GLRMASK_SHARED)
# if defined(GLRMASK_BUILDING)
#  define GLRMASK_API __declspec(dllexport)
# else
#  define GLRMASK_API __declspec(dllimport)
# endif
#else
# define GLRMASK_API
#endif
#if defined(__cplusplus) && __cplusplus >= 201703L
# define GLRMASK_NODISCARD [[nodiscard]]
#elif defined(__GNUC__) || defined(__clang__)
# define GLRMASK_NODISCARD __attribute__((warn_unused_result))
#elif defined(_MSC_VER)
# include <sal.h>
# define GLRMASK_NODISCARD _Check_return_
#else
# define GLRMASK_NODISCARD
#endif
#ifdef __cplusplus
extern "C" {
#endif

/// Result of a fallible call. `GLRMASK_OK` means success; otherwise output handles
/// are set to NULL and `glrmask_error_message()` describes the failure.
typedef int32_t glrmask_status;
/// Status values. On failure an output handle is NULL. More kinds may be added.
/// Treat an unknown non-zero code as a failure.
enum {
    GLRMASK_OK=0,
    GLRMASK_ERROR_SYNTAX=1, ///< The grammar source (GLRM or Lark) or JSON Schema is malformed.
    GLRMASK_ERROR_INVALID_INPUT=2, ///< An invalid argument, binding or token ID.
    GLRMASK_ERROR_COMPILATION=3, ///< A valid grammar that GLRMask can't compile, including unsupported JSON Schema features and rules that can never finish.
    GLRMASK_ERROR_RESOURCE_LIMIT=4, ///< A resource limit, such as a size, memory or work budget, was exceeded.
    GLRMASK_ERROR_STRATEGY_UNSUPPORTED=5, ///< The chosen strategy can't handle this grammar; another strategy may work.
    GLRMASK_ERROR_SERIALIZATION=6, ///< Saved bytes are damaged or from another GLRMask version.
    GLRMASK_ERROR_VOCAB_MISMATCH=7, ///< A compiled artifact or module belongs to another vocabulary.
    GLRMASK_ERROR_BUFFER_TOO_SMALL=8, ///< The supplied output buffer is too small.
    GLRMASK_ERROR_INTERNAL=9, ///< A bug in GLRMask.
    GLRMASK_ERROR_UNBOUND_EXTERN=10 ///< An extern is still unbound.
};
/// How masks are computed.
enum {
    GLRMASK_MASK_STRATEGY_AUTO=0,         ///< The default. Currently resolves to `GLRMASK_MASK_STRATEGY_FAST_MASKS`.
    GLRMASK_MASK_STRATEGY_FAST_COMPILE=1, ///< Faster compilation, slower masks.
    GLRMASK_MASK_STRATEGY_FAST_MASKS=2    ///< Faster masks, slower compilation.
};
/// What an extern can be bound to. More kinds may be added.
enum {
    GLRMASK_EXTERN_TOKEN=0,    ///< A token set.
    GLRMASK_EXTERN_GRAMMAR=1   ///< A grammar, module, expression or token set.
};

/// Each token ID and its bytes.
typedef struct glrmask_vocab glrmask_vocab;
/// A set of token IDs.
typedef struct glrmask_token_set glrmask_token_set;

/// A grammar, written as source text or built from an expression.
typedef struct glrmask_grammar glrmask_grammar;
/// A partially compiled grammar.
typedef struct glrmask_module glrmask_module;
/// A grammar expression.
typedef struct glrmask_expr glrmask_expr;
/// A compiled grammar, ready to compute masks.
typedef struct glrmask_constraint glrmask_constraint;
/// The state of one generated sequence.
typedef struct glrmask_state glrmask_state;
typedef struct glrmask_bytes glrmask_bytes;
/// A read-only collection of extern declarations.
typedef struct glrmask_externs glrmask_externs;

/// One vocabulary entry: a token ID and its exact bytes.
typedef struct {
    uint32_t id;
    const uint8_t *bytes;
    size_t bytes_len;
} glrmask_vocab_entry;
/** A range of token IDs. `start` is included and `end` is not. */
typedef struct {
    uint32_t start;
    uint32_t end;
} glrmask_token_range;
/// Options for compiling a grammar or module. Set `struct_size` to
/// `sizeof(glrmask_compile_options)`; fields past `struct_size` count as zero.
typedef struct {
    size_t struct_size;
    uint32_t mask_strategy;           ///< A `GLRMASK_MASK_STRATEGY_*` value; 0 is Auto.
    uint32_t reserved[3];             ///< Reserved; must be zero.
    uint64_t memory_limit;            ///< Bytes that the build's tables may need, about; 0 is no limit.
    uint64_t time_limit_ms;           ///< Milliseconds that the build may take; 0 is no limit.
} glrmask_compile_options;
/// One part of an expression; `kind` is a `GLRMASK_PART_*` value.
typedef struct { uint32_t kind; const void* handle; } glrmask_expr_part;
/// The kinds of expression part: grammar, module, constraint, expression, token set.
enum {
    GLRMASK_PART_GRAMMAR=0,
    GLRMASK_PART_MODULE=1,
    GLRMASK_PART_EXPR=2,
    GLRMASK_PART_TOKEN_SET=3,
    GLRMASK_PART_CONSTRAINT=4
};

/// The ABI version these declarations describe; compare it with `glrmask_abi_version()`.
#define GLRMASK_ABI_VERSION 12
/// The library's ABI version. It changes only when an existing function or struct changes.
GLRMASK_API uint32_t glrmask_abi_version(void);
/// The GLRMask version, as a static string.
GLRMASK_API const char *glrmask_version(void);
/// The last error on this thread (empty string if none). Valid until the next
/// GLRMask call on this thread, except this error-message accessor.
GLRMASK_API const char *glrmask_error_message(void);
/// Initializes the caller-owned options buffer with defaults and its size in bytes.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_compile_options_init(glrmask_compile_options* opts,size_t struct_size);

/// Each token ID and its bytes.
///
/// Hugging Face tokenizers don't expose token bytes ([#2719](https://github.com/huggingface/tokenizers/issues/2719)). Converting their tokens to bytes is outside GLRMask's scope.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_vocab_new(const glrmask_vocab_entry* entries,size_t n,glrmask_vocab** out);
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_vocab_clone(const glrmask_vocab* vocab,glrmask_vocab** out);
GLRMASK_API void glrmask_vocab_free(glrmask_vocab* vocab);
/// Returns `GLRMASK_ERROR_INVALID_INPUT` for an ID of 2^24 or more.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_token_set_new(const uint32_t* ids,size_t n,glrmask_token_set** out);
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_token_set_from_ranges(const glrmask_token_range* ranges,size_t n,glrmask_token_set** out);
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_token_set_clone(const glrmask_token_set* token_set,glrmask_token_set** out);
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_token_set_equal(const glrmask_token_set* a,const glrmask_token_set* b,bool* out);
GLRMASK_API void glrmask_token_set_free(glrmask_token_set* token_set);

/// Parses GLRM grammar source.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_grammar_from_glrm(const char* source,size_t n,glrmask_grammar** out);
/// Parses Lark grammar source.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_grammar_from_lark(const char* source,size_t n,glrmask_grammar** out);
/// Parses JSON Schema source.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_grammar_from_json_schema(const char* source,size_t n,glrmask_grammar** out);

/// Builds a grammar from an `Expr`.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_grammar_from_expr(const glrmask_expr* expr,glrmask_grammar** out);
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_grammar_clone(const glrmask_grammar* grammar,glrmask_grammar** out);
GLRMASK_API void glrmask_grammar_free(glrmask_grammar* grammar);
/// All extern declarations.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_grammar_externs(const glrmask_grammar* grammar,glrmask_externs** out);
/// Compiles the grammar into a constraint.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_grammar_compile(const glrmask_grammar* grammar,const glrmask_vocab* vocab,const glrmask_compile_options* options,glrmask_constraint** out);

/// Creates a module from a grammar, with all its externs unbound.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_new(const glrmask_grammar* grammar,glrmask_module** out);
/// Creates a module from an `Expr`, which can contain modules, constraints and token sets.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_from_expr(const glrmask_expr* expr,glrmask_module** out);
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_clone(const glrmask_module* module,glrmask_module** out);
GLRMASK_API void glrmask_module_free(glrmask_module* module);
/// Binds an extern by name.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_bind_grammar(glrmask_module* module,const char* name,size_t name_len,const glrmask_grammar* value);
/// Binds an extern by name.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_bind_module(glrmask_module* module,const char* name,size_t name_len,const glrmask_module* value);
/// Binds an extern by name.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_bind_constraint(glrmask_module* module,const char* name,size_t name_len,const glrmask_constraint* value);
/// Binds an extern by name.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_bind_expr(glrmask_module* module,const char* name,size_t name_len,const glrmask_expr* value);
/// Binds an extern by name.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_bind_token_set(glrmask_module* module,const char* name,size_t name_len,const glrmask_token_set* value);
/// Compiles as much of the module as possible and ties it to `vocab`. Later `precompile` and `compile` calls must use the same `vocab`.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_precompile(glrmask_module* module,const glrmask_vocab* vocab,const glrmask_compile_options* options);
/// Finishes compiling the module and returns the constraint. A module that isn't tied to a vocabulary stays untied.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_compile(const glrmask_module* module,const glrmask_vocab* vocab,const glrmask_compile_options* options,glrmask_constraint** out);
/// All extern declarations, including bound externs.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_externs(const glrmask_module* module,glrmask_externs** out);
/// Only externs that still need bindings.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_unbound_externs(const glrmask_module* module,glrmask_externs** out);
/// Serializes the module, including any precompiled work.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_save(const glrmask_module* module,glrmask_bytes** out);
/// Loads a saved module. A module with compiled work needs the `vocab` it was compiled with; otherwise `vocab` may be NULL. May fail if saved by a different GLRMask version.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_module_load(const uint8_t* bytes,size_t n,const glrmask_vocab* vocab,glrmask_module** out);

/// Matches any one of `parts`.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_expr_choice(const glrmask_expr_part* parts,size_t n,glrmask_expr** out);
/// Matches `parts` in order.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_expr_sequence(const glrmask_expr_part* parts,size_t n,glrmask_expr** out);
/// Matches `bytes` exactly.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_expr_literal(const uint8_t* bytes,size_t n,glrmask_expr** out);
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_expr_clone(const glrmask_expr* expr,glrmask_expr** out);
GLRMASK_API void glrmask_expr_free(glrmask_expr* expr);

GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_constraint_clone(const glrmask_constraint* constraint,glrmask_constraint** out);
GLRMASK_API void glrmask_constraint_free(glrmask_constraint* constraint);
/// Starts a new sequence.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_constraint_start(const glrmask_constraint* constraint,glrmask_state** out);
/// The mask's length in bits (max token ID plus one).
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_constraint_mask_bit_len(const glrmask_constraint* constraint,size_t* out);
/// About how many bytes the constraint takes in memory, without the vocabulary.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_constraint_memory_size(const glrmask_constraint* constraint,size_t* out);

/// Serializes the constraint.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_constraint_save(const glrmask_constraint* constraint,glrmask_bytes** out);
/// Loads a saved constraint. May fail if saved by a different GLRMask version. Fails if `vocab` differs from the one it was compiled with.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_constraint_load(const uint8_t* bytes,size_t n,const glrmask_vocab* vocab,glrmask_constraint** out);

GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_state_clone(const glrmask_state* state,glrmask_state** out);
GLRMASK_API void glrmask_state_free(glrmask_state* state);
/// The mask's length in bits (max token ID plus one).
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_state_mask_bit_len(const glrmask_state* state,size_t* out);
/// Whether the output so far could end here. Writes a boolean to `out`.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_state_is_accepting(const glrmask_state* state,bool* out);
/// The allowed tokens, as packed uint32 words: token i is bit i % 32 of word i / 32.
/// Writes the words into `out` and sets any extra words to 0. Returns
/// `GLRMASK_ERROR_BUFFER_TOO_SMALL`, writing nothing, if `word_count` is below (N + 31) / 32,
/// where N is the state mask bit length.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_state_fill_mask(const glrmask_state* state,uint32_t* out,size_t word_count);
/// Whether nothing more can be committed. Writes a boolean to `out`.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_state_is_terminated(const glrmask_state* state,bool* out);
/// Advances the state by the token. If it isn't allowed, writes `false` to `allowed` and terminates the state.
/// Returns `GLRMASK_OK` on ordinary rejection; a non-OK status reports a failure.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_state_commit_token(glrmask_state* state,uint32_t id,bool* allowed);

/// Advances the state by the bytes. If they aren't allowed, writes `false` to `allowed` and terminates the state.
/// Returns `GLRMASK_OK` on ordinary rejection; a non-OK status reports a failure.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_state_commit_bytes(glrmask_state* state,const uint8_t* bytes,size_t n,bool* allowed);
/// The bytes that must come next.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_state_forced_bytes(const glrmask_state* state,glrmask_bytes** out);

/// Points `*out_data` at the contents, valid until the buffer is freed.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_bytes_data(const glrmask_bytes* bytes,const uint8_t** out_data,size_t* out_len);
GLRMASK_API void glrmask_bytes_free(glrmask_bytes* bytes);

GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_externs_len(const glrmask_externs* externs,size_t* out);
/// Returns the name of the extern at `index`; the name stays valid until the view is freed.
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_externs_name(const glrmask_externs* externs,size_t index,const char** out,size_t* n);
GLRMASK_NODISCARD GLRMASK_API glrmask_status glrmask_externs_kind(const glrmask_externs* externs,size_t index,uint32_t* out);
GLRMASK_API void glrmask_externs_free(glrmask_externs* externs);

#ifdef __cplusplus
}
#endif
#endif
