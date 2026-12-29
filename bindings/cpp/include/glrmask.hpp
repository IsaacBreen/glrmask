#ifndef GLRMASK_HPP
#define GLRMASK_HPP
// GLRMask C++17 API. It wraps the C API in glrmask.h.
#include "glrmask.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace glrmask {
using TokenId = std::uint32_t;
/// A range of token IDs. `start` is included and `end` is not.
using TokenRange = glrmask_token_range;
using Bytes = std::vector<std::uint8_t>;

struct CompileOptions;
namespace detail {
inline glrmask_compile_options native_compile_options(const CompileOptions& options);
} // namespace detail

/// How masks are computed.
class MaskStrategy {
    std::uint32_t value_;
    explicit constexpr MaskStrategy(std::uint32_t value) noexcept : value_(value) {}
    friend glrmask_compile_options detail::native_compile_options(const CompileOptions&);
    friend struct std::hash<MaskStrategy>;
public:
    /// The default. Currently resolves to `FastMasks`.
    static const MaskStrategy Auto;
    /// Faster compilation, slower masks.
    static const MaskStrategy FastCompile;
    /// Faster masks, slower compilation.
    static const MaskStrategy FastMasks;
    constexpr bool operator==(const MaskStrategy& other) const noexcept { return value_ == other.value_; }
    constexpr bool operator!=(const MaskStrategy& other) const noexcept { return !(*this == other); }
};
inline constexpr MaskStrategy MaskStrategy::Auto{GLRMASK_MASK_STRATEGY_AUTO};
inline constexpr MaskStrategy MaskStrategy::FastCompile{GLRMASK_MASK_STRATEGY_FAST_COMPILE};
inline constexpr MaskStrategy MaskStrategy::FastMasks{GLRMASK_MASK_STRATEGY_FAST_MASKS};
} // namespace glrmask

namespace std {
template<> struct hash<glrmask::MaskStrategy> {
    size_t operator()(const glrmask::MaskStrategy& strategy) const noexcept {
        return hash<uint32_t>{}(strategy.value_);
    }
};
} // namespace std

namespace glrmask {

/// What an extern can be bound to. More kinds may be added.
enum class ExternKind : std::uint32_t {
    /// A token set.
    Token = GLRMASK_EXTERN_TOKEN,
    /// A grammar, module, expression or token set.
    Grammar = GLRMASK_EXTERN_GRAMMAR
};

/// The category of an error. More kinds may be added.
enum class ErrorKind : std::int32_t {
    /// The grammar source (GLRM or Lark) or JSON Schema is malformed.
    Syntax = GLRMASK_ERROR_SYNTAX,
    /// An invalid argument, binding or token ID.
    InvalidInput = GLRMASK_ERROR_INVALID_INPUT,
    /// An extern is still unbound.
    UnboundExtern = GLRMASK_ERROR_UNBOUND_EXTERN,
    /// A valid grammar that GLRMask can't compile, including unsupported JSON Schema features and rules that can never finish.
    Compilation = GLRMASK_ERROR_COMPILATION,
    /// A resource limit, such as a size, memory or work budget, was exceeded.
    ResourceLimit = GLRMASK_ERROR_RESOURCE_LIMIT,
    /// The chosen strategy can't handle this grammar; another strategy may work.
    StrategyUnsupported = GLRMASK_ERROR_STRATEGY_UNSUPPORTED,
    /// Saved bytes are damaged or from another GLRMask version.
    Serialization = GLRMASK_ERROR_SERIALIZATION,
    /// A compiled artifact or module belongs to another vocabulary.
    VocabMismatch = GLRMASK_ERROR_VOCAB_MISMATCH,
    /// The supplied output buffer is too small.
    BufferTooSmall = GLRMASK_ERROR_BUFFER_TOO_SMALL,
    /// A bug in GLRMask.
    Internal = GLRMASK_ERROR_INTERNAL,
};

/// An error from GLRMask.
class Error : public std::runtime_error {
    ErrorKind kind_;
public:
    Error(ErrorKind kind, const std::string& message) : std::runtime_error(message), kind_(kind) {}
    /// The category of this error.
    ErrorKind kind() const noexcept { return kind_; }
};

/// A named placeholder in a grammar.
class Extern {
    std::string name_;
    ExternKind kind_;
public:
    Extern(std::string name, ExternKind kind) : name_(std::move(name)), kind_(kind) {}
    const std::string& name() const noexcept { return name_; }
    ExternKind kind() const noexcept { return kind_; }
    bool operator==(const Extern& other) const { return name_ == other.name_ && kind_ == other.kind_; }
    bool operator!=(const Extern& other) const { return !(*this == other); }
};

/// A read-only mapping of extern names to `Extern`.
class Externs {
    std::vector<Extern> entries_;
    std::shared_ptr<std::vector<Extern>> unbound_;
    friend class Grammar;
    friend class Module;
    Externs() : entries_{}, unbound_{std::make_shared<std::vector<Extern>>()} {}
    explicit Externs(std::vector<Extern> entries, std::vector<Extern> unbound = {})
        : entries_(std::move(entries)), unbound_(std::make_shared<std::vector<Extern>>(std::move(unbound))) {}

public:
    using const_iterator = std::vector<Extern>::const_iterator;
    const_iterator begin() const noexcept { return entries_.begin(); }
    const_iterator end() const noexcept { return entries_.end(); }
    const_iterator cbegin() const noexcept { return entries_.cbegin(); }
    const_iterator cend() const noexcept { return entries_.cend(); }

    std::size_t size() const noexcept { return entries_.size(); }
    bool empty() const noexcept { return entries_.empty(); }


    std::optional<Extern> get(std::string_view name) const {
        for (const auto& item : entries_) {
            if (item.name() == name) return item;
        }
        return std::nullopt;
    }
    bool has(std::string_view name) const {
        for (const auto& item : entries_) {
            if (item.name() == name) return true;
        }
        return false;
    }

    /// Only externs that still need bindings.
    Externs unbound() const {
        if (!unbound_) return Externs{};
        return Externs(*unbound_, *unbound_);
    }
    bool operator==(const Externs& other) const {
        if (entries_ != other.entries_) return false;
        if (unbound_ && other.unbound_) return *unbound_ == *other.unbound_;
        return (!unbound_ || unbound_->empty()) && (!other.unbound_ || other.unbound_->empty());
    }
    bool operator!=(const Externs& other) const { return !(*this == other); }
};

/// Options for compiling a grammar or module.
struct CompileOptions {
    /// Defaults to `MaskStrategy::Auto`.
    MaskStrategy mask_strategy = MaskStrategy::Auto;
    /// Stops the build with `ErrorKind::ResourceLimit` when its tables need more than about this many bytes. No limit by default.
    std::optional<std::uint64_t> memory_limit{};
    /// Stops the build with `ErrorKind::ResourceLimit` when it takes longer. No limit by default.
    std::optional<std::chrono::milliseconds> time_limit{};
};

/// One vocabulary entry: a token ID and its exact bytes.
struct VocabEntry {
    TokenId id;
    Bytes bytes;
    VocabEntry(TokenId id_, Bytes bytes_) : id(id_), bytes(std::move(bytes_)) {}
    VocabEntry(TokenId id_, std::string_view bytes_) : id(id_), bytes(bytes_.begin(), bytes_.end()) {}
};

namespace detail {
inline glrmask_compile_options native_compile_options(const CompileOptions& options) {
    glrmask_compile_options native{};
    native.struct_size = sizeof(native);
    native.mask_strategy = options.mask_strategy.value_;
    if (options.memory_limit) {
        if (*options.memory_limit == 0) throw Error(ErrorKind::InvalidInput, "memory_limit must be at least 1 byte");
        native.memory_limit = *options.memory_limit;
    }
    if (options.time_limit) {
        if (options.time_limit->count() <= 0) throw Error(ErrorKind::InvalidInput, "time_limit must be more than zero");
        native.time_limit_ms = static_cast<std::uint64_t>(options.time_limit->count());
    }
    return native;
}
inline ErrorKind error_kind(glrmask_status status) noexcept {
    switch (status) {
        case GLRMASK_ERROR_SYNTAX: return ErrorKind::Syntax;
        case GLRMASK_ERROR_INVALID_INPUT: return ErrorKind::InvalidInput;
        case GLRMASK_ERROR_UNBOUND_EXTERN: return ErrorKind::UnboundExtern;
        case GLRMASK_ERROR_COMPILATION: return ErrorKind::Compilation;
        case GLRMASK_ERROR_RESOURCE_LIMIT: return ErrorKind::ResourceLimit;
        case GLRMASK_ERROR_STRATEGY_UNSUPPORTED: return ErrorKind::StrategyUnsupported;
        case GLRMASK_ERROR_SERIALIZATION: return ErrorKind::Serialization;
        case GLRMASK_ERROR_VOCAB_MISMATCH: return ErrorKind::VocabMismatch;
        case GLRMASK_ERROR_BUFFER_TOO_SMALL: return ErrorKind::BufferTooSmall;
        case GLRMASK_ERROR_INTERNAL: return ErrorKind::Internal;
        default: return ErrorKind::Internal;
    }
}
inline void check(glrmask_status status) {
    if (status == GLRMASK_OK) return;
    std::string message = glrmask_error_message();
    // Name the C++ strategy in hints from the C layer.
    const std::string c_name = "GLRMASK_MASK_STRATEGY_FAST_COMPILE";
    for (auto at = message.find(c_name); at != std::string::npos; at = message.find(c_name, at))
        message.replace(at, c_name.size(), "MaskStrategy::FastCompile");
    throw Error(error_kind(status), message);
}
template<class H, void(*Free)(H*), glrmask_status(*Clone)(const H*, H**)>
class Owned {
    std::unique_ptr<H, decltype(Free)> handle_;
protected:
    explicit Owned(H* handle) : handle_(handle, Free) {}
public:
    Owned(const Owned& other) : handle_(nullptr, Free) {
        H* handle = nullptr; check(Clone(other.native_handle(), &handle)); handle_.reset(handle);
    }
    Owned(Owned&&) noexcept = default;
    Owned& operator=(const Owned& other) { Owned copy(other); handle_.swap(copy.handle_); return *this; }
    Owned& operator=(Owned&&) noexcept = default;
    /// Borrows the live native handle; do not free it or retain it beyond this object.
    const H* native_handle() const {
        if (!handle_) throw Error(ErrorKind::InvalidInput, "object has been moved from");
        return handle_.get();
    }
    H* native_handle() {
        if (!handle_) throw Error(ErrorKind::InvalidInput, "object has been moved from");
        return handle_.get();
    }
};

inline Bytes take_bytes(glrmask_bytes* raw) {
    std::unique_ptr<glrmask_bytes, decltype(&glrmask_bytes_free)> owner(raw, glrmask_bytes_free);
    const std::uint8_t* data = nullptr; std::size_t len = 0;
    check(glrmask_bytes_data(raw, &data, &len));
    return len ? Bytes(data, data + len) : Bytes{};
}
inline std::vector<Extern> take_externs(glrmask_externs* raw) {
    std::unique_ptr<glrmask_externs, decltype(&glrmask_externs_free)> owner(raw, glrmask_externs_free);
    std::size_t len = 0; check(glrmask_externs_len(raw, &len));
    std::vector<Extern> result; result.reserve(len);
    for (std::size_t i = 0; i < len; ++i) {
        const char* name = nullptr; std::size_t n = 0; std::uint32_t kind = 0;
        check(glrmask_externs_name(raw, i, &name, &n));
        check(glrmask_externs_kind(raw, i, &kind));
        result.emplace_back(std::string(name, n), static_cast<ExternKind>(kind));
    }
    return result;
}
} // namespace detail

class Vocab;
class Grammar;
class Module;
class Expr;
class Constraint;
class ConstraintState;

/// A set of token IDs.
class TokenSet : public detail::Owned<glrmask_token_set, glrmask_token_set_free, glrmask_token_set_clone> {
    using Base = detail::Owned<glrmask_token_set, glrmask_token_set_free, glrmask_token_set_clone>;
    explicit TokenSet(glrmask_token_set* p) : Base(p) {}
public:
    /// Throws `glrmask::Error` (`ErrorKind::InvalidInput`) for an ID of 2^24 or more.
    explicit TokenSet(const std::vector<TokenId>& ids) : Base(create_ids(ids)) {}
    static TokenSet from_ranges(const std::vector<TokenRange>& ranges) {
        glrmask_token_set* p = nullptr; detail::check(glrmask_token_set_from_ranges(ranges.data(), ranges.size(), &p)); return TokenSet(p);
    }
    friend bool operator==(const TokenSet& a, const TokenSet& b) {
        bool equal = false;
        detail::check(glrmask_token_set_equal(a.native_handle(), b.native_handle(), &equal));
        return equal;
    }
    friend bool operator!=(const TokenSet& a, const TokenSet& b) { return !(a == b); }
private:
    static glrmask_token_set* create_ids(const std::vector<TokenId>& ids) {
        glrmask_token_set* p = nullptr; detail::check(glrmask_token_set_new(ids.data(), ids.size(), &p)); return p;
    }
};

/// Each token ID and its bytes.
class Vocab : public detail::Owned<glrmask_vocab, glrmask_vocab_free, glrmask_vocab_clone> {
    using Base = detail::Owned<glrmask_vocab, glrmask_vocab_free, glrmask_vocab_clone>;
    static glrmask_vocab* create(const std::vector<VocabEntry>& entries) {
        std::vector<glrmask_vocab_entry> native; native.reserve(entries.size());
        for (const auto& e : entries) native.push_back({e.id, e.bytes.data(), e.bytes.size()});
        glrmask_vocab* p = nullptr;
        detail::check(glrmask_vocab_new(native.data(), native.size(), &p)); return p;
    }
public:

    /// Hugging Face tokenizers don't expose token bytes ([#2719](https://github.com/huggingface/tokenizers/issues/2719)). Converting their tokens to bytes is outside GLRMask's scope.
    explicit Vocab(const std::vector<VocabEntry>& entries) : Base(create(entries)) {}
};

/// A grammar, written as source text or built from an expression.
class Grammar : public detail::Owned<glrmask_grammar, glrmask_grammar_free, glrmask_grammar_clone> {
    using Base = detail::Owned<glrmask_grammar, glrmask_grammar_free, glrmask_grammar_clone>;
    explicit Grammar(glrmask_grammar* p) : Base(p) {}
    static Grammar source(glrmask_status (*parse)(const char*, std::size_t, glrmask_grammar**), std::string_view text) {
        glrmask_grammar* p = nullptr; detail::check(parse(text.data(), text.size(), &p)); return Grammar(p);
    }
public:
    /// Parses [GLRM](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/docs/glrm-format.md) source.
    static Grammar from_glrm(std::string_view text) { return source(glrmask_grammar_from_glrm, text); }
    /// Parses [Lark](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/GUIDE.md#grammar-formats) source.
    static Grammar from_lark(std::string_view text) { return source(glrmask_grammar_from_lark, text); }
    /// Parses a [JSON Schema](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/GUIDE.md#grammar-formats), given as JSON text.
    static Grammar from_json_schema(std::string_view text) { return source(glrmask_grammar_from_json_schema, text); }

    /// Builds a grammar from an `Expr`.
    static Grammar from_expr(const Expr& value);
    /// All extern declarations.
    Externs externs() const {
        glrmask_externs* p_all = nullptr;
        detail::check(glrmask_grammar_externs(native_handle(), &p_all));
        auto all_items = detail::take_externs(p_all);
        // A grammar binds nothing, so every extern is unbound.
        auto unbound_items = all_items;
        return Externs(std::move(all_items), std::move(unbound_items));
    }
    /// Compiles the grammar into a constraint.
    Constraint compile(const Vocab& vocab, const CompileOptions& options = {}) const;
};

/// One part of an expression: a grammar, module, constraint, expression or token set.
class ExprPart {
    std::shared_ptr<const void> owner_;
    std::uint32_t kind_;
    glrmask_expr_part native() const;
    friend class Expr;
public:
    ExprPart(const Grammar&);
    ExprPart(const Module&);
    ExprPart(const Constraint&);
    ExprPart(const Expr&);
    ExprPart(const TokenSet&);
};

/// A grammar expression.
class Expr : public detail::Owned<glrmask_expr, glrmask_expr_free, glrmask_expr_clone> {
    using Base = detail::Owned<glrmask_expr, glrmask_expr_free, glrmask_expr_clone>;
    explicit Expr(glrmask_expr* p) : Base(p) {}
public:
    /// Matches any one of `values`.
    static Expr choice(const std::vector<ExprPart>& values) {
        std::vector<glrmask_expr_part> items; items.reserve(values.size());
        for (const auto& value : values) items.push_back(value.native());
        glrmask_expr* p = nullptr; detail::check(glrmask_expr_choice(items.data(), items.size(), &p)); return Expr(p);
    }
    /// Matches `values` in order.
    static Expr sequence(const std::vector<ExprPart>& values) {
        std::vector<glrmask_expr_part> items; items.reserve(values.size());
        for (const auto& value : values) items.push_back(value.native());
        glrmask_expr* p = nullptr; detail::check(glrmask_expr_sequence(items.data(), items.size(), &p)); return Expr(p);
    }
    /// Matches `data` exactly.
    static Expr literal(const std::uint8_t* data, std::size_t len) {
        glrmask_expr* p = nullptr; detail::check(glrmask_expr_literal(data, len, &p)); return Expr(p);
    }
    /// Matches `bytes` exactly.
    static Expr literal(std::string_view bytes) {
        return literal(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
    }
    /// Matches `bytes` exactly.
    static Expr literal(const Bytes& bytes) {
        return literal(bytes.data(), bytes.size());
    }
};

inline Grammar Grammar::from_expr(const Expr& value) {
    glrmask_grammar* p = nullptr; detail::check(glrmask_grammar_from_expr(value.native_handle(), &p)); return Grammar(p);
}

/// A partially compiled grammar.
class Module : public detail::Owned<glrmask_module, glrmask_module_free, glrmask_module_clone> {
    using Base = detail::Owned<glrmask_module, glrmask_module_free, glrmask_module_clone>;
    explicit Module(glrmask_module* p) : Base(p) {}
    friend class Grammar;
    static glrmask_module* create(const Grammar& grammar) {
        glrmask_module* p = nullptr; detail::check(glrmask_module_new(grammar.native_handle(), &p)); return p;
    }
    static glrmask_module* create(const Expr& expr) {
        glrmask_module* p = nullptr; detail::check(glrmask_module_from_expr(expr.native_handle(), &p)); return p;
    }
public:

    /// Creates a module from a grammar, with all its externs unbound.
    explicit Module(const Grammar& grammar) : Base(create(grammar)) {}
    /// Creates a module from an `Expr`, which can contain modules, constraints and token sets.
    explicit Module(const Expr& expr) : Base(create(expr)) {}

    /// All extern declarations, including bound externs.
    Externs externs() const {
        glrmask_externs* p_all = nullptr;
        detail::check(glrmask_module_externs(native_handle(), &p_all));
        auto all_items = detail::take_externs(p_all);

        glrmask_externs* p_unbound = nullptr;
        detail::check(glrmask_module_unbound_externs(native_handle(), &p_unbound));
        auto unbound_items = detail::take_externs(p_unbound);

        return Externs(std::move(all_items), std::move(unbound_items));
    }
    /// Binds an extern by name.
    void bind(std::string_view name, const Module& value) {
        detail::check(glrmask_module_bind_module(native_handle(), name.data(), name.size(), value.native_handle()));
    }
    /// Binds an extern by name.
    void bind(std::string_view name, const Grammar& value) {
        detail::check(glrmask_module_bind_grammar(native_handle(), name.data(), name.size(), value.native_handle()));
    }
    /// Binds an extern by name.
    void bind(std::string_view name, const Constraint& value);
    /// Binds an extern by name.
    void bind(std::string_view name, const Expr& value) {
        detail::check(glrmask_module_bind_expr(native_handle(), name.data(), name.size(), value.native_handle()));
    }
    /// Binds an extern by name.
    void bind(std::string_view name, const TokenSet& value) {
        detail::check(glrmask_module_bind_token_set(native_handle(), name.data(), name.size(), value.native_handle()));
    }

    /// Compiles as much of the module as possible and ties it to `vocab`. Later `precompile` and `compile` calls must use the same `vocab`.
    void precompile(const Vocab& vocab, const CompileOptions& options = {}) {
        const glrmask_compile_options native = detail::native_compile_options(options);
        detail::check(glrmask_module_precompile(native_handle(), vocab.native_handle(), &native));
    }
    /// Finishes compiling the module and returns the constraint. A module that isn't tied to a vocabulary stays untied.
    Constraint compile(const Vocab& vocab, const CompileOptions& options = {}) const;


    /// Serializes the module, including any precompiled work.
    Bytes save() const {
        glrmask_bytes* p = nullptr; detail::check(glrmask_module_save(native_handle(), &p)); return detail::take_bytes(p);
    }

    /// Loads a saved module that has no compiled work. May fail if saved by a different GLRMask version.
    static Module load(const Bytes& bytes) { return load(bytes.data(), bytes.size()); }
    /// Loads a saved module that has no compiled work. May fail if saved by a different GLRMask version.
    static Module load(const std::uint8_t* bytes, std::size_t size) {
        glrmask_module* p = nullptr; detail::check(glrmask_module_load(bytes, size, nullptr, &p)); return Module(p);
    }
    /// Loads a saved module with the `vocab` it was compiled with. May fail if saved by a different GLRMask version.
    static Module load(const Bytes& bytes, const Vocab& vocab) { return load(bytes.data(), bytes.size(), vocab); }
    /// Loads a saved module with the `vocab` it was compiled with. May fail if saved by a different GLRMask version.
    static Module load(const std::uint8_t* bytes, std::size_t size, const Vocab& vocab) {
        glrmask_module* p = nullptr; detail::check(glrmask_module_load(bytes, size, vocab.native_handle(), &p)); return Module(p);
    }
};

inline ExprPart::ExprPart(const Grammar& value) : owner_(std::make_shared<Grammar>(value)), kind_(GLRMASK_PART_GRAMMAR) {}
inline ExprPart::ExprPart(const Module& value) : owner_(std::make_shared<Module>(value)), kind_(GLRMASK_PART_MODULE) {}
inline ExprPart::ExprPart(const Expr& value) : owner_(std::make_shared<Expr>(value)), kind_(GLRMASK_PART_EXPR) {}
inline ExprPart::ExprPart(const TokenSet& value) : owner_(std::make_shared<TokenSet>(value)), kind_(GLRMASK_PART_TOKEN_SET) {}

/// A compiled grammar, ready to compute masks.
class Constraint : public detail::Owned<glrmask_constraint, glrmask_constraint_free, glrmask_constraint_clone> {
    using Base = detail::Owned<glrmask_constraint, glrmask_constraint_free, glrmask_constraint_clone>;
    explicit Constraint(glrmask_constraint* p) : Base(p) {}
    friend class Grammar; friend class Module;
public:
    /// Starts a new sequence.
    ConstraintState start() const;
    /// The mask's length in bits (max token ID plus one).
    std::size_t mask_bit_len() const { std::size_t n = 0; detail::check(glrmask_constraint_mask_bit_len(native_handle(), &n)); return n; }
    /// About how many bytes the constraint takes in memory, without the vocabulary.
    std::size_t memory_size() const { std::size_t n = 0; detail::check(glrmask_constraint_memory_size(native_handle(), &n)); return n; }

    /// Serializes the constraint.
    Bytes save() const { glrmask_bytes* p = nullptr; detail::check(glrmask_constraint_save(native_handle(), &p)); return detail::take_bytes(p); }
    /// Loads a saved constraint. May fail if saved by a different GLRMask version. Fails if `vocab` differs from the one it was compiled with.
    static Constraint load(const Bytes& bytes, const Vocab& vocab) { return load(bytes.data(), bytes.size(), vocab); }
    static Constraint load(const std::uint8_t* bytes, std::size_t size, const Vocab& vocab) {
        glrmask_constraint* p = nullptr; detail::check(glrmask_constraint_load(bytes, size, vocab.native_handle(), &p)); return Constraint(p);
    }
};

inline ExprPart::ExprPart(const Constraint& value) : owner_(std::make_shared<Constraint>(value)), kind_(GLRMASK_PART_CONSTRAINT) {}

inline glrmask_expr_part ExprPart::native() const {
    if (!owner_) throw Error(ErrorKind::InvalidInput, "object has been moved from");
    switch (kind_) {
        case GLRMASK_PART_GRAMMAR: return {kind_, static_cast<const Grammar*>(owner_.get())->native_handle()};
        case GLRMASK_PART_MODULE: return {kind_, static_cast<const Module*>(owner_.get())->native_handle()};
        case GLRMASK_PART_EXPR: return {kind_, static_cast<const Expr*>(owner_.get())->native_handle()};
        case GLRMASK_PART_TOKEN_SET: return {kind_, static_cast<const TokenSet*>(owner_.get())->native_handle()};
        case GLRMASK_PART_CONSTRAINT: return {kind_, static_cast<const Constraint*>(owner_.get())->native_handle()};
        default: throw Error(ErrorKind::InvalidInput, "invalid expression part");
    }
}

inline void Module::bind(std::string_view name, const Constraint& value) {
    detail::check(glrmask_module_bind_constraint(native_handle(), name.data(), name.size(), value.native_handle()));
}

/// The state of one generated sequence.
class ConstraintState : public detail::Owned<glrmask_state, glrmask_state_free, glrmask_state_clone> {
    using Base = detail::Owned<glrmask_state, glrmask_state_free, glrmask_state_clone>;
    explicit ConstraintState(glrmask_state* p) : Base(p) {}
    friend class Constraint;
public:
    /// The allowed tokens, as packed uint32 words: token i is bit i % 32 of word i / 32.
    std::vector<std::uint32_t> mask() const { std::vector<std::uint32_t> out((mask_bit_len() + 31) / 32); fill_mask(out); return out; }
    /// Like `mask()`, but writes the words into `output`. A longer one is fine: the extra words are set to 0.
    ///
    /// Throws `Error` if `word_count` is less than `(mask_bit_len() + 31) / 32`.
    void fill_mask(std::uint32_t* output, std::size_t word_count) const { detail::check(glrmask_state_fill_mask(native_handle(), output, word_count)); }
    /// Like `mask()`, but writes the words into `output`. A longer one is fine: the extra words are set to 0.
    void fill_mask(std::vector<std::uint32_t>& output) const { fill_mask(output.data(), output.size()); }
    /// The mask's length in bits (max token ID plus one).
    std::size_t mask_bit_len() const { std::size_t n = 0; detail::check(glrmask_state_mask_bit_len(native_handle(), &n)); return n; }
    /// Advances the state by the token. If it isn't allowed, returns `false` and terminates the state.
    [[nodiscard]] bool commit_token(TokenId id) { bool allowed = false; detail::check(glrmask_state_commit_token(native_handle(), id, &allowed)); return allowed; }
    /// Advances the state by the bytes. If they aren't allowed, returns `false` and terminates the state.
    [[nodiscard]] bool commit_bytes(const std::uint8_t* bytes, std::size_t size) { bool allowed = false; detail::check(glrmask_state_commit_bytes(native_handle(), bytes, size, &allowed)); return allowed; }
    /// Advances the state by the bytes. If they aren't allowed, returns `false` and terminates the state.
    [[nodiscard]] bool commit_bytes(const Bytes& bytes) { return commit_bytes(bytes.data(), bytes.size()); }
    /// Advances the state by the bytes. If they aren't allowed, returns `false` and terminates the state.
    [[nodiscard]] bool commit_bytes(std::string_view bytes) { return commit_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()); }
    /// The bytes that must come next.
    Bytes forced_bytes() const { glrmask_bytes* p = nullptr; detail::check(glrmask_state_forced_bytes(native_handle(), &p)); return detail::take_bytes(p); }
    /// Whether the output so far could end here.
    bool is_accepting() const { bool value = false; detail::check(glrmask_state_is_accepting(native_handle(), &value)); return value; }
    /// Whether nothing more can be committed.
    bool is_terminated() const { bool value = false; detail::check(glrmask_state_is_terminated(native_handle(), &value)); return value; }
};

inline Constraint Grammar::compile(const Vocab& vocab, const CompileOptions& options) const {
    const auto native = detail::native_compile_options(options); glrmask_constraint* p = nullptr;
    detail::check(glrmask_grammar_compile(native_handle(), vocab.native_handle(), &native, &p)); return Constraint(p);
}
inline Constraint Module::compile(const Vocab& vocab, const CompileOptions& options) const {
    const auto native = detail::native_compile_options(options); glrmask_constraint* p = nullptr;
    detail::check(glrmask_module_compile(native_handle(), vocab.native_handle(), &native, &p)); return Constraint(p);
}
inline ConstraintState Constraint::start() const {
    glrmask_state* p = nullptr; detail::check(glrmask_constraint_start(native_handle(), &p)); return ConstraintState(p);
}
inline const char* version() noexcept { return glrmask_version(); }
} // namespace glrmask
#endif
