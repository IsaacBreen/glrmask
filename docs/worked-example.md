# Worked example: constrained chat with Qwen3.5

Generate a weather request with [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Allow up to 64 thinking tokens, then require a JSON object and the model's end-of-turn token.

Install Python 3.10+ dependencies (tested with GLRMask 1.0.0rc1 and Transformers 5.24.1):

    pip install --pre glrmask "transformers>=5.24.1" torch numpy jsonschema gguf accelerate

The example downloads the official tokenizer and a [533 MB quantized GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF). On CPU, Transformers can dequantize the weights to float32 in memory.

```python
"""Constrain a real Qwen3.5 assistant turn, including its thinking-token budget."""
import itertools
import json
import os
import time

import numpy as np
import torch
from glrmask import Grammar, MaskStrategy, Module, TokenSet, Vocab
from jsonschema import validate
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3.5-0.8B"
N = 64
schema = {
    "type": "object",
    "properties": {
        "city": {"enum": ["Perth", "Sydney", "Melbourne"]},
        "unit": {"enum": ["celsius", "fahrenheit"]},
    },
    "required": ["city", "unit"],
    "additionalProperties": False,
}


def token_bytes(tokenizer, excluded):
    # Qwen's byte-level BPE alphabet (the GPT-2 byte-to-Unicode mapping).
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    alphabet = direct + [256 + n for n in range(256 - len(direct))]
    byte_order = direct + [b for b in range(256) if b not in direct]
    inverse = dict(zip(map(chr, alphabet), byte_order))
    added = tokenizer.added_tokens_decoder
    return {
        i: (token.encode("utf-8") if i in added else bytes(inverse[c] for c in token))
        for token, i in tokenizer.get_vocab().items()
        if i not in excluded
    }


def token_ranges(ids):
    # Compress contiguous IDs into half-open Python ranges.
    for _, run in itertools.groupby(enumerate(sorted(ids)), lambda pair: pair[1] - pair[0]):
        group = list(run)
        yield range(group[0][1], group[-1][1] + 1)


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    think_start = tokenizer.convert_tokens_to_ids("<think>")
    think_end = tokenizer.convert_tokens_to_ids("</think>")
    end_turn = tokenizer.eos_token_id
    excluded = set(tokenizer.all_special_ids) | {think_start, think_end, end_turn}
    # Treat the two dedicated thinking markers as controls even though Qwen
    # does not mark them special in tokenizer_config.json.
    byte_map = token_bytes(tokenizer, excluded)
    check = tokenizer.encode("Perth: 25°C ☀", add_special_tokens=False)
    assert b"".join(byte_map[i] for i in check).decode() == tokenizer.decode(check)
    vocab = Vocab(byte_map)

    grammar = Grammar.from_glrm(rf"""
        extern token THINK_START
        extern token ANY
        extern token THINK_END
        extern grammar ANSWER
        extern token END_TURN
        start reply
        nt reply = THINK_START "\n" ANY{{0,{N}}} THINK_END "\n\n" ANSWER END_TURN
    """)
    module = Module(grammar)
    module.bind("THINK_START", TokenSet([think_start]))
    module.bind("ANY", TokenSet(token_ranges(byte_map)))
    module.bind("THINK_END", TokenSet([think_end]))
    module.bind("ANSWER", Grammar.from_json_schema(json.dumps(schema)))
    module.bind("END_TURN", TokenSet([end_turn]))
    started = time.perf_counter()
    state = module.compile(vocab, mask_strategy=MaskStrategy.FAST_COMPILE).start()
    print(f"compile: {time.perf_counter() - started:.3f}s", flush=True)

    messages = [{"role": "user", "content":
        "Think briefly, then return a JSON weather request for Perth in Celsius. "
        "Use exactly the keys city and unit."}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=True, return_dict=False,
    )
    # The official template already prefills the opening thinking marker.
    opening = tokenizer.encode("<think>\n", add_special_tokens=False)
    assert prompt[-len(opening):] == opening
    for token in opening:
        assert state.commit_token(token)

    model = AutoModelForCausalLM.from_pretrained(
        "unsloth/Qwen3.5-0.8B-GGUF", gguf_file="Qwen3.5-0.8B-Q4_K_M.gguf",
        dtype=torch.float32,
    ).eval()
    output = []
    mask_us = []
    with torch.inference_mode():
        result = model(torch.tensor([prompt]), use_cache=True, logits_to_keep=1)
        started = time.perf_counter()
        for _ in range(N + 128):
            logits = result.logits[0, -1].float().numpy()
            before = time.perf_counter_ns()
            words = state.mask()
            mask_us.append((time.perf_counter_ns() - before) / 1000)
            bits = np.unpackbits(words.view(np.uint8), bitorder="little")[:state.mask_bit_len]
            allowed = np.zeros(logits.shape, dtype=bool)
            allowed[:len(bits)] = bits
            assert allowed.any(), "constraint has no continuation"
            token = int(np.where(allowed, logits, -np.inf).argmax())
            assert state.commit_token(token)
            output.append(token)
            if token == end_turn:
                break
            result = model(torch.tensor([[token]]), cache=result.past_key_values,
                           use_cache=True, logits_to_keep=1)
        elapsed = time.perf_counter() - started

    assert output[-1] == end_turn and state.is_accepting()
    boundary = output.index(think_end)
    assert boundary <= N
    answer = tokenizer.decode(output[boundary + 1:-1], skip_special_tokens=False)
    validate(json.loads(answer), schema)
    print("thinking:", tokenizer.decode(output[:boundary])[:300])
    print("answer:", answer.strip())
    print(f"thinking tokens: {boundary}/{N}; generated: {len(output)}; {len(output)/elapsed:.2f} tok/s")
    print(f"mask us max/p99/p50: {max(mask_us):.3f}/{np.percentile(mask_us,99):.3f}/{np.median(mask_us):.3f}")


if __name__ == "__main__":
    main()
```

Example output (thinking text shortened):

    thinking: Thinking Process: ...
    answer: {"city": "Perth", "unit": "celsius"}
    thinking tokens: 64/64

### Model-specific details

- **Vocabulary:** Qwen uses byte-level BPE. Invert its byte alphabet to recover the exact token bytes. The round-trip assertion checks a string containing multibyte characters.
- **Template:** The official template prefills the opening thinking marker and newline. Commit them to the constraint before generating the next token.
- **Control tokens:** Qwen dedicates token IDs to the thinking markers, although its tokenizer does not mark them special. Exclude these IDs and the tokenizer's special IDs from the byte map, then bind the control IDs explicitly. The mask also excludes unused padded logits.

On the Windows CPU test machine this generated 82 tokens at 3.21 tokens/s, including the full 64-token thinking budget. Mask latency max/p99/p50 was 929/201/0.209 ms in this run. FAST_COMPILE performed better than FAST_MASKS for the repeated large token set; these timings include the Python mask call and are specific to this example.
