*This project has been created as part of the 42 curriculum by alsaleh.*

# call_me_maybe

## Description

call_me_maybe is a function calling system that translates natural language prompts into structured JSON function calls using a small language model (Qwen3-0.6B) and constrained decoding.

The goal is to bridge the gap between human language and machine-executable code. Given a sentence like "What is the sum of 2 and 3?", the system does not answer the question directly. Instead it produces a structured function call with the correct function name and argument values. A computer can then execute that function call and get the actual answer.

This is how modern AI assistants work under the hood — they translate what you say into precise instructions that computers can run. The challenge is that small language models are unreliable at producing valid JSON when prompted naively — they succeed only about 30% of the time. This project solves that using constrained decoding, which guarantees 100% valid JSON on every single output.

---

## Instructions

### Installation

Clone the repository and install all dependencies:

```bash
git clone <your_repo_url>
cd call_me_maybe
uv sync
```

### Running the program

Run with default input files:

```bash
uv run python -m src
```

Run with custom input files:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

### Other Makefile commands

```bash
make install   # install dependencies
make run       # run the program
make lint      # run flake8 and mypy
make debug     # run with pdb debugger
make clean     # remove cache files
```

---

## Example Usage

Input prompt file `data/input/function_calling_tests.json`:

```json
[
  {"prompt": "What is the sum of 2 and 3?"},
  {"prompt": "Greet shrek"}
]
```

Functions definition file `data/input/functions_definition.json`:

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {
      "a": {"type": "number"},
      "b": {"type": "number"}
    },
    "returns": {"type": "number"}
  },
  {
    "name": "fn_greet",
    "description": "Generate a greeting message for a person by name.",
    "parameters": {
      "name": {"type": "string"}
    },
    "returns": {"type": "string"}
  }
]
```

Output file `data/output/function_calls.json`:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": {"name": "shrek"}
  }
]
```

---

## Algorithm Explanation

The system uses constrained decoding to guarantee valid JSON output at every generation step.

### What is a token?

An LLM does not read or write text directly. It works with tokens — small chunks of text that each have a unique integer ID. A token might represent a whole word like "hello" (one token), part of a word like "fn" (one token), or a punctuation character like "{" (one token). The model used in this project has a vocabulary of approximately 151,000 tokens.

### What is a logit?

At each generation step, the model processes all tokens generated so far and produces a score called a logit for every single token in its vocabulary — all 151,000 of them simultaneously. A higher logit score means the model thinks that token is more likely to come next given the context. The token with the highest score is selected as the next output.

### What is constrained decoding?

Constrained decoding adds one step before selecting the highest-scoring token. Before picking the winner, the system looks at what has been written so far and determines which tokens are structurally valid at this exact position in the JSON. All invalid tokens have their logit score set to negative infinity using numpy, so they can never win. The model then selects the best token from the remaining valid options.

This means the model's intelligence is still doing the real work — understanding what the user wants, choosing the right function, extracting the right argument values. But the constrained decoder acts as a mathematical guarantee that the structural output is always correct. Invalid JSON is literally impossible because invalid tokens are blocked at every single step.

### The state machine

To know which tokens are valid at each step, the system tracks the current position in the JSON structure using a finite state machine with 14 states:

- START — nothing written yet, only the opening brace { is valid
- EXPECT_NAME_KEY — forces the model to write the literal key "name"
- EXPECT_COLON_AFTER_NAME_KEY — forces a colon :
- EXPECT_NAME_VALUE — allows only tokens that continue toward a known function name
- EXPECT_COMMA_AFTER_NAME — forces a comma ,
- EXPECT_PARAMETERS_KEY — forces the literal key "parameters"
- EXPECT_COLON_AFTER_PARAMETERS_KEY — forces a colon :
- EXPECT_PARAMETERS_OPEN_BRACE — forces an opening brace {
- EXPECT_PARAM_KEY_OR_CLOSE — allows only tokens that continue toward a known parameter name
- EXPECT_COLON_AFTER_PARAM_KEY — forces a colon :
- EXPECT_PARAM_VALUE — constrains based on parameter type (number, string, boolean)
- EXPECT_COMMA_OR_CLOSE_PARAMS — forces comma if more parameters remain, otherwise allows } or ,
- EXPECT_FINAL_CLOSE — forces the closing }
- DONE — generation complete, loop exits

### Prefix-based token matching

The tokenizer produces multi-character tokens. For example "name" is token ID 606 — a single token, not four character tokens. This means we cannot simply allow the character 'n', then 'a', then 'm', then 'e' one at a time.

Instead, for any target string we need to write, we use prefix matching. At each step we look at what has been written so far in the current state, find all target strings that start with that prefix, and for each one we encode the remaining text and take the first token as the next valid option. This correctly handles multi-character tokens of any length.

For function names and parameter keys — where we do not know in advance which one the model will choose — we apply prefix matching across all valid candidates simultaneously. The model can also choose a reserved no-match name when none of the listed functions can handle the request; the program then prints a clear error and exits.

### Number, string, and boolean handling

For number parameters, the system allows only tokens that keep the current value a valid integer or decimal, including a leading minus sign. The program writes accepted number values as JSON floating-point values.

For string parameters, the system forces the opening quote mark, then allows all vocabulary tokens. The system detects an unescaped closing quote and serializes the extracted string with JSON escaping. If a token contains text after the closing quote, that extra text is discarded.

For boolean parameters, prefix matching is applied on the two candidates "true" and "false" exactly as it is for function names.

---

## Design Decisions

**Exact token lookup for single characters**

For single fixed characters like {, }, :, ,, and ", the system uses exact dictionary lookup instead of prefix matching. This is necessary because multi-character tokens like {" exist in the vocabulary. A prefix search for { would also return {" as a valid match, causing double-quote bugs. The exact lookup returns only the single-character token ID.

**Written parameters tracking**

For functions with multiple parameters, the system tracks which parameters have already been written in a list called written_params. When reaching EXPECT_COMMA_OR_CLOSE_PARAMS, if any parameters remain unwritten, a comma is forced — the model cannot close the parameters object prematurely. This ensures all required parameters are always present in the output.

**Pydantic validation**

All input files are validated using pydantic models (FunctionDefinition and TestPrompt) before any processing begins. If an input file is missing, contains invalid JSON, or does not match the expected structure, a clear error message is printed and the program exits cleanly instead of crashing with a confusing traceback deep in the decoder.

**Special space character handling**

The Qwen tokenizer uses the special character Ġ (unicode U+0120) to represent a space before a word, following the BPE tokenization convention. Without handling this, space characters appear as \u0120 in the JSON output. The system replaces all Ġ characters with plain spaces immediately after each token is decoded, before adding it to the output string.

**Graceful error handling**

Input loading and model initialization handle missing or malformed files and initialization errors with clear messages. If a prompt fails during decoding or validation, the program prints a clear error and exits with a nonzero status instead of writing a partial result.

---

## Performance Analysis

The current input contains 11 prompts and 5 function definitions. A full run
on the review machine completed in 1 minute 27 seconds. When each generated
regex is applied to its source text, ten of the 11 calls produce the expected
result. The number replacement prompt uses `[0-9]+` with replacement
`NUMBERS`, which matches the digits in the source. The vowel replacement
prompt generated a negated character class on the latest run, which replaces
non-vowels instead of vowels. Additional tests for -5, -3.25, and positive
decimal values returned the expected numeric arguments. A quoted-string test
and an empty-string test still returned incorrect values; an unmatched weather
request also selected an unrelated function. Runtime depends on hardware and
cache state.

```bash
time uv run python -m src
```

The decoder restricts generated tokens to the JSON structure, selected
function names, parameter names, and parameter types. The program then checks
the generated call against the selected function schema. It does not replace
generated argument values with values parsed from the prompt. Accuracy must be
checked against the expected calls for the prompts being evaluated. The run
time and accuracy figures above are observed results from this review.

---

## Challenges Faced

**Multi-character tokens**: The most significant challenge was discovering that the tokenizer uses multi-character tokens, not single characters. Early implementations assumed that searching for the string "name" in the vocabulary would find a matching token. In reality "name" is token 606 — a single token — but searching with prefix matching on the whole string "name" returned nothing useful. The fix was to use model.encode() to find the exact token sequence for any target string, then emit one token at a time.

**Multi-character token pollution**: Tokens like {" exist in the vocabulary as a single unit. Using prefix-based search for { would match both token 90 ({) and token 4913 ({"}, causing the model to write an extra quote character at the start of the JSON. Fixed by implementing exact dictionary lookup for all single-character structural tokens.

**String termination with garbage**: When generating string values with all tokens allowed, the model can emit a token containing a closing quote and trailing text. The decoder finds an unescaped closing quote and discards trailing text before JSON serialization.

**Special space characters**: The Qwen tokenizer represents spaces through its token encoding. String values are reconstructed with the SDK's decode method before they are JSON-escaped, so the output contains ordinary spaces.

**Premature parameter closing**: For functions with multiple string parameters, the model would close the parameters object after writing the first parameter. Fixed by tracking which parameters had been written and forcing a comma when any parameters remained unwritten.

---

## Testing Strategy

Testing was done incrementally throughout development:

1. Inspected the vocabulary file directly to understand token IDs for specific characters and strings before writing any generation logic.
2. Added step-by-step debug print statements to the generation loop showing the current state, current output, and token being generated at every step.
3. Tested with a single prompt first to confirm the basic pipeline worked end to end.
4. Expanded to the full test set only after single-prompt tests passed.
5. Tested each parameter type separately — numbers first, then strings, then multi-parameter functions.
6. Validated every output file using json.loads() to confirm parseability.
7. Tested error handling by passing missing files and malformed JSON as inputs.

---

## Resources

**Documentation**:
- Qwen3 model: https://huggingface.co/Qwen/Qwen3-0.6B
- Hugging Face tokenizers: https://huggingface.co/docs/tokenizers
- Pydantic: https://docs.pydantic.dev
- Python typing module: https://docs.python.org/3/library/typing.html
- Constrained generation overview: https://huggingface.co/docs/text-generation-inference/conceptual/guidance
- BPE tokenization: https://huggingface.co/learn/nlp-course/chapter6/5
- numpy documentation: https://numpy.org/doc/

**How AI was used**:

Claude (Anthropic) was used as a learning mentor throughout this project. Specifically it was used for explaining foundational concepts including what LLMs are, what tokens and logits are, how BPE tokenization works, and what constrained decoding means. It was used for helping design the state machine architecture, debugging specific bugs including the multi-character token issue and the Ġ space character issue, explaining Python concepts and syntax as they were introduced including numpy, pydantic, type hints, and argparse, and reviewing code structure.

All code was written incrementally with full understanding of each line before it was typed. The AI served as an explanation tool and debugging partner. Every design decision was understood and validated before implementation.
