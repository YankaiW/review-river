# Learning notes

## Week 1

### 1. In FastAPI, when should an endpoint be `async def` and when plain `def`? What happens if you call a blocking function inside `async def`?

* When there is waiting time, e.g. I/O operation, while during the waiting time the function can work on other tasks, we should use `async def`.
* When there is no waiting time, the function do the tasks as sequential, we should use plain `def`.
* If calling a blocking function inside `async def`, it would break the whole pipeline.

**Reference answer:**
* `async def` when everything slow inside is awaited (async DB/HTTP/LLM clients). It runs on the event loop; each `await` hands the thread back, so one thread serves many waiting requests.
* Plain `def` when the endpoint calls blocking (sync-only) libraries: `requests`, `boto3`, `psycopg2`, `time.sleep`. FastAPI runs it in a thread pool (~40 threads), so the blocking stays in its own thread.
* Mixed: keep `async def` and wrap the one blocking call in `await asyncio.to_thread(fn, ...)`.
* A blocking call inside `async def` freezes the event loop, the only thread serving requests: every other request, even `/health`, waits.
* Evidence (5 concurrent requests, 2 s each): `async def` + `time.sleep` → 10 s; `async def` + `await asyncio.sleep` → 2 s; `def` + `time.sleep` → 2 s.


### 2. What does dependency injection (`Depends`) buy you in tests?

* It can reduce repeated code work.
* It can enforce dependencies before path operation functions and prepare input for it.
* It can confirm the input parameter data types and show in OpenAPI schema.

**Reference answer:**
* The point for tests: you can replace a real dependency with a fake, `app.dependency_overrides[get_classifier] = lambda: fake`, without changing any endpoint code.
* So API tests run in isolation: fast, deterministic, no network or LLM cost, and you choose the behaviour (a fixed answer, an error).
* A fake can also record what it received (`fake.seen`), proving what the endpoint passed on, and that invalid input never reached it.
* Evidence: `test_api.py` returns the fake's `content`/0.99 and asserts `fake.seen == []` on 422s.


### 3. Why define the classifier as a `Protocol` instead of calling a concrete class?

* When using `Protocal`, the endpoint/function could accept more classes with the required methods, otherwise, it would accept only that classifier class.

**Reference answer:**
* A `Protocol` is a contract by shape: any class with a matching `async classify(review) -> Classification` fits, no inheritance needed. pyright checks this before running.
* Callers depend on the contract, not an implementation (chapter 3), so adapters are swappable: keyword now, LLM in week 2, a fake in tests, a LoRA model in week 11, with no change to the API.
* Compared with a plain base class: subclassing silently inherits an empty `classify` if you misspell the method, giving `None` at runtime. With a Protocol, pyright flags the mismatch.


### 4. What does pyright strict catch that your tests don't, and the other way round?

* pyright catches the static type errors.
* tests check the logics inside functions/methods.

**Reference answer:**
* pyright: type and contract errors in every line, without running anything, including paths no test executes.
  Evidence: `add("1", 2)`; untyped parameters in strict mode; the misspelled `dependency_overides` (Python would silently create a new attribute); `KeywordClassifier` not fitting `Classifier`.
* Tests: runtime behaviour and logic that is type-correct but wrong.
  Evidence: `@dataclass` on `BaseModel` (pyright 0 errors, runtime crash); assigning to the frozen model (pyright missed it); `\bcrash\b` missing "crashes".
* Neither replaces the other: pyright proves the pieces fit; tests prove they do the right thing.


### 5. Why does a lockfile (`uv.lock`) plus a multi-stage Dockerfile make builds reproducible and small?

* uv.lock gives us a stable dependency environment.
* Two-stage Dockerfile split building into builder and runtime, where the runtime doesn't need the building env or cache at all.

**Reference answer:**
* Reproducible: `uv.lock` pins the exact version (and hash) of every package, including indirect dependencies. `uv sync --frozen` installs exactly that, and fails if the lockfile is out of date, so laptop, CI and Docker get identical environments.
* Small: the builder stage has uv and the build caches; the runtime stage copies only the finished `.venv` onto `python:3.12-slim`, with no dev tools, tests or source tree. Fewer files also means less attack surface.
* Fast rebuilds: dependencies are installed before the source is copied, so a code change reuses the cached dependency layer.
* Evidence: multi-stage ~160 MB vs a naive `python:3.12` + `COPY . .` image ~1.3 GB (measured 2026-10-20; record your own numbers).


## Week 2

### 1. What does structured output guarantee, and what can still go wrong when the JSON is valid?

* Structured output guarantees the pre-defined structure in output(mainly JSON with key-value pairs) that can be used in downstream task, where there is no unexpected keys.
* When JSON is valid, the value could be wrong still because LLM read value constrains just as description, the output value could be not in the defined range or rules.

**Reference answer:**
* Guaranteed: the API constrains generation to the JSON schema, so the text parses and has the required keys, the right types and only allowed enum values (`Category`). No missing keys, no free text around the JSON.
* Not guaranteed by the API: some schema constraints, e.g. numeric bounds. `confidence: Field(ge=0, le=1)` is checked locally by pydantic after the call.
* Still possible with valid JSON: the answer is wrong (wrong category, a confident but made-up `reason`), or `stop_reason` is `refusal`. A truncated answer (`max_tokens`) is the one case where the JSON is not valid at all.
* So check `stop_reason` and validate locally, and measure correctness with an eval: the schema guarantees shape, not truth.
* Evidence: "When new DLC would come out?" came back as valid JSON, `other` at 0.60, wrong under the label policy; `test_refusal_raises_output_error` rejects valid JSON with `stop_reason="refusal"`.


### 2. Which failures should be retried, by whom (the SDK or you), and which must not be?

* Connection errors, 408 Request Timeout, 409 Conflict, $29 Rate Limit and >=500 Internal errors should be retried by SDK.
* Others must not to be.

**Reference answer:**
* Retry, by the SDK: transient failures. Connection errors, timeouts, 408, 409, 429 and 5xx (including 529 overloaded), with exponential backoff that honours `retry-after`. Set `max_retries` (2) and a short `timeout` (10 s) and let the SDK do it.
* Not by you on top: a retry loop around the SDK multiplies attempts (3 × 3 = 9) and latency. Your layer reports the failure instead: 503 with `Retry-After`, so the caller retries later.
* Never retry: 400, 401, 403, 404 (e.g. unknown model), 413. They fail the same way every time, so a retry only adds latency.
* Output failures (`refusal`, `max_tokens`) are not retried either: the same request gives the same problem, and every attempt is billed. Fix the cause (prompt, `max_tokens`).
* Worst case before the client gets its 503: timeout × (retries + 1) + backoff sleeps ≈ 10 × 3 + ~1.5 ≈ 31.5 s.
* Evidence: `test_retries_overloaded_then_succeeds` (529 then 200, two requests); `test_bad_request_is_not_retried` (400, one request); break-it (b): a 401 is sent once.


### 3. Why create the LLM client once at startup instead of per request?

* We don't need re-create LLM client for each request, because requests can share one.
* Inside one shared client, memory and cached materials(e.g. prompts) can be shared, to improve efficiency and save cost.
* This can be done by lifespan, i.e. LLM client can be created before requests coming.
* One client for each request is a new start where there is no cached memory, and performance could be bad.

**Reference answer:**
* Connection pool: the shared client keeps TCP + TLS connections alive and reuses them, so only the first requests pay the handshake. A new client per request pays it every time.
* Bounded resources: one pool instead of one per request; per-request clients that are never closed leak sockets and memory under load.
* One owner: the lifespan builds it with the settings, stores it on `app.state` and closes it on shutdown.
* Not a reason: the prompt cache lives on Anthropic's servers (keyed by model and prompt prefix), and the Messages API is stateless. A new client per request still gets `cache_read`; the client holds no memory of earlier calls.
* Evidence: `test_api.py` asserts the client is open during requests and closed after shutdown; break-it (a), 50 concurrent requests on Haiku, warm burst: p50 1.56 s shared vs 1.67 s per request (~110 ms, the handshake), no errors in either.


### 4. What does one classification cost, and which tokens dominate the bill?

* No idea?
* Input context would dominate the bill.

**Reference answer:**
* Cost = tokens × price per million: input $4 / output $20 on Opus 5.5, $0.10 / $0.50 on Haiku 5.5. Output includes thinking tokens.
* Uncached Opus: ~1,500 in × $4 + ~60 out × $20 ≈ $0.007 per review ($7.25 per 1K). Input is ~84%, because the ~1,474-token system prompt repeats on every call.
* Cached Opus: 1,474 read × $0.20 + ~25 in × $4 + ~60 out × $20 ≈ $0.0017 ($1.97 per 1K). Output is now ~76%. The first call in 5 minutes pays the cache write at 1.25× input.
* Haiku: $0.19 → $0.06 per 1K, about 33× cheaper than Opus at the same accuracy on the 20 samples.
* Next levers after caching: a shorter `reason`, or the cheaper model.
* Evidence: smoke runs 2026-11-02 in `LEARNING_LOG.md`.


### 5. What does the model's self-reported `confidence` mean, and how would you test whether it is calibrated?

* `Confidence` means probability.
* We can validate it by backtest where there is real label, e.g. 80% is bug, then there should be 80% forecasted to be bug by LLM.

**Reference answer:**
* It is a number the model writes as text, a verbal estimate, not a probability read from the model's internals. It is not calibrated by default and moves with the prompt (`output_guidance` tells it what 0.9 and 0.5 mean).
* Calibrated means: among answers with confidence ≈ p, about p are correct. Matching class shares (predicted share of bugs = true share) is a different property.
* Test: a labelled set of hundreds of reviews; bin by confidence, plot accuracy against mean confidence per bin (reliability diagram), summarise with ECE or Brier score.
* If it is off: recalibrate on held-out data (isotonic or Platt), or use it only to rank, e.g. send the lowest-confidence reviews to a human.
* Evidence: 20 samples are far too few to measure it; Opus put 0.60 on the Mac review and was wrong. The W5 golden set is where this gets tested.


## Week 3

### 1. What is a token, and why does the same review cost a different number of tokens in English, German or Chinese?

* A token is a numeric value representing some plain word or a combination of words.
* Because the tokenizer is mostly based on English, where the most merging happens, when using other languages, the merging 
  cannot work well as English does, which give us longer encoded sequence.

**Reference answer:**
* A token is a piece of text, usually a word or part of one, mapped to an integer id in the tokenizer's vocabulary. Common words are one token; rare words split into several.
* The vocabulary comes from merging frequent sequences in mostly-English text, so English packs into fewer tokens.
* Same review: English 32, German 65 (2.0×, long compounds split), Chinese 40 (1.25×). Compare tokens for the same content, not tokens per character.


### 2. Why do output tokens cost 5× input tokens, and why does a long prompt add little latency while a long answer adds a lot?

* During input prefill can do work on parallel, while the decoder during output needs to spend a whole pass of weights on each token.
* Because all input token can be processed in parallel, while one output token needs to be written one by one.

**Reference answer:**
* Prefill reads all input tokens in one parallel pass; each weight is reused across thousands of tokens, so the GPU stays busy.
* Decode makes one token per step, and each step reads all weights plus the KV cache from memory: limited by memory bandwidth, not compute.
* Measured on Haiku: ~13.5 ms per 1K input tokens vs ~6.4 ms per output token, so one output token takes as long as ~475 input tokens.
* The 5× is pricing; batching many users' decodes together shrinks the real gap.


### 3. What does the KV cache do inside one request, and how does prompt caching across requests (W2) build on it?

* KV cache writes Key and Value matrices into cache, so when it process each token in input, they don't need to be re-calculated.
* The system prompt can be cached then each following requested prompt can re-use system prompt with lower cost.

**Reference answer:**
* KV cache (one request): prefill computes K and V for every input token once and keeps them; each decode step computes K and V only for the new token and reads the rest. It saves recompute, not reads.
* Prompt cache (across requests): the server keeps the KV of a prompt prefix for 5 minutes (refreshed on each hit). A request with a byte-identical prefix skips prefill for it.
* Write 1.25× input price, read 0.10×. Measured on Haiku, ~50K tokens: $0.0005 vs $0.00495, 1,183 vs 1,506 ms. Mainly a cost lever.


### 4. If current Claude models take no `temperature`, where does run-to-run variation come from, and how much of it does your classifier show?

* The run-to-run variation can come from GPU math calculation.

**Reference answer:**
* No `temperature` parameter does not mean greedy decoding: the provider may still sample at its own setting.
* Floating-point sums depend on order, and order changes with server batch size, so near-tied tokens can flip. Longer outputs (thinking) give more chances to diverge.
* Measured, 3 runs × 20 samples: no label flips on either model. Confidence spread mean / max: Opus 0.01 / 0.10, Haiku 0.05 / 0.25. Opus "18/20 agree" is 4 failed calls, likely timeouts.
* So labels are stable but confidence moves; don't trust thresholds finer than ±0.1–0.25.


### 5. For `/ask` over 10,000 reviews: how do putting everything in the context and retrieving the top 20 (RAG) differ in cost, latency and failure modes?

* Assumptions: 10,000 reviews × 80 tokens = 800K input for long context; top 20 × 80 + 50-token question ≈ 1.65K for RAG; 300-token answer either way. Prices from the pricing page, 2026-11-24.
* Cost per question:
  * Opus 5.5 (flat price up to 1M): long context $3.21 uncached, $0.17 cached (after the $4.01 first call), ~$0.20 averaged over 100 questions; RAG $0.013.
  * Haiku 5.5 (5× price for prompts over 100K, assumed to apply to the whole request, cache reads included): $0.40 uncached, $0.041 cached; RAG $0.0003.
  * Cached long context is still 13× (Opus) to 130× (Haiku) the cost of RAG. The cache only pays off while questions keep coming: the 5-minute TTL resets on each read.
* Latency, from the W3 Haiku fit: long context ~13.6 s uncached, ~7.6 s cached; RAG ~2.8 s plus retrieval. RAG time is mostly the 300-token answer (~1.9 s). The fit stops at ~77K tokens, so 800K may be slower.
* Failure modes:
  * Long context: reviews in the middle get used less reliably; ~12,500 reviews hit the 1M limit and the call fails with a 400 (W3 break-it); answers are hard to trace back to reviews.
  * RAG: retrieval misses the relevant reviews (low recall); the index lags new reviews; German or Chinese reviews may match poorly.
  * Both: counting questions ("how many mention crashes?") need classifier labels plus a database count, not the LLM.
* What W5 can measure: recall@20 on labelled questions; a planted review at start, middle and end of the long prompt; whether cited reviews support the answer (LLM judge); whether new reviews are found.
* Choose long context anyway when the corpus fits with margin and gets many questions within the cache TTL, when a question needs the whole corpus at once, or to prototype before building retrieval.

## Week 4

### 1. Reviews are ~80 tokens, so why is "no chunking" right here, and what does the embedding model do with a 2,000-word review?

* Chunking could break the meaning inside the reviews, only ~80 tokens are short enough without any chunking.
* Embedding model transform a 2000-word review into numerical vector, which can be used to compare with other embedded text.

**Reference answer:**
* No chunking: a review is one complaint, about 80 tokens, well under the embedding model's limit. It is also the unit `/ask` cites, so one review = one vector = one citation.
* A 2,000-word review (~2,700 tokens) is cut silently at the model's max input length (512 tokens for `bge-small-en-v1.5`): the vector only reflects the first ~20%. No error is raised.
* To confirm: the session 3 break-it (embed the full review vs its first ~400 words, compare cosine similarity).


### 2. What does vector search find that keyword search misses, and the other way round? Why fuse the two by rank (RRF) rather than by score?

* Vector search could find the meaning from the text even without some exact words.
* Keyword search could give us high recall, which means more related text.
* No idea

**Reference answer:**
* Vector search matches meaning: "game won't start" finds "stuck on the loading screen" with no shared words. It blurs exact strings: an error code like `0xC0000005` becomes a generic "crash".
* Keyword search matches exact strings: error codes, product and feature names ("DLSS", "Steam Deck"). Its weakness is recall: it misses synonyms and paraphrases.
* RRF fuses by rank because the scores are on different scales: cosine distance is 0–2, `ts_rank_cd` is unbounded and its spread changes per query, so adding them is meaningless. Ranks are comparable: `score = Σ 1/(60 + rank)` over both lists.
* Postgres `ts_rank_cd` has term frequency and length normalisation but no IDF, so it is BM25-like, not BM25.


### 3. What does an HNSW index trade away for speed, and does a 15K-row table need one at all?

* I forgot about HNSW index

**Reference answer:**
* HNSW is a graph linking each vector to its near neighbours; a query walks the graph from an entry point and scores only the nodes it visits instead of every row.
* It trades away recall (the walk can miss a true neighbour), plus build time (the graph is built up front and updated on every insert) and index size (a copy of every vector plus the links). `hnsw.ef_search` (default 40) tunes recall vs speed per query.
* 15K rows: no. 15K × 384 floats ≈ 23 MB, a brute-force scan takes a few ms and is exact. An index pays off at millions of rows or high query rates.


### 4. "Since the last patch" is a filter, not a similarity. How do filters combine with an ANN index, and how can a filtered query silently return fewer than k rows?

* Filter would go into a WHERE and to filter less reviews
* After the k rows, filter would select only the results under that condition.

**Reference answer:**
* Without an index, Postgres scans every row, applies the `WHERE` first and ranks only the matching rows: the result is exact.
* With HNSW, the index search runs first and returns `ef_search` (40) candidates; `WHERE app_id = … AND created_at >= …` then drops the ones that don't match. If only 3 of the 40 are from that game and date, the query returns 3 rows instead of 20, with no error.
* Fixes: iterative index scans (`SET hnsw.iterative_scan = relaxed_order`, pgvector 0.8+) keep walking until k rows match; a larger `ef_search`; or no ANN index at this size.
* To confirm: the session 4 break-it.


### 5. How does `/ask` make every claim checkable against a review, and what should it do when retrieval finds nothing relevant?

**Reference answer:**
* The retrieved reviews go in as `search_result` blocks with citations enabled, `source` = `review:<id>`. The API, not the model, attaches each citation: `source` points to a review that was sent and `cited_text` is copied from it, so checking a claim is a lookup, not trust.
* Citations and structured outputs can't be combined (400), so `/ask` builds `{answer, citations, retrieved_ids}` in code from the text blocks.
* Zero hits after the filters: return "no matching reviews" without calling the model: no cost, nothing to invent.
* "Nothing relevant" is harder than zero hits: top-k always returns something unless the filter empties it. Detecting irrelevant hits needs a score threshold or a judge, measured in W5.
