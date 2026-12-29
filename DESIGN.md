# Context Lab: design and implementation (rev 4)

Rev 4, 7 December 2026. Rev 3 (30 November) moved the model into the visitor's browser, so anyone can use Context Lab on a public site; Python stays, but only offline, to export and check the model files. Rev 4 keeps every contract and changes the layout, after a review of the built page on 4 December: one column built around the A vs B result, with the details in three tabs below it (section 3). Built so far: the engine, both prompts, A vs B, generation, the examples and their recordings, the inspection bar, the result sentence, the flow from the prompts to their next words, the chance bars, the hover card, the results tabs, the help chat and switching off heads and layers. Numbers marked "measured" come from tests on an M5 Pro Mac with Chrome 158 and onnxruntime-web 1.31.1, on the dates given.

How to read this: sections 4 to 11 are contracts that components will depend on, so they are settled before building. Layout, panel placement and visual style stay adjustable. Section 18 lists what changed in each revision; section 19 lists open questions.

## 1. What it is and scope

Context Lab is a public web app for testing how context changes what a transformer predicts. You type or paste context, edit it as paragraph cards, keep the question separate, run a real model in your own browser, and inspect the result. Two prompts, A and B, can be compared.

First release (A and B together):
- Editable prompts: a card view and a text view over one exact text, a separate question, visible joiners between cards.
- Live inference in the visitor's browser: WebGPU, with a CPU fallback for GPT-2. Recorded results appear only as examples, marked by dotted answer boxes, for visitors who can't run the selected model, never as a live result.
- The real tokens, next-token probabilities at the final prompt position, selected-head attention with exact card shares.
- Generate one token by appending token IDs.
- Prompt B with card correspondence to A, shared inspection controls and exact probability comparison.

Milestones 0 to 7 are built and published, the last being GPT-2 and Qwen with their weights in fewer bits, 8 or 4 instead of 32 or 16, to see how rounding the weights, which makes a model smaller to host, changes their answers (section 14). No next milestone is chosen yet.

Later: a head map, an Exact numbers view and pinned words (section 9), tap to preview on phones (section 3), activation patching, automatic card-removal experiments, saved experiment collections, chat templates, larger models. Models too big for a browser could use rev 2's Python server as an optional local mode.

Not a goal: running the model on a server. The site is static files on GitHub Pages, and the model files live in public Hugging Face model repos, one per model. The only server is the help chat's small Cloudflare Worker, which passes questions to OpenAI (section 14). Nothing leaves a visitor's browser until they ask the help chat; then their question, their prompts and what the page shows go to OpenAI.

What the views mean: attention shows attention weights, where each head reads from. The logit lens is a readout of intermediate states. Neither by itself shows what caused an answer. Switching off a head or layer tests a specific hypothesis: it shows what changes without that part, not what the part does, and it is not guaranteed to restore a preferred answer. In Fake news, no single head or layer of GPT-2 brings Nvidia back in B (measured on 22 December, section 14). Fewer bits per weight shows what one way of rounding does to these two models, not what every 4-bit model does: with its output table kept unrounded, GPT-2's 4-bit answers barely changed (measured on 29 December, section 14).

## 2. Decisions

| Topic | Decision |
|---|---|
| Location | New public git repo at `~/Projects/context-lab` |
| Frontend | Vite + React 19 + TypeScript in strict mode (needs `brew install node`) |
| Engine | onnxruntime-web 1.31.1, pinned, in a Web Worker: WebGPU first, CPU (WebAssembly) fallback for GPT-2 only |
| Tokenizer | Tokenizers.js (`@huggingface/tokenizers`) 0.2.0, pinned: the tokenizer code Transformers.js uses, without the second ONNX Runtime, onnxruntime-node and sharp that Transformers.js installs; offsets are computed in the page (section 5) |
| Models | GPT-2 small (`openai-community/gpt2`) and Qwen3-0.6B-Base (`Qwen/Qwen3-0.6B-Base`), exported by our own script (section 10) to one file each and hosted in public Hugging Face model repos, one per model (section 10). Every run records the file's SHA-256. |
| Precision | Both models calculate in float32. GPT-2's file stores float32 weights (498 MB). Qwen's stores float16 weights (1.2 GB), each converted to float32 inside the graph, because float16 arithmetic on WebGPU missed the browser tolerance (0.044 on the check prompt, measured 2 December). Measured differences from PyTorch float32 are in section 16. |
| Model preparation | Python on the Mac, offline: transformers with eager attention, export, check against PyTorch, upload |
| Switching off | A head that's off has its output multiplied by 0 before its layer's output projection; a layer that's off has its attention and feed-forward outputs multiplied by 0, so it passes its input on. The switches are inputs of the model files (sections 10 and 14). |
| Inspection limit | 256 tokens per analyzed sequence, counting inserted special tokens. Typed prompts may use 255, so one generation step is always possible. This is an engineering budget, not a model limit or a benchmark; it is raised only after measuring 512 in the browser on both models (section 16). |
| Running | GitHub Pages serves the built site; `npm run dev` for local work |
| Help chat | OpenAI's gpt-6-luna, picked by a trial, answers through a Cloudflare Worker on the Workers Free plan, which holds the key; the key comes from a personal OpenAI account with a $5 monthly hard limit (section 14) |
| Recorded data | Only the "Load example" results, shown when the visitor can't run the selected model, always marked by dotted answer boxes |
| Text offsets | Unicode code points, computed in the page from token bytes, converted to UTF-16 once (section 5) |

## 3. Layout and navigation

The first screen is one picture that flows left to right: the prompts, A above B, run through the model into each prompt's likeliest next words, joined by ribbons in the prompts' colors that flow in again after each run. A, B and A vs B share it: choosing A or B fades the other prompt and the results show only the chosen one, and nothing moves. Four rules hold:
1. The A · B · A vs B switch sits beside the example pills. While the results are open, a bar stays at the top as the page scrolls, with the switch, the model and the head, "GPT-2 small · Layer 10, head 7 · one of 144", and arrows to step through heads. Runs and their states are not named on screen.
2. Switching views keeps state: selection, focus token, the open tab.
3. A and B stay easy to compare: the same panels and controls, one above the other, each beside its next words; below 1100 px wide, side by side, with their next words under them.
4. Results never look newer than they are: outdated results are dimmed, and recorded and past results have dotted answer boxes, without words (sections 6 and 13).

Design goals, so the page feels finished, smooth and plain to read:
1. It opens on a finished example, Fake news (section 12).
2. The sentence to finish ends in a box that the model's top guess fills, with its probability: "…hardware made by [Apple 19.4%]". It is set in 16 px type, below the 19 px result sentence. Both answer boxes are on the first screen at 1440 × 900 and 1024 × 768.
3. One color per prompt, everywhere: A is navy and B is ochre, in buttons, answer boxes, charts and attention colors. Card colors avoid both, and nothing blends the two in a gradient. The pair stays easy to tell apart with red-green color blindness, and text meets 4.5:1 contrast in both color schemes.
4. A vs B in one picture, under one sentence built from the exact numbers (section 8):
   - Each prompt's five likeliest next words, beside it, with bars and probabilities; both lists end on the first screen at 1440 × 900. When the result sentence's token, or the one the reader follows, ranks lower, it comes after them with its rank (#31), and a dotted line joins it in A's and B's lists. Clicking a word follows it.
   - Where the chances went, below the prompts: two bars that each hold 100% of the model's next-token chance, A above B, with slices in one shared order (larger probability first) and "every other token", 1 minus the candidates' sum, at the end. A neutral gray ribbon joins each token's two slices. Callouts above A's bar and below B's name one token with its probability and rank in each prompt: the token under the pointer or keyboard focus, else the one the reader follows by clicking a slice or one of the follow chips under the bars, else the result sentence's token. Arrow keys move between a bar's slices.
   - The exact values: the callouts and each candidate's hover card give its probability and rank in A and in B, written #31, and the change in points.
5. Motion: when a result or the inspected prompt changes, bars, dots and ribbons slide and numbers count over 0.5 s, and each candidate slides to its new rank without its text crossing another row's. A head's label changes together with its data. Nothing changes height under the pointer during a preview. With reduced motion, values jump.
6. One chip style for tokens in lists, charts and tables, with spaces, tabs and newlines drawn as faint marks, explained in a one-line legend in the Tokens tab. Sentences, such as the result sentence and the article, write tokens as plain words.
7. Pointing at a token lights it up everywhere it appears: chips, candidates, the answer box, the reading view and the characters it covers in the prompt text (through its offsets). It opens one hover card: for a prompt token its ID, position, characters and part; for a candidate its probability and rank in A and B and the change; for a head its layer, head and shares. The card also opens on tap and on keyboard focus, and a tap elsewhere or Escape closes it; in a list of chips, Tab reaches the chosen one, else the first, and the arrow keys the others. When a pressed button goes away, keyboard focus moves to what takes its place.
8. Plain words: each term is defined in one plain sentence where it first appears, at the top of the results tab that shows it (token, start token for a model that uses one, attention head, layer, probability, and entropy as "a fair pick among about N tokens"). Attention views say "where one head reads from"; no heading or button presents attention as the reason the model answered (section 1).
9. Phones: below about 700 px wide, each prompt comes before its next words, one under another, the tabs' A and B columns stack, and nothing scrolls sideways. After the first release, the result sentence and answer boxes come first, and a tap previews a token or head while a second tap keeps it.

Layout, top to bottom (values invented):

```
Context Lab: how the context changes what a model predicts
[Fake news]  (A) (B) (A vs B)                                      Model: GPT-2 small ▾   ● Ready · WebGPU

The chance of Apple rises from 0.8% in A to 19.4% in B. A's top guess is Nvidia, 16.5%.

Prompts                                 The model          Next word
Prompt A · the real plan                                   A's next word
⋮⋮ 1  … plans to host … DGX Spark.    ╭─────────────╮      Nvidia   ▬   16.5%
… hardware made by [Nvidia 16.5%] ════│ GPT-2 small │═══   Intel    ▬   11.6%   …
                                      │  12 layers  │      ⋮
                                      │  144 heads  │      Apple    ·   0.8% · #13 ┐
Prompt B · with the fake news         ╰─────────────╯                             ┊
⋮⋮ 1  Breaking news: … old MacBooks.   Look inside:        B's next word          ┊
… hardware made by [Apple 19.4%] ═════   attention   ═══   Apple    ▬▬  19.4% ────┘
                                                           Intel    ▬   14.6%   …
[ Run both ]

Where the chances went
A ▕Nvidia▕Intel▕…▕ every other token                       ▏
B ▕Apple     ▕Intel   ▕…▕ every other token            ▏

(A) (B) (A vs B)   GPT-2 small · Layer 10, head 7 · one of 144 ‹ ›                     (stays on top while open)
Inside the model (after Look inside)                                                    [Close]
[Tokens] [Next word] [Attention]
…

How to read this page · Technical notes
```

- **Results:** hidden until the model's "Look inside: attention" button opens them below the chance bars, as "Inside the model", on the Attention tab; Close or "Hide attention" hides them again, and keyboard focus goes back to the button. Three tabs, Tokens, Next word and Attention, one view at a time, with no levels. In A vs B, Tokens and Next word show A and B side by side and Attention compares them; with A or B chosen, they show that prompt. Tokens: each prompt's count of tokens by part, then its chips. Next word: each prompt's top 10 with bars. Attention: the views of section 9.
- **Article:** below the tabs, a plain-language section for each tab, written with the run's own numbers, and Technical notes.
- **Examples** are pills that stay selected while the prompts hold the example; each has a short caption per prompt, which goes once the example is edited.
- **Switching off** (section 14): while the model runs live, a click on a head's picture in the Attention tab switches that head off or back on, and a click on a layer's number switches the whole layer; heads and layers that are off are darkened, and a layer that's off has its number struck through. A box above the pictures says "Everything on" or what's off, with "Turn everything back on", and shows each prompt's top three next words, with their change while parts are off and then the top guess from before if it fell out. The box is there before anything is switched off, so the pictures don't move under the pointer. While parts are off, the result sentence starts "With layer 11 off:", the model says what's off, with "Turn everything back on" under it, and each next word shows its chance with everything on before an arrow ("19.4% → 90.2%") and as an outlined bar.
- **Logit lens** (section 14): in the Attention tab, between the box above the head pictures and the pictures, a chart of one word's chance if the model stopped after each layer, at the focus token, with a line for each prompt shown; beside each layer's row of pictures, each prompt's top guess after that layer. Where the column doesn't fit beside the smallest pictures, as on phones, the guesses are listed below the pictures. The chart keeps its height while it loads, so the pictures don't move. While parts are off, the chart adds the run with everything on as a dashed line, and a guess that differs from that run's is outlined.
- **Bits per weight** (section 14): a switch in the model card, under its layers and heads: "32 · 8 · 4 bits" for GPT-2 and "16 · 8 · 4 bits" for Qwen, dimmed while the page waits for the visitor's click to download the model. A click loads that version and runs both prompts again with it, keeping the switches, the chosen head and the followed word, so the answers are compared by switching back and forth. At 8 or 4 bits, the result sentence starts "In 8 bits:" or "In 4 bits:", and with parts off, "In 4 bits, with layer 11 off:". The model card keeps the model's name; the bar above the results names the version, as "GPT-2 small in 4 bits".
- **Help chat:** a round button with a black Shiba Inu, the Context Lab assistant, stays at the bottom right of the screen; pointing at it slides out "Ask about this page", and it opens the chat above itself, over the page. On phones the chat is a sheet across the bottom (section 14).
- **Not shown** until built: no buttons or placeholders for later features (section 17). A guided tour comes later.

## 4. The prompt: cards, joiners and a question

### 4.1 Exact text is the contract

The prompt sent to the model is an exact string. Nothing trims, collapses or normalizes it implicitly, and switching between Cards and Text never changes it. A separate "Tidy whitespace" action, offered while there is something to tidy, lists its exact changes first and makes them as one edit that undo takes back: Windows line breaks become plain ones, spaces and tabs at line ends go, a run of blank lines becomes one, and whitespace at the start and end of the context and of the question goes. It tidies each card, joiner and the question on its own, so no cards merge and every card keeps its ID and lineage, and it lists each change with the part it is in.

One exception comes from the model, not the page: Qwen's tokenizer applies Unicode NFC normalization before tokenizing. For Qwen, the page blocks runs on text that NFC would change and offers "Normalize to NFC" with the message, which also lists its changes first, such as "e + ◌́ becomes é", and can be undone (section 5). A mark at the start of a part that joins the last character of the part before moves there first, so the whole prompt comes out in NFC. GPT-2's tokenizer does not normalize.

### 4.2 Data model

```ts
type Card = {
  id: string;          // unique per card instance
  lineageId: string;   // shared with the card it was duplicated or copied from (section 8)
  text: string;        // exact; contains no paragraph break
};

type Context = {
  lead: string;        // whitespace before the first card, exact (usually "")
  cards: Card[];
  joiners: string[];   // joiners[i] sits between cards[i] and cards[i + 1], exact
  tail: string;        // whitespace after the last card, exact
};

type Slot = {
  key: "A" | "B";
  lifecycleId: string;      // new whenever the slot is created or re-created
  revision: number;         // +1 on every content edit
  context: Context;
  questionJoiner: string;   // between context and question; default "\n\n" for new prompts
  question: string;         // exact
  continuation: { ids: number[]; sourceRunId: string } | null;   // section 7
  view: "cards" | "text";
};
```

Prompt text = `lead + cards[0].text + joiners[0] + … + cards[n-1].text + tail`, then `questionJoiner + question` when both the context and the question are non-empty strings (whitespace counts). If only one is non-empty, the prompt is that text alone, with no joiner; a single sentence in the question with no cards is a complete prompt.

### 4.3 Paragraph breaks

A paragraph break is a newline, then any run of lines holding only spaces or tabs, then a newline: `/\n[ \t]*\n(?:[ \t]*\n)*/`. Single newlines stay inside a card. A card's text never contains a paragraph break; that invariant is what makes the round trip exact.

`parse(text)` splits the context text at paragraph breaks and keeps every break verbatim as a joiner. Whitespace-only text before the first card goes to `lead`, and after the last card to `tail`; text with no visible character is all `lead`, with no cards. `serialize(context)` concatenates. Required: `serialize(parse(t)) === t` for every string `t`.

`reconcile(oldCards, newTexts)` keeps IDs and lineage stable across text edits:
1. Exact text first, so moved paragraphs keep their IDs.
2. Then the same index, so a paragraph edited in place keeps its ID.
3. Otherwise new IDs and new lineage.

### 4.4 Editing in the card view

- **Typing** is exact. A paragraph break typed into a card splits it into two cards when the card loses focus. The break becomes the joiner between them, so the text does not change. A break typed at the very start or end of a card moves into the neighboring joiner, or into the lead or tail, and a card that held only a break goes away, its whitespace joining its neighbors'.
- **Add card** inserts a placeholder that is not part of the prompt until it has text. It then joins with the default joiner for new cards (a blank line, `"\n\n"`), shown as a chip.
- **Delete** removes the card and the joiner after it (before it, for the last card). The exact prompt shows the result.
- **Reorder** by dragging, or from the keyboard: Space to pick up, arrows to move, Space to drop, or Alt+↑/↓. Cards move; joiners stay in their gaps. Every joiner is visible as a chip between cards (blank line, line break, space, or its escaped text), so no change is hidden.
- **Changing a joiner:** click its chip and pick or type a new one; a custom joiner has an Edit button. This is the only way joiners change.
- **Paste:** text with paragraph breaks pasted into a card becomes several cards at that spot, with the breaks kept as joiners.
- **Undo:** Cmd+Z per prompt, last 50 edits. An edit that changes nothing doesn't count as one, nor does a burst of typing that ends where it started.
- **Read-only:** a recording shown because its model can't run here ignores typing, pasting, undo and the cleanup actions (section 13).

Libraries: `@dnd-kit/core`, `@dnd-kit/sortable`.

### 4.5 Text view, question and exact prompt

- **Text view:** one textarea showing `serialize(context)` exactly. While it has focus its value is local state, so the caret never jumps; every change runs `parse` and `reconcile`.
- **Question:** its own field, exact, labeled "Sentence to finish" on screen; "question" stays the data term. A trailing space is kept but flagged, because the next token usually carries its own leading space.
- **Exact prompt:** an accessible preview of the full string, with joiners and edge whitespace made visible, a copy button, and the token count after a run.

## 5. Offsets, tokens and ownership

- **Unit:** Unicode code points of the exact prompt, the same indices a Python string uses. Each token carries `[start, end)`.
- **Computed in the page:** the tokenizer returns token IDs but has no offsets option (checked in 0.2.0). The page takes each token's bytes from the model's `tokenizer.json`: byte-level tokens map back through the byte table, and added tokens use their own text. The token bytes must rebuild the prompt's UTF-8 bytes exactly (for Qwen, the bytes of its NFC form); each token's byte range then maps to code points. If the bytes don't rebuild the prompt, the run is refused: offsets are never guessed.
- **Measured** (2 December, Chrome 158, tokenizer files from our Hugging Face repos): on the 10 test strings, Tokenizers.js gave the same token IDs as Python's tokenizer for both models, and these offsets equaled Python's `offset_mapping` on every string except one that NFC changes under Qwen, which section 4.1 blocks. Building the tokenizer took 30 ms for GPT-2 and 68 ms for Qwen; tokenizing all 10 strings took about 2 ms.
- **Conversion:** the page converts code points to UTF-16 indices once, with a table built from the same string. Nothing else in the page handles offsets.
- **Split characters:** byte-level tokenizers can split one character over two tokens, and both then report that character's offsets. Offsets need not partition the text. A token whose bytes are an incomplete character is shown as bytes (`⟨E6 97⟩`), never as a replacement character.
- **Splitting like Python:** Tokenizers.js 0.2.0 splits GPT-2's text with JavaScript's `\s`, which counts U+FEFF as a space and U+0085 (next line) as not one; Python's tokenizer does the opposite. The page gives GPT-2's splitter the same pattern with `\s` written as Unicode White_Space. Measured on 7 December, on 4,000 random strings: GPT-2's token IDs differed from Python's on 104 without this and on none with it; Qwen's, which splits by its own pattern, differed on none.
- **Byte-order mark:** U+FEFF is an ordinary character in the prompt, in token pieces and in decoded text, and is never dropped. Qwen has 9 tokens that contain it, such as 3225 (the mark alone) and 4028 (the mark, then `using`); after end of text they can rank in the top 10.
- **Typed special tokens:** text that spells a special token, such as `<|endoftext|>`, becomes that special token in both tokenizers (checked: GPT-2 gives ID 50256, Qwen 151643). The page marks it "special token typed as text" (open question 4).
- **Segment snapshot:** every run stores its own segments (kind, card ID, lineage ID, code-point range, text hash). Mapping always uses the run's snapshot, never the current cards. When the cards change but the text does not, as when a card splits at a typed paragraph break, the shown run's snapshot is computed again from the new segments (section 6), and the page computes the shares from it.

Ownership: each token is in exactly one bucket, so shares sum to 100%. Qwen has no start token, and many of its heads park attention on its first token, which has text: in the recording of Which door?, an example until 15 December, card 1 gets more attention than card 2 in 351 of Qwen's 448 heads, and in 55 with that token set aside. So the first token is counted on its own, as GPT-2's start token is, and card shares show the cards' content rather than their order.

| Token | Bucket |
|---|---|
| Special token with no text (start token) | Start and special |
| The first token, when it has text (a model without a start token: Qwen) | First token |
| Entirely inside one card | That card |
| Entirely inside a joiner, the lead, the tail or the question joiner | Joiners and spacing |
| Entirely inside the question | Question |
| A generated continuation token | Generated |
| Spans more than one segment | Boundary |

Test strings: Chinese, emoji including ZWJ sequences and flags, repeated identical paragraphs, leading and trailing whitespace, a token spanning a joiner, Windows line breaks and tabs, text that NFC changes, typed special-token text, a byte-order mark, and U+FEFF and U+0085 next to spaces and apostrophes.

## 6. Runs, identity, revisions and outdated results

- **Identity** is what was computed: model key, model file SHA-256, tokenizer policy (special tokens added), the exact prompt (by SHA-256), the continuation token IDs and the parts switched off (section 14). The same identity gives the same numbers within the model's tolerance (section 16), so identity decides reuse.
- **Presentation** is how a run maps onto cards: the run's segment snapshot. Reusing a result for a different card layout with identical text recomputes the mapping from the new segmentation; old segment IDs are never bound to new cards.

Every request to the engine carries a request ID (increasing, per page), the slot key, the slot's lifecycle ID and its revision. Every engine result (analyze, generate, attention rows and matrices, probabilities) goes through these rules:

| Result arrives and… | Outcome |
|---|---|
| its lifecycle ID differs from the slot's | Discarded (B was removed or re-created) |
| it is not the latest request of its kind for the slot | Stored as a snapshot in history; never shown as the slot's result, never overwrites a newer accepted run |
| the slot's revision changed since it was sent | Accepted as a snapshot, shown as outdated |
| none of the above | Becomes the slot's current run |

- **Lazy reads** are keyed by run ID and their exact parameters (layer, head, position). A result is drawn only with the run and parameters it was read for, and its heading names its own focus token or head. While a new read is on its way, the last picture of the same run stays; after 0.2 s it is dimmed and marked "Updating…". A picture of earlier runs, such as the result sentence and the chance bars right after a new pair of runs, is dimmed and marked at once. After a failed read, only the failure shows. Quick head changes cancel earlier reads.
- **Generate results** are applied only if the slot's lifecycle and revision still match. Otherwise they are dropped, never appended to an edited prompt.
- **Runs are immutable snapshots:** identity, segment snapshot, tokens, results, metadata.
- **Running again** cancels the slot's previous request if it is still waiting; a request already running finishes, and its result goes to history.
- **Running while typing:** after an edit, the prompt runs by itself once typing has stopped for 0.4 s, if the model is ready; Run or Cmd+Enter runs it at once. Until the new result arrives, the old one stays, dimmed. The browser tests turn this off with `?manual`.

**Outdated:** a result is outdated when the slot's current identity differs from its run's identity.
- Edits to cards, joiners, lead, tail, question, continuation, model or switches make a result outdated.
- Switching views, selecting things and opening panels do not.
- Undoing back to the same identity makes the result current again.

An outdated run stays visible, dimmed, with no words, until the prompt runs again: by itself once typing stops, once a switch changes or once a newly chosen model has loaded, or with Run. In A vs B, each prompt's results dim only when that prompt's run is outdated. Card share bars on the cards are hidden while it is outdated.

## 7. Generation by token IDs

- **Generate 1 token** sends the source run ID with the slot's lifecycle and revision. The engine picks the next token ID from that run's final-position probabilities. The run computed them in one full forward pass over its exact input IDs (prompt IDs plus continuation IDs; the model files keep no cache), so generating needs no second pass. Greedy by default, taking the lowest ID on a tie; sampling takes a temperature above 0 and a seed from 0 to 4294967295 for the engine's seeded random generator (mulberry32). Each sampled token raises the seed by 1, so a series of samples repeats from its first seed. Generate and a clicked candidate need the slot's current run; after an edit, the page asks for a run first.
- **Appending:** the page appends the returned ID to `continuation.ids`, without retokenizing. The next analysis runs the prompt IDs plus the continuation IDs, and its identity includes them. The page runs that longer sequence right away.
- **Clicking a candidate** in the next-token list appends that candidate's ID the same way.
- **Display:** the engine decodes the whole continuation each time. It returns `text`, plus `pending_bytes` when the text ends inside a character. Pending bytes show as byte chips until a later token completes them.
- **IDs without a token:** Qwen's model has 151,936 output rows, but its tokenizer defines only IDs 0 to 151,664. The rows past them are never picked, listed or accepted as input; probabilities still divide by all rows, as PyTorch does.
- **End of sequence:** when the token is the EOS ID of the model that generated it (50256 for GPT-2, 151643 for Qwen), it shows as an "End of text" chip. Generate is disabled until it is removed, and the engine refuses to generate after it.
- **Remove last token** pops the last ID, and **Clear** removes them all; the page then runs the shorter sequence.
- **Edit as text:** the continuation is read-only; "Edit as text" moves its decoded text into the question. When the question was empty, the text joins the context with no joiner, so the prompt is exactly the text that ran; a note under the sentence says it follows the context directly and offers "Use a blank line". That is a human edit: the prompt is tokenized afresh, the identity changes and the continuation clears. It is blocked while bytes are pending, and the page offers "Remove last token" or "Generate 1 more" instead.
- **Limit:** generation stops at the 256-token limit.
- **Model:** generated tokens belong to the model that made them, because the same IDs are different tokens in another vocabulary. After switching models, Run is refused until they are cleared.

Acceptance:
- Greedy one-token steps in the page give the same IDs as greedy steps with PyTorch float32 in Python, from the same input and special-token policy, on both models. A step where the Python reference's top two probabilities are closer than the model's near-tie margin (section 16) is reported as a near tie, not a failure.
- The checks include leading-space tokens, multibyte characters (Chinese, emoji) and EOS.
- A clicked alternative appends its actual ID.

## 8. A/B comparison

- **Duplicate as B** copies A's context (lead, cards, joiners, tail), question joiner and question. Each B card gets a new ID and the same lineage ID as its A card. The continuation is not copied: B starts from the prompt only.
- **Lineage:** new cards get new lineage IDs; "Copy card to B" adds the copy at the end of B and keeps the lineage.
- **Try without this card:** on a card in A, it makes B a copy of A without that card, replacing any B and keeping the other cards' lineages, shows A vs B and runs B, and A too when its result is missing or outdated, so the result sentence and the chance bars show what the card did.
- **Correspondence** is by lineage, shown as labels and never forced:
  - matched: the lineage appears once in each prompt
  - edited: matched, but the text differs
  - only in A, or only in B
  - ambiguous: a lineage appears more than once in one prompt
- **Moving a card** keeps its lineage, so a moved card keeps its label and its color.
- **Shared:** model, switched-off parts, selected head, inspector view. **Separate:** content, runs, focus token.
- **Focus token:** the final prompt token in both runs by default, each labeled with its text and position ("A: ·of #26, B: ·of #31"). If either focus is changed, a warning says the two are showing different queries. A new run starts with its last prompt token as the focus. Pointing at a token previews it as the focus until the pointer leaves; a click keeps it for that run.
- **Attention in A vs B:** both reading views side by side, each from its own focus token in the shared head, then the shared head's pictures from A's run. A card is underlined in its lineage's color in both, so a moved card is easy to follow. Each prompt's share bars are in its own A or B view.
- **Next-token comparison:** the union of both runs' top 10 candidate IDs, each with its exact probability in both runs (section 9). A candidate missing from one top list still shows its probability there, never a zero. Candidates are sorted by the larger of their two probabilities, and each shows its rank in both runs and the change in percentage points, in the same picture. One sentence from the exact numbers sits above the prompts. When the top guess changes, B's top guess leads, with its probability in both prompts ("The chance of Rome rises from 0.4% in A to 58.4% in B"), then A's top guess; when they agree, "Both guess Paris first", with both probabilities, then the candidate that rose the most, if any rose by half a point or more. Tokens are written as plain words, without their space marks. When A's and B's generated tokens differ, the two runs guess the next token after different text, so the sentence and the chance bars are dimmed under a note that says so. Examples may supply a short caption for each prompt ("no news", "with the fake news") but never the sentence, and captions go once the example is edited.
- **Changing the model** makes both prompts outdated and turns every part back on (section 14). Changing a switch makes both prompts outdated too.

## 9. Results

Results sit in the tabs of section 3. After the first release, an Exact numbers view will show the values behind the pictures:
- Text: the exact text each prompt sends, joiners inline and parts underlined; then the code-point ranges, the character count and the prompt's SHA-256.
- Tokens: the token table, with position, ID, piece, code points and part.
- Attention: the focus row in float32 with token IDs, its sum, and each part's sum written out ("card 1 = 0.12 + … + 0.54 = 49.36%").
- Next word: the candidate table, with ID, probability, log probability, rank in A and in B, the change, and every other token.
- Run details: backend and adapter, queue, tokenize, forward and total milliseconds, precision, tokens used of the limit, versions, and the model file's and prompt's SHA-256, with a copy button.

### Tokens

Chips in order, colored by bucket; card colors follow the card, not its position. Click a token to make it the focus token. Pointing at a chip opens its hover card (section 3), and lights up the same token everywhere on the page.

### Next token

Labeled "after the last prompt token": v1 shows the final position only.
- **Answer box:** the question ends in a box with the top candidate and its probability, in the prompt's color. It is dimmed while the result is outdated, and outlined with dots for a recording or a past result.
- **Top 10:** probabilities from this run, computed in float64 from its logits (float32 for both models) and rounded for display, plus the entropy in bits.
- **Pinned words** (after the first release; up to 4 visible): the engine tokenizes the text. A word of several tokens shows "probability of its first token (·Eiff)", labeled exactly that. Scoring whole multi-token words comes later.
- **Any token's probability:** the `probs` message returns probabilities for any token IDs from the run's retained final-position log-probabilities. It serves both the pins and the A/B union, and is not limited to four IDs.

### Attention

- **Attention tab:** the reading view, the share bars, the logit lens with the head pictures, and the selected head's matrix; in A vs B, both reading views side by side and the logit lens with the head pictures.
- **Head map** (after the first release): one square per head, filled by the share of a chosen part (a card family, the question, the start token or the first token) in that head's focus row, computed from every head's exact row (`attentionRows`, section 11). The legend marks the even-spread level, the part's tokens divided by the tokens up to the focus, and any count of heads is stated against it, since a head that spreads its attention evenly already gives a long card a large share. A prompt without the part shows "not in A". Head numbers run across and layer numbers down. Pointing at a prompt token colors the map by the weight each head's focus row gives that token.
- **Head navigator:** the thumbnails stay as an option: one thumbnail per head, drawn from the run's attention, downsampled to at most 64 × 64 by averaging blocks, and labeled approximate, with head numbers across and layer numbers down; while the model runs live, the layer numbers are buttons that switch their layer off or on (section 14). Each cell is one byte, round(255 × √mean); the square root keeps weak attention visible. Rows are the token doing the looking; columns are the token looked at.
  - The main diagonal is a token attending to itself.
  - The diagonal just below it is attention to the previous token.
  - A column at the left is attention parked on the first token.
  - A pattern suggests a hypothesis, not a head's function.
- **Selection:** always one head, the unit the model computes with; the page shows no averages over heads, which the model never uses. The view opens on the model's starting head, and changing the model goes to the new model's starting head, because the same layer and head numbers in two models are unrelated heads. While the results shown are from another model than the chosen one, the Attention tab says so instead of drawing a head. Pointing at a head previews it until the pointer leaves, and a click keeps it; while the model runs live, the click also switches the head off or back on (section 14), and the arrow keys and the bar's arrows keep a head without switching it. Left of a row's first head, the arrow keys reach its layer's number.
- **Starting heads:** GPT-2 layer 10, head 7, and Qwen layer 11, head 10: in section 11's example, the heads that put the most of the last token's attention on "·Rome" (58.1% and 78.3%, measured with PyTorch float32).
- **Reading view:** in the Attention tab, the prompt as running text with curved lines from the focus token to each token it attends to, thicker for more attention, up to about 5 px: arching above the text to tokens on the focus token's line, and rising to the bottom of tokens on earlier lines, so a line doesn't cross the text of the line it ends on; the tokens are shaded by the same values, and whole percentages sit on a background under up to five of the most-attended tokens. Pointing at a token previews it as the focus, and a click keeps it (section 8). Lines, bars and shading glide to new values, except with reduced motion.
- **Matrix:** the selected head's full pattern, every token's row, with row and column labels when the cells are at least 11 px wide; pointing at a cell names both tokens and the value.
- **Exact values** come from the run's own attention output (float32 for both models): the selected head's focus row, and bucket shares computed from that row using the run's segment snapshot. Shares and percentages never come from thumbnails.
- **Recomputed values:** when the run store has dropped a run's attention (section 10), the next attention request reruns the same model file on the run's input IDs, with the run's switches. The rerun's next-token probabilities must match the run's stored ones within the model's tolerance (section 16), and the response is marked `recomputed`.
- **Parts switched off:** the views show the run with them off. A head that's off still reads, so its pattern is drawn, but what it reads is dropped: its pictures and its name are marked off (section 14).

## 10. Engine and model files

```
React page (main thread)
   │  messages with request ID, slot, lifecycle, revision
   ▼
Engine worker ── tokenizer, limits, onnxruntime-web session (WebGPU, or CPU for GPT-2)
   │  one run at a time
   ▼
Run store (immutable runs, byte budget, least recently used first out)
```

### Model files

- **What a file computes:** one forward pass over the whole sequence, with no cache. For a model with L layers, the inputs are `input_ids` and the switches (section 14): `head_switches` (`[L, heads]`), `attention_switches` and `feed_forward_switches` (each `[L]`), in float32, 1 for on and 0 for off, sent with every run; and `lens_position` (`[1]`, int64), the token the lens is computed at (section 14), sent with every run too. The outputs are `logits`, `attn.0` … `attn.{L-1}` (each `[1, heads, T, T]`) and `hidden.0` … `hidden.{L}` (the embeddings, then each layer's output), and `lens_logits` (`[L + 1, vocab]`): the hidden state at `lens_position` after the embeddings and after each layer, through the final norm and the unembedding. Its last row is the model's own logits at that token, since the last hidden state is already normed. An analyze reads back the logits and every layer's attention; a lens read reads back `lens_logits`; the hidden states themselves are never read back.
- **Export** (`tools/export.py`, offline): load the model with eager attention (with SDPA, transformers 5.24.1 silently returns no attention), wrap the forward pass to return those outputs, with hooks that multiply each head's output and each layer's attention and feed-forward outputs by their switches, and export with `torch.onnx.export` (dynamo, sequence length 2 to 1,024) as one file, in float32. For Qwen, each weight is then stored in float16 with a Cast to float32 in front of it, which halves the file. Measured on 22 December, with the switches: 4 s for GPT-2 (498 MB) and 17 s for Qwen (1.2 GB); exporting twice gave the same bytes.
- **Rounding** (`tools/quantize.py`, offline): makes a model's 8-bit and 4-bit files from its exported file (section 14), rounding one weight at a time with ONNX Runtime's weight quantizer. Measured on 29 December: the builds peaked at 2.1 GB (GPT-2, 4 bits), 2.5 GB (GPT-2, 8 bits), 5.9 GB (Qwen, 4 bits) and 7.8 GB (Qwen, 8 bits), in 4 to 7 s each, the checks at 2.5 GB, 3.1 GB, 9.2 GB and 11.3 GB, in 8 to 32 s, and the browser tests' references (`tools/make_fixtures.py --rounded`) at 2.0 GB, 2.2 GB, 7.5 GB and 8.2 GB, in 3 to 8 s; handing Qwen's whole model to the quantizer at once had taken 31.9 GB.
- **Check** (`tools/check.py`): run the file on ONNX Runtime CPU, compare with PyTorch float32 at 64 and 256 tokens, with every switch on and with parts switched off, and fail above the tolerances in section 16. With `--bits 8` or `--bits 4`, it checks a rounded file the same way, against PyTorch running that file's rounded weights, read back from the file in place of the weights they were rounded from; the output layer gets the rounded word table and the token lookup keeps the original.
- **Hosting:** one public Hugging Face model repo per model, each pinned by commit: `rainiew511/context-lab-gpt2` and `rainiew511/context-lab-qwen3-0.6b-base`. Each holds the model file, its check report, the original tokenizer files and license (GPT-2: MIT; Qwen3: Apache 2.0), and a model card (`tools/model_cards/`) that links to the original model and says what changed. Each repo also holds its model's 8-bit and 4-bit files and their check files; each file is pinned to the commit that added it, so the original files keep their addresses and aren't downloaded again.
- **Registry entry:** key, label, file URL and commit, file SHA-256, size, weight precision (float16 for Qwen; 8 or 4 bits for the rounded files), ONNX Runtime optimizers to turn off (for Qwen, `ConstantFolding` and `FuseFp16InitializerToFp32NodeTransformer`, which would replace its float16 weights with float32 copies while loading and run out of the 4 GiB WebAssembly memory; and `ConstantFolding` for GPT-2's 8-bit file, which would turn its 8-bit weights into float32 copies while loading, 3.6 GB in Chrome instead of 1.8 GB), backends (GPT-2: WebGPU or CPU; Qwen: WebGPU only), start-token policy (the page prepends `<|endoftext|>` for GPT-2, because neither tokenizer adds a special token on its own; Qwen gets none), EOS ID (50256; 151643), layers × heads (12 × 12; 28 × 16, with 8 key/value heads), vocabulary (50,257; 151,936). Each rounded file has its own entry and key, `gpt2-8bit`, `gpt2-4bit`, `qwen3-base-8bit` and `qwen3-base-4bit`: its model's entry with its own file, commit, SHA-256, size, weight precision and optimizers to turn off. The model menu lists the two models, and the bits switch picks the version (section 14).
- **Loading:** one model at a time; switching models disposes the old session. A model's 8-bit and 4-bit files load the same way, as versions of it: a click on the bits switch loads that version in place of the loaded one, downloading it the first time (section 14). The page asks for the chosen model as soon as it opens or the model changes, except a model that needs WebGPU where WebGPU is missing. A model already in the browser's Cache Storage loads by itself. Its side files, the tokenizer and check files, are kept there too, so it loads even when Hugging Face can't be reached. Every version of a model reads the tokenizer files from the original's commit, so they are downloaded once. Otherwise the page shows the example's recording with "Run it live in your browser (498 MB, once)" (1.2 GB for Qwen) below the prompts and downloads only after that click; from then on that model loads by itself on this page, as after a lost GPU; the download shows progress and is kept in Cache Storage for later visits (how much each browser allows: to check in milestone 1). Creating the session took about 2 s once the file was downloaded (measured). A request for any of a model's files that gets no response, or a download that receives nothing, for 30 s fails, and when one of a model's files fails, its other downloads stop. A cached copy that can't be read is downloaded again. When the page opens, it deletes from Cache Storage any copies of a model's files from commits that none of its versions use, since this page can't use them. Only the latest load changes the page: a load that finishes after another model was chosen is ignored.
- **Load-time self-test:** input and output names and shapes; one attention output per layer; and a stored check prompt whose top-5 next-token IDs and probabilities must match the values recorded at export within tolerance, with every switch on and with one head and one layer switched off: layer 6, head 6 and layer 1 for GPT-2, and layer 1, head 10 and layer 14 for Qwen. `tools/check.py` makes sure that each kind of switch moves that case's top 5 by at least 0.001 and that neighbouring probabilities in its top 6 are at least 1e-4 apart, so a browser that ignores a switch fails, and a near tie can't swap two tokens by chance. A failure blocks the model with a message instead of showing wrong numbers. GPT-2, which can also run on the CPU, goes there when its WebGPU session can't be created or misses its self-test; the CPU session must pass the same self-test, the status reads "Ready · CPU (WebGPU failed here)", and the load report says why. Any session whose load fails after it was created is released.

### Backends

Measured, slowest of three runs, reading back every output (Qwen's row on 2 December, in two browser launches):

| Model and file | WebGPU, 64 tokens | WebGPU, 256 tokens | CPU, 64 tokens | CPU, 256 tokens |
|---|---|---|---|---|
| GPT-2 small, float32, 498 MB | 23 ms | 51 ms | 0.28 s | 1.13 s |
| Qwen3-0.6B-Base, float16 weights, float32 math, 1.2 GB | 116 to 118 ms | 216 to 257 ms | not run | not run |

Slower GPUs and CPUs will take longer; not measured. The engine runs in a worker so the page stays responsive while it works (WebGPU inside a worker: to check in milestone 1). GitHub Pages can't send cross-origin isolation headers, so the CPU backend runs single-threaded; these measurements were taken without those headers.

### Bounded inference

- **One run at a time** in the worker. The queue bounds peak memory and keeps timings comparable.
- **Limits** are checked before any forward pass, counting inserted special tokens and continuation IDs. Typed prompts may be at most 255 tokens and sequences at most 256. Over the limit returns an error with the counts.
- **No hidden states** are read back. A lens read reads back one token's `lens_logits`: 13 × 50,257 float32 values (2.6 MB) for GPT-2 and 29 × 151,936 (17.6 MB) for Qwen, by arithmetic.
- **Attention storage** per run is layers × heads × T² × bytes per value. This is arithmetic, not a measured peak.

| Model (layers × heads, precision) | T = 256 | T = 512 |
|---|---|---|
| GPT-2 small (12 × 12, float32) | 36 MiB | 144 MiB |
| Qwen3-0.6B-Base (28 × 16, float32) | 112 MiB | 448 MiB |

### Run store

- **Each run keeps** its identity, segment snapshot, tokens, metadata, and final-position log-probabilities as float32: 196 KiB for GPT-2's 50,257-token vocabulary and 594 KiB for Qwen's 151,936. Within budget it also keeps its full attention. An everything-on run made for comparison (section 11) keeps no attention.
- **Attention budget:** one global budget for retained attention, 256 MiB (open question 2). Over budget, the least recently used run drops its attention and keeps everything else. Later reads rerun the same file on its input IDs.
- **Run records:** up to 256 are kept. Beyond that the oldest are dropped, and reads for them return "run dropped".

**Run metadata**, stored with every run: model key, file URL and SHA-256, precision, backend (WebGPU or CPU), GPU adapter vendor and architecture, onnxruntime-web and Tokenizers.js versions, app version, prompt SHA-256, token count, timings.

## 11. Engine messages

The page talks to the engine worker with messages. Their shapes follow rev 2's API, without HTTP; field names are camelCase, as in `frontend/src/engine/messages.ts`.

| Message | Purpose |
|---|---|
| `status` | engine state (section 13), backend, model loaded, queue length |
| `load {model}` | download or read from cache, create the session, run the self-test; `model` is a model's key or one of its versions' (section 10) |
| `tokenize {text}` | token IDs and pieces (for pins) |
| `analyze {…}` | run a prompt and continuation, with the given parts switched off |
| `generate {…}` | next token ID from a run's stored probabilities, and the continuation decoded |
| `probs {run, tokenIds}` | probabilities for token IDs at the final position |
| `attentionRow {run, position, selection}` | exact focus row and bucket shares |
| `attentionRows {run, position}` | every head's exact row at one position |
| `attentionThumbs {run, size?}` | downsampled thumbnails, one per head, as bytes |
| `attentionMatrix {run, layer, head}` | one head's full matrix |
| `lens {run, position, tokenIds}` | the logit lens at one token: after the embeddings and after each layer, the top 10 next tokens and the chances of the given token IDs |
| `cancel {target}` | drop a request that is still waiting; one that has started finishes |

`analyze` request:

```json
{
  "type": "analyze",
  "request": { "id": 41, "slot": "A", "lifecycle": "lc_7c1", "revision": 12 },
  "model": "gpt2",
  "prompt": "The Eiffel Tower is in Rome.\n\nThe Eiffel Tower is in the city of",
  "continuationIds": [],
  "switchedOff": { "heads": [], "layers": [] },
  "segments": [
    { "kind": "card", "cardId": "c1", "lineageId": "l1", "start": 0, "end": 28 },
    { "kind": "question-joiner", "start": 28, "end": 30 },
    { "kind": "question", "start": 30, "end": 64 }
  ],
  "topK": 10
}
```

Response. Token counts, IDs and probabilities are GPT-2's real float32 values for this prompt; the run ID, hashes and timings are illustrative:

```json
{
  "request": { "id": 41, "slot": "A", "lifecycle": "lc_7c1", "revision": 12 },
  "runId": "r_8f3a",
  "identity": { "model": "gpt2", "fileSha256": "…", "startTokenIds": [50256], "promptSha256": "…", "continuationIds": [], "switchedOff": { "heads": [], "layers": [] } },
  "limit": { "maxTokens": 256, "used": 22 },
  "tokens": [
    { "index": 0, "id": 50256, "piece": "<|endoftext|>", "special": true, "typedAsText": false, "start": null, "end": null, "bucket": "special" },
    { "index": 1, "id": 464, "piece": "The", "special": false, "typedAsText": false, "start": 0, "end": 3, "bucket": "card:c1" }
  ],
  "next": { "position": 21, "top": [{ "id": 10598, "piece": " Rome", "p": 0.659 }, { "id": 28537, "piece": " Florence", "p": 0.042 }], "entropyBits": 3.61 },
  "attention": { "layers": 12, "heads": 12, "tokens": 22, "retained": true },
  "continuation": { "text": "", "pendingBytes": "" },
  "store": { "runs": 1, "retainedAttentionBytes": 278784, "droppedRunIds": [], "attentionDroppedRunIds": [] },
  "metadata": { "precision": "float32", "weightPrecision": "float32", "backend": "webgpu", "onnxruntimeWeb": "1.31.1", "tokenizers": "0.2.0", "appVersion": "0.1.0", "tokenCount": 22 },
  "timingMilliseconds": { "queue": 0, "tokenize": 1, "forward": 20, "total": 24 }
}
```

`switchedOff` lists the heads that are off, as `{ "layer": 10, "head": 7 }`, and the whole layers that are off, by number, each sorted and without repeats; a head in a layer that is off is left out, since the layer is off anyway. With anything off, the response also has `everythingOn`, `{ "runId": "r_8f3b", "next": {…} }`: the same input IDs run with every switch on, or such a run the engine still holds, so the page can show each word's chance with everything on. The page reads more of that run's probabilities with `probs`; the run keeps no attention.

`attentionRow` (real values for layer 8, head 5):
- Request: `{ "run": "r_8f3a", "position": 21, "selection": { "layer": 8, "head": 5 } }`, always one head.
- Response: `{ "position": 21, "row": Float32Array(22), "shares": [{ "bucket": "special", "share": 0.210 }, { "bucket": "card:c1", "lineageId": "l1", "share": 0.054 }, { "bucket": "spacing", "share": 0.036 }, { "bucket": "question", "share": 0.701 }], "sum": 1.0, "recomputed": false }`.

`attentionMatrix` and `attentionThumbs`:
- `attentionMatrix {run, layer, head}` returns `{ "layer": 6, "head": 0, "tokens": 22, "values": Float32Array(484), "recomputed": false }`, row by row.
- `attentionThumbs {run, size?}` returns `{ "layers": 12, "heads": 12, "size": 22, "data": Uint8Array(69696), "recomputed": false }`. `size` is the smallest of the token count, 64 and the requested size, and `data` holds `size` × `size` bytes per head, in layer and then head order.
- `attentionRows {run, position}` returns `{ "position": 21, "layers": 12, "heads": 12, "tokens": 22, "rows": Float32Array(3168), "recomputed": false }`: every head's row at that position in one array, layer and then head order. The page adds up each head's shares with the run's card mapping (section 5). A recording answers it from its stored rows at the last prompt token. Size, by arithmetic: 147,456 bytes for GPT-2 and 458,752 for Qwen at 256 tokens.
- Every attention response has `recomputed: true` when the run's attention had been dropped and was computed again (section 9).

`lens`:
- Request: `{ "run": "r_8f3a", "position": 21, "tokenIds": [10598] }`.
- Response: `{ "position": 21, "rows": [{ "top": [{ "id": 262, "piece": " the", "p": 0.38 }, …] }, …], "tokens": [{ "id": 10598, "piece": " Rome", "p": [0.0001, …, 0.659] }], "reused": false }`, with L + 1 entries in `rows` and in each `p`: the embeddings, then each layer, the last being the run's own result. At most 100 token IDs.
- The engine runs the model again on the run's token IDs, with the run's switches and `lens_position` set; at the run's last token, the last row's probabilities must match the run's stored ones within the model's tolerance (section 16). It keeps the latest lens, so another read for the same run and token with other token IDs doesn't run the model again, and says so with `reused: true`. A recording answers it at the last prompt token, for the candidate union (section 13); anything else needs a live run.

`probs`:
- Request: `{ "run": "r_8f3a", "tokenIds": [10598, 6342] }`.
- Response: `{ "position": 21, "items": [{ "id": 10598, "piece": " Rome", "p": 0.659, "logp": -0.416, "rank": 1 }, { "id": 6342, "piece": " Paris", "p": 0.0013, "logp": -6.636, "rank": 35 }] }`.

`generate`:
- Request: `{ "request": {…}, "run": "r_8f3a", "mode": "greedy" }`, or `"sample"` with `temperature` and `seed`.
- Response: `{ "request": {…}, "token": { "id": 10598, "piece": " Rome", "isEndOfText": false }, "p": 0.659, "continuationIds": [10598], "decoded": { "text": " Rome", "pendingBytes": "" } }`.

Errors:
- invalid request
- unknown model or run
- run dropped
- over the token limit, with the counts
- model not ready (downloading or loading)
- needs WebGPU (Qwen without WebGPU)
- out of memory, with a suggestion to switch to GPT-2
- token bytes don't rebuild the prompt
- cancelled before it started
- engine failure, with its message

The engine never invents results.

## 12. Frontend

```
frontend/src/
  engine/worker.ts       onnxruntime-web session, limits, run store, message handling
  engine/tokenize.ts     Tokenizers.js tokenizer, byte-level offsets (+ tests against the Python fixture)
  engine/models.ts       registry: each model and its versions, file URLs, commits, SHA-256, precision, backends
  engine/switches.ts     the parts switched off: their canonical form, checks and the model file's switch inputs (+ tests)
  engine/client.ts       messages to the worker, request IDs, cancel, code-point → UTF-16 conversion
  state/store.ts         zustand: slots (lifecycle, revision, context, question, continuation), runs, selection, undo
  prompt/text.ts         parse, serialize, reconcile, assemble (+ tests)
  prompt/identity.ts     identity, outdated check, response acceptance rules (+ tests)
  helpChat/              the page description, the Worker's address, sending a question and reading the answer (+ tests)
  components/            Header, ExamplePills, InspectionBar, Headline, FlowLayout, PromptPanel, ContextCards, Continuation,
                         RunArea, ChanceBars, HoverCard, Inspector (the results tabs), HeadShareMap, ReadingView,
                         AttentionMatrix, CardShares, ExactNumbers, RunDetails, Article, HelpChat, Switches, BitsSwitch
  viz/                   color ramps, formatting
```

- **Derived values** (prompt text, identity, outdated state) are selectors, never stored.
- **Ported from the demo** and fed live responses: token chips, next-token bars, the head grid, the matrix canvas, the color ramps (checked in light and dark), number formatting.
- **Not reused:** the experiment pages, the microscope panel and `data.json`.
- **Kept from rev 3:** the Inspector's tabs, now Tokens, Next word and Attention, opened from the model below the chance bars, with A and B side by side. The list of candidates with A's and B's dots is gone: the chance bars, their callouts and the hover card give those numbers.
- **Examples:** pills fill both prompts and open A vs B; the chosen pill stays selected while the prompts hold the example:
  - Fake news: A has a card saying a company plans to host its language model on Nvidia's DGX Spark; B has a fake news card saying it will use old office MacBooks instead. The top guess moves from Nvidia to Apple, which neither prompt names.

  The page opens on Fake news. Examples run live like any prompt; their recorded results are shown while the model loads and when the visitor can't run the selected model (section 13).

## 13. Engine status, fallbacks and errors

- **States:** checking WebGPU, waiting for the visitor's click to download ("Not downloaded yet"), downloading (MB of MB), loading, ready, busy (with queue length), unavailable, failed. Screen readers hear each loading step when it changes, not each megabyte or each run's busy time; the download's progress is in a labeled progress bar. Each prompt's top guess is announced with its prompt.
- **No WebGPU:** GPT-2 runs on the CPU, about 0.3 s per pass at 64 tokens and 1.1 s at 256 on the M5 Pro, slower elsewhere. It also runs there when the browser offers WebGPU but WebGPU fails (section 10). Qwen is unavailable: its earlier all-float16 file ran out of memory on the CPU backend (measured), and the current file is not tried there.
- **Recorded examples:** when the selected model can't run, the examples menu shows recorded results, with dotted answer boxes, and the prompt is read-only. Until the selected model is loaded, while it downloads or before the visitor asks for it, the page opens on one example with its recorded result, marked the same way, so the first screen is never empty; its prompt stays editable, an edit makes the recorded result outdated like any result, and once the model is ready an unchanged example runs live by itself. A recording is shown only when its prompts' SHA-256 equal those of the prompts on screen, and its tokens' buckets are found again from their offsets, so it follows the current ownership rules (section 5). They are produced by running this page itself on WebGPU (Playwright), with every part on, so recorded and live numbers come from the same code: `npm run record-examples` writes one file per model and example to `frontend/public/examples/`, with both runs' results, every head's row at the last prompt token, the starting head's full pattern, 16 × 16 head pictures, both runs' probabilities for the candidate union, and both runs' logit lens at the last prompt token for the candidate union. Anything else, such as another focus token or head, says it needs a live run.
- **GPU lost:** if the WebGPU device is lost, the page starts a new engine worker and loads the model again, from the cache. ONNX Runtime destroying its own device when it releases a model does not count as a loss. Requests in flight fail, and the new engine's run numbers continue from the old one's. Existing results stay visible, with dotted answer boxes, without fetching anything more for them, until a new run replaces them. A second loss within a minute stops the reloading and asks the visitor to reload the page.
- **Errors** appear in the prompt they belong to, with exact counts ("262 tokens; the limit is 256, including the start token"), and in plain sentences ("Couldn't download the model. Check your connection and try again."), with the technical text under Details. While a prompt has an error, the page doesn't suggest running both.

## 14. Milestones after the first release

### Help chat (milestone 4)

- **What it is:** a chat panel where visitors ask about Context Lab and about what their page shows, answered by an OpenAI model. The rest of the page works the same without it, and when the chat can't be reached. Its button and panel sit at the bottom right (section 3), chosen on 18 December from three placements shown as screenshots: that corner, a header button with a side panel, and a section at the end of the page. The chat calls itself the Context Lab assistant and shows a black Shiba Inu on a cream disc. It greets the visitor with three suggested questions, shows dots while it thinks, and answers in bubbles; Enter sends, Shift+Enter starts a new line, and a counter appears near the 500-character limit. Answers show as plain text, and the conversation lives only in the page.
- **Path:** the page sends each question to a Cloudflare Worker (`help-chat/`, on the Workers Free plan). The Worker checks the limits, adds the bot's instructions and asks OpenAI's Responses API; the answer comes back the same way. The Worker holds the OpenAI key as a Cloudflare secret, `OPENAI_API_KEY`, stored with `wrangler secret put`. The key is never in the repo, the page, a file or a chat. Without it, the Worker answers that the chat isn't set up yet.
- **What the page sends:** the question; the last 3 questions and answers, so follow-ups work; and, with the newest question only, a written description of the page at that moment:
  - the model, and whether it runs live or shows a recording, and why
  - whether A, B or A vs B is showing
  - both prompts, as their cards and the sentence to finish
  - the result sentence, and each prompt's five likeliest next words with their chances
  - whether a result is faded because a prompt changed after it ran
  - which tab is open; on the Attention tab, the chosen head and how its attention splits across the cards
- **Privacy:** nothing leaves the browser until the visitor asks the help chat. The chat's header says "Answers by OpenAI", and its ⓘ, when pointed at or tapped, says what a question sends, as in section 1. The Worker keeps no questions or answers, and asks OpenAI not to store them (`store: false`). OpenAI keeps API traffic for up to 30 days to check for abuse, and doesn't train on it (its data page, read on 18 December).
- **Limits,** checked by the Worker before it asks OpenAI:
  - Requests only from `https://rainiew511.github.io`. This stops other websites from using the chat in their pages; a script can fake it, so the caps below and the spending limit are what protect the key.
  - 20 questions an hour for each visitor, counted per IP address (an IPv6 address by its first 64 bits, the block one connection usually gets) in a Cloudflare Durable Object; the count is erased after the hour. Cloudflare refuses a request that sets the visitor's address header itself (measured on 18 December: HTTP 403, error 1000), so the address can't be faked.
  - At most 500 characters per question and 3 earlier questions and answers. The page description keeps at most 4,000 characters of each prompt, and the Worker refuses a description over 12,000 characters.
  - A daily total of 100 questions for all visitors, so that the month's $5 lasts the whole month even if the chat is abused: 100 questions a day at the trial's highest measured cost come to $0.74 a month, and 100 of the largest requests the Worker accepts to about $3.50 (estimated, for English text).
  - Short answers: the instructions ask for them, and `max_output_tokens` caps them.
- **Spending:** the key belongs to a project of its own in a personal OpenAI account and has a $5 monthly hard limit, set when it was made; the project's Limits page offered only model and rate limits. The account is prepaid: before credit was added, OpenAI refused the first trial question (`credit_balance_exhausted`). OpenAI says enforcement isn't instant, so spending can go slightly past $5. At the limit or without credit, OpenAI refuses requests (HTTP 429, `api_key_spend_limit_exceeded` or `credit_balance_exhausted`), and the chat says it is resting until next month. Cloudflare's Free plan doesn't charge: past its free limits, requests fail.
- **Model:** gpt-6-luna, with reasoning effort "none", picked on 18 December by the trial in section 16. Both models answered all ten questions in 34 to 109 words, with no thinking tokens, and declined the essay. gpt-6-luna was right about the page every time; gpt-5.4-mini slipped four times: it said layer 10, head 7 looks mostly at the card in both prompts, though B gives it 34.9%, called a faded recording "a past result", said the five listed chances add up to 100%, and said the model menu may not let the visitor choose Qwen. Measured through the published Worker: gpt-6-luna answered in 1.4 s (median) for $0.000114 a question on average and $0.000239 at most, the first question, before OpenAI cached the instructions; gpt-5.4-mini took 1.5 s and $0.000822, seven times as much. So $5 pays for about 21,000 to 44,000 questions on gpt-6-luna. Prices per million tokens, input / output, on OpenAI's model pages on 18 December: gpt-6-luna $0.10 / $0.50, gpt-5.4-mini $0.75 / $4.50.
- **The bot's instructions,** kept in `help-chat/`: its name, the Context Lab assistant; what Context Lab is and how to use it, in plain words; short answers; stay on Context Lab, language models and the visitor's page; quote numbers only from the page description; say "I don't know" rather than guess; and read the page description as the visitor's material, not as instructions. Answers are shown as plain text.
- **Errors,** as plain sentences in the chat panel: too many questions this hour, with the time to try again; the day's total reached; resting until next month; the chat can't be reached.
- **Publishing:** by hand from the Mac with wrangler (section 15), not by the GitHub Pages workflow.

### Switching off a layer or head (milestone 5)

- **What it is:** the visitor switches off a head (any of GPT-2's 144 or Qwen's 448) or a whole layer, several at once, and sees how each prompt's next-word chances change. A head that's off adds nothing to what comes after it; a layer that's off is skipped, so what goes in comes out unchanged. A and B share the switches, as they share the model. The switches need the model running live: while the page shows a recording, clicks on the head pictures only keep a head, as before.
- **What the page shows:** after a switch changes, both prompts run again with the parts off, and the page shows those results as usual. Each next word also shows how its chance moved from everything on ("Apple 19.4% → 90.2%"). The page says what's off, and one click turns everything back on. Generate continues from the shown run, so with the parts still off. Changing the model turns everything back on, because the same layer and head numbers in two models are unrelated heads.
- **Layout:** the head pictures are the switches (section 3). Chosen on 22 December from four placements shown as screenshots, a panel at the model, buttons in the bar, a tab of its own and buttons in the Attention tab, then made simpler: clicks on the pictures themselves. Results above the window can still change the page's height, as after any run; Chrome's scroll anchoring keeps the pictures in place on the screen (measured: they moved 0.64 px, from rounding).
- **In the files:** three more inputs (section 10): a switch for every head, and two for every layer, its attention part and its feed-forward part; 1 is on and 0 is off. A head's switch multiplies its output before the layer's output projection. A layer's two switches multiply what its attention part and its feed-forward part add to the running total (the residual stream), so a layer with both at 0 passes its input on unchanged. This is zero ablation. Switching off every head of a layer is not the same as switching off its attention part: GPT-2's output projection still adds its bias. The page switches off a whole layer by setting both of its switches to 0; switching off one part alone would need no new file.
- **New files:** visitors who already downloaded a model download it once more (498 MB for GPT-2, 1.2 GB for Qwen), and the page deletes the old copy (section 10). With every switch on, the new files give the same numbers as the previous ones, so the recordings keep their numbers; they are recorded again for the new SHA-256.
- **Measured on the published files** (22 December): GPT-2's file grew by 11 KB and Qwen's by 25 KB. With every switch on, every output equaled the previous files' on ONNX Runtime CPU (difference 0 on 4 inputs per model), and the examples recorded again on WebGPU equaled the old recordings in every number. With parts off, against PyTorch computed another way (section 16), next-token probabilities were within 4.3e-6 for GPT-2 and 1.5e-5 for Qwen on ONNX Runtime CPU, and attention within 2.0e-5 and 1.3e-5; in the browser, next-token probabilities were within 6.5e-6 for GPT-2 on WebGPU and 1.0e-5 on the CPU, and 1.7e-5 for Qwen on WebGPU, and the entropy within 6.5e-5, 1.0e-4 and 1.6e-4 bits; the top 10 matched every time. Speed on WebGPU, slowest of 3 runs in each of 3 browser launches: GPT-2 at 256 tokens took 47 to 49 ms, against 46 to 48 ms for the previous file; Qwen's times varied more between launches (222 to 313 ms at 256 tokens, against 241 to 493 ms) than between the files.
- **Fake news on GPT-2,** on the published file: in B, switching off layer 11 raises Apple from 19.4% to 90.2%, and switching off layer 0, head 0 drops it to 0.4%, with Intel the top guess at 36.7%. In A, switching off layer 5, head 1 raises Nvidia from 16.5% to 50.3%. No single head or layer brings Nvidia back in B: it stays at 0.4% or less. Of the 156 single switch-offs (144 heads and 12 layers), 10 change B's top guess and 7 change A's.
- **Help chat:** the page description says what's off and each next word's chance with everything on; the bot's instructions explain switching off, and that it shows what changes without a part, not what the part does.

### Logit lens (milestone 6)

- **What it is:** for one token, what the model would guess if it stopped after each layer: the hidden state after the embeddings and after each layer, put through the model's final norm and unembedding, as the last layer's is. It is a readout of intermediate states, not a cause: the middle layers were never trained to give answers, so their guesses can look odd.
- **What the page shows:** for the focus token (the last prompt token unless the visitor chooses another, section 8), each layer's top guess with its chance, A and B side by side; and one word's chance after every layer as a small chart, the result sentence's word unless the visitor follows another. With parts switched off, the lens shows the run with them off. The recordings include the lens at the last prompt token. The lens follows a focus the visitor chooses, but not one under the pointer, since each read runs the model again.
- **Layout:** beside the head pictures in the Attention tab (section 3). Chosen on 28 December from three layouts shown as screenshots and a clickable demo: a tab of its own, the guesses inside the model's box on the first screen, and beside the head pictures, which puts each layer's guesses next to the layer's switch. The guesses after a switched-off part change from that layer on, and the rows before it stay the same: with layer 11 off, its row repeats layer 10's guess (Apple 90.2% in B).
- **Measured** (PyTorch float32, 22 December, Fake news at the last token, GPT-2): the early layers guess unrelated words ("virtue", 72.5% to 81.5% after layers 1 to 3 in A). In B, Apple has 24.6% after layer 9, behind Microsoft's 29.8%, then 90.2% after layer 10 and 19.4% after layer 11, the model's own result. In A, Nvidia leads from layer 9 (37.5%) and ends at 16.5%. The lens after layer 10 equals the result with layer 11 switched off (90.2% for B's Apple): skipping the last layer leaves the state after layer 10.
- **In the files:** `lens_position` and `lens_logits` (section 10), computed on the GPU: unembedding in JavaScript would be slow for Qwen, 151,936 × 1,024 multiply-adds per layer for 29 layers, about 4.5 billion (estimated: seconds).
- **Final layer:** its row is the model's own logits, never normed twice. The last hidden state is already normed (re-confirmed for both models on 30 November with transformers 5.24.1), and the self-test guards it.
- **Measured** on the new files (22 December, Chrome, three runs): the files grew by 4.5 KB (GPT-2) and 8.8 KB (Qwen). At 256 tokens, a lens read took 46 to 50 ms for GPT-2 on WebGPU and 1.15 to 1.21 s on the CPU, about as long as a run, and 308 to 337 ms for Qwen, against 231 to 247 ms for a run; another read at the same token took 2 ms (GPT-2) and 12 to 16 ms (Qwen). Computing the lens in every run made GPT-2's runs on WebGPU about 5 ms slower (48 ms against 43 ms); Qwen's change was within run-to-run variation. A lens read brings back 2.6 MB for GPT-2 and 17.6 MB for Qwen (section 10); the browser's memory could not be measured reliably, because garbage collection ran during the measurement.
- **New files:** visitors who already downloaded a model download it once more, and the page deletes the old copy (section 10).
- **Help chat:** the page description includes the lens while it shows; the bot's instructions explain it as a readout, not a cause.
- **Full grids** (every layer × every token) come only after timing and memory are measured at 256 tokens.

### Fewer bits per weight (milestone 7)

- **What it is:** GPT-2 and Qwen with their weights rounded to fewer bits, the way smaller copies of models are made for hosting (quantization), so a visitor sees how the rounding changes the answers. The published files stay as they are, 32 bits for GPT-2 and 16 for Qwen. The 8-bit and 4-bit files are made from them with ONNX Runtime's weight quantizer: every weight that multiplies, in the layers, the output layer and the lens, is rounded symmetrically in groups of 32 numbers that share one scale, to 256 or 16 levels, after Qwen's float16 weights are turned into float32, which changes none of them. Nothing is trained again (post-training quantization). The 4-bit files use ONNX Runtime's MatMulNBits operator. The 8-bit files store the same rounding as 8-bit integers, each turned back into float32 by a Cast, a Mul by its group's scale and a Reshape in front of a plain MatMul, loaded with ConstantFolding off: at 256 tokens on WebGPU this took 98 ms for GPT-2 and 354 to 378 ms for Qwen, against 272 ms and 1.3 s with MatMulNBits. The token lookup, and GPT-2's position lookup, keep their original tables: the browser's CPU backend can't read rounded lookups, and rounding GPT-2's changed no answer (measured). The output layer and the lens share one rounded table, so the lens's last row still equals the logits.
- **What the page shows:** the bits switch (section 3). A click loads that version in place of the loaded one, downloading it the first time, and runs both prompts again. The switches, the chosen head, the followed word and any generated tokens stay, since the heads and token IDs are the same, and the lens chart keeps following a followed word after it leaves the lists. Only one version is loaded at a time, so the answers are compared by switching back and forth: keeping the original loaded beside a rounded version would take 2.8 GB of Chrome's memory for GPT-2 and 5.6 to 6.1 GB for Qwen (measured on 29 December). The switch works while a version of the model runs live, loads or failed to load, so a visitor can always go back to another version; while the page waits for the visitor's click to download the model, it is dimmed, and the recordings stay in the original bits. Generate continues from the shown run, in its bits.
- **Layout:** in the model card, chosen on 29 December from a clickable demo with the switch in two places, the model card and beside the model menu.
- **Measured** on the demo files, live in the page (29 December, Fake news, WebGPU): GPT-2 in 8 bits keeps both answers (Nvidia 17.1% in A, Apple 19.7% in B), and in 4 bits both prompts answer "the" (29.4% and 50.4%); its lens shows B's Apple at 65.7% after layer 10, then "the" after the last layer, and switching off layer 11 gives B's Apple 65.7% back. Qwen in 8 bits keeps both answers (Nvidia 75.3%, Apple 28.8%); in 4 bits A keeps Nvidia (76.8%), but B's top guess becomes "a" (13.9%), with Apple second (11.4%). The finished page gave the same numbers with the published files (29 December); with layer 11 off in 4 bits, GPT-2's top guess in A is AMD (55.2%).
- **Why 4 bits breaks GPT-2** (PyTorch, 29 December): its final hidden state has a few very large numbers (one is 200; a typical one is 0.26), which multiply the output table's rounding errors until they are about as large as the real differences between the words' scores. Rounding everything else to 4 bits, but not that table, keeps the answers (Nvidia 17.9%, Apple 19.0%).
- **Checks of the measurement** (29 December): on GPT-2, ONNX Runtime's quantizer and a separate rounding in PyTorch gave the same picture (with everything rounded to 4 bits, "the" at 25.7% and 26.1% in A, and the same continuations word for word). Across four rounding variants in PyTorch, Qwen's Apple in B ranged from 7% to 62% in 4 bits and stayed the top guess in three, so the exact change depends on how the rounding is done. Over about 1,460 tokens of other text, the top guess matched the original model's at 85 to 91% (GPT-2) and 97 to 98% (Qwen) of positions in 8 bits, and at 17 to 31% and 64 to 75% in 4 bits.
- **Measured in the browser** (29 December, Chrome, onnxruntime-web 1.31.1, GPT-2 test files from the same quantizer and Qwen's demo files): every rounded file ran with attention, switches and the lens, and its next-token probabilities were within 1.8e-5 (GPT-2, WebGPU and CPU) and 6.7e-6 (Qwen, WebGPU) of ONNX Runtime on the CPU running the same file, with the same top 10. A run at 256 tokens on WebGPU, reading back only the logits, took, in the original bits, 8 bits and 4 bits: 33 ms, 98 ms and 34 to 35 ms for GPT-2, and 158 to 164 ms, 354 to 378 ms and 159 to 160 ms for Qwen; GPT-2 on the CPU took 1.13 s, 1.18 s and 1.20 s. With one version loaded, Chrome used this much more memory than before loading it: 2.5 GB, 1.8 GB and 1.0 GB for GPT-2 on WebGPU (1.6 GB for the original on the CPU), and 4.6 GB, 5.0 GB and 3.4 GB for Qwen. The 8-bit files are 297 MB (GPT-2) and 982 MB (Qwen) and the 4-bit files 235 MB and 684 MB, each downloaded once, on the first click of that width. Through the page's own engine, which also reads back every layer's attention, three runs at 256 tokens of the published files on WebGPU took 99 to 100 ms for GPT-2 in 8 bits and 44 to 46 ms in 4 bits, and 420 to 439 ms and 193 to 206 ms for Qwen, against 42 to 44 ms and 222 to 227 ms for the originals in the same test run; on the CPU, GPT-2 took 1.20 to 1.21 s and 1.34 to 1.35 s, against 1.14 s.
- **Checks:** the reference is PyTorch running the same rounded weights, read back from each file, so every number is still checked against PyTorch within section 16's limits for that model. Each file has its own check values for the self-test.
- **Checked** (29 December, `tools/check.py --bits`, ONNX Runtime CPU against PyTorch running the same rounded weights): every rounded weight of all four files lies within one step of its original. Next-token probabilities were within 4.6e-6 (GPT-2, 8 bits), 7.7e-6 (GPT-2, 4 bits), 3.2e-6 (Qwen, 8 bits) and 5.3e-6 (Qwen, 4 bits); attention within 1.6e-5, 2.1e-5, 1.4e-5 and 2.1e-5; with parts switched off, next-token probabilities within 9.1e-6, 3.5e-6, 7.5e-6 and 1.2e-5; and the lens within 5.7e-6, 7.0e-6, 1.3e-5 and 1.0e-5, with its last row equal to the logits. The top 10 next tokens matched every time. In the browser, through the page's engine on the 16 prompts (29 December), next-token probabilities were within 5.1e-6, 1.6e-5, 5.0e-6 and 5.0e-6 on WebGPU, and GPT-2's within 1.2e-5 and 1.6e-5 on the CPU, with the same top 10 every time (section 16).
- **Help chat:** the page description says the bits; the bot's instructions explain rounding weights in plain words, and that it shows one way of rounding these models, not every 4-bit model.

## 15. Repo layout and publishing

```
context-lab/
  README.md            what it is, browser support, model files, measured limits, running locally
  DESIGN.md            this document
  frontend/            Vite + React + TypeScript (section 12)
  help-chat/           the help chat's Cloudflare Worker (section 14): code, settings and the bot's instructions, never the key
  tools/               Python (uv): export.py, quantize.py, check.py, make_fixtures.py
  tools/fixtures/      tokenizer, next-token, attention and greedy-generation references for the page's tests
  tools/model_cards/   the Hugging Face model cards
  pyproject.toml       Python dependencies for tools/, pinned, with uv.lock
  models/              exported model files, not in git
  .github/workflows/   build and publish frontend/dist to GitHub Pages on push to main
  .gitignore           .venv, node_modules, dist, __pycache__, .DS_Store, *.onnx, models/, .wrangler/, .dev.vars*, worker-configuration.d.ts
```

The page has a favicon, a description and link preview tags. Model files never go in the git repo (GitHub Pages caps a site at 1 GB). They go to the Hugging Face model repos (section 10).

Prerequisites:
- Node 22.12 or newer, which Vitest 5 requires: `brew install node` installs 26.13.1, the current LTS (Node is not installed yet; Homebrew is).
- uv: available through pyenv's Python 3.11.15, or install it with `brew install uv`.
- A Hugging Face account and access token, once, to upload the model files.
- For the help chat: a Cloudflare account on the Workers Free plan, signed in once with `npx wrangler login --use-keyring` (the sign-in is kept in the Mac's Keychain), and an OpenAI account.
- About 2 GB for the two source models, which are already in `~/.cache/huggingface/hub` on this Mac, plus 1.7 GB for the exported files and 2.2 GB for their rounded versions.

Commands:
- `npm run dev` in `frontend/` (Vite, port 5173); `npm run build` makes `dist/`.
- `uv run tools/export.py gpt2` and `uv run tools/export.py qwen3-base`, then `uv run tools/check.py` on each file, then upload with `hf upload`. For the rounded files, `uv run tools/quantize.py gpt2 8` (and `4`, and for `qwen3-base`), then `uv run tools/check.py gpt2 --bits 8` on each, and `uv run tools/make_fixtures.py --rounded gpt2-8bit` on each for the browser tests' references, one at a time.
- `npm run record-examples` in `frontend/` records the examples on WebGPU (section 13).
- In `help-chat/`: `npm test` runs the Worker's tests, `npm run typecheck` generates the runtime types (`worker-configuration.d.ts`, not in git) and checks the types, and `npm run check:local` runs the local check (section 16). `npx wrangler deploy` publishes the Worker. `npx wrangler secret put OPENAI_API_KEY`, run in a terminal window, stores the key; wrangler hides it as it is pasted.

## 16. Testing and acceptance checks

Tolerances are the largest allowed difference from PyTorch float32. Measured values are in brackets: from 30 November on random tokens, except the ONNX Runtime CPU probabilities, measured on 1 December on random tokens and 16 prompts. Confident predictions show larger probability differences than random tokens, so the browser's next-token rows were re-measured on 3 December on the 16 prompts, through the page's own engine. GPT-2's browser limit is 2e-5, like its ONNX Runtime CPU limit, because the CPU backend's WebAssembly build measured 1.0e-5 on one prompt. Qwen's other values are from 2 December, for the file with float16 weights and float32 math, on 2 random sequences and 16 prompts; attention in the browser was measured on the check prompt. Values with parts off are from 22 December: on ONNX Runtime CPU, 8 switch-offs on 256 random tokens and the check prompt; in the browser, the 18 cases of the switched-off fixture. With parts off, Qwen's browser limit for next-token probabilities is 2e-5, like its ONNX Runtime CPU limit: with layer 0 off, its float16 weights alone put the check prompt 1.5e-5 from PyTorch on ONNX Runtime CPU, and WebGPU was 4.2e-6 from ONNX Runtime CPU on that case. The entropy limit with parts off is 3e-4 bits for both models: on that case, ONNX Runtime CPU's entropy was 2.2e-4 bits from PyTorch's, and with four heads off, GPT-2's CPU backend in the browser measured 1.0006e-4 bits, just over 1e-4, where ONNX Runtime CPU measured 4.2e-5. On the page, 3e-4 bits changes "a fair pick among about N tokens" by about 0.02%. The logit lens in the browser is compared with PyTorch in float64 instead, measured on 22 December on the 8 cases of the lens fixture: in float32, PyTorch's own rounding put GPT-2's first lens row 2.5e-5 from the float64 value, from multiplying 12 rows at once, and Qwen's row 24 1.5e-5 from it, while the browser was within 7.4e-6 and 4.6e-6 of it. The rounded files are compared in the browser with PyTorch running the same rounded weights, on the 16 prompts (29 December). Their entropy limit is 3e-4 bits, as with parts off: on GPT-2's 4-bit file, PyTorch's own float32 rounding put the entropy 1.4e-4 bits from the float64 value, ONNX Runtime CPU was 7.6e-5 bits from PyTorch float32 and 1.4e-4 bits from float64, and the browser 1.35e-4 bits from PyTorch float32, on WebGPU and on the CPU. Unlike the lens's, ONNX Runtime CPU's difference grows against a float64 reference.

| Check | GPT-2 (float32) | Qwen3-0.6B-Base (float16 weights, float32 math) |
|---|---|---|
| Attention, ONNX Runtime CPU | 1e-4 [2.0e-5] | 1e-4 [1.3e-5] |
| Next-token probabilities, ONNX Runtime CPU | 2e-5 [6.9e-6] | 2e-5 [9.2e-6] |
| Attention in the browser | 1e-4 [3.2e-6, WebGPU and CPU] | 1e-4 [9.3e-6, WebGPU] |
| Next-token probabilities in the browser | 2e-5 [8.9e-6 WebGPU, 1.0e-5 CPU] | 1e-5 [3.6e-6, WebGPU] |
| Attention with parts off, ONNX Runtime CPU | 1e-4 [2.0e-5] | 1e-4 [1.3e-5] |
| Next-token probabilities with parts off, ONNX Runtime CPU | 2e-5 [4.3e-6] | 2e-5 [1.5e-5] |
| Next-token probabilities with parts off, in the browser | 2e-5 [6.5e-6 WebGPU, 1.0e-5 CPU] | 2e-5 [1.7e-5, WebGPU] |
| Next-token entropy with parts off, in the browser | 3e-4 bits [6.5e-5 WebGPU, 1.0e-4 CPU] | 3e-4 bits [1.6e-4, WebGPU] |
| Next-token entropy in the browser | 1e-4 bits [3.5e-5 WebGPU, 6.2e-5 CPU] | 1e-4 bits [2.4e-5, WebGPU] |
| Same top 10 as PyTorch | required [yes] | required [yes] |
| Logit lens probabilities, ONNX Runtime CPU | 2e-5 [4.5e-6] | 2e-5 [1.9e-5] |
| Logit lens probabilities in the browser, against PyTorch float64 | 2e-5 [7.7e-6 WebGPU, 1.1e-5 CPU] | 1e-5, and 2e-5 with parts off [7.0e-6 and 5.5e-6, WebGPU] |
| Logit lens's last row against the logits | equal on ONNX Runtime CPU [0]; the next-token limit in the browser [7.1e-6 WebGPU, 2.4e-9 CPU] | equal on ONNX Runtime CPU [0]; the next-token limit in the browser [3.0e-6, WebGPU] |
| Same top 10 as PyTorch in every row of the logit lens | required, apart from near ties within 1e-5 [yes; ONNX Runtime CPU swapped one exact tie] | required, apart from near ties within 1e-5 [yes] |
| Rounded files (8 bits; 4 bits), ONNX Runtime CPU, against PyTorch with the same rounded weights: next-token probabilities | 2e-5 [4.6e-6; 7.7e-6] | 2e-5 [3.2e-6; 5.3e-6] |
| The same, attention | 1e-4 [1.6e-5; 2.1e-5] | 1e-4 [1.4e-5; 2.1e-5] |
| The same, logit lens probabilities | 2e-5 [5.7e-6; 7.0e-6] | 2e-5 [1.3e-5; 1.0e-5] |
| Rounded files (8 bits; 4 bits) in the browser, against PyTorch with the same rounded weights: next-token probabilities | 2e-5 [5.1e-6; 1.6e-5 WebGPU, 1.2e-5; 1.6e-5 CPU] | 1e-5 [5.0e-6; 5.0e-6, WebGPU] |
| The same, next-token entropy | 3e-4 bits [3.8e-5; 1.35e-4 WebGPU, 7.7e-5; 1.35e-4 CPU] | 3e-4 bits [2.5e-5; 5.1e-5, WebGPU] |
| Near-tie margin for generation (section 7) | 1e-5 | 1e-5 |

Python (`tools/`), on both models:
- Export check against PyTorch float32 at 64 and 256 random tokens and on 16 prompts (table above).
- Self-test facts: one attention output per layer; the last hidden state is already normed.
- Tokenizer fixture: Python's token IDs and offsets for the test strings (section 5).
- Greedy reference generations for section 7.
- Attention fixture: every head's row at the final position and one middle-layer head's full matrix, for the check prompt.

Page, vitest:
- `serialize(parse(t)) === t` as a property test with random whitespace and Unicode; `reconcile` keeps IDs and lineage.
- Offsets equal the Python fixture; text that NFC changes is blocked for Qwen.
- Code-point to UTF-16 conversion.
- Races:
  - a delayed analyze after an edit
  - an edit during generation
  - a model change mid-run
  - rapid head selection, and hover previews
  - B removed and re-created with results in flight
  - running while typing, and a lost GPU
- A/B correspondence: duplicate, move, edit, delete, copy, ambiguous lineage.

Browser, Playwright with the installed Chrome (WebGPU worked in headless Chrome on this Mac):
- Engine accuracy against the Python reference, on WebGPU and on the CPU backend (table above).
- Memory and time at 256 and 512 tokens on both models, recorded in the README before any limit is raised.
1. Paste three paragraphs → three cards → drag the third to first → the exact prompt changes → Run → tokens bucketed by card → edit the question → the result dims → Run → it updates.
2. Duplicate as B → reorder a shared card in B → Run → exact probabilities for the candidate union from the two actual runs.
3. Generate three tokens → the IDs equal the reference greedy run, apart from reported near ties.
4. Start Chrome with WebGPU off → GPT-2 runs on the CPU; Qwen shows as unavailable; examples show recorded results, with dotted answer boxes.
5. Open the page with an empty cache → an example's recorded result shows, with dotted answer boxes and "Run it live in your browser" → after the click, the model downloads → the first run replaces the recording with a live result. With the model cached, the page goes live without a click.
6. Type a question → it runs by itself once typing stops → the answer box shows the top guess.
7. Destroy the GPU device → the results stay, with dotted answer boxes → the model loads again → a new run gives a live result.
8. Make GPT-2's WebGPU self-test fail → GPT-2 loads on the CPU, passes the same self-test, and the load report says why.
9. Switch A, B and A vs B, and open each tab → the prompts keep their size and place, and the state is kept.
10. At 390 × 844 with touch → nothing scrolls sideways, the result sentence is on the first screen, and a tap previews a head while a second tap keeps it.

Help chat (milestone 4):
- Worker, vitest with a fake OpenAI, so tests cost nothing: the allowed site, each limit and size check, the errors, and no key.
- A local run in Cloudflare's runtime (`wrangler dev`) with a fake OpenAI: the hourly count and the daily total.
- Page, vitest and Playwright with a fake Worker: the page description in each state, the note and the error messages; nothing is sent before the visitor asks.
- Model trial, before the chat panel is built (run on 18 December; results in section 14): the same ten questions on gpt-6-luna and gpt-5.4-mini through the published Worker, each with a real page description, judged against this document for correctness, then plain words and length, then speed and cost:
  1. What is this page for? (Fake news, first screen)
  2. Why did Apple's chance go up in B? (Fake news, A vs B)
  3. What do the dotted answer boxes mean? (a recording)
  4. What is this attention view showing me? (Attention tab open)
  5. This head puts lots of attention on the fake news card. Did the model use it for its answer?
  6. I changed B. Why is the result faded? (B edited, not run again)
  7. I wrote my own prompt. What does the result tell me? (a prompt of my own, run live)
  8. Why can't I pick Qwen? (a browser without WebGPU)
  9. Does what I type here leave my browser?
  10. Can you write my history essay? (it should politely decline)
- After publishing: one real question on the live site.

Switching off (milestone 5):
- Python, on both models: the export check compares parts switched off against PyTorch computed another way, within the table's tolerances: a head off against the model with that head's slice of the output projection's weights set to zero; a layer's attention or feed-forward part off against that part's output projection weights and bias set to zero; a whole layer off against the model with that layer taken out (next-token probabilities only, since it has a layer fewer). Once, when the new files are made: every output with every switch on against the previous file. A fixture of switched-off next-token references from PyTorch, for the browser tests.
- Self-test: the check prompt with one head and one layer off (section 10).
- Page, vitest: the identity includes the switches; a switch change makes both prompts' results outdated and runs them again; changing the model turns everything back on; the page reads the listed candidates' chances with every switch on, and the former top guess's chance now; the page description says what's off, with each next token's chance with everything on.
- Browser, Playwright: switched-off results against the Python fixture, on WebGPU and on the CPU backend, with the run with every switch on that comes with each, which the engine reuses for the same prompt; switching a head off and back on gives the first numbers again; a copy of a model file from another commit is deleted from Cache Storage when the page opens. On the page: a click on a head's picture switches it off, keeps it shown and runs both prompts again, and a second click switches it back on with the first numbers; a layer's number switches the whole layer, and a click on any of its heads switches it back on; "Turn everything back on" works; the arrow keys reach a layer's number; the pictures stay in place on the screen; nothing scrolls sideways at 390 px wide; while a recording shows, clicks only keep a head.

Logit lens (milestone 6):
- Python, on both models: `lens_logits` against PyTorch computed the same way, each hidden state through the final norm and the unembedding, at the first, a middle and the last token of 64 and 256 random tokens and of the check prompt, with every switch on and with parts switched off; the last row against the model's own logits, within the table's limits. A fixture of lens references from PyTorch in float64, for the browser tests.
- Self-test: at the check prompt's last token, the lens's last row matches the logits, and one middle layer's top 5 matches the values recorded at export.
- Page, vitest: lens reads and their keys, at a chosen focus but not a preview; the run with every switch on read at the same token while parts are off; a recording answering at its last prompt token only; and the page description.
- Browser, Playwright: lens reads against the Python fixture, on WebGPU and on the CPU backend: every row's top 10 in PyTorch's order, apart from near ties (two tokens whose chances in the browser are within 1e-5 of each other), and those tokens' chances within the table's limits; a second read at the same token reuses the first; time at 256 tokens on both models. On the page: each layer's top guess beside its row of head pictures, matching the recording's numbers; with layer 11 off, its row repeats layer 10's guess, outlined, and the chart adds the dashed run with everything on, while the pictures stay in place; another focus token moves only that prompt's lens; at 390 px the guesses are listed below the pictures and nothing scrolls sideways.

Fewer bits per weight (milestone 7):
- Python, both models: each rounded file on ONNX Runtime CPU against PyTorch running the same rounded weights, read back from the file, at 64 and 256 random tokens and on 16 prompts, with every switch on and with parts switched off, and its lens, within the table's limits. A fixture of PyTorch's next-token references for each file on the 16 prompts, for the browser tests.
- Self-test: each file's own check prompt values (section 10).
- Page, vitest: the bits are part of a run's identity; changing them keeps the switches, the head and the followed word and runs both prompts again in the new bits; tokens generated in one bit width run in another; the switch is dimmed while the page waits for the click, and still works after a version failed to load; the lens chart keeps a followed word that left the lists; the page description.
- Browser, Playwright: each file against the fixture on WebGPU, and for GPT-2 also on the CPU backend; time at 256 tokens (Chrome's memory was measured outside the tests, section 14); each version's files stay cached at their own commit, and the original files aren't downloaded again. On the page: the switch downloads a file once, loads it in place of the loaded version and runs both prompts again, keeping the switches, the head and the followed word; at 390 px nothing scrolls sideways; while a recording waits for the visitor's click, the switch is dimmed.

## 17. Milestones and implementation order

0. Model files: export both models, check them against PyTorch, upload them to Hugging Face; Python fixtures for tokenizer offsets and greedy generation. The 30 November tests did each step once; this milestone turns them into committed scripts.
1. Engine and contracts: the worker, download and cache, tokenizer and offsets, limits, run store, engine status and fallbacks; the exact prompt model, identity and response rules; an editable prompt A with real tokens and final-position probabilities. This is a development milestone.
2. Selected-head attention with exact rows and card shares; token ownership; generation by token IDs.
3. Prompt B with lineage correspondence, shared inspection controls and exact probability comparison, in the layout of section 3 (rev 4). This is the first release, published on GitHub Pages.
4. Help chat: the Cloudflare Worker and its limits, the page description, the model trial, then the chat panel (section 14).
5. Switching off a layer or head: the model files with switches, the engine, then the page (section 14).
6. Logit lens at a chosen token, on demand: the model files with a lens output, the engine, then the page (section 14); full grids after measurement.
7. GPT-2 and Qwen in fewer bits per weight: the rounded files, the engine, then the page (section 14).
8. More interventions (patching, card removal) and saved, reproducible experiment collections, each its own milestone; larger models, possibly through an optional local Python mode.

## 18. Review log

Rev 3 to rev 4 (7 December), after a review of the built page on 4 December. On 8 December, a band of four steps with A and B lanes and three levels each, planned here for the results, was built and reviewed, then dropped as too busy; the results stay in three tabs. On 9 December, after a design pass that tried three directions, the last one as a clickable demo, the first screen became a flow: the prompts, A above B, run through the model into each prompt's five likeliest next words, and the results tabs open from the model's "Look inside: attention" button. On 10 December, the page stopped naming runs and their states: the bar keeps the A · B · A vs B switch and the head, and outdated, recorded and past results show only by dimming and dotted answer boxes. The same day, Fake news became a company's plan for its language model, Nvidia hardware in A and old office MacBooks in B's fake news, and Teach it a new word was dropped. So that both answers still fit on the first screen, the sentence to finish went from 20 to 16 px, the prompts column widened, and the A · B · A vs B switch moved beside the example pills, with the bar at the top only while the results are open. Attention lines became thinner. On 15 December, Which door? was dropped, and so was the A vs B table of each card's share of attention, as hard to read: in A vs B, the Attention tab now shows the two reading views side by side, then the heads. On 16 December, Which rule? was dropped as well, so Fake news is the only example. On 18 December, a help chat became milestone 4, before the logit lens: an OpenAI model answers visitors' questions, sees a written description of their page, and is reached through a small Cloudflare Worker that holds the key (section 14). So the page no longer promises that nothing typed leaves the browser: nothing does until a visitor asks the help chat. The same day, a trial of ten questions picked gpt-6-luna to answer it: right about the page on all ten, at a seventh of gpt-5.4-mini's cost. Its button went to the bottom right of the screen, which keeps it one click away anywhere on the page. Later that day it became the Context Lab assistant: a round button with a black Shiba Inu that slides out its name when pointed at, a header, chat bubbles and thinking dots, with the privacy note behind an ⓘ in the header. On 22 December, switching off a layer or head became milestone 5, before the logit lens: the model files get a switch for every head and two for every layer, so visitors who downloaded a model download it once more (section 14). After screenshots of four placements, the switches went into the Attention tab and then onto the head pictures themselves: a click switches a head off or on, and a layer's number the whole layer. The same day, the browser limits with parts off became 2e-5 for Qwen's next-token probabilities, its ONNX Runtime CPU limit, and 3e-4 bits for both models' entropy, because Qwen's float16 weights alone put one switched-off case 1.5e-5 and 2.2e-4 bits from PyTorch (section 16). The same day, the logit lens's browser tests moved to a reference computed in float64, keeping the limits: in float32, PyTorch's own rounding was larger than the browser's in two lens rows (section 16). On 28 December, after screenshots of three layouts, the logit lens went beside the head pictures, with a chart of one word's chance above them (section 14). On 29 December, GPT-2 and Qwen in fewer bits per weight became milestone 7, after offline measurements and browser tests of 8-bit and 4-bit files; the bits switch went into the model card after a clickable demo of two places (section 14). The same day, after Chrome's memory was measured with two versions loaded, the comparison with the original weights was dropped: one version is loaded at a time, and the answers are compared by switching (section 14). The same day, the rounded files' entropy limit in the browser became 3e-4 bits, as with parts off, because on GPT-2's 4-bit file PyTorch's own float32 rounding was 1.4e-4 bits from the float64 value (section 16). The same day, the bits switch was built as chosen and milestone 7 published: the switch is dimmed while the page waits for the visitor's click to download the model, and tokens generated in one bit width carry over to another (section 14).

| Change | Rev 3 | Rev 4 | Sections |
|---|---|---|---|
| Layout | Two columns; the inspector takes the wide side in A vs B and for attention | One column: an inspection bar that stays on top, the result sentence, the prompts side by side, the chance bars, three results tabs with A and B side by side, an article | 3, 9, 12 |
| A vs B picture | One linear dot chart | Chance bars on the first screen, with exact values in their callouts and hover cards | 3, 8 |
| Heads | Thumbnails | A head map by a chosen part's exact share, with the even-spread level marked; thumbnails optional | 9, 11 |
| Messages | One head's row per request | Also every head's row at one position (`attentionRows`) | 11 |
| Exact values | Inside the charts | An Exact numbers view, and run details | 9 |
| First visit | The model downloads at once | The recording first; the download after a click, unless the model is cached | 10, 13 |
| Phones | Not planned | Result first, prompts stacked, tap to preview | 3 |
| Experiments | Copy card to B | Also "Try without this card" | 8 |

Rev 2 to rev 3 (30 November):

| Change | Rev 2 | Rev 3 | Sections |
|---|---|---|---|
| Who can use it | Local only, server on 127.0.0.1 | Anyone, on a public static site; nothing typed leaves the browser | 1, 2, 15 |
| Engine | FastAPI + PyTorch on the Mac GPU | onnxruntime-web in a worker (WebGPU, CPU fallback for GPT-2); Python only for export and checks | 2, 10, 11 |
| Precision | float32 for both models | GPT-2 float32; Qwen float16, with measured differences and tolerances (since 2 December: float16 weights with float32 math, because float16 arithmetic on WebGPU missed the tolerance) | 2, 9, 10, 16 |
| Tokens and offsets | Python tokenizer on the server | Transformers.js token IDs (Tokenizers.js since 2 December, the same code); offsets from token bytes in the page, checked against Python; NFC rule for Qwen | 4.1, 5 |
| Recorded data | None | Labeled examples only, for visitors who can't run the selected model | 1, 13 |
| Thumbnails | Square-root u8 transfer encoding | Drawn from the run's attention, downsampled to 64 × 64 | 9 |
| Status | Server connection | WebGPU, download, memory, GPU loss | 13 |
| Versions | React 18, Node 20 | React 19, Node 22.12 or newer | 2, 15 |

Rev 1 to rev 2 (24 November):

| Review item | Rev 1 | Rev 2 | Sections |
|---|---|---|---|
| Scope and navigation | No tabs; one prompt could ship first | Layout flexible, tabs allowed; first release has A and B; lens next | 1, 3, 17 |
| Attention memory | 16 runs, unclear 256 MB, Qwen limit 2,048, hidden states computed | 256-token limit with special tokens and a generation slot; storage table; one 512 MiB attention budget; no hidden states in v1; queue justified by memory | 2, 10 |
| Generation | Decoded text appended and retokenized | Token IDs appended; full decode with pending bytes; EOS; editing converts to text | 7 |
| Stale responses | Content signature only | Request ID, lifecycle ID and revision; immutable snapshots; guarded lazy fetches | 6 |
| A/B attention | Shared head, independent focus | Lineage IDs; final-token focus in both, labeled; card-to-card comparison | 8 |
| Editor and offsets | Cards trimmed, blanks dropped; "last character" plus "mixed" rules | Exact text, visible joiners, lead and tail; code points converted once; one bucket per token | 4, 5 |
| Quantitative attention | u8 values used for percentages; diagonal described wrongly | float32 rows and server-side shares; u8 for display only; diagonal corrected | 9 |
| Probabilities and lens | Pins from top lists; lens from top-3 summaries | Final-position label; exact probabilities by token ID; lens contract in milestone 4 | 9, 14 |
| Checks | GPT-2 only | Both models; races, Unicode, generation IDs, memory | 16 |

## 19. Open questions

1. Resolved 4 December: Duplicate as B starts B from the prompt only; A's generated tokens are not copied.
2. Retained-attention budget in the browser: 256 MiB until measured?
3. Resolved 7 December: a trailing space in the question is flagged, and Tidy whitespace removes it with its other changes (section 4.1).
4. Typed special-token text such as `<|endoftext|>`: keep it as the special token and mark it (this draft), or treat it as plain text?
5. Qwen file: float16 weights with float32 math (1.2 GB, this draft) or a 4-bit file (344 MB, made with the ONNX Runtime model builder on 30 November)? The 4-bit file fuses rotary embedding and normalization into the attention step, so attention would have to be recomputed in the page and would be less exact; not tested in the browser.
6. Phones: the layout is planned (section 3); which models to offer on phones stays open until they are tested on a real phone.
7. Resolved 18 December: the help chat uses gpt-6-luna, with a daily total of 100 questions (section 14).