# Context Lab
A web app that runs a real language model in the browser (onnxruntime-web, WebGPU) and shows how context changes the model's predictions and attention. DESIGN.md (rev 3) is the source of truth: read it before changing anything, and update it when a decision changes.

## Stack (pinned)
- Frontend: Vite, React 19, TypeScript (strict), zustand, dnd-kit. Node 22.12 or newer.
- Engine: onnxruntime-web 1.31.1 in a Web Worker; Tokenizers.js (`@huggingface/tokenizers`) 0.2.0 for tokenizing.
- Tools: Python 3.11 with uv (pinned in pyproject.toml and uv.lock): PyTorch 2.15, transformers 5.24.1, ONNX Runtime 1.32 (CPU) for checks.
- Tests: Vitest 5 for the page and the help chat's Worker; Playwright with the installed Chrome for browser checks.
- Help chat: a Cloudflare Worker in `help-chat/`, published with wrangler 4.172.1, that passes visitors' questions to OpenAI (DESIGN.md section 14).

## Rules from the design
- The prompt is an exact string: never trim or normalize it implicitly. For Qwen, text that NFC would change is blocked, not silently normalized (section 4.1).
- Token offsets are Unicode code points, computed from token bytes (section 5).
- The OpenAI key lives only in Cloudflare's secret store, set with `wrangler secret put`: never in the repo, the page, a file or the chat.
- Generation appends token IDs; decoded text is never retokenized (section 7).
- Export models with eager attention; SDPA silently returns no attention weights.
- Model files never go in git; they live on Hugging Face.
- Every number is checked against PyTorch within the section 16 tolerances.
- Recorded results always have dotted answer boxes and are never shown as live.

## Git
- Conventional commit messages (feat:, fix:, docs:, test:, chore:).
- Commits as rainiew511 (set in this repo's local git config) and pushes through the github-personal SSH alias; never push with the work account.
- No secrets or tokens in the repo.

## Approach
- Keep the first release in view (DESIGN.md section 17, milestone 3): a public site where visitors run GPT-2 (WebGPU, or CPU without it) and Qwen (WebGPU only) in their own browser, and compare prompts A and B. Test the riskiest end-to-end assumptions first, in a real browser.
