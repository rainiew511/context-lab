// Runs the Worker in Cloudflare's local runtime (wrangler dev) against a fake OpenAI and checks the allowed site, the
// size checks, the hourly count per visitor, the daily total and the missing key (DESIGN.md section 16). Nothing
// reaches OpenAI or Cloudflare's servers.
import { spawn } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import path from 'node:path';

const SITE = 'https://rainiew511.github.io';
const HOUR = 60 * 60 * 1000;
const results = [];

function check(name, passed, detail = '') {
  results.push({ name, passed });
  console.log(`${passed ? 'pass' : 'FAIL'}  ${name}${detail === '' ? '' : `  (${detail})`}`);
}

/** A port nothing listens on yet. */
async function freePort() {
  const server = createServer();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  await new Promise((resolve) => server.close(resolve));
  return port;
}

/** A stand-in for OpenAI's Responses API that answers every question and keeps what it was sent. */
async function startFakeOpenAI() {
  const received = [];
  const server = createServer((request, response) => {
    let body = '';
    request.on('data', (chunk) => (body += chunk));
    request.on('end', () => {
      received.push({ url: request.url, authorization: request.headers.authorization, body: JSON.parse(body) });
      response.writeHead(200, { 'Content-Type': 'application/json' });
      response.end(
        JSON.stringify({
          status: 'completed',
          output: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: `Fake answer ${received.length}` }] }],
          usage: { input_tokens: 100, input_tokens_details: { cached_tokens: 0 }, output_tokens: 5, output_tokens_details: { reasoning_tokens: 0 } },
        }),
      );
    });
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return { url: `http://127.0.0.1:${server.address().port}/v1/responses`, received, close: () => new Promise((resolve) => server.close(resolve)) };
}

/** Starts `wrangler dev` with these vars and fresh local storage; resolves once it answers. */
async function startWorker(vars) {
  const port = await freePort();
  const storage = await mkdtemp(path.join(tmpdir(), 'help-chat-local-check-'));
  const varArguments = Object.entries(vars).flatMap(([name, value]) => ['--var', `${name}:${value}`]);
  const child = spawn(
    'npx',
    ['wrangler', 'dev', '--ip', '127.0.0.1', '--port', String(port), '--persist-to', storage, '--show-interactive-dev-session=false', '--log-level', 'warn', ...varArguments],
    { env: { ...process.env, WRANGLER_SEND_METRICS: 'false' }, stdio: ['ignore', 'pipe', 'pipe'] },
  );
  let output = '';
  child.stdout.on('data', (chunk) => (output += chunk));
  child.stderr.on('data', (chunk) => (output += chunk));
  const base = `http://127.0.0.1:${port}`;
  const deadline = Date.now() + 60_000;
  for (;;) {
    try {
      await fetch(`${base}/ask`, { method: 'OPTIONS', headers: { Origin: SITE } });
      break;
    } catch {
      if (Date.now() > deadline || child.exitCode !== null) throw new Error(`wrangler dev didn't start:\n${output}`);
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  }
  const stop = async () => {
    child.kill('SIGTERM');
    if (child.exitCode === null) await new Promise((resolve) => child.once('exit', resolve));
    await rm(storage, { recursive: true, force: true });
  };
  return { base, stop, output: () => output };
}

async function ask(base, body, { origin = SITE, ip } = {}) {
  const headers = { 'Content-Type': 'application/json' };
  if (origin !== null) headers.Origin = origin;
  if (ip !== undefined) headers['CF-Connecting-IP'] = ip;
  const response = await fetch(`${base}/ask`, { method: 'POST', headers, body: typeof body === 'string' ? body : JSON.stringify(body) });
  return { status: response.status, body: await response.json(), allowOrigin: response.headers.get('Access-Control-Allow-Origin') };
}

const question = (text = 'What does the attention view show?') => ({ question: text, earlier: [], page: 'Model: GPT-2 small.' });

const openAI = await startFakeOpenAI();
const common = { OPENAI_URL: openAI.url, MODEL: 'fake-model', OPENAI_API_KEY: 'fake-key-for-local-check' };

try {
  console.log('Hourly count: 3 questions an hour per visitor');
  const hourly = await startWorker({ ...common, QUESTIONS_PER_VISITOR_PER_HOUR: 3, QUESTIONS_PER_DAY: 100 });
  try {
    const preflight = await fetch(`${hourly.base}/ask`, { method: 'OPTIONS', headers: { Origin: SITE } });
    check('the preflight from the site is allowed', preflight.status === 204 && preflight.headers.get('Access-Control-Allow-Origin') === SITE, `HTTP ${preflight.status}`);
    const other = await ask(hourly.base, question(), { origin: 'https://example.com' });
    check('another site is refused', other.status === 403 && other.allowOrigin === null, `HTTP ${other.status}`);
    const long = await ask(hourly.base, question('a'.repeat(501)));
    check('a 501-character question is refused', long.status === 400, `HTTP ${long.status}`);
    const large = await ask(hourly.base, { ...question(), page: 'x'.repeat(70_000) });
    check('a 70,000-character body is refused', large.status === 413, `HTTP ${large.status}`);
    check('OpenAI was asked nothing so far', openAI.received.length === 0);
    const asked = Date.now();
    const answers = [];
    for (let index = 0; index < 3; index += 1) answers.push(await ask(hourly.base, question()));
    check('3 questions are answered', answers.every((answer) => answer.status === 200 && answer.allowOrigin === SITE), answers.map((answer) => answer.body.answer).join(', '));
    const fourth = await ask(hourly.base, question());
    const retryIn = fourth.body.retryAt - asked;
    check('the 4th question in the hour is refused until the hour ends', fourth.status === 429 && fourth.body.error === 'visitor-hour' && Math.abs(retryIn - HOUR) < 60_000, `HTTP ${fourth.status}, ${fourth.body.error}, again in ${Math.round(retryIn / 60_000)} minutes`);
    const sent = openAI.received.at(-1);
    check(
      'OpenAI got the model, the key, the instructions and the page description, with store false and no reasoning',
      openAI.received.length === 3 &&
        sent.authorization === 'Bearer fake-key-for-local-check' &&
        sent.body.model === 'fake-model' &&
        sent.body.store === false &&
        sent.body.reasoning?.effort === 'none' &&
        sent.body.max_output_tokens === 600 &&
        sent.body.instructions.startsWith('You are the help chat on Context Lab') &&
        sent.body.input.at(-1).content.includes('<page>\nModel: GPT-2 small.\n</page>'),
    );
    const otherVisitor = await ask(hourly.base, question(), { ip: '198.51.100.9' });
    console.log(`note  a question sent with another CF-Connecting-IP got HTTP ${otherVisitor.status}: local dev ${otherVisitor.status === 200 ? 'passes that header on' : 'sets its own address'}`);
  } finally {
    await hourly.stop();
  }

  console.log('Daily total: 2 questions a day for everyone');
  const daily = await startWorker({ ...common, QUESTIONS_PER_VISITOR_PER_HOUR: 100, QUESTIONS_PER_DAY: 2 });
  try {
    const first = await ask(daily.base, question());
    const second = await ask(daily.base, question());
    const third = await ask(daily.base, question());
    const now = new Date();
    const midnight = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1);
    check('2 questions are answered', first.status === 200 && second.status === 200);
    check('the 3rd is refused until midnight UTC', third.status === 429 && third.body.error === 'day' && third.body.retryAt === midnight, `HTTP ${third.status}, ${third.body.error}`);
  } finally {
    await daily.stop();
  }

  console.log('No key');
  const { OPENAI_API_KEY: _key, ...withoutKey } = common;
  const unset = await startWorker({ ...withoutKey, QUESTIONS_PER_VISITOR_PER_HOUR: 20, QUESTIONS_PER_DAY: 100 });
  try {
    const before = openAI.received.length;
    const answer = await ask(unset.base, question());
    check('without the key, the chat says it is not set up and asks OpenAI nothing', answer.status === 503 && answer.body.error === 'not-set-up' && openAI.received.length === before, `HTTP ${answer.status}`);
  } finally {
    await unset.stop();
  }
} finally {
  await openAI.close();
}

const failed = results.filter((result) => !result.passed).length;
console.log(`${results.length - failed} of ${results.length} checks passed`);
process.exit(failed === 0 ? 0 : 1);
