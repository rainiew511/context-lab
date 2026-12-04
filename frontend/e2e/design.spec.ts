import { expect, test, type Page } from '@playwright/test';
import { DOWNLOAD_TIMEOUT, ORIGIN, openProfile, watchContext } from './helpers';

const question = (page: Page) => page.getByRole('textbox', { name: 'Question', exact: true });

/** The number in a label such as "Inspecting A · run 7 · current". */
async function runNumberShown(page: Page): Promise<number> {
  return Number(/run (\d+)/.exec((await page.getByTestId('inspecting').textContent()) ?? '')?.[1]);
}

async function openPage(page: Page, url: string): Promise<void> {
  page.on('console', (message) => {
    if (message.type() === 'error' && !message.text().includes('VerifyEachNodeIsAssignedToAnEp')) console.log(`  browser console error: ${message.text()}`);
  });
  await page.goto(url);
  await expect(page.getByTestId('engine-status')).toHaveText('Ready · WebGPU', { timeout: DOWNLOAD_TIMEOUT });
}

test('A prompt runs by itself once typing stops, and its top guess fills the box at the end of the question (DESIGN.md section 6)', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await context.newPage();
    await openPage(page, `${ORIGIN}/context-lab/?blank`);
    const runState = page.getByTestId('run-state-A');
    await question(page).fill('The Eiffel Tower is in the city of');
    await expect(runState).toHaveText(/^A: current \(run \d+\)$/);
    const answer = page.locator('.answer');
    await expect(answer).toHaveText(/^London\s*8\.1%$/);
    const field = await question(page).boundingBox();
    const box = await answer.boundingBox();
    expect(box !== null && field !== null && box.x > field.x + 100 && box.y + box.height / 2 < field.y + field.height, 'the box sits after the text').toBe(true);

    const first = await runNumberShown(page);
    await question(page).fill('The Eiffel Tower is in the city of the');
    await expect(runState).toHaveText(/^A: current \(run \d+\)$/);
    expect(await runNumberShown(page)).toBeGreaterThan(first);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('After the GPU is lost, results stay as past results, the model loads again and the next run is live with a new run number (DESIGN.md section 13)', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await context.newPage();
    await openPage(page, `${ORIGIN}/context-lab/?blank&manual&test-hooks`);
    await question(page).fill('The Eiffel Tower is in the city of');
    await page.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(page.getByTestId('inspecting')).toHaveText(/^Inspecting A · run \d+ · current$/);
    const before = await runNumberShown(page);

    await page.evaluate(() => window.contextLabEngine?.loseDevice());
    await expect(page.getByTestId('inspecting')).toHaveText(`Inspecting A · run ${before} · past result`);
    await expect(page.getByTestId('run-state-A')).toHaveText(`A: past result (run ${before}, from before the GPU was reset)`);
    await expect(page.locator('.answer')).toHaveText(/^London\s*8\.1%$/);
    await expect(page.getByTestId('engine-status')).toHaveText('Ready · WebGPU', { timeout: DOWNLOAD_TIMEOUT });

    await page.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(page.getByTestId('inspecting')).toHaveText(/^Inspecting A · run \d+ · current$/);
    expect(await runNumberShown(page)).toBeGreaterThan(before);
    await expect(page.locator('.answer')).toHaveText(/^London\s*8\.1%$/);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});
