import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  workers: 1,
  timeout: 20 * 60 * 1000,
  reporter: [['list']],
  webServer: {
    command: 'npm run build && npm run preview',
    url: 'http://localhost:4173/context-lab/',
    reuseExistingServer: false,
    timeout: 180 * 1000,
  },
});
