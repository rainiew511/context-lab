import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';

// The tests run in Node, where the runtime module `cloudflare:workers` is replaced by a stand-in.
export default defineConfig({
  resolve: {
    alias: { 'cloudflare:workers': fileURLToPath(new URL('./test/cloudflareWorkers.ts', import.meta.url)) },
  },
  test: {
    include: ['test/**/*.test.ts'],
  },
});
