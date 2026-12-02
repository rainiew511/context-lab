import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { EngineCheckPage } from './EngineCheckPage';
import { EngineClient } from './engine/client';

declare global {
  interface Window {
    /** The engine client, exposed when the page URL has ?engine-test, for the browser tests. */
    contextLabEngine?: EngineClient;
  }
}

const engine = new EngineClient();
if (new URLSearchParams(window.location.search).has('engine-test')) window.contextLabEngine = engine;

const root = document.getElementById('root');
if (root === null) throw new Error('the page has no #root element');
createRoot(root).render(
  <StrictMode>
    <EngineCheckPage engine={engine} />
  </StrictMode>,
);
