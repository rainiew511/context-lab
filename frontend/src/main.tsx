import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { EngineCheckPage } from './EngineCheckPage';
import { EngineClient } from './engine/client';
import { deleteOtherCommits } from './engine/modelFiles';
import { MODELS } from './engine/models';
import { OPENING_EXAMPLE } from './examples/examples';
import { describePage } from './helpChat/describePage';
import { browserEnvironment } from './state/environment';
import { AUTO_RUN_MILLISECONDS, createPageStore } from './state/store';
import { PageStoreContext } from './state/usePage';
import './styles.css';

declare global {
  interface Window {
    /** The engine client, exposed when the page URL has ?engine-test or ?test-hooks, for the browser tests. */
    contextLabEngine?: EngineClient;
    /** The help chat's description of the page, exposed when the page URL has ?test-hooks, for the browser tests. */
    contextLabPage?: { readonly describe: () => string };
  }
}

// Copies of the model files from other commits can't run on this page, so they are deleted to free the visitor's storage.
void deleteOtherCommits(Object.values(MODELS)).catch(() => undefined);

const engine = new EngineClient();
const root = document.getElementById('root');
if (root === null) throw new Error('the page has no #root element');

const parameters = new URLSearchParams(window.location.search);
if (parameters.has('engine-test')) {
  window.contextLabEngine = engine;
  createRoot(root).render(
    <StrictMode>
      <EngineCheckPage engine={engine} />
    </StrictMode>,
  );
} else {
  // ?blank opens empty prompts instead of the opening example, and ?manual runs prompts only when Run is clicked.
  const store = createPageStore(engine, browserEnvironment, 'gpt2', {
    openingExample: parameters.has('blank') ? null : OPENING_EXAMPLE,
    autoRunMilliseconds: parameters.has('manual') ? null : AUTO_RUN_MILLISECONDS,
  });
  if (parameters.has('test-hooks')) {
    window.contextLabEngine = engine;
    window.contextLabPage = { describe: () => describePage(store.getState(), { resultsOpen: document.querySelector('.inspector-panel') !== null }) };
  }
  createRoot(root).render(
    <StrictMode>
      <PageStoreContext.Provider value={store}>
        <App />
      </PageStoreContext.Provider>
    </StrictMode>,
  );
}
