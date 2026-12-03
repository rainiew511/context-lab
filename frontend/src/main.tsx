import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { EngineCheckPage } from './EngineCheckPage';
import { EngineClient } from './engine/client';
import { browserEnvironment } from './state/environment';
import { createPageStore } from './state/store';
import { PageStoreContext } from './state/usePage';
import './styles.css';

declare global {
  interface Window {
    /** The engine client, exposed when the page URL has ?engine-test, for the browser tests. */
    contextLabEngine?: EngineClient;
  }
}

const engine = new EngineClient();
const root = document.getElementById('root');
if (root === null) throw new Error('the page has no #root element');

if (new URLSearchParams(window.location.search).has('engine-test')) {
  window.contextLabEngine = engine;
  createRoot(root).render(
    <StrictMode>
      <EngineCheckPage engine={engine} />
    </StrictMode>,
  );
} else {
  const store = createPageStore(engine, browserEnvironment);
  createRoot(root).render(
    <StrictMode>
      <PageStoreContext.Provider value={store}>
        <App />
      </PageStoreContext.Provider>
    </StrictMode>,
  );
}
