import { useEffect } from 'react';
import { Header } from './components/Header';
import { Inspector } from './components/Inspector';
import { ModelLoader } from './components/ModelLoader';
import { PromptPanel } from './components/PromptPanel';
import { usePage } from './state/usePage';

/** The page: header, the model loader until the chosen model is ready, prompts A and B, and what the inspected prompt's run shows. */
export function App() {
  const start = usePage((state) => state.start);
  const wide = usePage((state) => state.inspector.tab === 'attention' || state.inspector.show === 'compare');
  const hasB = usePage((state) => state.slots.B !== undefined);
  const shown = usePage((state) => state.inspector.show);
  useEffect(() => {
    void start();
  }, [start]);
  return (
    <div className="app">
      <Header />
      <ModelLoader />
      <main className="workspace" data-wide={wide ? '' : undefined}>
        <div className="prompts">
          <PromptPanel slotKey="A" />
          {hasB && <PromptPanel slotKey="B" />}
        </div>
        <Inspector show={shown} />
      </main>
    </div>
  );
}
