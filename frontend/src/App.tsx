import { useEffect } from 'react';
import { Header } from './components/Header';
import { Inspector } from './components/Inspector';
import { ModelLoader } from './components/ModelLoader';
import { PromptPanel } from './components/PromptPanel';
import { usePage } from './state/usePage';

/** The page: header, the model loader until the chosen model is ready, prompt A and what its run shows. */
export function App() {
  const start = usePage((state) => state.start);
  const wide = usePage((state) => state.inspector.tab === 'attention');
  useEffect(() => {
    void start();
  }, [start]);
  return (
    <div className="app">
      <Header />
      <ModelLoader />
      <main className="workspace" data-wide={wide ? '' : undefined}>
        <PromptPanel slotKey="A" />
        <Inspector slotKey="A" />
      </main>
    </div>
  );
}
