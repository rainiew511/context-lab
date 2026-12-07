import { useEffect } from 'react';
import { ChanceBars } from './components/ChanceBars';
import { Header } from './components/Header';
import { Headline } from './components/Headline';
import { HoverCardProvider } from './components/HoverCard';
import { InspectionBar } from './components/InspectionBar';
import { Inspector } from './components/Inspector';
import { AddPromptB, PromptPanel } from './components/PromptPanel';
import { RunArea } from './components/RunArea';
import { usePage } from './state/usePage';

/**
 * The page in one column: header, the bar naming what is inspected, the result sentence, prompts A and B side by side,
 * Run both, where the chances went, and what the runs show (DESIGN.md section 3). One hover card serves the whole page.
 */
export function App() {
  const start = usePage((state) => state.start);
  const hasB = usePage((state) => state.slots.B !== undefined);
  const shown = usePage((state) => state.inspector.show);
  useEffect(() => {
    void start();
  }, [start]);
  return (
    <HoverCardProvider>
      <div className="app">
        <Header />
        <InspectionBar />
        <main className="workspace">
          <Headline />
          <div className="prompts">
            <PromptPanel slotKey="A" />
            {hasB ? <PromptPanel slotKey="B" /> : <AddPromptB />}
          </div>
          <RunArea />
          <ChanceBars />
          <Inspector show={shown} />
        </main>
      </div>
    </HoverCardProvider>
  );
}
