import { useEffect, useState } from 'react';
import { ChanceBars } from './components/ChanceBars';
import { FlowInside, FlowLayout } from './components/FlowLayout';
import { Header } from './components/Header';
import { Headline } from './components/Headline';
import { HoverCardProvider } from './components/HoverCard';
import { InspectionBar } from './components/InspectionBar';
import { Inspector } from './components/Inspector';
import { RunArea } from './components/RunArea';
import { usePage } from './state/usePage';

/**
 * The page: header, the bar with the A · B · A vs B switch, the result sentence, the prompts flowing through the model
 * into their next words, Run both and where the chances went; the results open below from the model's button
 * (DESIGN.md section 3). One hover card serves the whole page.
 */
export function App() {
  const start = usePage((state) => state.start);
  const shown = usePage((state) => state.inspector.show);
  const [inside, setInside] = useState(false);
  useEffect(() => {
    void start();
  }, [start]);
  return (
    <HoverCardProvider>
      <div className="app">
        <Header />
        <InspectionBar showHead={inside} />
        <main className="workspace">
          <Headline />
          <FlowLayout inside={inside} onInside={setInside} />
          <RunArea />
          <ChanceBars />
          {inside && (
            <FlowInside onClose={() => setInside(false)}>
              <Inspector show={shown} />
            </FlowInside>
          )}
        </main>
      </div>
    </HoverCardProvider>
  );
}
