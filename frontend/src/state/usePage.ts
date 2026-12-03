import { createContext, useContext } from 'react';
import { useStore } from 'zustand';
import type { PageActions, PageState, PageStore } from './store';

export const PageStoreContext = createContext<PageStore | null>(null);

/**
 * A value from the page state. The selector must return the same object while the state is the same,
 * as zustand 5 requires; derived values are computed with useMemo in the component.
 */
export function usePage<Value>(selector: (state: PageState & PageActions) => Value): Value {
  const store = useContext(PageStoreContext);
  if (store === null) throw new Error('usePage needs a PageStoreContext provider');
  return useStore(store, selector);
}
