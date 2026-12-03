/** Card colors: each lineage keeps one color for the whole session, so a card's color follows it when it moves (DESIGN.md section 9). */

/** The number of card colors in the stylesheet, --card-0 to --card-7. */
export const CARD_COLOR_COUNT = 8;

const colorOfLineage = new Map<string, number>();

/** The CSS color of a card's lineage; lineages get the next free color the first time they are shown. */
export function cardColor(lineageId: string): string {
  let index = colorOfLineage.get(lineageId);
  if (index === undefined) {
    index = colorOfLineage.size % CARD_COLOR_COUNT;
    colorOfLineage.set(lineageId, index);
  }
  return `var(--card-${index})`;
}
