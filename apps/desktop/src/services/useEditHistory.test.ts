import { describe, expect, it } from "vitest";
import { makeRecipe } from "./testFixtures";
import { appendHistory, createHistory, jumpHistory } from "./useEditHistory";

const start = Date.parse("2026-12-06T12:00:00.000Z");
const at = (offset: number) => new Date(start + offset).toISOString();

describe("edit history", () => {
  it("takes immutable snapshots and collapses only rapid edits of the same control", () => {
    const original = makeRecipe();
    const initial = createHistory(original, at(0));
    original.adjustments.color.exposure = 3;
    expect(initial.entries[0].recipe.adjustments.color.exposure).toBe(0);

    const first = appendHistory(initial, makeRecipe(0.5), "Exposure (EV)", at(100));
    const second = appendHistory(first, makeRecipe(0.7), "Exposure (EV)", at(700));
    expect(second.entries).toHaveLength(2);
    expect(second.entries[1].recipe.adjustments.color.exposure).toBe(0.7);

    const third = appendHistory(second, makeRecipe(1), "Exposure (EV)", at(1401));
    expect(third.entries).toHaveLength(3);
    expect(third.index).toBe(2);
    expect(first.entries[1].recipe.adjustments.color.exposure).toBe(0.5);
  });

  it("keeps consecutive brush strokes as separate undo steps", () => {
    const firstRecipe = makeRecipe();
    firstRecipe.adjustments.local_adjustments = [{
      id: "local", name: "Local", visible: true, opacity: 1,
      adjustments: { exposure: 0.5, contrast: 0, highlights: 0, shadows: 0, temperature: 0, tint: 0, saturation: 0 },
      strokes: [{ mode: "paint", size: 0.1, feather: 0.5, flow: 0.7, points: [[0.2, 0.3]] }],
    }];
    const secondRecipe = structuredClone(firstRecipe);
    secondRecipe.adjustments.local_adjustments[0].strokes.push({
      mode: "paint", size: 0.1, feather: 0.5, flow: 0.7, points: [[0.4, 0.3], [0.5, 0.4]],
    });
    let history = createHistory(makeRecipe(), at(0));
    history = appendHistory(history, firstRecipe, "Paint local mask", at(100), false);
    history = appendHistory(history, secondRecipe, "Paint local mask", at(150), false);
    expect(history.entries).toHaveLength(3);
    history = jumpHistory(history, 1);
    expect(history.entries[history.index].recipe.adjustments.local_adjustments[0].strokes).toHaveLength(1);
    history = jumpHistory(history, 2);
    expect(history.entries[history.index].recipe.adjustments.local_adjustments[0].strokes).toHaveLength(2);
  });

  it("truncates the redo branch after editing an undone state", () => {
    let history = createHistory(makeRecipe(), at(0));
    history = appendHistory(history, makeRecipe(1), "First", at(1000));
    history = appendHistory(history, makeRecipe(2), "Second", at(2000));
    history = jumpHistory(history, 1, at(3000));
    expect(history.entries[history.index].recipe.adjustments.color.exposure).toBe(1);

    history = appendHistory(history, makeRecipe(4), "New branch", at(4000));
    expect(history.entries).toHaveLength(3);
    expect(history.index).toBe(2);
    expect(history.entries.map((entry) => entry.recipe.adjustments.color.exposure)).toEqual([0, 1, 4]);
  });

  it("retains the latest 50 steps and rejects invalid history navigation", () => {
    let history = createHistory(makeRecipe(), at(0));
    for (let index = 0; index < 60; index++) {
      history = appendHistory(history, makeRecipe(index + 1), `Step ${index}`, at((index + 1) * 1000));
    }
    expect(history.entries).toHaveLength(50);
    expect(history.index).toBe(49);
    expect(history.entries[0].label).toBe("Step 10");
    expect(history.entries[49].label).toBe("Step 59");

    expect(jumpHistory(history, -1)).toBe(history);
    expect(jumpHistory(history, 50)).toBe(history);
    expect(jumpHistory(history, 1.5)).toBe(history);
    expect(jumpHistory(history, Number.NaN)).toBe(history);
    expect(jumpHistory(history, 49)).toBe(history);
  });
});
