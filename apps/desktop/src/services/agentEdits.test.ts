import { describe, expect, it } from "vitest";
import { parseAgentEditProposal } from "./agentEdits";
import { makeRecipe } from "./testFixtures";

function proposal() {
  return {
    kind: "portrait-craft.edit-proposal",
    version: 1,
    id: "a".repeat(32),
    input_path: "D:\\photos\\portrait.jpg",
    recipe: makeRecipe(),
    changes: ["Exposure +0.25 EV"],
    requires_confirmation: true,
  };
}

describe("agent edit proposal boundaries", () => {
  it("accepts a complete server proposal without inventing edits", () => {
    expect(parseAgentEditProposal(proposal())).toEqual({
      id: "a".repeat(32),
      sourcePath: "D:\\photos\\portrait.jpg",
      recipe: makeRecipe(),
      changes: ["Exposure +0.25 EV"],
    });
  });

  it("rejects errors, automatic edits, and malformed recipes", () => {
    expect(parseAgentEditProposal({ error: "missing file" })).toBeNull();
    expect(parseAgentEditProposal({ ...proposal(), requires_confirmation: false })).toBeNull();
    expect(parseAgentEditProposal({ ...proposal(), changes: [] })).toBeNull();
    expect(parseAgentEditProposal({ ...proposal(), recipe: { preset: "natural_family" } })).toBeNull();
  });
});
