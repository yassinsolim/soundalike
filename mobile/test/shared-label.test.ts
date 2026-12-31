import { describe, expect, test } from "vitest";

import { parseSharedLabel } from "../src/lib/spotify";

describe("parseSharedLabel with a title that holds the word by", () => {
  test.each([
    ["Stand by Me by Ben E. King", "Stand by Me", "Ben E. King"],
    ["Step By Step by New Kids On The Block", "Step By Step", "New Kids On The Block"],
  ])("splits %s at the artist", (line, title, artist) => {
    const text = `${line}\nhttps://open.spotify.com/track/0VjIjW4GlUZAMYd2vXMi3b`;
    expect(parseSharedLabel(text)).toEqual({ title, artist });
  });
});
