import { describe, expect, test } from "vitest";

import { theme } from "../src/theme";

const channel = (hex: string, shift: number) => parseInt(hex.slice(shift, shift + 2), 16);

const luminance = (hex: string) => {
  const r = channel(hex, 1) / 255;
  const g = channel(hex, 3) / 255;
  const b = channel(hex, 5) / 255;
  return 0.299 * r + 0.587 * g + 0.114 * b;
};

describe("theme tokens", () => {
  test("every color token is a valid 6-digit hex color", () => {
    for (const [name, value] of Object.entries(theme)) {
      if (typeof value !== "string") continue;
      expect(value).toMatch(/^#[0-9a-f]{6}$/);
      expect(value, `${name} must be lower-case hex`).toBe(value.toLowerCase());
    }
  });

  test("spacing and radius are positive numbers", () => {
    expect(theme.space).toBeGreaterThan(0);
    expect(theme.radius).toBeGreaterThan(0);
  });

  test("the accent pair contrasts: text on accent uses the dark accent text", () => {
    expect(luminance(theme.accent)).toBeGreaterThan(luminance(theme.accentText));
    expect(luminance(theme.accentText)).toBeLessThan(0.1);
  });

  test("the dark background is far darker than the text color", () => {
    expect(luminance(theme.bg)).toBeLessThan(luminance(theme.text) / 4);
  });
});
