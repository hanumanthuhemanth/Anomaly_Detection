import { describe, expect, it } from 'vitest';

describe('environment', () => {
  it('runs vitest with jsdom', () => {
    expect(typeof window).toBe('object');
    expect(window.document.documentElement.tagName).toBe('HTML');
  });
});
