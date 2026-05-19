import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { FunnelBreakdown } from '@/components/FunnelBreakdown';

describe('FunnelBreakdown', () => {
  it('returns null on empty breakdown', () => {
    const { container } = render(<FunnelBreakdown breakdown={{}} />);
    expect(container).toBeEmptyDOMElement();
  });

  it('renders one row per funnel event', () => {
    render(
      <FunnelBreakdown
        breakdown={{ page_view: 1.5, add_to_cart: -2.0, purchase: 0.5 }}
      />,
    );
    expect(screen.getByTestId('funnel-row-page_view')).toBeInTheDocument();
    expect(screen.getByTestId('funnel-row-add_to_cart')).toBeInTheDocument();
    expect(screen.getByTestId('funnel-row-purchase')).toBeInTheDocument();
  });

  it('sorts entries by |value| descending', () => {
    render(
      <FunnelBreakdown
        breakdown={{ small: 0.1, large: -3.0, medium: 1.5 }}
      />,
    );
    const root = screen.getByTestId('funnel-breakdown');
    const rows = Array.from(root.querySelectorAll('[data-testid^="funnel-row-"]'));
    const names = rows.map((r) => r.getAttribute('data-testid'));
    expect(names).toEqual([
      'funnel-row-large',
      'funnel-row-medium',
      'funnel-row-small',
    ]);
  });

  it('renders deviation values with a sign', () => {
    render(<FunnelBreakdown breakdown={{ a: 2.5, b: -1.25 }} />);
    expect(screen.getByTestId('funnel-value-a')).toHaveTextContent('+2.50σ');
    expect(screen.getByTestId('funnel-value-b')).toHaveTextContent('-1.25σ');
  });

  it('tags positive vs negative rows', () => {
    render(<FunnelBreakdown breakdown={{ up: 2, down: -2 }} />);
    expect(screen.getByTestId('funnel-row-up')).toHaveAttribute('data-sign', 'positive');
    expect(screen.getByTestId('funnel-row-down')).toHaveAttribute('data-sign', 'negative');
  });

  it('scales bar widths against the max-absolute value', () => {
    render(<FunnelBreakdown breakdown={{ big: 4.0, small: 1.0 }} />);
    const root = screen.getByTestId('funnel-breakdown');
    const bars = Array.from(root.querySelectorAll('[style*="width"]'));
    const widths = bars.map((b) => (b as HTMLElement).style.width);
    // bigger entry renders first → 100%
    expect(widths[0]).toBe('100%');
    expect(widths[1]).toBe('25%');
  });

  it('handles a single entry without dividing by zero', () => {
    render(<FunnelBreakdown breakdown={{ only: 0 }} />);
    expect(screen.getByTestId('funnel-row-only')).toBeInTheDocument();
  });
});
