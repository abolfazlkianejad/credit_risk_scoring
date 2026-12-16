import { useEffect, useRef, useState } from 'react';
import type * as PlotlyTypes from 'plotly.js';
import { BarChart3 } from 'lucide-react';

// Plotly is ~4 MB minified. Load it on demand (first rendered chart) so the
// initial application shell stays small; all chart functionality is unchanged.
interface PlotlyLike {
  newPlot(
    el: HTMLElement,
    data: PlotlyTypes.Data[],
    layout: Partial<PlotlyTypes.Layout>,
    config: Partial<PlotlyTypes.Config>
  ): unknown;
  Plots: { resize(el: HTMLElement): void };
  purge(el: HTMLElement): void;
}
let plotlyPromise: Promise<PlotlyLike> | null = null;
function loadPlotly(): Promise<PlotlyLike> {
  if (!plotlyPromise) {
    plotlyPromise = import('plotly.js-dist-min').then(
      (m) => (m.default ?? m) as unknown as PlotlyLike
    );
  }
  return plotlyPromise;
}

interface PlotlyChartProps {
  data: PlotlyTypes.Data[];
  layout: Partial<PlotlyTypes.Layout>;
  config?: Partial<PlotlyTypes.Config>;
  emptyMessage?: string;
  ariaLabel?: string;
  minHeight?: number;
}

export function PlotlyChart({
  data,
  layout,
  config,
  emptyMessage = 'Chart data is unavailable for this view.',
  ariaLabel,
  minHeight = 320,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [renderFailed, setRenderFailed] = useState(false);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || data.length === 0) return;

    let cancelled = false;
    let observer: ResizeObserver | null = null;
    let plotly: PlotlyLike | null = null;

    void loadPlotly()
      .then((module) => {
        if (cancelled || !containerRef.current) return;
        plotly = module;
        try {
          setRenderFailed(false);
          module.newPlot(
            el,
            data,
            {
              paper_bgcolor: 'rgba(0,0,0,0)',
              plot_bgcolor: 'rgba(0,0,0,0)',
              font: {
                family: 'DM Sans, system-ui, -apple-system, sans-serif',
                color: '#0F172A',
                size: 12,
              },
              autosize: true,
              ...layout,
            },
            {
              responsive: true,
              displayModeBar: false,
              ...config,
            }
          );

          if (typeof ResizeObserver !== 'undefined') {
            observer = new ResizeObserver(() => {
              if (containerRef.current) {
                try {
                  module.Plots.resize(containerRef.current);
                } catch {
                  // Ignore resize errors when element is detached
                }
              }
            });
            observer.observe(el);
          }
        } catch {
          setRenderFailed(true);
        }
      })
      .catch(() => {
        if (!cancelled) setRenderFailed(true);
      });

    return () => {
      cancelled = true;
      if (observer) observer.disconnect();
      if (plotly) {
        try {
          plotly.purge(el);
        } catch {
          // Ignore cleanup errors in headless test environments
        }
      }
    };
  }, [data, layout, config]);

  if (data.length === 0 || renderFailed) {
    return (
      <div
        className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50 px-4 py-10 text-center"
        style={{ minHeight }}
      >
        <BarChart3 className="w-6 h-6 text-slate-400 mb-2" aria-hidden="true" />
        <p className="text-sm text-slate-500 max-w-md">{emptyMessage}</p>
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className="w-full"
      style={{ minHeight }}
      role="img"
      aria-label={ariaLabel}
    />
  );
}
