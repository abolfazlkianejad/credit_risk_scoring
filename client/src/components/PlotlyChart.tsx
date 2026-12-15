import { useEffect, useRef, useState } from 'react';
import type * as PlotlyTypes from 'plotly.js';
import Plotly from 'plotly.js-dist-min';
import { BarChart3 } from 'lucide-react';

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

    let observer: ResizeObserver | null = null;
    try {
      setRenderFailed(false);
      Plotly.newPlot(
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
              Plotly.Plots.resize(containerRef.current);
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

    return () => {
      if (observer) observer.disconnect();
      try {
        Plotly.purge(el);
      } catch {
        // Ignore cleanup errors in headless test environments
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
