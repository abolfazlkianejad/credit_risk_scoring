import { useState, type ReactNode } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart2,
  BookOpen,
  Calculator,
  CheckCircle2,
  Clock,
  CloudOff,
  Gauge,
  LayoutDashboard,
  Menu,
  RefreshCw,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import type { AppMode, SystemStatusResponse } from '../../../../shared/creditRiskSchema';
import { APP_TITLE } from '../../../../shared/creditRiskSchema';
import { Button } from '../ui/Button';
import { Hero } from '../Hero';

export type NavSectionId =
  | 'overview'
  | 'assessment'
  | 'performance'
  | 'thresholds'
  | 'calibration'
  | 'history'
  | 'status'
  | 'about';

export interface NavItem {
  id: NavSectionId;
  label: string;
  icon: typeof LayoutDashboard;
}

export const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'assessment', label: 'Credit Assessment', icon: Calculator },
  { id: 'performance', label: 'Model Performance', icon: BarChart2 },
  { id: 'thresholds', label: 'Threshold Analysis', icon: SlidersHorizontal },
  { id: 'calibration', label: 'Calibration', icon: Gauge },
  { id: 'history', label: 'Prediction History', icon: Clock },
  { id: 'status', label: 'System Status', icon: Activity },
  { id: 'about', label: 'About Project', icon: BookOpen },
];

interface AppShellProps {
  activeSection: NavSectionId;
  onSelectSection: (section: NavSectionId) => void;
  activeMode: AppMode;
  systemStatus: SystemStatusResponse | null;
  checkingHealth: boolean;
  onRefreshStatus: () => void;
  onToggleDemo: (enabled: boolean) => void;
  demoEnabled: boolean;
  children: ReactNode;
}

export function AppShell({
  activeSection,
  onSelectSection,
  activeMode,
  systemStatus,
  checkingHealth,
  onRefreshStatus,
  onToggleDemo,
  demoEnabled,
  children,
}: AppShellProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const currentNav = NAV_ITEMS.find((item) => item.id === activeSection) ?? NAV_ITEMS[0];

  const handleNavClick = (section: NavSectionId) => {
    onSelectSection(section);
    setMobileMenuOpen(false);
  };

  const apiConnectivityText = checkingHealth && !systemStatus
    ? 'Checking API'
    : systemStatus?.fastapi_reachable
      ? 'API Connected'
      : systemStatus?.fastapi_configured
        ? 'API Unreachable'
        : 'API Unconfigured';

  const modelReadinessText = systemStatus?.model_loaded ? 'Model Loaded' : 'Model Not Loaded';

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between bg-[#0F172A] text-slate-100">
      <div>
        <div className="flex items-center justify-between px-5 py-5 border-b border-slate-800">
          <div className="min-w-0">
            <div className="text-base font-bold tracking-tight text-white whitespace-nowrap">
              {APP_TITLE}
            </div>
            <div className="text-xs text-slate-400 mt-0.5 whitespace-nowrap">
              Risk Analytics Console
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close navigation menu"
            className="lg:hidden inline-flex h-10 w-10 items-center justify-center rounded-lg text-slate-300 hover:bg-slate-800 hover:text-white cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav aria-label="Primary navigation" className="px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = item.id === activeSection;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavClick(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`w-full min-h-10 flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors duration-150 whitespace-nowrap cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-400 ${
                  isActive
                    ? 'bg-[#1D4ED8] text-white'
                    : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="border-t border-slate-800 px-4 py-4 space-y-3">
        <div>
          <div className="text-xs font-medium text-slate-400">Operating Mode</div>
          <div className="mt-1 flex items-center gap-2 text-sm font-semibold text-white">
            {activeMode === 'LIVE' && (
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" aria-hidden="true" />
            )}
            {activeMode === 'DEMO' && (
              <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" aria-hidden="true" />
            )}
            {activeMode === 'UNAVAILABLE' && (
              <CloudOff className="w-4 h-4 text-red-400 shrink-0" aria-hidden="true" />
            )}
            <span>{activeMode}</span>
          </div>
          <div className="mt-1 text-xs text-slate-400 tabular-nums">
            Threshold:{' '}
            {systemStatus?.decision_threshold !== null &&
            systemStatus?.decision_threshold !== undefined
              ? systemStatus.decision_threshold.toFixed(2)
              : 'Unavailable'}
          </div>
        </div>

        <div className="flex flex-col gap-2">
          {systemStatus?.mode !== 'LIVE' ? (
            <button
              type="button"
              onClick={() => onToggleDemo(!demoEnabled)}
              className="w-full min-h-10 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-100 hover:bg-slate-700 transition-colors whitespace-nowrap cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-400"
            >
              {demoEnabled ? 'Exit Demo Mode' : 'Switch to Demo Mode'}
            </button>
          ) : (
            <button
              type="button"
              onClick={() => onToggleDemo(!demoEnabled)}
              className="w-full min-h-10 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-100 hover:bg-slate-700 transition-colors whitespace-nowrap cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-400"
            >
              {demoEnabled ? 'Return to LIVE Mode' : 'Preview Demo Mode'}
            </button>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-[#F5F7FB] text-slate-900">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block w-[260px] shrink-0 border-r border-slate-800 sticky top-0 h-screen overflow-y-auto">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-50 lg:hidden flex"
          role="dialog"
          aria-modal="true"
          aria-label="Mobile navigation drawer"
        >
          <div
            className="fixed inset-0 bg-slate-950/60"
            onClick={() => setMobileMenuOpen(false)}
          />
          <div className="relative w-72 max-w-[85vw] h-full shadow-2xl z-10 overflow-y-auto">
            {sidebarContent}
          </div>
        </div>
      )}

      {/* Main Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Navigation Bar */}
        <header className="sticky top-0 z-30 bg-white border-b border-slate-200 px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden inline-flex h-10 w-10 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 cursor-pointer shrink-0"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="min-w-0 flex items-center gap-2 text-sm">
              <span className="font-semibold text-slate-900 whitespace-nowrap truncate">
                {APP_TITLE}
              </span>
              <span className="text-slate-300 hidden sm:inline" aria-hidden="true">
                /
              </span>
              <span className="text-slate-600 hidden sm:inline whitespace-nowrap truncate">
                {currentNav.label}
              </span>
            </div>
          </div>

          <div className="hidden md:flex items-center gap-2 text-xs text-slate-600 whitespace-nowrap">
            <span
              className={`font-semibold ${
                activeMode === 'LIVE'
                  ? 'text-[#15803D]'
                  : activeMode === 'DEMO'
                    ? 'text-[#B45309]'
                    : 'text-[#B91C1C]'
              }`}
            >
              Mode: {activeMode}
            </span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span>{apiConnectivityText}</span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span>{modelReadinessText}</span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <Button
              variant="secondary"
              size="sm"
              onClick={onRefreshStatus}
              disabled={checkingHealth}
              aria-label="Refresh backend status"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${checkingHealth ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              <span className="hidden sm:inline">Refresh Status</span>
            </Button>
          </div>
        </header>

        {/* Page Content */}
        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-6">
          <div className="crs-shell">
            <Hero
              activeMode={activeMode}
              systemStatus={systemStatus}
              checkingHealth={checkingHealth}
            />
            {children}
          </div>
        </main>
      </div>
    </div>
  );
}
