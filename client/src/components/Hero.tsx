import type { AppMode, SystemStatusResponse } from '../../../shared/creditRiskSchema';
import { APP_SUBTITLE, APP_TITLE } from '../../../shared/creditRiskSchema';

interface HeroProps {
  activeMode: AppMode;
  systemStatus: SystemStatusResponse | null;
  checkingHealth: boolean;
}

export function Hero({ activeMode, systemStatus, checkingHealth }: HeroProps) {
  let pillClass = 'offline';
  let statusText = 'API Offline';

  if (checkingHealth && !systemStatus) {
    pillClass = 'warning';
    statusText = 'Checking API';
  } else if (systemStatus?.fastapi_reachable && systemStatus.model_loaded) {
    pillClass = 'online';
    statusText = 'API Online · Model Ready';
  } else if (systemStatus?.fastapi_reachable) {
    pillClass = 'warning';
    statusText = 'API Online · Model Not Ready';
  }

  return (
    <section className="crs-hero" aria-label="Application header">
      <div className="crs-hero-top">
        <div>
          <h1 className="crs-hero-title">{APP_TITLE}</h1>
          <p className="crs-hero-subtitle">{APP_SUBTITLE}</p>
        </div>
        <span className={`crs-status-pill ${pillClass}`} role="status">
          ● {statusText}
        </span>
      </div>
      <p className="mt-4 text-xs text-white/70">
        Mode: <strong>{activeMode}</strong> · threshold{' '}
        {systemStatus?.decision_threshold !== null &&
        systemStatus?.decision_threshold !== undefined
          ? systemStatus.decision_threshold.toFixed(2)
          : 'unavailable'}{' '}
        · synthetic-data portfolio prototype
      </p>
    </section>
  );
}
