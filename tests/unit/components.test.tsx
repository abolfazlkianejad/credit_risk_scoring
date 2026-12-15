import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { InputForm } from '../../client/src/components/InputForm';
import { PredictionResult } from '../../client/src/components/PredictionResult';
import { PlotlyChart } from '../../client/src/components/PlotlyChart';
import {
  PredictionHistoryPage,
  type SessionPredictionRecord,
} from '../../client/src/pages/PredictionHistoryPage';
import {
  CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
  SAMPLE_CUSTOMER,
} from '../../shared/creditRiskSchema';

describe('InputForm validation and submission', () => {
  it('validates required empty fields, fractional integers, and out-of-range inputs inline', async () => {
    const onSubmit = vi.fn();
    render(<InputForm onSubmit={onSubmit} isSubmitting={false} activeMode="LIVE" />);

    const ageInput = screen.getByLabelText(/Applicant Age/i, { selector: 'input' });
    const incomeInput = screen.getByLabelText(/Annual Income/i, { selector: 'input' });
    const rateInput = screen.getByLabelText(/Annual Interest Rate/i, { selector: 'input' });
    const credHistInput = screen.getByLabelText(/Credit History Length/i, { selector: 'input' });

    fireEvent.change(ageInput, { target: { value: '' } });
    fireEvent.change(incomeInput, { target: { value: '' } });
    fireEvent.change(rateInput, { target: { value: '125' } });
    fireEvent.change(credHistInput, { target: { value: '4.5' } });

    fireEvent.click(screen.getByRole('button', { name: /Predict Credit Risk/i }));

    expect(await screen.findByText(/Applicant Age is required\./i)).toBeInTheDocument();
    expect(screen.getByText(/Annual Income is required\./i)).toBeInTheDocument();
    expect(
      screen.getByText(/Annual Interest Rate must be between 0\.01 and 100\./i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Credit History Length must be a whole integer\./i)
    ).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent(/Validation failed for 4 fields/i);
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('disables submission in UNAVAILABLE mode and allows reset to canonical sample', async () => {
    const onSubmit = vi.fn();
    render(<InputForm onSubmit={onSubmit} isSubmitting={false} activeMode="UNAVAILABLE" />);

    const submitBtn = screen.getByRole('button', { name: /Predict Credit Risk/i });
    expect(submitBtn).toBeDisabled();

    const ageInput = screen.getByLabelText(/Applicant Age/i, {
      selector: 'input',
    }) as HTMLInputElement;
    fireEvent.change(ageInput, { target: { value: '55' } });
    expect(ageInput.value).toBe('55');

    fireEvent.click(screen.getByRole('button', { name: /Reset to Canonical Sample/i }));
    expect(ageInput.value).toBe(String(SAMPLE_CUSTOMER.person_age));
  });

  it('submits updated 11-field customer payload when categorical and numeric inputs change', async () => {
    const onSubmit = vi.fn();
    render(<InputForm onSubmit={onSubmit} isSubmitting={false} activeMode="LIVE" />);

    fireEvent.change(screen.getByLabelText(/Loan Grade/i, { selector: 'select' }), {
      target: { value: 'D' },
    });
    fireEvent.change(screen.getByLabelText(/Loan Amount/i, { selector: 'input' }), {
      target: { value: '18500' },
    });

    fireEvent.click(screen.getByRole('button', { name: /Predict Credit Risk/i }));
    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith({
        ...SAMPLE_CUSTOMER,
        loan_grade: 'D',
        loan_amnt: 18500,
      });
    });
  });
});

describe('PredictionResult rendering', () => {
  it('renders LIVE HIGH_RISK and LOW_RISK results with submitted inputs and disclaimer', () => {
    const { rerender } = render(
      <PredictionResult
        prediction={{
          default_probability: 0.42,
          risk_level: 'HIGH_RISK',
          decision_threshold: 0.3,
        }}
        submittedInput={SAMPLE_CUSTOMER}
      />
    );

    expect(screen.getByText('LIVE FastAPI Response')).toBeInTheDocument();
    expect(screen.getByText('42.00%')).toBeInTheDocument();
    expect(screen.getByText('30.00%')).toBeInTheDocument();
    expect(screen.getAllByText('HIGH_RISK').length).toBeGreaterThan(0);
    expect(screen.getByText('Submitted Applicant Input Summary')).toBeInTheDocument();
    expect(screen.getByText('45500')).toBeInTheDocument();
    expect(
      screen.getByText(/This assessment is an experimental ML output based on a synthetic dataset/i)
    ).toBeInTheDocument();

    rerender(
      <PredictionResult
        prediction={{
          default_probability: 0.145,
          risk_level: 'LOW_RISK',
          decision_threshold: 0.3,
        }}
        submittedInput={SAMPLE_CUSTOMER}
      />
    );

    expect(screen.getByText('14.50%')).toBeInTheDocument();
    expect(screen.getAllByText('LOW_RISK').length).toBeGreaterThan(0);
    expect(screen.getByText(/LOW_RISK · Below Cutoff/i)).toBeInTheDocument();
  });

  it('renders clear DEMO MODE labels for canonical sample and non-predictive preview for custom inputs', () => {
    const { rerender } = render(
      <PredictionResult
        prediction={{
          default_probability: CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
          risk_level: 'LOW_RISK',
          decision_threshold: 0.3,
          is_demo: true,
          demo_mode_type: 'canonical_sample',
          demo_notice: 'Canonical repository sample output.',
        }}
        submittedInput={SAMPLE_CUSTOMER}
      />
    );

    expect(screen.getAllByText(/DEMO MODE — NOT A LIVE ML PREDICTION/i).length).toBeGreaterThan(0);
    expect(screen.getByText('16.34%')).toBeInTheDocument();

    rerender(
      <PredictionResult
        prediction={{
          default_probability: null,
          risk_level: null,
          decision_threshold: 0.3,
          is_demo: true,
          demo_mode_type: 'non_predictive_preview',
          demo_notice: 'Custom inputs cannot be scored without LIVE FastAPI.',
        }}
        submittedInput={{ ...SAMPLE_CUSTOMER, loan_amnt: 25000 }}
      />
    );

    expect(screen.getByText('Requires LIVE API')).toBeInTheDocument();
    expect(screen.getByText('Not Scored')).toBeInTheDocument();
    expect(screen.getByText('25000')).toBeInTheDocument();
  });
});

describe('PlotlyChart Empty State & PredictionHistoryPage', () => {
  it('renders empty state message when chart data is empty', () => {
    render(
      <PlotlyChart
        data={[]}
        layout={{}}
        emptyMessage="ROC curve coordinates are unavailable."
      />
    );
    expect(screen.getByText('ROC curve coordinates are unavailable.')).toBeInTheDocument();
  });

  it('renders empty history state and navigates to Credit Assessment', () => {
    const onNavigate = vi.fn();
    render(
      <PredictionHistoryPage records={[]} onClearHistory={vi.fn()} onNavigate={onNavigate} />
    );

    expect(screen.getByText(/No predictions in this session yet/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Go to Credit Assessment/i }));
    expect(onNavigate).toHaveBeenCalledWith('assessment');
  });

  it('filters by mode and risk level, sorts by timestamp and probability, and clears history', () => {
    const onClear = vi.fn();
    const onNavigate = vi.fn();
    const records: SessionPredictionRecord[] = [
      {
        id: '1',
        timestamp: '2026-12-14T10:00:00.000Z',
        defaultProbability: 0.45,
        riskLevel: 'HIGH_RISK',
        decisionThreshold: 0.3,
        mode: 'LIVE',
        loanGrade: 'D',
        loanIntent: 'MEDICAL',
      },
      {
        id: '2',
        timestamp: '2026-12-14T10:05:00.000Z',
        defaultProbability: CANONICAL_SAMPLE_DEFAULT_PROBABILITY,
        riskLevel: 'LOW_RISK',
        decisionThreshold: 0.3,
        mode: 'DEMO',
        demoType: 'canonical_sample',
        loanGrade: 'B',
        loanIntent: 'PERSONAL',
      },
      {
        id: '3',
        timestamp: '2026-12-14T10:02:00.000Z',
        defaultProbability: null,
        riskLevel: null,
        decisionThreshold: 0.3,
        mode: 'DEMO',
        demoType: 'non_predictive_preview',
        loanGrade: 'C',
        loanIntent: 'VENTURE',
      },
    ];

    render(
      <PredictionHistoryPage
        records={records}
        onClearHistory={onClear}
        onNavigate={onNavigate}
      />
    );

    expect(screen.getByText('Session Assessments (3 of 3)')).toBeInTheDocument();

    // Filter by mode = LIVE
    fireEvent.change(screen.getByLabelText('Filter by mode'), { target: { value: 'LIVE' } });
    expect(screen.getByText('Session Assessments (1 of 3)')).toBeInTheDocument();
    expect(screen.getByText('45.0000%')).toBeInTheDocument();

    // Reset mode, filter by risk = LOW_RISK (excludes HIGH_RISK and non-predictive null)
    fireEvent.change(screen.getByLabelText('Filter by mode'), { target: { value: 'ALL' } });
    fireEvent.change(screen.getByLabelText('Filter by risk level'), {
      target: { value: 'LOW_RISK' },
    });
    expect(screen.getByText('Session Assessments (1 of 3)')).toBeInTheDocument();
    expect(screen.getByText('16.3398%')).toBeInTheDocument();

    // Reset filters and sort by probability ascending (null/-1 first, then 16.3398%, then 45.0000%)
    fireEvent.change(screen.getByLabelText('Filter by risk level'), { target: { value: 'ALL' } });
    fireEvent.click(screen.getByRole('button', { name: /Prob/i }));
    fireEvent.click(screen.getByRole('button', { name: /Prob/i }));
    const rowsAsc = screen.getAllByRole('row').slice(1);
    expect(rowsAsc[0]).toHaveTextContent('Not scored');
    expect(rowsAsc[1]).toHaveTextContent('16.3398%');
    expect(rowsAsc[2]).toHaveTextContent('45.0000%');

    // Toggle time sort ascending
    fireEvent.click(screen.getByRole('button', { name: /Time/i }));
    fireEvent.click(screen.getByRole('button', { name: /Time/i }));
    const rowsByTimeAsc = screen.getAllByRole('row').slice(1);
    expect(rowsByTimeAsc[0]).toHaveTextContent('45.0000%');
    expect(rowsByTimeAsc[1]).toHaveTextContent('Not scored');
    expect(rowsByTimeAsc[2]).toHaveTextContent('16.3398%');

    // Clear session history via modal
    fireEvent.click(screen.getByRole('button', { name: /Clear Session History/i }));
    fireEvent.click(screen.getByRole('button', { name: /Confirm Clear/i }));
    expect(onClear).toHaveBeenCalledTimes(1);
  });
});
